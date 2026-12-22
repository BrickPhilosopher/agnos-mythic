// SPDX-License-Identifier: MIT
// Copyright (c) 2026 BrickPhilosopher
//
// General-purpose Wave32 WMMA BF16 small-batch GEMM (M <= 64) for AMD RDNA 3.5 (gfx1151).
//
// Computes row-major Y[M, N] = X[M, K] * W[N, K]^T with FP32 accumulation and
// round-to-nearest-even BF16 output conversion. Zero weight-layout repacking required.
//
// Design:
//   - M <= 16:  Double-buffered LDS-X + non-temporal W-streaming Wave32 WMMA (for K <= 4096),
//               double-buffered shared-W + shared-X LDS Wave32 WMMA (16x64, PAD=8, CTA
//               K-stagger for general K, and optional Split-K for K >= 16384).
//   - M <= 32:  Double-buffered shared-W + shared-X LDS Wave32 WMMA (256 threads,
//               32x64 / 32x128, PAD=8, CTA K-stagger, Split-K for K >= 16384).
//   - M <= 64:  Double-buffered shared-W + shared-X LDS Wave32 WMMA (512 threads,
//               64x64 / 64x128, PAD=8, CTA K-stagger, Split-K for K >= 16384).
//
// Scope:
//   - Intended for main projection GEMMs with N >= 4096 and K >= 64 (K % 64 == 0).
//   - Narrow projections (N < 4096) and unaligned inputs return 0 so callers fall back
//     cleanly to hipBLASLt (torch.nn.functional.linear).
//
// Build standalone (no PyTorch headers required):
//   hipcc -O3 --shared -fPIC --offload-arch=gfx1151 \
//     agnos/kernels/gfx1151_bf16_smallbatch_gemm.hip \
//     -o agnos/kernels/libgfx1151_bf16_smallbatch_gemm.so

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace {

typedef uint32_t v4u32 __attribute__((ext_vector_type(4)));
typedef __bf16   bf16x16 __attribute__((ext_vector_type(16)));
typedef float    fp32x8  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ v4u32 load_nt_v4u32(const void* p) {
    return __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(p));
}

__device__ __forceinline__ v4u32 load_ca_v4u32(const void* p) {
    return *reinterpret_cast<const v4u32*>(p);
}

__device__ __forceinline__ bf16x16 pack_bf16x16(v4u32 lo, v4u32 hi) {
    union {
        uint32_t u[8];
        __bf16 b[16];
    } conv;
    conv.u[0] = lo[0]; conv.u[1] = lo[1]; conv.u[2] = lo[2]; conv.u[3] = lo[3];
    conv.u[4] = hi[0]; conv.u[5] = hi[1]; conv.u[6] = hi[2]; conv.u[7] = hi[3];
    return *reinterpret_cast<bf16x16*>(conv.b);
}

template <int STRIDE>
__device__ __forceinline__ bf16x16 load_lds_bf16x16(const __bf16* tile, int t_idx, int ks, int r) {
    const v4u32* p = reinterpret_cast<const v4u32*>(tile + (t_idx * 16 + r) * STRIDE + ks * 16);
    return pack_bf16x16(p[0], p[1]);
}

template <int ROWS, int BK, int NT, bool USE_NT, int ITERS>
__device__ __forceinline__ void prefetch_gmem_tile(
    const uint16_t* __restrict__ src,
    v4u32 (&regs)[ITERS],
    int r0, int k0, int r_max, int K
) {
    constexpr int VPR = BK / 8;
    constexpr int TOTAL = ROWS * VPR;
    const int tid = threadIdx.x;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int idx = tid + it * NT;
        if (idx < TOTAL) {
            int rr = idx / VPR;
            int kc = idx % VPR;
            int rg = r0 + rr;
            if (rg < r_max) {
                const void* addr = src + static_cast<size_t>(rg) * K + k0 + (kc << 3);
                regs[it] = USE_NT ? load_nt_v4u32(addr) : load_ca_v4u32(addr);
            } else {
                regs[it] = {0u, 0u, 0u, 0u};
            }
        }
    }
}

template <int ROWS, int BK, int STRIDE, int NT, int ITERS>
__device__ __forceinline__ void store_lds_tile(__bf16* dst, const v4u32 (&regs)[ITERS]) {
    constexpr int VPR = BK / 8;
    constexpr int TOTAL = ROWS * VPR;
    const int tid = threadIdx.x;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int idx = tid + it * NT;
        if (idx < TOTAL) {
            int rr = idx / VPR;
            int kc = idx % VPR;
            *reinterpret_cast<v4u32*>(dst + rr * STRIDE + (kc << 3)) = regs[it];
        }
    }
}

// Double-buffered shared-W + shared-X LDS Wave32 WMMA kernel.
// PAD avoids LDS bank conflicts; SWZ_K staggers CTA K-tile traversal to reduce L2/DRAM
// set aliasing on power-of-two K strides (e.g. K=4096).
template <int WM, int WN, int MT, int NT_W, int BK, int PAD, bool USE_NT,
          bool SPLIT_K = false, bool SWZ_K = false>
__global__ __launch_bounds__(WM * WN * 32)
void bf16_wmma_smallbatch_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    void* __restrict__ Y_out,
    int M, int N, int K, int k_per_split
) {
    constexpr int BM = WM * MT * 16;
    constexpr int BN = WN * NT_W * 16;
    constexpr int NT = WM * WN * 32;
    constexpr int STRIDE = BK + PAD;
    constexpr int KSUBS = BK / 16;
    constexpr int VPR = BK / 8;
    constexpr int X_ITERS = (BM * VPR + NT - 1) / NT;
    constexpr int W_ITERS = (BN * VPR + NT - 1) / NT;

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int sk_id = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
    const int k_start = SPLIT_K ? (sk_id * k_per_split) : 0;
    const int k_end = SPLIT_K ? min(K, k_start + k_per_split) : K;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave / WN;
    const int wn = wave % WN;
    const int r = lane & 15;
    const int half = lane >> 4;

    const int n_tiles = (k_end - k_start) / BK;
    if (n_tiles <= 0) return;

    const int k_stagger = (SWZ_K && !SPLIT_K) ? ((blockIdx.x * 7 + blockIdx.y * 13) % n_tiles) : 0;

    __shared__ alignas(16) __bf16 x_lds[2][BM * STRIDE];
    __shared__ alignas(16) __bf16 w_lds[2][BN * STRIDE];

    fp32x8 acc[MT][NT_W];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nw = 0; nw < NT_W; ++nw)
            acc[mt][nw] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int buf = 0;
    {
        int k0 = k_start + (SWZ_K && !SPLIT_K ? k_stagger * BK : 0);
        v4u32 xr[X_ITERS], wr[W_ITERS];
        prefetch_gmem_tile<BM, BK, NT, false, X_ITERS>(X, xr, m0, k0, M, K);
        prefetch_gmem_tile<BN, BK, NT, USE_NT, W_ITERS>(W, wr, n0, k0, N, K);
        store_lds_tile<BM, BK, STRIDE, NT, X_ITERS>(x_lds[0], xr);
        store_lds_tile<BN, BK, STRIDE, NT, W_ITERS>(w_lds[0], wr);
    }
    __syncthreads();

    for (int t = 0; t < n_tiles; ++t) {
        const int next_buf = buf ^ 1;
        v4u32 xr[X_ITERS], wr[W_ITERS];
        if (t + 1 < n_tiles) {
            int kt = (SWZ_K && !SPLIT_K) ? ((t + 1 + k_stagger) % n_tiles) : (t + 1);
            int k_next = k_start + kt * BK;
            prefetch_gmem_tile<BM, BK, NT, false, X_ITERS>(X, xr, m0, k_next, M, K);
            prefetch_gmem_tile<BN, BK, NT, USE_NT, W_ITERS>(W, wr, n0, k_next, N, K);
        }

        const __bf16* xcur = x_lds[buf] + (wm * MT * 16) * STRIDE;
        const __bf16* wcur = w_lds[buf] + (wn * NT_W * 16) * STRIDE;

        #pragma unroll
        for (int ks = 0; ks < KSUBS; ++ks) {
            bf16x16 a_frag[MT], b_frag[NT_W];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                a_frag[mt] = load_lds_bf16x16<STRIDE>(xcur, mt, ks, r);
            #pragma unroll
            for (int nw = 0; nw < NT_W; ++nw)
                b_frag[nw] = load_lds_bf16x16<STRIDE>(wcur, nw, ks, r);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int nw = 0; nw < NT_W; ++nw)
                    acc[mt][nw] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        a_frag[mt], b_frag[nw], acc[mt][nw]);
        }

        if (t + 1 < n_tiles) {
            store_lds_tile<BM, BK, STRIDE, NT, X_ITERS>(x_lds[next_buf], xr);
            store_lds_tile<BN, BK, STRIDE, NT, W_ITERS>(w_lds[next_buf], wr);
        }
        __syncthreads();
        buf = next_buf;
    }

    if constexpr (SPLIT_K) {
        float* partial = reinterpret_cast<float*>(Y_out) +
                         static_cast<size_t>(sk_id) * static_cast<size_t>(M) * static_cast<size_t>(N);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            #pragma unroll
            for (int nw = 0; nw < NT_W; ++nw) {
                int ng = n0 + (wn * NT_W + nw) * 16 + r;
                if (ng < N) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int mg = m0 + (wm * MT + mt) * 16 + 2 * i + half;
                        if (mg < M) partial[static_cast<size_t>(mg) * N + ng] = acc[mt][nw][i];
                    }
                }
            }
        }
    } else {
        uint16_t* Y = reinterpret_cast<uint16_t*>(Y_out);
        uint16_t* smem_y = reinterpret_cast<uint16_t*>(x_lds[0]);
        constexpr int CHUNK = (BN < 64) ? BN : 64;
        for (int c_n = 0; c_n < BN; c_n += CHUNK) {
            __syncthreads();
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                #pragma unroll
                for (int nw = 0; nw < NT_W; ++nw) {
                    int nc_full = (wn * NT_W + nw) * 16 + r;
                    if (nc_full >= c_n && nc_full < c_n + CHUNK) {
                        int nc = nc_full - c_n;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int mr = (wm * MT + mt) * 16 + 2 * i + half;
                            smem_y[mr * CHUNK + nc] = f32_to_bf16_rne(acc[mt][nw][i]);
                        }
                    }
                }
            }
            __syncthreads();
            const int total_u16 = BM * CHUNK;
            for (int idx = tid; idx < total_u16; idx += NT) {
                int mr = idx / CHUNK;
                int nc = idx % CHUNK;
                int mg = m0 + mr;
                int ng = n0 + c_n + nc;
                if (mg < M && ng < N) Y[static_cast<size_t>(mg) * N + ng] = smem_y[idx];
            }
        }
    }
}

// Double-buffered LDS-X + non-temporal direct W-streaming Wave32 WMMA kernel for M <= 16.
template <int WM, int WN, int BK, int NW, bool USE_NT>
__global__ __launch_bounds__(WM * WN * 32)
void bf16_m16_nt_direct_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    uint16_t* __restrict__ Y,
    int M, int N, int K
) {
    constexpr int BM = 16;
    constexpr int BN = WN * NW * 16;
    constexpr int NT = WM * WN * 32;
    constexpr int VPR = BK / 8;
    constexpr int KSUBS = BK / 16;
    constexpr int X_ITERS = (BM * VPR + NT - 1) / NT;
    constexpr int STRIDE = BK + 8;

    const int n0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wn = wave % WN;
    const int r = lane & 15;
    const int half = lane >> 4;

    const int n_tiles = K / BK;
    if (n_tiles <= 0) return;

    const int k_stagger = (blockIdx.x * 7) % n_tiles;

    __shared__ alignas(16) __bf16 x_lds[2][BM * STRIDE];

    fp32x8 acc[NW];
    #pragma unroll
    for (int j = 0; j < NW; ++j) acc[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int buf = 0;
    {
        v4u32 xr[X_ITERS];
        prefetch_gmem_tile<BM, BK, NT, false, X_ITERS>(X, xr, m0, k_stagger * BK, M, K);
        store_lds_tile<BM, BK, STRIDE, NT, X_ITERS>(x_lds[0], xr);
    }
    __syncthreads();

    for (int t = 0; t < n_tiles; ++t) {
        const int next_buf = buf ^ 1;
        int kt = (t + k_stagger) % n_tiles;
        int k_cur = kt * BK;
        v4u32 xr[X_ITERS];
        if (t + 1 < n_tiles) {
            int kt_n = (t + 1 + k_stagger) % n_tiles;
            prefetch_gmem_tile<BM, BK, NT, false, X_ITERS>(X, xr, m0, kt_n * BK, M, K);
        }

        const __bf16* xcur = x_lds[buf];
        #pragma unroll
        for (int ks = 0; ks < KSUBS; ++ks) {
            bf16x16 a_frag = load_lds_bf16x16<STRIDE>(xcur, 0, ks, r);
            #pragma unroll
            for (int j = 0; j < NW; ++j) {
                int ng = n0 + (wn * NW + j) * 16 + r;
                bf16x16 b_frag;
                if (ng < N) {
                    const uint16_t* wp = W + static_cast<size_t>(ng) * K + k_cur + ks * 16;
                    v4u32 lo = USE_NT ? load_nt_v4u32(wp) : load_ca_v4u32(wp);
                    v4u32 hi = USE_NT ? load_nt_v4u32(wp + 8) : load_ca_v4u32(wp + 8);
                    b_frag = pack_bf16x16(lo, hi);
                } else {
                    v4u32 z = {0u, 0u, 0u, 0u};
                    b_frag = pack_bf16x16(z, z);
                }
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, acc[j]);
            }
        }
        if (t + 1 < n_tiles) {
            store_lds_tile<BM, BK, STRIDE, NT, X_ITERS>(x_lds[next_buf], xr);
        }
        __syncthreads();
        buf = next_buf;
    }

    uint16_t* smem_y = reinterpret_cast<uint16_t*>(x_lds[0]);
    constexpr int CHUNK = (BN < 64) ? BN : 64;
    for (int c_n = 0; c_n < BN; c_n += CHUNK) {
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < NW; ++j) {
            int nc_full = (wn * NW + j) * 16 + r;
            if (nc_full >= c_n && nc_full < c_n + CHUNK) {
                int nc = nc_full - c_n;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int mr = 2 * i + half;
                    smem_y[mr * CHUNK + nc] = f32_to_bf16_rne(acc[j][i]);
                }
            }
        }
        __syncthreads();
        const int total_u16 = BM * CHUNK;
        for (int idx = tid; idx < total_u16; idx += NT) {
            int mr = idx / CHUNK;
            int nc = idx % CHUNK;
            int mg = m0 + mr;
            int ng = n0 + c_n + nc;
            if (mg < M && ng < N) Y[static_cast<size_t>(mg) * N + ng] = smem_y[idx];
        }
    }
}

__global__ void splitk_reduce_bf16_kernel(
    const float* __restrict__ partial,
    uint16_t* __restrict__ Y,
    int mn,
    int split_k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= mn) return;
    float s = 0.0f;
    for (int k = 0; k < split_k; ++k) {
        s += partial[static_cast<size_t>(k) * mn + idx];
    }
    Y[idx] = f32_to_bf16_rne(s);
}

inline void launch_splitk_reduce(
    const float* partial, uint16_t* Y, int mn, int split_k, hipStream_t stream
) {
    splitk_reduce_bf16_kernel<<<(mn + 255) / 256, 256, 0, stream>>>(partial, Y, mn, split_k);
}

inline int finish_launch(int kernel_id) {
    return (hipGetLastError() == hipSuccess) ? kernel_id : -1;
}

}  // namespace

extern "C" {

// General-purpose gfx1151 Wave32 WMMA BF16 small-batch GEMM auto-dispatch (M <= 64).
// Returns:
//   > 0 : selected kernel ID (execution launched on stream)
//     0 : shape/alignment outside kernel scope (caller should fall back to hipBLASLt)
//    -1 : HIP launch error
int agnos_bf16_smallbatch_linear(
    const void* X,
    const void* W,
    void* Y,
    int M, int N, int K,
    void* scratch,
    size_t scratch_bytes,
    void* stream_ptr
) {
    if (!X || !W || !Y || M <= 0 || M > 64 || N < 4096 || K < 64 || (K & 63) != 0) {
        return 0;
    }
    if ((reinterpret_cast<uintptr_t>(X) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(W) & 15u) != 0) {
        return 0;
    }

    hipStream_t s = reinterpret_cast<hipStream_t>(stream_ptr);
    const uint16_t* Xp = reinterpret_cast<const uint16_t*>(X);
    const uint16_t* Wp = reinterpret_cast<const uint16_t*>(W);
    uint16_t* Yp = reinterpret_cast<uint16_t*>(Y);
    const int mn = M * N;

    if (M <= 16) {
        if (N <= 8192 && K <= 4096) {
            dim3 grid((N + 63) / 64, (M + 15) / 16);
            bf16_m16_nt_direct_kernel<1, 4, 64, 1, true><<<grid, 128, 0, s>>>(Xp, Wp, Yp, M, N, K);
            return finish_launch(162);
        }
        if (N <= 8192 && K >= 16384 && scratch &&
            scratch_bytes >= static_cast<size_t>(4) * mn * sizeof(float)) {
            constexpr int sk = 4;
            const int kps = ((K / 64 + sk - 1) / sk) * 64;
            const int active_sk = (K + kps - 1) / kps;
            dim3 grid((N + 63) / 64, (M + 15) / 16, active_sk);
            bf16_wmma_smallbatch_kernel<1, 4, 1, 1, 64, 8, true, true, false>
                <<<grid, 128, 0, s>>>(Xp, Wp, scratch, M, N, K, kps);
            launch_splitk_reduce(reinterpret_cast<const float*>(scratch), Yp, mn, active_sk, s);
            return finish_launch(163);
        }
        dim3 grid((N + 63) / 64, (M + 15) / 16);
        bf16_wmma_smallbatch_kernel<1, 4, 1, 1, 64, 8, true, false, true>
            <<<grid, 128, 0, s>>>(Xp, Wp, Yp, M, N, K, K);
        return finish_launch(164);
    }

    if (M <= 32) {
        if (N <= 8192 && K >= 16384 && scratch &&
            scratch_bytes >= static_cast<size_t>(2) * mn * sizeof(float)) {
            constexpr int sk = 2;
            const int kps = ((K / 64 + sk - 1) / sk) * 64;
            const int active_sk = (K + kps - 1) / kps;
            dim3 grid((N + 127) / 128, (M + 31) / 32, active_sk);
            bf16_wmma_smallbatch_kernel<2, 4, 1, 2, 64, 8, true, true, false>
                <<<grid, 256, 0, s>>>(Xp, Wp, scratch, M, N, K, kps);
            launch_splitk_reduce(reinterpret_cast<const float*>(scratch), Yp, mn, active_sk, s);
            return finish_launch(322);
        }
        dim3 grid((N + 63) / 64, (M + 31) / 32);
        bf16_wmma_smallbatch_kernel<2, 4, 1, 1, 64, 8, true, false, true>
            <<<grid, 256, 0, s>>>(Xp, Wp, Yp, M, N, K, K);
        return finish_launch(323);
    }

    // 32 < M <= 64
    if (N <= 8192 && K >= 16384 && scratch &&
        scratch_bytes >= static_cast<size_t>(2) * mn * sizeof(float)) {
        constexpr int sk = 2;
        const int kps = ((K / 64 + sk - 1) / sk) * 64;
        const int active_sk = (K + kps - 1) / kps;
        dim3 grid((N + 127) / 128, (M + 63) / 64, active_sk);
        bf16_wmma_smallbatch_kernel<4, 4, 1, 2, 64, 8, true, true, false>
            <<<grid, 512, 0, s>>>(Xp, Wp, scratch, M, N, K, kps);
        launch_splitk_reduce(reinterpret_cast<const float*>(scratch), Yp, mn, active_sk, s);
        return finish_launch(642);
    }
    if (N <= 8192 && K <= 4096) {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        bf16_wmma_smallbatch_kernel<4, 4, 1, 1, 64, 8, true, false, true>
            <<<grid, 512, 0, s>>>(Xp, Wp, Yp, M, N, K, K);
        return finish_launch(643);
    }
    if (N <= 8192) {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        bf16_wmma_smallbatch_kernel<4, 4, 1, 1, 64, 8, true, false, true>
            <<<grid, 512, 0, s>>>(Xp, Wp, Yp, M, N, K, K);
        return finish_launch(644);
    }
    dim3 grid((N + 127) / 128, (M + 63) / 64);
    bf16_wmma_smallbatch_kernel<4, 4, 1, 2, 64, 8, true, false, false>
        <<<grid, 512, 0, s>>>(Xp, Wp, Yp, M, N, K, K);
    return finish_launch(645);
}

}  // extern "C"
