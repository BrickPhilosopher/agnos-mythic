#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstdio>

// Note: this file builds standalone with `hipcc -O3 --shared -fPIC` (without torch headers),
// so launchers return C-ABI int status codes (0 = OK, non-zero = bounds or HIP launch error)
// instead of throwing TORCH_CHECK exceptions across ctypes.

typedef uint32_t v4u32 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float dot_bf16x8_v4(v4u32 wv, const float x[8]) {
    float s0 = 0.0f, s1 = 0.0f;
    s0 = fmaf(__uint_as_float((wv[0] & 0xFFFFu) << 16), x[0], s0);
    s1 = fmaf(__uint_as_float((wv[0] & 0xFFFF0000u)),   x[1], s1);
    s0 = fmaf(__uint_as_float((wv[1] & 0xFFFFu) << 16), x[2], s0);
    s1 = fmaf(__uint_as_float((wv[1] & 0xFFFF0000u)),   x[3], s1);
    s0 = fmaf(__uint_as_float((wv[2] & 0xFFFFu) << 16), x[4], s0);
    s1 = fmaf(__uint_as_float((wv[2] & 0xFFFF0000u)),   x[5], s1);
    s0 = fmaf(__uint_as_float((wv[3] & 0xFFFFu) << 16), x[6], s0);
    s1 = fmaf(__uint_as_float((wv[3] & 0xFFFF0000u)),   x[7], s1);
    return s0 + s1;
}

__device__ __forceinline__ void unpack_bf16x8(v4u32 v, float out[8]) {
    out[0] = __uint_as_float((v[0] & 0xFFFFu) << 16);
    out[1] = __uint_as_float((v[0] & 0xFFFF0000u));
    out[2] = __uint_as_float((v[1] & 0xFFFFu) << 16);
    out[3] = __uint_as_float((v[1] & 0xFFFF0000u));
    out[4] = __uint_as_float((v[2] & 0xFFFFu) << 16);
    out[5] = __uint_as_float((v[2] & 0xFFFF0000u));
    out[6] = __uint_as_float((v[3] & 0xFFFFu) << 16);
    out[7] = __uint_as_float((v[3] & 0xFFFF0000u));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Wave32 warp reduction (AMD RDNA 3 / RDNA 3.5; NOT wave64 CDNA without width adjustment).
__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// =========================================================================
// 1. M=1 Cooperative Multi-Wave BF16 GEMV (up to 240.5 GB/s on gfx1151!)
// =========================================================================
template <int WAVES, int R, bool USE_NT>
__global__ void __launch_bounds__(WAVES * 32, 2)
bf16_gemv_coop_m1_kernel(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    int N, int K8
) {
    constexpr int NT = WAVES * 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int base_row = blockIdx.x * R;

    const v4u32* x4 = reinterpret_cast<const v4u32*>(x);
    const v4u32* wr[R];
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int rr = (base_row + r < N) ? (base_row + r) : (N - 1);
        wr[r] = reinterpret_cast<const v4u32*>(W) + (size_t)rr * K8;
        acc[r] = 0.0f;
    }

    for (int k = tid; k < K8; k += NT) {
        float xf[8];
        unpack_bf16x8(x4[k], xf);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            v4u32 wv = USE_NT ? __builtin_nontemporal_load(wr[r] + k) : wr[r][k];
            acc[r] += dot_bf16x8_v4(wv, xf);
        }
    }

    __shared__ float smem[R][WAVES];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = warp_reduce_sum(acc[r]);
        if (lane == 0) smem[r][wave] = v;
    }
    __syncthreads();
    if (tid < R) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WAVES; ++w) sum += smem[tid][w];
        if (base_row + tid < N) y[base_row + tid] = f32_to_bf16_bits(sum);
    }
}

// =========================================================================
// 2. M=1 Fused SwiGLU gate_up + SiLU (exact expf, 234.4 GB/s on gfx1151!)
// =========================================================================
template <int WAVES, int R_PAIR, bool USE_NT>
__global__ void __launch_bounds__(WAVES * 32, 2)
bf16_fused_gu_silu_coop_m1_kernel(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    int I_DIM, int K8
) {
    constexpr int NT = WAVES * 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int base_row = blockIdx.x * R_PAIR;

    const v4u32* x4 = reinterpret_cast<const v4u32*>(x);
    const v4u32* wg[R_PAIR];
    const v4u32* wu[R_PAIR];
    float acc_g[R_PAIR];
    float acc_u[R_PAIR];
    #pragma unroll
    for (int r = 0; r < R_PAIR; ++r) {
        int rr = (base_row + r < I_DIM) ? (base_row + r) : (I_DIM - 1);
        wg[r] = reinterpret_cast<const v4u32*>(W) + (size_t)rr * K8;
        wu[r] = reinterpret_cast<const v4u32*>(W) + (size_t)(rr + I_DIM) * K8;
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }

    for (int k = tid; k < K8; k += NT) {
        float xf[8];
        unpack_bf16x8(x4[k], xf);
        #pragma unroll
        for (int r = 0; r < R_PAIR; ++r) {
            v4u32 gv, uv;
            if constexpr (USE_NT) {
                gv = __builtin_nontemporal_load(wg[r] + k);
                uv = __builtin_nontemporal_load(wu[r] + k);
            } else {
                gv = wg[r][k];
                uv = wu[r][k];
            }
            acc_g[r] += dot_bf16x8_v4(gv, xf);
            acc_u[r] += dot_bf16x8_v4(uv, xf);
        }
    }

    __shared__ float smem_g[R_PAIR][WAVES];
    __shared__ float smem_u[R_PAIR][WAVES];
    #pragma unroll
    for (int r = 0; r < R_PAIR; ++r) {
        float vg = warp_reduce_sum(acc_g[r]);
        float vu = warp_reduce_sum(acc_u[r]);
        if (lane == 0) {
            smem_g[r][wave] = vg;
            smem_u[r][wave] = vu;
        }
    }
    __syncthreads();
    if (tid < R_PAIR) {
        float sg = 0.0f, su = 0.0f;
        #pragma unroll
        for (int w = 0; w < WAVES; ++w) {
            sg += smem_g[tid][w];
            su += smem_u[tid][w];
        }
        if (base_row + tid < I_DIM) {
            float silu = sg / (1.0f + expf(-sg));
            y[base_row + tid] = f32_to_bf16_bits(silu * su);
        }
    }
}

// =========================================================================
// 3. Low-VGPR Multi-Token Streaming NT GEMM (M=2..16, weight read ONCE!)
//    Uses 1 row per WG for M>=5 or R=2 for M<=4; keeps raw packed v4u32 wv
//    in 4 packed VGPRs instead of 8 unpacked floats to reduce VGPR pressure.
// =========================================================================
template <int WAVES, int R, int MAX_M>
__global__ void __launch_bounds__(WAVES * 32, 2)
bf16_gemm_coop_nt_lowreg_kernel(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ x, // [M, K]
    uint16_t* __restrict__ y,       // [M, N]
    int M, int N, int K8
) {
    constexpr int NT = WAVES * 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int base_row = blockIdx.x * R;

    const v4u32* x4 = reinterpret_cast<const v4u32*>(x);
    const v4u32* wr[R];
    float acc[R][MAX_M];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int rr = (base_row + r < N) ? (base_row + r) : (N - 1);
        wr[r] = reinterpret_cast<const v4u32*>(W) + (size_t)rr * K8;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[r][m] = 0.0f;
    }

    for (int k = tid; k < K8; k += NT) {
        v4u32 wv[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            wv[r] = __builtin_nontemporal_load(wr[r] + k);
        }
        // Stream M tokens using only 4 packed regs for W and 4 for x!
        for (int m = 0; m < M; ++m) {
            v4u32 xv = x4[(size_t)m * K8 + k];
            float xf[8];
            unpack_bf16x8(xv, xf);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[r][m] += dot_bf16x8_v4(wv[r], xf);
            }
        }
    }

    __shared__ float smem[R][MAX_M][WAVES];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        for (int m = 0; m < M; ++m) {
            float v = warp_reduce_sum(acc[r][m]);
            if (lane == 0) smem[r][m][wave] = v;
        }
    }
    __syncthreads();
    int total_out = R * M;
    for (int idx = tid; idx < total_out; idx += NT) {
        int r = idx / M;
        int m = idx % M;
        if (base_row + r < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < WAVES; ++w) sum += smem[r][m][w];
            y[(size_t)m * N + base_row + r] = f32_to_bf16_bits(sum);
        }
    }
}

// Even lower-VGPR multi-row/multi-token kernel: tile W into K-slices using
// 4 waves x 1 row for M=16? Better: exact template specialization for M=16
// using x staged in shared memory chunk or fixed #pragma unroll 4!
template <int WAVES, int FIXED_M>
__global__ void __launch_bounds__(WAVES * 32, 2)
bf16_gemm_nt_fixedm_kernel(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ x, // [FIXED_M, K]
    uint16_t* __restrict__ y,       // [FIXED_M, N]
    int N, int K8
) {
    constexpr int NT = WAVES * 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row = blockIdx.x;
    if (row >= N) return;

    const v4u32* wr = reinterpret_cast<const v4u32*>(W) + (size_t)row * K8;
    const v4u32* x4 = reinterpret_cast<const v4u32*>(x);
    float acc[FIXED_M];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) acc[m] = 0.0f;

    // 2D-free single pass over W row (non-temporal, coalesced 128-bit reads!)
    // Process one uint32_t (2 BF16) at a time inside inner loop? No, keep v4u32 wv (4 VGPRs)
    // and reuse L1-cached x4 across all rows on the same WGP!
    for (int k = tid; k < K8; k += NT) {
        v4u32 wv = __builtin_nontemporal_load(wr + k);
        float w0 = __uint_as_float((wv[0] & 0xFFFFu) << 16);
        float w1 = __uint_as_float((wv[0] & 0xFFFF0000u));
        float w2 = __uint_as_float((wv[1] & 0xFFFFu) << 16);
        float w3 = __uint_as_float((wv[1] & 0xFFFF0000u));
        float w4 = __uint_as_float((wv[2] & 0xFFFFu) << 16);
        float w5 = __uint_as_float((wv[2] & 0xFFFF0000u));
        float w6 = __uint_as_float((wv[3] & 0xFFFFu) << 16);
        float w7 = __uint_as_float((wv[3] & 0xFFFF0000u));
        #pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            v4u32 xv = x4[(size_t)m * K8 + k];
            float s = acc[m];
            s = fmaf(w0, __uint_as_float((xv[0] & 0xFFFFu) << 16), s);
            s = fmaf(w1, __uint_as_float((xv[0] & 0xFFFF0000u)),   s);
            s = fmaf(w2, __uint_as_float((xv[1] & 0xFFFFu) << 16), s);
            s = fmaf(w3, __uint_as_float((xv[1] & 0xFFFF0000u)),   s);
            s = fmaf(w4, __uint_as_float((xv[2] & 0xFFFFu) << 16), s);
            s = fmaf(w5, __uint_as_float((xv[2] & 0xFFFF0000u)),   s);
            s = fmaf(w6, __uint_as_float((xv[3] & 0xFFFFu) << 16), s);
            s = fmaf(w7, __uint_as_float((xv[3] & 0xFFFF0000u)),   s);
            acc[m] = s;
        }
    }

    __shared__ float smem[FIXED_M][WAVES];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) smem[m][wave] = v;
    }
    __syncthreads();
    if (tid < FIXED_M) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WAVES; ++w) sum += smem[tid][w];
        y[(size_t)tid * N + row] = f32_to_bf16_bits(sum);
    }
}

// =========================================================================
// 4. Low-VGPR Multi-Token Fused SwiGLU (FIXED_M = 4, 8, 16)
// =========================================================================
template <int WAVES, int FIXED_M>
__global__ void __launch_bounds__(WAVES * 32, 2)
bf16_fused_gu_silu_nt_fixedm_kernel(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ y,
    int I_DIM, int K8
) {
    constexpr int NT = WAVES * 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row = blockIdx.x;
    if (row >= I_DIM) return;

    const v4u32* wg = reinterpret_cast<const v4u32*>(W) + (size_t)row * K8;
    const v4u32* wu = reinterpret_cast<const v4u32*>(W) + (size_t)(row + I_DIM) * K8;
    const v4u32* x4 = reinterpret_cast<const v4u32*>(x);
    float acc_g[FIXED_M];
    float acc_u[FIXED_M];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    for (int k = tid; k < K8; k += NT) {
        v4u32 gv = __builtin_nontemporal_load(wg + k);
        v4u32 uv = __builtin_nontemporal_load(wu + k);
        #pragma unroll
        for (int m = 0; m < FIXED_M; ++m) {
            v4u32 xv = x4[(size_t)m * K8 + k];
            float xf[8];
            unpack_bf16x8(xv, xf);
            acc_g[m] += dot_bf16x8_v4(gv, xf);
            acc_u[m] += dot_bf16x8_v4(uv, xf);
        }
    }

    __shared__ float smem_g[FIXED_M][WAVES];
    __shared__ float smem_u[FIXED_M][WAVES];
    #pragma unroll
    for (int m = 0; m < FIXED_M; ++m) {
        float vg = warp_reduce_sum(acc_g[m]);
        float vu = warp_reduce_sum(acc_u[m]);
        if (lane == 0) { smem_g[m][wave] = vg; smem_u[m][wave] = vu; }
    }
    __syncthreads();
    if (tid < FIXED_M) {
        float sg = 0.0f, su = 0.0f;
        #pragma unroll
        for (int w = 0; w < WAVES; ++w) {
            sg += smem_g[tid][w];
            su += smem_u[tid][w];
        }
        float silu = sg / (1.0f + expf(-sg));
        y[(size_t)tid * I_DIM + row] = f32_to_bf16_bits(silu * su);
    }
}

// =========================================================================
// 5. Fused CenteredRMSNorm & Residual-Add CenteredRMSNorm
// =========================================================================
__global__ void bf16_centered_rmsnorm_kernel(
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    uint16_t* __restrict__ y,
    int rows, int D, float eps
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const uint16_t* xr = x + (size_t)row * D;
    uint16_t* yr = y + (size_t)row * D;

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float v = __uint_as_float(((uint32_t)xr[i]) << 16);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < D; i += 256) {
        float v = __uint_as_float(((uint32_t)xr[i]) << 16);
        yr[i] = f32_to_bf16_bits(v * inv * (1.0f + w[i]));
    }
}

__global__ void bf16_residual_add_centered_rmsnorm_kernel(
    const uint16_t* __restrict__ res,
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    uint16_t* __restrict__ out,
    int rows, int D, float eps
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const uint16_t* rr = res + (size_t)row * D;
    const uint16_t* xr = x + (size_t)row * D;
    uint16_t* orow = out + (size_t)row * D;

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float v = __uint_as_float(((uint32_t)xr[i]) << 16);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < D; i += 256) {
        float rv = __uint_as_float(((uint32_t)rr[i]) << 16);
        float v = __uint_as_float(((uint32_t)xr[i]) << 16);
        orow[i] = f32_to_bf16_bits(rv + v * inv * (1.0f + w[i]));
    }
}

// =========================================================================
// 6. Single-Launch GPU DFlash-2 CandidateSelector Greedy Path (1 sync!)
// =========================================================================
__global__ void dflash2_select_path_kernel(
    const float* __restrict__ unary,       // [K, TOPK]
    const int64_t* __restrict__ cand,      // [K, TOPK]
    const uint16_t* __restrict__ hp,       // [K, RANK] bf16
    const uint16_t* __restrict__ pred_cb,  // [V, RANK] bf16
    const uint16_t* __restrict__ succ_cb,  // [V, RANK] bf16
    int64_t anchor_tok,
    int K, int TOPK, int RANK,
    int64_t* __restrict__ out_ids          // [K]
) {
    // 1 WG of 32 threads (wave32) runs sequential path selection; requires TOPK <= 32.
    if (TOPK <= 0 || TOPK > 32) return;
    const int lane = threadIdx.x;
    __shared__ int64_t pred_id;
    __shared__ float best_scores[32];
    __shared__ int best_idx[32];
    if (lane == 0) pred_id = anchor_tok;
    __syncthreads();

    for (int j = 0; j < K; ++j) {
        const uint16_t* pvec = pred_cb + (size_t)pred_id * RANK;
        const uint16_t* hvec = hp + (size_t)j * RANK;
        if (lane < TOPK) {
            int64_t cid = cand[j * TOPK + lane];
            const uint16_t* svec = succ_cb + (size_t)cid * RANK;
            float dot = 0.0f;
            for (int r = 0; r < RANK; ++r) {
                float pf = __uint_as_float(((uint32_t)pvec[r]) << 16);
                float hf = __uint_as_float(((uint32_t)hvec[r]) << 16);
                float sf = __uint_as_float(((uint32_t)svec[r]) << 16);
                dot = fmaf(pf * hf, sf, dot);
            }
            best_scores[lane] = unary[j * TOPK + lane] + dot;
            best_idx[lane] = lane;
        }
        __syncthreads();
        if (lane == 0) {
            float bv = best_scores[0];
            int bi = 0;
            for (int t = 1; t < TOPK; ++t) {
                if (best_scores[t] > bv) {
                    bv = best_scores[t];
                    bi = t;
                }
            }
            int64_t chosen = cand[j * TOPK + bi];
            out_ids[j] = chosen;
            pred_id = chosen;
        }
        __syncthreads();
    }
}

static inline int check_hip_launch(const char* name) {
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "[bf16_gemv_gfx1151] %s failed: %s\n", name, hipGetErrorString(err));
        return static_cast<int>(err);
    }
    return 0;
}

extern "C" int launch_bf16_gemv_m1(
    const void* W, const void* x, void* y,
    int N, int K, int waves, int r_rows, int use_nt, void* stream_ptr
) {
    if (N <= 0 || K <= 0 || (K & 7) != 0) {
        fprintf(stderr, "[bf16_gemv_gfx1151] launch_bf16_gemv_m1 invalid shape N=%d K=%d\n", N, K);
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const auto* wp = reinterpret_cast<const uint16_t*>(W);
    const auto* xp = reinterpret_cast<const uint16_t*>(x);
    auto* yp = reinterpret_cast<uint16_t*>(y);
    int K8 = K >> 3;
    #define LAUNCH(WW, RR) do { \
        dim3 grid((N + (RR) - 1) / (RR)); \
        dim3 blk((WW) * 32); \
        if (use_nt) hipLaunchKernelGGL((bf16_gemv_coop_m1_kernel<WW, RR, true>),  grid, blk, 0, stream, wp, xp, yp, N, K8); \
        else        hipLaunchKernelGGL((bf16_gemv_coop_m1_kernel<WW, RR, false>), grid, blk, 0, stream, wp, xp, yp, N, K8); \
    } while(0)
    if (waves == 2 && r_rows == 4) LAUNCH(2, 4);
    else if (waves == 4 && r_rows == 1) LAUNCH(4, 1);
    else if (waves == 4 && r_rows == 2) LAUNCH(4, 2);
    else if (waves == 4 && r_rows == 4) LAUNCH(4, 4);
    else if (waves == 8 && r_rows == 1) LAUNCH(8, 1);
    else if (waves == 8 && r_rows == 2) LAUNCH(8, 2);
    else if (waves == 8 && r_rows == 4) LAUNCH(8, 4);
    else LAUNCH(8, 2);
    #undef LAUNCH
    return check_hip_launch("launch_bf16_gemv_m1");
}

extern "C" int launch_bf16_fused_gu_silu_m1(
    const void* W, const void* x, void* y,
    int I_DIM, int K, int waves, int r_pair, int use_nt, void* stream_ptr
) {
    if (I_DIM <= 0 || K <= 0 || (K & 7) != 0) {
        fprintf(stderr, "[bf16_gemv_gfx1151] launch_bf16_fused_gu_silu_m1 invalid shape I_DIM=%d K=%d\n", I_DIM, K);
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const auto* wp = reinterpret_cast<const uint16_t*>(W);
    const auto* xp = reinterpret_cast<const uint16_t*>(x);
    auto* yp = reinterpret_cast<uint16_t*>(y);
    int K8 = K >> 3;
    #define LAUNCH_GU(WW, RR) do { \
        dim3 grid((I_DIM + (RR) - 1) / (RR)); \
        dim3 blk((WW) * 32); \
        if (use_nt) hipLaunchKernelGGL((bf16_fused_gu_silu_coop_m1_kernel<WW, RR, true>),  grid, blk, 0, stream, wp, xp, yp, I_DIM, K8); \
        else        hipLaunchKernelGGL((bf16_fused_gu_silu_coop_m1_kernel<WW, RR, false>), grid, blk, 0, stream, wp, xp, yp, I_DIM, K8); \
    } while(0)
    if (waves == 4 && r_pair == 1) LAUNCH_GU(4, 1);
    else if (waves == 4 && r_pair == 2) LAUNCH_GU(4, 2);
    else if (waves == 8 && r_pair == 1) LAUNCH_GU(8, 1);
    else if (waves == 8 && r_pair == 2) LAUNCH_GU(8, 2);
    else LAUNCH_GU(8, 1);
    #undef LAUNCH_GU
    return check_hip_launch("launch_bf16_fused_gu_silu_m1");
}

extern "C" int launch_bf16_gemm_nt(
    const void* W, const void* x, void* y,
    int M, int N, int K, void* stream_ptr
) {
    if (M < 1 || M > 16 || N <= 0 || K <= 0 || (K & 7) != 0) {
        fprintf(stderr, "[bf16_gemv_gfx1151] launch_bf16_gemm_nt invalid shape M=%d N=%d K=%d (expected 1 <= M <= 16, K %% 8 == 0)\n", M, N, K);
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const auto* wp = reinterpret_cast<const uint16_t*>(W);
    const auto* xp = reinterpret_cast<const uint16_t*>(x);
    auto* yp = reinterpret_cast<uint16_t*>(y);
    int K8 = K >> 3;
    if (M <= 4) {
        hipLaunchKernelGGL((bf16_gemm_coop_nt_lowreg_kernel<8, 2, 4>), dim3((N + 1) / 2), dim3(256), 0, stream, wp, xp, yp, M, N, K8);
    } else if (M == 8) {
        hipLaunchKernelGGL((bf16_gemm_nt_fixedm_kernel<8, 8>), dim3(N), dim3(256), 0, stream, wp, xp, yp, N, K8);
    } else if (M == 16) {
        hipLaunchKernelGGL((bf16_gemm_nt_fixedm_kernel<8, 16>), dim3(N), dim3(256), 0, stream, wp, xp, yp, N, K8);
    } else if (M <= 8) {
        hipLaunchKernelGGL((bf16_gemm_coop_nt_lowreg_kernel<8, 1, 8>), dim3(N), dim3(256), 0, stream, wp, xp, yp, M, N, K8);
    } else {
        hipLaunchKernelGGL((bf16_gemm_coop_nt_lowreg_kernel<8, 1, 16>), dim3(N), dim3(256), 0, stream, wp, xp, yp, M, N, K8);
    }
    return check_hip_launch("launch_bf16_gemm_nt");
}

extern "C" int launch_bf16_fused_gu_silu_nt(
    const void* W, const void* x, void* y,
    int M, int I_DIM, int K, void* stream_ptr
) {
    if ((M != 4 && M != 8 && M != 16) || I_DIM <= 0 || K <= 0 || (K & 7) != 0) {
        fprintf(stderr, "[bf16_gemv_gfx1151] launch_bf16_fused_gu_silu_nt invalid shape M=%d I_DIM=%d K=%d (expected M in {4, 8, 16}, K %% 8 == 0)\n", M, I_DIM, K);
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const auto* wp = reinterpret_cast<const uint16_t*>(W);
    const auto* xp = reinterpret_cast<const uint16_t*>(x);
    auto* yp = reinterpret_cast<uint16_t*>(y);
    int K8 = K >> 3;
    if (M == 4) {
        hipLaunchKernelGGL((bf16_fused_gu_silu_nt_fixedm_kernel<8, 4>), dim3(I_DIM), dim3(256), 0, stream, wp, xp, yp, I_DIM, K8);
    } else if (M == 8) {
        hipLaunchKernelGGL((bf16_fused_gu_silu_nt_fixedm_kernel<8, 8>), dim3(I_DIM), dim3(256), 0, stream, wp, xp, yp, I_DIM, K8);
    } else {
        hipLaunchKernelGGL((bf16_fused_gu_silu_nt_fixedm_kernel<8, 16>), dim3(I_DIM), dim3(256), 0, stream, wp, xp, yp, I_DIM, K8);
    }
    return check_hip_launch("launch_bf16_fused_gu_silu_nt");
}

extern "C" int launch_bf16_centered_rmsnorm(
    const void* x, const void* w, void* y,
    int rows, int D, float eps, void* stream_ptr
) {
    if (rows <= 0 || D <= 0) {
        fprintf(stderr, "[bf16_gemv_gfx1151] launch_bf16_centered_rmsnorm invalid shape rows=%d D=%d\n", rows, D);
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        bf16_centered_rmsnorm_kernel, dim3(rows), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(x),
        reinterpret_cast<const float*>(w),
        reinterpret_cast<uint16_t*>(y),
        rows, D, eps
    );
    return check_hip_launch("launch_bf16_centered_rmsnorm");
}

extern "C" int launch_bf16_residual_add_centered_rmsnorm(
    const void* res, const void* x, const void* w, void* out,
    int rows, int D, float eps, void* stream_ptr
) {
    if (rows <= 0 || D <= 0) {
        fprintf(stderr, "[bf16_gemv_gfx1151] launch_bf16_residual_add_centered_rmsnorm invalid shape rows=%d D=%d\n", rows, D);
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        bf16_residual_add_centered_rmsnorm_kernel, dim3(rows), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(res),
        reinterpret_cast<const uint16_t*>(x),
        reinterpret_cast<const float*>(w),
        reinterpret_cast<uint16_t*>(out),
        rows, D, eps
    );
    return check_hip_launch("launch_bf16_residual_add_centered_rmsnorm");
}

extern "C" int launch_dflash2_select_path(
    const void* unary, const void* cand, const void* hp,
    const void* pred_cb, const void* succ_cb,
    int64_t anchor_tok, int K, int TOPK, int RANK,
    void* out_ids, void* stream_ptr
) {
    if (K <= 0 || TOPK <= 0 || TOPK > 32 || RANK <= 0) {
        fprintf(stderr, "[bf16_gemv_gfx1151] launch_dflash2_select_path invalid args K=%d TOPK=%d RANK=%d (require 1 <= TOPK <= 32)\n", K, TOPK, RANK);
        return -1;
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        dflash2_select_path_kernel, dim3(1), dim3(32), 0, stream,
        reinterpret_cast<const float*>(unary),
        reinterpret_cast<const int64_t*>(cand),
        reinterpret_cast<const uint16_t*>(hp),
        reinterpret_cast<const uint16_t*>(pred_cb),
        reinterpret_cast<const uint16_t*>(succ_cb),
        anchor_tok, K, TOPK, RANK,
        reinterpret_cast<int64_t*>(out_ids)
    );
    return check_hip_launch("launch_dflash2_select_path");
}
