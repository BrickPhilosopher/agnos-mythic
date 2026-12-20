"""agnos/backend.py — Zero-Dependency Hardware Auto-Dispatch Layer for Agnos Mythic.

Cleanly detects and dispatches across supported compute backends with zero hard
dependencies at import time (pure Python stdlib until a tensor op is executed):

  - rocm_gfx1151 : AMD Strix Halo (gfx1151) — custom HIP BF16 GEMV + Triton kernels
  - rocm_gfx1100 : AMD RDNA3 (gfx1100) — Triton + hipBLASLt
  - rocm_generic : Other AMD ROCm (RDNA3 / CDNA) — Triton + hipBLASLt
  - cuda         : NVIDIA GPUs — Triton + cuBLAS + SDPA flash/efficient/math fallback
  - mps          : Apple Silicon Metal via PyTorch MPS — FP16/BF16 safe dtype guard + SDPA
  - cpu          : x86_64 / ARM64 universal fallback — BF16/FP32 safe dtype guard + SDPA

All kernel imports (HIP `.so`, Triton) are lazy and guarded so Agnos runs cleanly even
when optional GPU toolkits are not installed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import os
from pathlib import Path
import platform
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

SUPPORTED_HARDWARE_BACKENDS: Tuple[str, ...] = (
    "rocm_gfx1151",
    "rocm_gfx1100",
    "rocm_generic",
    "cuda",
    "mps",
    "cpu",
)

VALID_DEVICE_ARGS: Tuple[str, ...] = (
    "auto",
    "cuda",
    "rocm",
    "mps",
    "cpu",
)

_HIP_BF16_SO_NAME = "libbf16_gemv_gfx1151.so"


@dataclass(frozen=True)
class HardwareBackend:
    """Resolved hardware backend descriptor returned by `detect_backend()`."""

    name: str
    torch_device: str
    vendor: str
    arch: str
    device_name: str
    has_triton: bool
    has_hip_bf16: bool
    supports_bf16: bool
    supports_fp16: bool
    default_dtype: str

    @property
    def is_rocm(self) -> bool:
        return self.vendor == "amd"

    @property
    def is_cuda(self) -> bool:
        return self.vendor == "nvidia"

    @property
    def is_mps(self) -> bool:
        return self.vendor == "apple"

    @property
    def is_cpu(self) -> bool:
        return self.torch_device == "cpu"

    @property
    def is_gpu(self) -> bool:
        return self.torch_device != "cpu"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self, active_dtype: Optional[str] = None) -> str:
        dt = active_dtype or self.default_dtype
        return (
            f"backend={self.name} vendor={self.vendor} arch={self.arch} "
            f"device={self.torch_device} dtype={dt} "
            f"triton={self.has_triton} hip_bf16={self.has_hip_bf16}"
        )


def _import_torch() -> Optional[Any]:
    if importlib.util.find_spec("torch") is None:
        return None
    try:
        import torch  # noqa: PLC0415

        return torch
    except Exception:
        return None


def _probe_triton() -> bool:
    return importlib.util.find_spec("triton") is not None


def _hip_bf16_so_path() -> Path:
    return Path(__file__).resolve().parent / "kernels" / _HIP_BF16_SO_NAME


def _probe_hip_bf16_so() -> bool:
    return _hip_bf16_so_path().is_file()


def _parse_device_request(device: Any) -> Tuple[str, Optional[int]]:
    if device is None:
        return "auto", None
    raw = str(device).strip().lower()
    if not raw or raw == "auto":
        return "auto", None
    if ":" in raw:
        base, idx_str = raw.split(":", 1)
        if base not in ("cuda", "rocm"):
            raise ValueError(
                f"Unsupported device {device!r}; expected one of {list(VALID_DEVICE_ARGS)} (or 'cuda:N' / 'rocm:N')."
            )
        try:
            idx = int(idx_str)
        except ValueError as exc:
            raise ValueError(f"Invalid device index in {device!r}.") from exc
        if idx < 0:
            raise ValueError(f"Device index must be non-negative in {device!r}.")
        return base, idx
    if raw not in VALID_DEVICE_ARGS:
        raise ValueError(
            f"Unsupported device {device!r}; expected one of {list(VALID_DEVICE_ARGS)} (or 'cuda:N' / 'rocm:N')."
        )
    return raw, None


def _is_mps_available(torch_mod: Any) -> bool:
    if torch_mod is None:
        return False
    try:
        backends = getattr(torch_mod, "backends", None)
        mps = getattr(backends, "mps", None)
        return bool(mps is not None and mps.is_available())
    except Exception:
        return False


def _mps_supports_bf16(torch_mod: Any) -> bool:
    if torch_mod is None or not hasattr(torch_mod, "bfloat16"):
        return False
    try:
        # macOS 14+ (Sonoma) introduced Metal BF16 support; older macOS / unknown platforms guard to FP16.
        mac_ver = platform.mac_ver()[0]
        if mac_ver:
            major = int(mac_ver.split(".", 1)[0])
            if major >= 14:
                return True
    except Exception:
        pass
    return False


def _cuda_supports_bf16(torch_mod: Any, *, is_rocm: bool, dev_idx: int) -> bool:
    if torch_mod is None or not hasattr(torch_mod, "bfloat16"):
        return False
    cuda_mod = getattr(torch_mod, "cuda", None)
    if not is_rocm:
        # Native BF16 on NVIDIA GPUs requires Ampere (sm_80) or newer.
        # PyTorch >= 2.3 defaults is_bf16_supported(including_emulation=True), which
        # returns True on Turing (sm_75) / Pascal (sm_61) and would run slow emulated BF16.
        try:
            major, _minor = cuda_mod.get_device_capability(dev_idx)
            if int(major) < 8:
                return False
        except Exception:
            pass
    fn = getattr(cuda_mod, "is_bf16_supported", None)
    if callable(fn):
        try:
            return bool(fn(including_emulation=False))
        except TypeError:
            try:
                return bool(fn())
            except Exception:
                pass
        except Exception:
            pass
    if is_rocm:
        return True
    try:
        major, _minor = cuda_mod.get_device_capability(dev_idx)
        return int(major) >= 8
    except Exception:
        return False


def _get_device_props(torch_mod: Any, dev_idx: int) -> Tuple[str, str]:
    """Return `(device_name, raw_gcn_arch_name)` safely."""
    cuda_mod = getattr(torch_mod, "cuda", None)
    dev_name = ""
    gcn_arch = ""
    try:
        props = cuda_mod.get_device_properties(dev_idx)
        dev_name = str(getattr(props, "name", "") or "")
        gcn_arch = str(getattr(props, "gcnArchName", "") or "")
    except Exception:
        pass
    if not dev_name:
        try:
            dev_name = str(cuda_mod.get_device_name(dev_idx) or "")
        except Exception:
            pass
    return dev_name, gcn_arch


def _build_rocm_backend(
    torch_mod: Any,
    *,
    dev_idx: Optional[int],
    triton_ok: bool,
    hip_so_ok: bool,
    env: Mapping[str, str],
) -> HardwareBackend:
    idx = 0 if dev_idx is None else dev_idx
    dev_name, raw_arch = _get_device_props(torch_mod, idx)
    arch = raw_arch.split(":", 1)[0].strip().lower() if raw_arch else "rocm_unknown"
    if arch.startswith("gfx1151"):
        name = "rocm_gfx1151"
        has_hip_bf16 = bool(hip_so_ok and env.get("AGNOS_BF16_FAST_GEMV", "1") == "1")
    elif arch.startswith("gfx1100"):
        name = "rocm_gfx1100"
        has_hip_bf16 = False
    else:
        name = "rocm_generic"
        has_hip_bf16 = False

    bf16_ok = _cuda_supports_bf16(torch_mod, is_rocm=True, dev_idx=idx)
    torch_dev = f"cuda:{dev_idx}" if dev_idx is not None else "cuda"
    return HardwareBackend(
        name=name,
        torch_device=torch_dev,
        vendor="amd",
        arch=arch,
        device_name=dev_name or f"AMD ROCm ({arch})",
        has_triton=triton_ok,
        has_hip_bf16=has_hip_bf16,
        supports_bf16=bf16_ok,
        supports_fp16=True,
        default_dtype="bf16" if bf16_ok else "fp16",
    )


def _build_cuda_backend(
    torch_mod: Any,
    *,
    dev_idx: Optional[int],
    triton_ok: bool,
) -> HardwareBackend:
    idx = 0 if dev_idx is None else dev_idx
    dev_name, _raw_arch = _get_device_props(torch_mod, idx)
    arch = "cuda_unknown"
    try:
        major, minor = torch_mod.cuda.get_device_capability(idx)
        arch = f"sm_{int(major)}{int(minor)}"
    except Exception:
        pass

    bf16_ok = _cuda_supports_bf16(torch_mod, is_rocm=False, dev_idx=idx)
    torch_dev = f"cuda:{dev_idx}" if dev_idx is not None else "cuda"
    return HardwareBackend(
        name="cuda",
        torch_device=torch_dev,
        vendor="nvidia",
        arch=arch,
        device_name=dev_name or f"NVIDIA CUDA ({arch})",
        has_triton=triton_ok,
        has_hip_bf16=False,
        supports_bf16=bf16_ok,
        supports_fp16=True,
        default_dtype="bf16" if bf16_ok else "fp16",
    )


def _build_mps_backend(torch_mod: Any) -> HardwareBackend:
    bf16_ok = _mps_supports_bf16(torch_mod)
    machine = (platform.machine() or "arm64").lower()
    return HardwareBackend(
        name="mps",
        torch_device="mps",
        vendor="apple",
        arch=f"metal_{machine}",
        device_name=f"Apple Silicon MPS ({machine})",
        has_triton=False,
        has_hip_bf16=False,
        supports_bf16=bf16_ok,
        supports_fp16=True,
        # Default to FP16 on MPS for reliable execution across M1-M4 & PyTorch versions.
        default_dtype="fp16",
    )


def _build_cpu_backend(torch_mod: Any) -> HardwareBackend:
    machine = (platform.machine() or "unknown").lower()
    bf16_ok = bool(torch_mod is not None and hasattr(torch_mod, "bfloat16"))
    return HardwareBackend(
        name="cpu",
        torch_device="cpu",
        vendor="cpu",
        arch=machine,
        device_name=f"CPU ({machine})",
        has_triton=False,
        has_hip_bf16=False,
        supports_bf16=bf16_ok,
        supports_fp16=bool(torch_mod is not None and hasattr(torch_mod, "float16")),
        default_dtype="fp32",
    )


def detect_backend(
    device: Any = "auto",
    *,
    torch_mod: Any = None,
    env: Optional[Mapping[str, str]] = None,
    has_triton: Optional[bool] = None,
    has_hip_bf16_so: Optional[bool] = None,
) -> HardwareBackend:
    """Detect and return the active `HardwareBackend` descriptor.

    Priority for `device="auto"`:
      1. AMD ROCm (`rocm_gfx1151` -> `rocm_gfx1100` -> `rocm_generic`)
      2. NVIDIA CUDA (`cuda`)
      3. Apple Silicon Metal (`mps`)
      4. Universal CPU fallback (`cpu`)
    """
    base, dev_idx = _parse_device_request(device)
    active_env = os.environ if env is None else env
    tmod = _import_torch() if torch_mod is None else torch_mod
    triton_ok = _probe_triton() if has_triton is None else bool(has_triton)
    hip_so_ok = _probe_hip_bf16_so() if has_hip_bf16_so is None else bool(has_hip_bf16_so)

    if base == "cpu":
        return _build_cpu_backend(tmod)

    cuda_avail = False
    is_rocm = False
    if tmod is not None:
        cuda_mod = getattr(tmod, "cuda", None)
        try:
            cuda_avail = bool(cuda_mod is not None and cuda_mod.is_available())
        except Exception:
            cuda_avail = False
        hip_ver = getattr(getattr(tmod, "version", None), "hip", None)
        is_rocm = bool(hip_ver)

    mps_avail = _is_mps_available(tmod)

    if base == "rocm":
        if not (cuda_avail and is_rocm):
            raise RuntimeError("Requested device 'rocm', but no AMD ROCm GPU runtime is available.")
        return _build_rocm_backend(
            tmod, dev_idx=dev_idx, triton_ok=triton_ok, hip_so_ok=hip_so_ok, env=active_env
        )

    if base == "cuda":
        if not cuda_avail:
            raise RuntimeError("Requested device 'cuda', but no CUDA/ROCm GPU is available.")
        if is_rocm:
            return _build_rocm_backend(
                tmod, dev_idx=dev_idx, triton_ok=triton_ok, hip_so_ok=hip_so_ok, env=active_env
            )
        return _build_cuda_backend(tmod, dev_idx=dev_idx, triton_ok=triton_ok)

    if base == "mps":
        if not mps_avail:
            raise RuntimeError("Requested device 'mps', but Apple Silicon MPS is not available.")
        return _build_mps_backend(tmod)

    # auto detection order: ROCm -> CUDA -> MPS -> CPU
    if cuda_avail:
        if is_rocm:
            return _build_rocm_backend(
                tmod, dev_idx=None, triton_ok=triton_ok, hip_so_ok=hip_so_ok, env=active_env
            )
        return _build_cuda_backend(tmod, dev_idx=None, triton_ok=triton_ok)

    if mps_avail:
        return _build_mps_backend(tmod)

    return _build_cpu_backend(tmod)


def dtype_label(dtype: Any) -> str:
    """Return a short readable dtype label (`bf16`, `fp16`, `fp32`, etc.)."""
    s = str(dtype).lower()
    if "bfloat16" in s or s == "bf16":
        return "bf16"
    if "float16" in s or s == "fp16":
        return "fp16"
    if "float32" in s or s == "fp32":
        return "fp32"
    return s.replace("torch.", "")


def resolve_torch_dtype(
    dtype_mode: str,
    raw_cfg: Optional[Mapping[str, Any]],
    backend: HardwareBackend,
) -> Any:
    """Resolve a safe `torch.dtype` for the checkpoint and active `HardwareBackend`.

    Guards against unsupported BF16/FP16 combinations on MPS, older NVIDIA GPUs, and CPU.
    """
    import torch  # noqa: PLC0415

    mode = (dtype_mode or "auto").strip().lower()
    if mode in ("bf16", "bfloat16"):
        if backend.supports_bf16:
            return torch.bfloat16
        return torch.float16 if backend.is_gpu else torch.float32
    if mode in ("fp16", "float16"):
        if backend.is_cpu:
            return torch.float32
        return torch.float16
    if mode in ("fp32", "float32"):
        return torch.float32

    cfg = raw_cfg or {}
    raw = str(cfg.get("dtype") or cfg.get("torch_dtype") or "").lower()
    if "float32" in raw or raw == "fp32":
        return torch.float32
    if "bfloat16" in raw or raw == "bf16":
        if backend.is_mps and not backend.supports_bf16:
            return torch.float16
        if backend.is_gpu and not backend.supports_bf16:
            return torch.float16
        return torch.bfloat16 if backend.supports_bf16 else torch.float32
    if "float16" in raw or raw == "fp16":
        return torch.float32 if backend.is_cpu else torch.float16

    if backend.default_dtype == "bf16" and backend.supports_bf16:
        return torch.bfloat16
    if backend.default_dtype == "fp16" and backend.supports_fp16 and backend.is_gpu:
        return torch.float16
    return torch.float32


def format_backend_banner(
    backend: HardwareBackend,
    active_dtype: Any = None,
    *,
    model_name: Optional[str] = None,
) -> str:
    """Format a concise single-line boot banner announcing detected hardware & dtype."""
    dt = dtype_label(active_dtype) if active_dtype is not None else backend.default_dtype
    prefix = f"[AGNOS] model={model_name} " if model_name else "[AGNOS] "
    return prefix + backend.summary(active_dtype=dt)


def get_hip_bf16_module(backend: HardwareBackend) -> Optional[Any]:
    """Lazily return the gfx1151 HIP BF16 kernel module if supported and loadable."""
    if not backend.has_hip_bf16:
        return None
    try:
        from agnos.kernels.triton_bf16_dense import get_hip_bf16_mod  # noqa: PLC0415

        return get_hip_bf16_mod()
    except Exception:
        return None


def get_hip_bf16_ops(backend: HardwareBackend) -> Dict[str, Optional[Callable[..., Any]]]:
    """Lazily load optional gfx1151 HIP BF16 op callables, returning Nones on non-gfx1151 or missing deps."""
    empty: Dict[str, Optional[Callable[..., Any]]] = {
        "linear": None,
        "centered_rmsnorm": None,
        "gate_up_silu": None,
    }
    if not backend.has_hip_bf16:
        return empty
    try:
        from agnos.kernels.triton_bf16_dense import (  # noqa: PLC0415
            bf16_centered_rmsnorm,
            bf16_gate_up_silu,
            bf16_linear,
            get_hip_bf16_mod,
        )

        if get_hip_bf16_mod() is None:
            return empty
        return {
            "linear": bf16_linear,
            "centered_rmsnorm": bf16_centered_rmsnorm,
            "gate_up_silu": bf16_gate_up_silu,
        }
    except Exception:
        return empty


def linear_dispatch(
    x: Any,
    w: Any,
    bias: Any = None,
    *,
    use_hip_bf16: bool = False,
    hip_linear_fn: Optional[Callable[..., Any]] = None,
) -> Any:
    """Dispatch a linear projection onto gfx1151 HIP BF16 GEMV when active, else `F.linear`."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    if (
        use_hip_bf16
        and bias is None
        and hip_linear_fn is not None
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and x.is_cuda
    ):
        return hip_linear_fn(x, w)
    return F.linear(x, w, bias)


def rms_norm_dispatch(
    x: Any,
    w: Any,
    eps: float,
    *,
    centered: bool = False,
    use_hip_bf16: bool = False,
    hip_centered_rmsnorm_fn: Optional[Callable[..., Any]] = None,
) -> Any:
    """Dispatch RMSNorm (standard or Gemma centered `1 + w`) with FP32 accumulation."""
    import torch  # noqa: PLC0415

    if (
        centered
        and use_hip_bf16
        and hip_centered_rmsnorm_fn is not None
        and x.dtype == torch.bfloat16
        and w.dtype == torch.float32
        and x.is_cuda
        and x.is_contiguous()
    ):
        return hip_centered_rmsnorm_fn(x, w, eps)
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    scale = (1.0 + w.float()) if centered else w.float()
    return (y * scale).to(x.dtype)


def activation_fn(name: str, gate: Any) -> Any:
    """Portable gated MLP activation helper."""
    import torch.nn.functional as F  # noqa: PLC0415

    n = (name or "silu").lower()
    if n in ("gelu_pytorch_tanh", "gelu_new", "gelu_fast", "geglu"):
        return F.gelu(gate, approximate="tanh")
    if n == "gelu":
        return F.gelu(gate)
    return F.silu(gate)


def gate_up_silu_dispatch(
    h: Any,
    gate_proj: Any,
    up_proj: Any,
    *,
    gate_up_packed: Any = None,
    activation: str = "silu",
    use_hip_bf16: bool = False,
    hip_gate_up_silu_fn: Optional[Callable[..., Any]] = None,
    hip_linear_fn: Optional[Callable[..., Any]] = None,
) -> Any:
    """Dispatch fused `gate_up + SiLU` on gfx1151 HIP when active, else portable linear + act."""
    import torch  # noqa: PLC0415

    if (
        use_hip_bf16
        and hip_gate_up_silu_fn is not None
        and gate_up_packed is not None
        and activation.lower() == "silu"
        and h.dtype == torch.bfloat16
        and h.is_cuda
    ):
        return hip_gate_up_silu_fn(h, gate_up_packed)
    gate = linear_dispatch(h, gate_proj, None, use_hip_bf16=use_hip_bf16, hip_linear_fn=hip_linear_fn)
    up = linear_dispatch(h, up_proj, None, use_hip_bf16=use_hip_bf16, hip_linear_fn=hip_linear_fn)
    return activation_fn(activation, gate) * up


def _sdpa_manual_math(
    q: Any,
    k: Any,
    v: Any,
    *,
    attn_mask: Any = None,
    is_causal: bool = False,
    scale: Optional[float] = None,
) -> Any:
    """Exact FP32-accumulated reference attention fallback when SDPA kernels reject a shape/device."""
    import math  # noqa: PLC0415
    import torch  # noqa: PLC0415

    d = q.shape[-1]
    eff_scale = (1.0 / math.sqrt(float(d))) if scale is None else float(scale)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * eff_scale
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        else:
            scores = scores + attn_mask.float()
    elif is_causal:
        T, S = q.shape[-2], k.shape[-2]
        q_pos = torch.arange(T, device=q.device).unsqueeze(1)
        k_pos = torch.arange(S, device=q.device).unsqueeze(0)
        scores = scores.masked_fill((k_pos > q_pos).unsqueeze(0).unsqueeze(0), float("-inf"))
    attn_w = torch.softmax(scores, dim=-1, dtype=torch.float32)
    return torch.matmul(attn_w, v.float()).to(q.dtype)


def sdpa_dispatch(
    q: Any,
    k: Any,
    v: Any,
    *,
    attn_mask: Any = None,
    is_causal: bool = False,
    scale: Optional[float] = None,
    backend: Optional[HardwareBackend] = None,
) -> Any:
    """Portable Scaled Dot-Product Attention across ROCm, CUDA, MPS, and CPU.

    Uses PyTorch's native SDPA (which automatically selects FlashAttention /
    memory-efficient / math kernels per vendor) and falls back cleanly to
    MATH SDPA or explicit FP32 attention if a backend kernel raises RuntimeError
    or NotImplementedError.
    """
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    eff_causal = False if attn_mask is not None else bool(is_causal)
    kwargs: Dict[str, Any] = {"is_causal": eff_causal}
    if attn_mask is not None:
        kwargs["attn_mask"] = attn_mask
    if scale is not None:
        kwargs["scale"] = scale

    try:
        return F.scaled_dot_product_attention(q, k, v, **kwargs)
    except (RuntimeError, NotImplementedError):
        # First retry explicitly under the portable PyTorch MATH SDPA kernel when available.
        try:
            import torch.nn.attention as _tna  # noqa: PLC0415
        except Exception:
            _tna = None
        sdpa_kernel_ctx = getattr(_tna, "sdpa_kernel", None)
        sdp_backend_enum = getattr(_tna, "SDPBackend", None)
        if (
            backend is not None
            and backend.torch_device.startswith("cuda")
            and callable(sdpa_kernel_ctx)
            and sdp_backend_enum is not None
        ):
            try:
                with sdpa_kernel_ctx(sdp_backend_enum.MATH):
                    return F.scaled_dot_product_attention(q, k, v, **kwargs)
            except (RuntimeError, NotImplementedError):
                pass
        return _sdpa_manual_math(q, k, v, attn_mask=attn_mask, is_causal=eff_causal, scale=scale)
