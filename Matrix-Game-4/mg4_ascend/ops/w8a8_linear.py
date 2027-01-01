# Copyright (c) 2026 Matrix-Game-4-Ascend Contributors.
# SPDX-License-Identifier: Apache-2.0
"""W8A8_DYNAMIC INT8 (per-token activation + per-channel weight, FRACTAL_NZ) linear layer
engine for Matrix-Game 4.0 (5.00B Causal Wan2.2 DiT) on Ascend 910C (CANN 9.0.0).

Design (matching AMD PR #100 / RTX 5070 Ti sensitivity analysis):
  - 5 of 6 DiT block linear roles (93.5% of linear FLOPs) run in INT8 W8A8_DYNAMIC
    via `torch_npu.npu_dynamic_quant` + `torch_npu.npu_quant_matmul` (FRACTAL_NZ=29):
      `self_qkv` (fused [3072 -> 9216]), `self_o`, `cross_o`, `ffn_in`, `ffn_out`.
  - `cross_q` (only 6.5% of linear FLOPs, known channel outliers) stays in BF16 to
    guarantee 120/120 frame visual parity against native BF16.
  - On CPU / non-NPU devices, executes an exact symmetric INT8 dynamic quantization
    simulation so all parity and end-to-end tests run offline with 0 NPU burn.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Tuple, Union
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fused_triton_ops import gelu_tanh_quant

try:
    import torch_npu  # type: ignore[import-not-found]

    HAS_TORCH_NPU = True
except Exception:  # pragma: no cover
    torch_npu = None  # type: ignore[assignment]
    HAS_TORCH_NPU = False

ACL_FORMAT_ND = 2
ACL_FORMAT_FRACTAL_NZ = 29

LINEAR_ROLES: Tuple[str, ...] = (
    "self_qkv",
    "self_o",
    "cross_q",
    "cross_o",
    "ffn_in",
    "ffn_out",
)

SUPPORTED_PRECISIONS: Tuple[str, ...] = ("w8a8", "bf16")

DEFAULT_ASCEND_PRECISION: Dict[str, str] = {
    "self_qkv": "w8a8",
    "self_o": "w8a8",
    "cross_q": "bf16",
    "cross_o": "w8a8",
    "ffn_in": "w8a8",
    "ffn_out": "w8a8",
}

_MIN_SCALE = 1e-8

class _NpuQmmConfig(NamedTuple):
    use_nz: bool
    scale_dtype: str  # "fp32" | "bf16"
    bias_mode: str    # "fused_bf16" | "fused_fp32" | "external"


# One-time runtime capability cache on NPU (probed eagerly on a tiny dummy tensor BEFORE
# NPUGraph capture so captured replays execute zero host branches or exception handlers).
_NPU_QMM_CONFIG: Optional[_NpuQmmConfig] = None


def get_w8a8_qmm_config() -> Optional[Dict[str, Any]]:
    """Return the probed Ascend `npu_quant_matmul` runtime config (`use_nz`, `scale_dtype`, `bias_mode`)."""
    if _NPU_QMM_CONFIG is None:
        return None
    return {
        "use_nz": _NPU_QMM_CONFIG.use_nz,
        "scale_dtype": _NPU_QMM_CONFIG.scale_dtype,
        "bias_mode": _NPU_QMM_CONFIG.bias_mode,
    }


def _is_npu_tensor(x: torch.Tensor) -> bool:
    return bool(HAS_TORCH_NPU and x.device.type == "npu")


@contextmanager
def _scoped_npu_internal_format():
    """Temporarily enable Ascend internal format ONLY during `FRACTAL_NZ (29)` weight cast,
    then restore `False` (or prior state) so TAEHV `Conv2D` avoids aclop `TransData` overhead
    and captures cleanly inside `NPUGraph`."""
    prev_py: Optional[bool] = None
    cfg = None
    if HAS_TORCH_NPU and torch_npu is not None:
        try:
            npu_mod = getattr(torch_npu, "npu", None)
            cfg = getattr(npu_mod, "config", None) if npu_mod is not None else None
            if cfg is not None and hasattr(cfg, "allow_internal_format"):
                prev_py = bool(cfg.allow_internal_format)
                cfg.allow_internal_format = True
        except Exception:
            cfg = None
        try:
            c_mod = getattr(torch_npu, "_C", None)
            set_opt = getattr(c_mod, "_npu_setOption", None) if c_mod is not None else None
            if callable(set_opt):
                set_opt({"ALLOW_INTERNAL_FORMAT": "enable"})
        except Exception:
            pass
    try:
        yield
    finally:
        if HAS_TORCH_NPU and torch_npu is not None:
            restore_val = False if prev_py is None else prev_py
            try:
                if cfg is not None and hasattr(cfg, "allow_internal_format"):
                    cfg.allow_internal_format = restore_val
            except Exception:
                pass
            try:
                c_mod = getattr(torch_npu, "_C", None)
                set_opt = getattr(c_mod, "_npu_setOption", None) if c_mod is not None else None
                if callable(set_opt):
                    set_opt({"ALLOW_INTERNAL_FORMAT": "enable" if restore_val else "disable"})
            except Exception:
                pass


def _is_verified_fractal_nz(tensor: torch.Tensor) -> bool:
    """Verify via `torch_npu.get_npu_format(tensor) == 29` that tensor truly uses `FRACTAL_NZ`."""
    if not HAS_TORCH_NPU or torch_npu is None:
        return False
    get_fmt = getattr(torch_npu, "get_npu_format", None)
    if not callable(get_fmt):
        return False
    try:
        return int(get_fmt(tensor)) == ACL_FORMAT_FRACTAL_NZ
    except Exception:
        return False


def _try_cast_fractal_nz(weight_kn: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Cast contiguous INT8 `[K, N]` weight to verified `FRACTAL_NZ (29)` on NPU when aligned.

    INT8 `FRACTAL_NZ` maps `[K, N]` -> `[ceil(N/32), ceil(K/16), 16, 32]`, requiring `K % 16 == 0`
    and `N % 32 == 0`. Uses `_scoped_npu_internal_format()` so global `allow_internal_format` is
    immediately restored after casting (preserving aclnn Conv2D & VAE NPUGraph capturability!).
    """
    if not _is_npu_tensor(weight_kn):
        return weight_kn, False
    k, n = weight_kn.shape
    if (k % 16 != 0) or (n % 32 != 0):
        return weight_kn, False
    w_contig = weight_kn.contiguous()

    with _scoped_npu_internal_format():
        fn = getattr(torch_npu, "npu_format_cast", None)
        if callable(fn):
            try:
                nz = fn(w_contig, ACL_FORMAT_FRACTAL_NZ)
                if _is_verified_fractal_nz(nz):
                    return nz, True
            except Exception:
                pass

        empty_fmt = getattr(torch_npu, "empty_with_format", None)
        if callable(empty_fmt):
            try:
                nz = empty_fmt(
                    w_contig.shape,
                    dtype=w_contig.dtype,
                    device=w_contig.device,
                    acl_format=ACL_FORMAT_FRACTAL_NZ,
                )
                nz.copy_(w_contig)
                if _is_verified_fractal_nz(nz):
                    return nz, True
            except Exception:
                pass

    return weight_kn, False


def _cast_to_nd(weight_kn: torch.Tensor) -> torch.Tensor:
    if not _is_npu_tensor(weight_kn):
        return weight_kn
    fn = getattr(torch_npu, "npu_format_cast", None)
    if fn is None:
        return weight_kn
    try:
        return fn(weight_kn, ACL_FORMAT_ND).contiguous()
    except Exception:
        return weight_kn


def _qmm_cos_ok(out: torch.Tensor, ref: torch.Tensor, threshold: float = 0.99) -> bool:
    if out.shape != ref.shape or not torch.isfinite(out).all():
        return False
    cos = float(F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0).item())
    return cos > threshold


def _probe_npu_qmm_config(device: torch.device, want_nz: bool) -> _NpuQmmConfig:
    """Probe once on a non-zero `[16, 64] @ [64, 64]` dummy tensor with FP32 cosine (> 0.99)
    verification to determine `(use_nz, scale_dtype, bias_mode)` for `npu_quant_matmul`."""
    global _NPU_QMM_CONFIG
    if _NPU_QMM_CONFIG is not None:
        return _NPU_QMM_CONFIG

    gen = torch.Generator(device="cpu").manual_seed(2026)
    x_cpu = torch.randn((16, 64), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    w_cpu = torch.randn((64, 64), generator=gen, dtype=torch.float32) * 0.5
    b_cpu = torch.randn((64,), generator=gen, dtype=torch.float32).to(torch.bfloat16) * 0.25

    ref_nobias_cpu = F.linear(x_cpu.float(), w_cpu, None)
    ref_bias_cpu = ref_nobias_cpu + b_cpu.float()[None, :]

    w_kn_cpu, s_fp32_cpu = _quantize_weight_per_channel(w_cpu)
    d_x = x_cpu.to(device=device)
    qx, x_scale = torch_npu.npu_dynamic_quant(d_x)
    w_nd = w_kn_cpu.to(device=device)
    s_fp32 = s_fp32_cpu.to(device=device)
    s_bf16 = s_fp32.to(torch.bfloat16)
    b_bf16 = b_cpu.to(device=device)
    b_fp32 = b_bf16.to(torch.float32)
    ref_nobias = ref_nobias_cpu.to(device=device)
    ref_bias = ref_bias_cpu.to(device=device)

    nz_candidates: List[Tuple[bool, torch.Tensor]] = []
    if want_nz:
        w_nz, ok_nz = _try_cast_fractal_nz(w_nd)
        if ok_nz:
            nz_candidates.append((True, w_nz))
    nz_candidates.append((False, w_nd))

    for use_nz_flag, w_cand in nz_candidates:
        for scale_name, scale_arg in (("fp32", s_fp32), ("bf16", s_bf16)):
            # 1. Verify bias=None succeeds AND numerically matches FP32 matmul (cos > 0.99)
            try:
                out_nb = torch_npu.npu_quant_matmul(
                    qx,
                    w_cand,
                    scale_arg,
                    pertoken_scale=x_scale,
                    bias=None,
                    output_dtype=torch.bfloat16,
                )
                if not _qmm_cos_ok(out_nb, ref_nobias, 0.99):
                    continue
            except Exception:
                continue

            # 2. Probe fused bias (BF16 -> FP32) with numeric parity check vs FP32 matmul+bias
            for b_name, b_arg in (("fused_bf16", b_bf16), ("fused_fp32", b_fp32)):
                try:
                    out_b = torch_npu.npu_quant_matmul(
                        qx,
                        w_cand,
                        scale_arg,
                        pertoken_scale=x_scale,
                        bias=b_arg,
                        output_dtype=torch.bfloat16,
                    )
                    if not _qmm_cos_ok(out_b, ref_bias, 0.99):
                        continue
                    if want_nz and not use_nz_flag:
                        warnings.warn(
                            "npu_quant_matmul rejected FRACTAL_NZ weight; falling back to ACL_FORMAT_ND",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    _NPU_QMM_CONFIG = _NpuQmmConfig(use_nz_flag, scale_name, b_name)
                    return _NPU_QMM_CONFIG
                except Exception:
                    continue

            # 3. External bias add fallback (must also match FP32 matmul+bias)
            if _qmm_cos_ok(out_nb + b_bf16, ref_bias, 0.99):
                if want_nz and not use_nz_flag:
                    warnings.warn(
                        "npu_quant_matmul rejected FRACTAL_NZ weight; falling back to ACL_FORMAT_ND",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                _NPU_QMM_CONFIG = _NpuQmmConfig(use_nz_flag, scale_name, "external")
                return _NPU_QMM_CONFIG

    raise RuntimeError(
        "torch_npu.npu_quant_matmul failed all (FRACTAL_NZ/ND, fp32/bf16 scale) numeric probes for "
        "pertoken_scale + output_dtype=torch.bfloat16 on Ascend NPU"
    )


def _quantize_weight_per_channel(weight_nk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` weight per output channel -> `(int8 [K, N], fp32 [N])`."""
    w_f32 = weight_nk.detach().to(torch.float32)
    scale = (w_f32.abs().amax(dim=1) / 127.0).clamp(min=_MIN_SCALE).contiguous()
    q_nk = torch.round(w_f32 / scale[:, None]).clamp(-127.0, 127.0).to(torch.int8)
    # Pre-transpose to contiguous [K, N] expected by `torch_npu.npu_quant_matmul`
    q_kn = q_nk.t().contiguous()
    return q_kn, scale


def _dynamic_quant_per_token_ref(x_2d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """CPU/non-NPU exact symmetric per-token dynamic INT8 quantization matching `npu_dynamic_quant`."""
    x_f32 = x_2d.to(torch.float32)
    amax = x_f32.abs().amax(dim=-1)
    # Match hardware `npu_dynamic_quant`: all-zero row produces zero scale and zero quantized row.
    scale = amax / 127.0
    safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    qx = torch.round(x_f32 / safe_scale[:, None]).clamp(-127.0, 127.0).to(torch.int8)
    return qx, scale.contiguous()


class AscendW8A8Linear(nn.Module):
    """Frozen INT8 per-channel weight (`[K, N]`, optional `FRACTAL_NZ`) + dynamic per-token INT8 activation.

    Preserves INT8 weight and FP32 weight_scale even if a parent module calls `.to(torch.bfloat16)`
    (only device transfers are applied to quantized buffers).
    """

    def __init__(
        self,
        weight_kn: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        gelu: bool = False,
        use_nz: bool = True,
    ):
        super().__init__()
        if weight_kn.ndim != 2 or weight_kn.dtype != torch.int8:
            raise ValueError(f"weight_kn must be INT8 [K, N], got {tuple(weight_kn.shape)} {weight_kn.dtype}")
        k, n = weight_kn.shape
        if (k % 16 != 0) or (n % 16 != 0):
            raise ValueError(f"AscendW8A8Linear requires K and N divisible by 16, got K={k}, N={n}")
        if weight_scale.shape != (n,) or weight_scale.dtype != torch.float32:
            raise ValueError(f"weight_scale must be FP32 [{n}], got {tuple(weight_scale.shape)} {weight_scale.dtype}")

        self.in_features = int(k)
        self.out_features = int(n)
        self.gelu = bool(gelu)
        self.use_nz = bool(use_nz)

        w_buf = weight_kn.contiguous()
        self.is_nz = False
        if self.use_nz and _is_npu_tensor(w_buf):
            w_buf, self.is_nz = _try_cast_fractal_nz(w_buf)

        self.register_buffer("weight", w_buf)
        ws_fp32 = weight_scale.contiguous()
        self.register_buffer("weight_scale", ws_fp32)
        self.register_buffer("_weight_scale_bf16", ws_fp32.to(torch.bfloat16).contiguous())
        if bias is None:
            self.register_buffer("bias", None)
            self.register_buffer("_bias_fp32", None)
        else:
            if bias.shape != (n,):
                raise ValueError(f"bias must have shape ({n},), got {tuple(bias.shape)}")
            b_bf16 = bias.detach().to(device=w_buf.device, dtype=torch.bfloat16).contiguous()
            self.register_buffer("bias", b_bf16)
            self.register_buffer("_bias_fp32", b_bf16.to(torch.float32).contiguous())

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        gelu: bool = False,
        use_nz: bool = True,
    ) -> "AscendW8A8Linear":
        """Quantize an `nn.Linear` into an `AscendW8A8Linear` on the linear's current device."""
        device = linear.weight.device
        # Quantize in FP32 (on CPU if weight is on CPU, else directly on device; 0 float64!)
        w_kn, w_scale = _quantize_weight_per_channel(linear.weight)
        w_kn = w_kn.to(device=device)
        w_scale = w_scale.to(device=device)
        bias = None if linear.bias is None else linear.bias.detach().to(device=device, dtype=torch.bfloat16)
        return cls(w_kn, w_scale, bias, gelu=gelu, use_nz=use_nz).eval()

    def _apply(self, fn, recurse: bool = True):
        # Protect INT8 weight & FP32 weight_scale from `.to(torch.bfloat16)` / `.half()` / `.float()`.
        # Only transfer device (preserving exact storage dtypes) and re-apply FRACTAL_NZ on NPU.
        probe = fn(torch.empty(0, device=self.weight.device, dtype=torch.bfloat16))
        target_device = probe.device
        if target_device != self.weight.device:
            w_src = _cast_to_nd(self.weight) if self.is_nz else self.weight
            w_moved = w_src.to(device=target_device)
            if self.use_nz and _is_npu_tensor(w_moved):
                w_moved, self.is_nz = _try_cast_fractal_nz(w_moved)
            else:
                self.is_nz = False
            self.weight = w_moved
            self.weight_scale = self.weight_scale.to(device=target_device)
            self._weight_scale_bf16 = self.weight_scale.to(torch.bfloat16).contiguous()
            if self.bias is not None:
                self.bias = self.bias.to(device=target_device, dtype=torch.bfloat16)
                self._bias_fp32 = self.bias.to(torch.float32).contiguous()
        return self

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, gelu={self.gelu}, nz={self.is_nz}"
        )

    def _matmul_2d_prequant(self, qx: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        if qx.shape[0] == 0:
            return qx.new_empty((0, self.out_features), dtype=torch.bfloat16)
        if _is_npu_tensor(qx):
            cfg = _probe_npu_qmm_config(qx.device, want_nz=self.is_nz)
            if self.is_nz and not cfg.use_nz:
                self.weight = _cast_to_nd(self.weight)
                self.is_nz = False
            w_scale_arg = self.weight_scale if cfg.scale_dtype == "fp32" else self._weight_scale_bf16
            if self.bias is None:
                out = torch_npu.npu_quant_matmul(
                    qx,
                    self.weight,
                    w_scale_arg,
                    pertoken_scale=x_scale,
                    bias=None,
                    output_dtype=torch.bfloat16,
                )
            elif cfg.bias_mode == "fused_bf16":
                out = torch_npu.npu_quant_matmul(
                    qx,
                    self.weight,
                    w_scale_arg,
                    pertoken_scale=x_scale,
                    bias=self.bias,
                    output_dtype=torch.bfloat16,
                )
            elif cfg.bias_mode == "fused_fp32":
                out = torch_npu.npu_quant_matmul(
                    qx,
                    self.weight,
                    w_scale_arg,
                    pertoken_scale=x_scale,
                    bias=self._bias_fp32,
                    output_dtype=torch.bfloat16,
                )
            else:
                out = torch_npu.npu_quant_matmul(
                    qx,
                    self.weight,
                    w_scale_arg,
                    pertoken_scale=x_scale,
                    bias=None,
                    output_dtype=torch.bfloat16,
                )
                out = out + self.bias
        else:
            acc_i32 = torch.matmul(qx.to(torch.int32), self.weight.to(torch.int32))
            out_f32 = acc_i32.to(torch.float32) * x_scale[:, None] * self.weight_scale[None, :]
            if self.bias is not None:
                out_f32 = out_f32 + self.bias.to(torch.float32)[None, :]
            out = out_f32.to(torch.bfloat16)

        if self.gelu:
            out = F.gelu(out, approximate="tanh")
        return out

    def _matmul_2d(self, x_2d: torch.Tensor) -> torch.Tensor:
        if x_2d.shape[0] == 0:
            return x_2d.new_empty((0, self.out_features), dtype=torch.bfloat16)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        if _is_npu_tensor(x_2d):
            qx, x_scale = torch_npu.npu_dynamic_quant(x_2d)
        else:
            qx, x_scale = _dynamic_quant_per_token_ref(x_2d)
        return self._matmul_2d_prequant(qx, x_scale)

    def forward_prequant(
        self,
        qx_2d: torch.Tensor,
        x_scale: torch.Tensor,
        lead_shape: Tuple[int, ...],
    ) -> torch.Tensor:
        """Consume pre-quantized `(qx_2d [M, K] int8, x_scale [M] fp32)` directly (0 `DynamicQuant`!)."""
        if qx_2d.ndim != 2 or qx_2d.dtype != torch.int8 or qx_2d.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected INT8 [M, {self.in_features}], got {tuple(qx_2d.shape)} {qx_2d.dtype}"
            )
        if x_scale.ndim != 1 or x_scale.dtype != torch.float32 or x_scale.shape[0] != qx_2d.shape[0]:
            raise ValueError(
                f"Expected FP32 [{qx_2d.shape[0]}], got {tuple(x_scale.shape)} {x_scale.dtype}"
            )
        if qx_2d.device != self.weight.device or x_scale.device != self.weight.device:
            raise RuntimeError(
                f"Device mismatch: input on ({qx_2d.device}, {x_scale.device}), weight on {self.weight.device}"
            )
        if not qx_2d.is_contiguous():
            qx_2d = qx_2d.contiguous()
        if not x_scale.is_contiguous():
            x_scale = x_scale.contiguous()
        out_2d = self._matmul_2d_prequant(qx_2d, x_scale)
        return out_2d.view(*lead_shape, self.out_features)

    def forward(self, x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...]]]) -> torch.Tensor:
        if isinstance(x, tuple):
            qx_2d, x_scale, lead_shape = x
            return self.forward_prequant(qx_2d, x_scale, lead_shape)
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected last dim {self.in_features}, got {x.shape[-1]}")
        if x.device != self.weight.device:
            raise RuntimeError(f"Device mismatch: input on {x.device}, weight on {self.weight.device}")
        lead_shape = tuple(int(d) for d in x.shape[:-1])
        out_2d = self._matmul_2d(x.reshape(-1, self.in_features))
        return out_2d.view(*lead_shape, self.out_features)


class AscendGeluTanhQuant(nn.Module):
    """Fused `nn.GELU(approximate='tanh') + DynamicQuant` feeding directly into `AscendW8A8Linear`."""

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, ...]]:
        return gelu_tanh_quant(x)


class AscendBF16Linear(nn.Module):
    """Frozen BF16 linear wrapper (used for outlier-sensitive `cross_q` and BF16 baselines)."""

    def __init__(
        self,
        weight_nk: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        gelu: bool = False,
    ):
        super().__init__()
        self.out_features, self.in_features = int(weight_nk.shape[0]), int(weight_nk.shape[1])
        self.gelu = bool(gelu)
        self.weight = nn.Parameter(weight_nk.detach().to(torch.bfloat16).contiguous(), requires_grad=False)
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(bias.detach().to(torch.bfloat16).contiguous(), requires_grad=False)

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, gelu: bool = False) -> "AscendBF16Linear":
        return cls(linear.weight, linear.bias, gelu=gelu).eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != self.weight.dtype:
            x = x.to(self.weight.dtype)
        out = F.linear(x, self.weight, self.bias)
        if self.gelu:
            out = F.gelu(out, approximate="tanh")
        return out


class AscendFusedQKVLinear(nn.Module):
    """Fused Q/K/V projection (`[D -> 3*D]`) executing ONE activation quantization and ONE GEMM.

    Supports both `mode="w8a8"` (Ascend 910C W8A8_DYNAMIC + FRACTAL_NZ) and `mode="bf16"`
    (fused BF16 Cube baseline). `.project(z)` returns `(q, k, v)` slices with unit last-dim
    stride (zero-copy views accepted directly by `fused_triton_ops.qk_rms_rope` and `v.view`).
    """

    def __init__(
        self,
        proj: nn.Module,
        *,
        in_features: int,
        out_features: int,
        mode: str,
    ):
        super().__init__()
        self.proj = proj
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.mode = mode

    @classmethod
    def from_qkv(
        cls,
        q: nn.Linear,
        k: nn.Linear,
        v: nn.Linear,
        *,
        mode: str = "w8a8",
        use_nz: bool = True,
    ) -> "AscendFusedQKVLinear":
        if mode not in SUPPORTED_PRECISIONS:
            raise ValueError(f"Unsupported QKV mode {mode!r}; expected one of {SUPPORTED_PRECISIONS}")
        in_f = q.in_features
        out_f = q.out_features
        if any(m.in_features != in_f or m.out_features != out_f for m in (k, v)):
            raise ValueError("Fused QKV requires identical (in_features, out_features) across q, k, v")
        has_bias = [m.bias is not None for m in (q, k, v)]
        if any(has_bias) and not all(has_bias):
            raise ValueError("Fused QKV requires either all three linears to have bias or none")

        w_cat = torch.cat([q.weight.detach(), k.weight.detach(), v.weight.detach()], dim=0)
        b_cat = (
            torch.cat([q.bias.detach(), k.bias.detach(), v.bias.detach()], dim=0)
            if all(has_bias)
            else None
        )

        if mode == "w8a8":
            w_kn, w_scale = _quantize_weight_per_channel(w_cat)
            device = q.weight.device
            proj: nn.Module = AscendW8A8Linear(
                w_kn.to(device),
                w_scale.to(device),
                None if b_cat is None else b_cat.to(device=device, dtype=torch.bfloat16),
                gelu=False,
                use_nz=use_nz,
            ).eval()
        else:
            proj = AscendBF16Linear(w_cat, b_cat, gelu=False).eval()

        return cls(proj, in_features=in_f, out_features=out_f, mode=mode).eval()

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}x3, mode={self.mode}"

    def project(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project `z [..., D]` -> `(q, k, v)` each `[..., D]` with stride(-1) == 1 (zero-copy split)."""
        qkv = self.proj(z)
        q, k, v = qkv.split(self.out_features, dim=-1)
        return q, k, v

    def project_prequant(
        self,
        qx_2d: torch.Tensor,
        x_scale: torch.Tensor,
        lead_shape: Tuple[int, ...],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project pre-quantized `(qx_2d, x_scale, lead_shape)` -> `(q, k, v)` with 0 `DynamicQuant`."""
        if not isinstance(self.proj, AscendW8A8Linear):
            raise RuntimeError("project_prequant requires mode='w8a8'")
        qkv = self.proj.forward_prequant(qx_2d, x_scale, lead_shape)
        q, k, v = qkv.split(self.out_features, dim=-1)
        return q, k, v

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.project(z)


def _convert_single_linear(
    linear: nn.Linear,
    precision: str,
    *,
    gelu: bool = False,
    use_nz: bool = True,
) -> nn.Module:
    if precision == "w8a8":
        return AscendW8A8Linear.from_linear(linear, gelu=gelu, use_nz=use_nz)
    if precision == "bf16":
        return AscendBF16Linear.from_linear(linear, gelu=gelu)
    raise ValueError(f"Unknown precision {precision!r}; expected one of {SUPPORTED_PRECISIONS}")


def _validate_precision_map(precision_map: Optional[Dict[str, str]]) -> Dict[str, str]:
    cfg = dict(DEFAULT_ASCEND_PRECISION) if precision_map is None else dict(precision_map)
    missing = set(LINEAR_ROLES) - set(cfg.keys())
    extra = set(cfg.keys()) - set(LINEAR_ROLES)
    if missing or extra:
        raise ValueError(f"precision_map keys must match {LINEAR_ROLES}; missing={missing}, extra={extra}")
    bad_vals = {k: v for k, v in cfg.items() if v not in SUPPORTED_PRECISIONS}
    if bad_vals:
        raise ValueError(f"Unsupported precision values {bad_vals}; expected {SUPPORTED_PRECISIONS}")
    return cfg


def quantize_dit_blocks(
    model: nn.Module,
    *,
    precision_map: Optional[Dict[str, str]] = None,
    fuse_qkv: bool = True,
    use_nz: bool = True,
) -> Dict[str, object]:
    """Convert all DiT blocks in `model.blocks` in place according to `precision_map`.

    Default (`precision_map=None`):
      - `self_qkv`, `self_o`, `cross_o`, `ffn_in`, `ffn_out` -> `w8a8` (INT8 W8A8_DYNAMIC + FRACTAL_NZ)
      - `cross_q` -> `bf16` (outlier-safe 120/120 visual parity)
      - `cross_attn.k` / `cross_attn.v`, embeddings, and head remain BF16.

    Passing `precision_map=dict.fromkeys(LINEAR_ROLES, "bf16")` builds an apples-to-apples BF16
    baseline with identical fused-QKV / graph structure.
    """
    cfg = _validate_precision_map(precision_map)
    blocks: Iterable[nn.Module] = getattr(model, "blocks", None)
    if blocks is None:
        raise ValueError("model must expose `.blocks` (CausalWanModel)")

    num_blocks = 0
    w8a8_layers = 0
    bf16_layers = 0
    nz_layers = 0

    def _tally(mod: nn.Module, role_prec: str) -> None:
        nonlocal w8a8_layers, bf16_layers, nz_layers
        if role_prec == "w8a8":
            w8a8_layers += 1
            inner = mod.proj if isinstance(mod, AscendFusedQKVLinear) else mod
            if isinstance(inner, AscendW8A8Linear) and inner.is_nz:
                nz_layers += 1
        else:
            bf16_layers += 1

    for block in blocks:
        num_blocks += 1
        self_attn = block.self_attn
        cross_attn = block.cross_attn

        # 1. self_qkv (fused or 3 separate linears)
        if fuse_qkv:
            if not (hasattr(self_attn, "q") and hasattr(self_attn, "k") and hasattr(self_attn, "v")):
                raise RuntimeError("block.self_attn missing q/k/v (already quantized?)")
            self_attn.qkv = AscendFusedQKVLinear.from_qkv(
                self_attn.q,
                self_attn.k,
                self_attn.v,
                mode=cfg["self_qkv"],
                use_nz=use_nz,
            )
            del self_attn.q, self_attn.k, self_attn.v
            _tally(self_attn.qkv, cfg["self_qkv"])
        else:
            for name in ("q", "k", "v"):
                rep = _convert_single_linear(getattr(self_attn, name), cfg["self_qkv"], use_nz=use_nz)
                setattr(self_attn, name, rep)
                _tally(rep, cfg["self_qkv"])

        # 2. self_o
        self_attn.o = _convert_single_linear(self_attn.o, cfg["self_o"], use_nz=use_nz)
        _tally(self_attn.o, cfg["self_o"])

        # 3. cross_q (default BF16 for outlier protection) and cross_o
        cross_attn.q = _convert_single_linear(cross_attn.q, cfg["cross_q"], use_nz=use_nz)
        _tally(cross_attn.q, cfg["cross_q"])
        cross_attn.o = _convert_single_linear(cross_attn.o, cfg["cross_o"], use_nz=use_nz)
        _tally(cross_attn.o, cfg["cross_o"])

        # 4. ffn[0], ffn[1], ffn[2]:
        # When ffn[1] is nn.GELU(approximate="tanh") and ffn[2] is w8a8, fuse Gelu + DynamicQuant
        # into `AscendGeluTanhQuant` feeding directly into `ffn[2]` (eliminates 11.6 MB BF16 HBM
        # round-trip + DynamicQuant launch!). Otherwise fold tanh-GELU into ffn[0].
        ffn_has_tanh_gelu = (
            len(block.ffn) >= 2
            and isinstance(block.ffn[1], nn.GELU)
            and getattr(block.ffn[1], "approximate", "none") == "tanh"
        )
        fuse_gelu_quant = bool(ffn_has_tanh_gelu and cfg["ffn_out"] == "w8a8")
        block.ffn[0] = _convert_single_linear(
            block.ffn[0],
            cfg["ffn_in"],
            gelu=(ffn_has_tanh_gelu and not fuse_gelu_quant),
            use_nz=use_nz,
        )
        if fuse_gelu_quant:
            block.ffn[1] = AscendGeluTanhQuant()
        elif ffn_has_tanh_gelu:
            block.ffn[1] = nn.Identity()
        _tally(block.ffn[0], cfg["ffn_in"])

        block.ffn[2] = _convert_single_linear(block.ffn[2], cfg["ffn_out"], use_nz=use_nz)
        _tally(block.ffn[2], cfg["ffn_out"])

    return {
        "num_blocks": num_blocks,
        "w8a8_layers": w8a8_layers,
        "bf16_layers": bf16_layers,
        "nz_layers": nz_layers,
        "fused_qkv": bool(fuse_qkv),
        "use_nz": bool(use_nz),
        "precision_map": cfg,
    }


__all__ = [
    "ACL_FORMAT_ND",
    "ACL_FORMAT_FRACTAL_NZ",
    "LINEAR_ROLES",
    "SUPPORTED_PRECISIONS",
    "DEFAULT_ASCEND_PRECISION",
    "get_w8a8_qmm_config",
    "AscendW8A8Linear",
    "AscendGeluTanhQuant",
    "AscendBF16Linear",
    "AscendFusedQKVLinear",
    "quantize_dit_blocks",
]
