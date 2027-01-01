# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Contract bridge binding T3 models/pipeline to S3's ``mg4_ascend.ops`` package.

S3 owns ``mg4_ascend/ops/{w8a8_linear, fused_triton_ops, fia_npu_graph, taehv_zero_aicpu}.py``.
This bridge imports S3's modules dynamically and exposes clean pure-PyTorch reference fallbacks
ONLY for 0-GPU offline development when S3's ops package is not yet present on disk. On live
Ascend 910C runs, call ``require_s3_ops()`` to fail closed if any S3 ops module is missing.
"""

from __future__ import annotations

import importlib
import math
from typing import Any, Callable, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .device import get_torch_npu, is_npu_device

LINEAR_ROLES: tuple[str, ...] = ("self_qkv", "self_o", "cross_q", "cross_o", "ffn_in", "ffn_out")
DEFAULT_ASCEND_PRECISION: dict[str, str] = {
    "self_qkv": "w8a8",
    "self_o": "w8a8",
    "cross_q": "bf16",
    "cross_o": "w8a8",
    "ffn_in": "w8a8",
    "ffn_out": "w8a8",
}
BF16_BASELINE_PRECISION: dict[str, str] = dict.fromkeys(LINEAR_ROLES, "bf16")


def _try_import(mod_name: str) -> Any | None:
    try:
        return importlib.import_module(mod_name)
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Reference fallbacks (strictly pure FP32/BF16 PyTorch; zero float64/CUDA)
# Used ONLY when S3's mg4_ascend.ops.* module is not yet present in 0-GPU dev.
# ---------------------------------------------------------------------------

class _FallbackKVPlan(NamedTuple):
    start: int
    end: int
    window_start: int


class _FallbackLayerBuffers(NamedTuple):
    cache_k: torch.Tensor
    cache_v: torch.Tensor
    cross_k: torch.Tensor
    cross_v: torch.Tensor
    sink_k: torch.Tensor


class _FallbackW8A8Linear(nn.Module):
    """Pure-PyTorch symmetric per-token INT8 × per-channel INT8 reference linear."""

    def __init__(self, in_features: int, out_features: int, *, has_bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.ones(out_features, dtype=torch.float32))
        if has_bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.bfloat16))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, use_nz: bool = True) -> "_FallbackW8A8Linear":
        del use_nz
        mod = cls(linear.in_features, linear.out_features, has_bias=linear.bias is not None)
        w_fp32 = linear.weight.detach().float()
        scale = (w_fp32.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
        q_w = torch.clamp(torch.round(w_fp32 / scale.unsqueeze(1)), -127, 127).to(torch.int8)
        mod.weight.copy_(q_w.to(linear.weight.device))
        mod.weight_scale.copy_(scale.to(linear.weight.device))
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(device=linear.weight.device, dtype=torch.bfloat16))
        return mod.to(device=linear.weight.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features).float()
        x_scale = (x2d.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
        q_x = torch.clamp(torch.round(x2d / x_scale), -127, 127)
        # Simulated INT8 matmul with per-token & per-channel dequantization
        out = F.linear(q_x, self.weight.float()) * x_scale * self.weight_scale.unsqueeze(0)
        if self.bias is not None:
            out = out + self.bias.float()
        return out.to(x.dtype).reshape(*orig_shape, self.out_features)


class _FallbackFusedQKVLinear(nn.Module):
    """Fused [D -> 3D] projection matching S3's AscendFusedQKVLinear.project(z) contract."""

    def __init__(self, proj: nn.Module, dim: int):
        super().__init__()
        self.proj = proj
        self.dim = dim

    @classmethod
    def from_qkv(
        cls,
        q: nn.Linear,
        k: nn.Linear,
        v: nn.Linear,
        *,
        mode: str = "w8a8",
        use_nz: bool = True,
    ) -> "_FallbackFusedQKVLinear":
        dim = q.in_features
        fused = nn.Linear(dim, dim * 3, bias=q.bias is not None, device=q.weight.device, dtype=q.weight.dtype)
        with torch.no_grad():
            fused.weight.copy_(torch.cat([q.weight, k.weight, v.weight], dim=0))
            if fused.bias is not None:
                fused.bias.copy_(torch.cat([q.bias, k.bias, v.bias], dim=0))
        if mode == "w8a8":
            proj: nn.Module = _FallbackW8A8Linear.from_linear(fused, use_nz=use_nz)
        else:
            proj = fused
        return cls(proj, dim)

    def project(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv = self.proj(z)
        q, k, v = qkv.split(self.dim, dim=-1)
        return q.contiguous(), k.contiguous(), v.contiguous()


def _fallback_quantize_dit_blocks(
    model: nn.Module,
    *,
    precision_map: dict[str, str] | None = None,
    fuse_qkv: bool = True,
    use_nz: bool = True,
) -> dict[str, Any]:
    pmap = dict(DEFAULT_ASCEND_PRECISION if precision_map is None else precision_map)
    if set(pmap) != set(LINEAR_ROLES):
        raise ValueError(f"precision_map must define {LINEAR_ROLES}, got {tuple(pmap)}")
    replaced: dict[str, int] = {r: 0 for r in LINEAR_ROLES}
    for block in model.blocks:
        sa = block.self_attn
        if fuse_qkv and hasattr(sa, "q") and hasattr(sa, "k") and hasattr(sa, "v"):
            sa.qkv = _FallbackFusedQKVLinear.from_qkv(sa.q, sa.k, sa.v, mode=pmap["self_qkv"], use_nz=use_nz)
            del sa.q, sa.k, sa.v
            replaced["self_qkv"] += 1
        elif pmap["self_qkv"] == "w8a8" and hasattr(sa, "q"):
            sa.q = _FallbackW8A8Linear.from_linear(sa.q, use_nz=use_nz)
            sa.k = _FallbackW8A8Linear.from_linear(sa.k, use_nz=use_nz)
            sa.v = _FallbackW8A8Linear.from_linear(sa.v, use_nz=use_nz)
            replaced["self_qkv"] += 1

        if pmap["self_o"] == "w8a8" and isinstance(sa.o, nn.Linear):
            sa.o = _FallbackW8A8Linear.from_linear(sa.o, use_nz=use_nz)
            replaced["self_o"] += 1

        ca = block.cross_attn
        if pmap["cross_q"] == "w8a8" and isinstance(ca.q, nn.Linear):
            ca.q = _FallbackW8A8Linear.from_linear(ca.q, use_nz=use_nz)
            replaced["cross_q"] += 1
        if pmap["cross_o"] == "w8a8" and isinstance(ca.o, nn.Linear):
            ca.o = _FallbackW8A8Linear.from_linear(ca.o, use_nz=use_nz)
            replaced["cross_o"] += 1

        if pmap["ffn_in"] == "w8a8" and isinstance(block.ffn[0], nn.Linear):
            block.ffn[0] = _FallbackW8A8Linear.from_linear(block.ffn[0], use_nz=use_nz)
            replaced["ffn_in"] += 1
        if pmap["ffn_out"] == "w8a8" and isinstance(block.ffn[2], nn.Linear):
            block.ffn[2] = _FallbackW8A8Linear.from_linear(block.ffn[2], use_nz=use_nz)
            replaced["ffn_out"] += 1

    est_bytes = sum(p.numel() * p.element_size() for p in model.parameters()) + sum(
        b.numel() * b.element_size() for b in model.buffers()
    )
    w8_layers = sum(v for k, v in replaced.items() if pmap[k] == "w8a8")
    bf16_layers = sum(v for k, v in replaced.items() if pmap[k] == "bf16")
    return {
        "backend": "fallback_cpu_ref",
        "num_blocks": len(model.blocks),
        "w8a8_layers": w8_layers,
        "bf16_layers": bf16_layers,
        "nz_layers": w8_layers if use_nz else 0,
        "fused_qkv": fuse_qkv,
        "precision_map": pmap,
        "replaced_counts": replaced,
        "est_weight_bytes": int(est_bytes),
    }


def _fallback_rope_rotations_fp32(
    freqs_cos_sin: torch.Tensor, start_frame: int, f: int, h: int, w: int
) -> torch.Tensor:
    """Expand FP32 [max_positions, head_dim//2, 2] -> contiguous FP32 [f*h*w, head_dim//2, 2]."""
    if freqs_cos_sin.ndim != 3 or freqs_cos_sin.shape[-1] != 2 or freqs_cos_sin.dtype != torch.float32:
        raise ValueError(
            f"freqs_cos_sin must be FP32 [max_pos, head_dim//2, 2], got {tuple(freqs_cos_sin.shape)} {freqs_cos_sin.dtype}"
        )
    half = freqs_cos_sin.shape[1]
    t_ch = half - 2 * (half // 3)
    h_ch = half // 3
    w_ch = half // 3
    if start_frame < 0 or start_frame + f > freqs_cos_sin.shape[0] or max(h, w) > freqs_cos_sin.shape[0]:
        raise ValueError(
            f"RoPE grid (frames {start_frame}..{start_frame + f}, {h}x{w}) exceeds table length {freqs_cos_sin.shape[0]}"
        )
    ft, fh, fw = freqs_cos_sin.split([t_ch, h_ch, w_ch], dim=1)
    rot = torch.cat(
        [
            ft[start_frame : start_frame + f].view(f, 1, 1, t_ch, 2).expand(f, h, w, t_ch, 2),
            fh[:h].view(1, h, 1, h_ch, 2).expand(f, h, w, h_ch, 2),
            fw[:w].view(1, 1, w, w_ch, 2).expand(f, h, w, w_ch, 2),
        ],
        dim=3,
    ).reshape(f * h * w, half, 2)
    return rot.contiguous()


def _fallback_ln_modulate(
    x: torch.Tensor,
    e: torch.Tensor,
    modulation: torch.Tensor,
    eps: float,
    shift_k: int,
    scale_k: int,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = x.dtype
    x_new = (x + residual).to(dtype) if residual is not None else x
    b, s, c = x_new.shape
    f = e.shape[1]
    per_frame = (f, s // f)
    normed = F.layer_norm(x_new.float(), (c,), None, None, eps).to(dtype).unflatten(1, per_frame)
    mod = (modulation.unsqueeze(1) + e).to(dtype)
    shift = mod[:, :, shift_k : shift_k + 1, :]
    scale = (1.0 + mod[:, :, scale_k : scale_k + 1, :]).to(dtype)
    z = (normed * scale).to(dtype) + shift
    return z.flatten(1, 2).to(dtype).contiguous(), x_new.contiguous()


def _fallback_gate_ln_affine(
    x: torch.Tensor,
    y: torch.Tensor,
    e: torch.Tensor,
    modulation: torch.Tensor,
    gate_k: int,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = x.dtype
    b, s, c = x.shape
    f = e.shape[1]
    per_frame = (f, s // f)
    gate = (modulation.unsqueeze(1) + e).to(dtype)[:, :, gate_k : gate_k + 1, :]
    x_new = (x + (y.unflatten(1, per_frame) * gate).to(dtype).flatten(1, 2)).to(dtype)
    z = F.layer_norm(x_new.float(), (c,), weight.float(), bias.float(), eps).to(dtype)
    return z.contiguous(), x_new.contiguous()


def _fallback_gate_residual(
    x: torch.Tensor,
    y: torch.Tensor,
    e: torch.Tensor,
    modulation: torch.Tensor,
    gate_k: int,
) -> torch.Tensor:
    dtype = x.dtype
    b, s, _ = x.shape
    f = e.shape[1]
    per_frame = (f, s // f)
    gate = (modulation.unsqueeze(1) + e).to(dtype)[:, :, gate_k : gate_k + 1, :]
    return (x + (y.unflatten(1, per_frame) * gate).to(dtype).flatten(1, 2)).to(dtype).contiguous()


def _fallback_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return ((xf * r).to(x.dtype) * weight.to(x.dtype)).contiguous()


def _apply_fp32_rope_4d(x: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
    """Apply pure FP32 RoPE to x [B, S, H, D] using FP32 rotations [S, D/2, 2]."""
    b, s, h, d = x.shape
    xf = x.float().view(b, s, h, d // 2, 2)
    xr, xi = xf[..., 0], xf[..., 1]
    cos = rotations[:, :, 0].view(1, s, 1, d // 2)
    sin = rotations[:, :, 1].view(1, s, 1, d // 2)
    out_r = xr * cos - xi * sin
    out_i = xr * sin + xi * cos
    return torch.stack((out_r, out_i), dim=-1).reshape(b, s, h, d).to(x.dtype)


def _fallback_qk_rms_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    rotations: torch.Tensor,
    cache_k: torch.Tensor,
    start: int,
    num_heads: int,
    eps: float,
    *,
    v: torch.Tensor | None = None,
    cache_v: torch.Tensor | None = None,
) -> torch.Tensor:
    b, s, c = q.shape
    head_dim = c // num_heads
    if (v is None) != (cache_v is None):
        raise ValueError("v and cache_v must either both be provided or both be None")
    if v is not None and cache_v is not None:
        cache_v[:, start : start + s].copy_(v.unflatten(-1, (num_heads, head_dim)))
    qn = _fallback_rms_norm(q, weight_q, eps).view(b, s, num_heads, head_dim)
    kn = _fallback_rms_norm(k, weight_k, eps).view(b, s, num_heads, head_dim)
    q_rot = _apply_fp32_rope_4d(qn, rotations)
    k_rot = _apply_fp32_rope_4d(kn, rotations)
    cache_k[:, start : start + s].copy_(k_rot)
    return q_rot.contiguous()


def _fallback_sink_k_rms_rope_inplace(
    sink_k: torch.Tensor,
    weight_k: torch.Tensor,
    sink_rotations: torch.Tensor,
    cache_k: torch.Tensor,
    num_heads: int,
    eps: float,
) -> None:
    b, s, c = sink_k.shape
    head_dim = c // num_heads
    kn = _fallback_rms_norm(sink_k, weight_k, eps).view(b, s, num_heads, head_dim)
    k_rot = _apply_fp32_rope_4d(kn, sink_rotations)
    cache_k[:, 0:s].copy_(k_rot)


def _fallback_ascend_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, scale: float | None = None
) -> torch.Tensor:
    """BSND attention: FIA on NPU, PyTorch SDPA on CPU."""
    head_dim = q.shape[-1]
    sc = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    torch_npu = get_torch_npu()
    if is_npu_device(q.device) and torch_npu is not None and hasattr(torch_npu, "npu_fused_infer_attention_score"):
        out = torch_npu.npu_fused_infer_attention_score(
            q,
            k,
            v,
            num_heads=q.shape[2],
            input_layout="BSND",
            scale=sc,
            sparse_mode=0,
        )
        return out[0] if isinstance(out, (tuple, list)) else out
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=sc
    )
    return out.transpose(1, 2).contiguous()


class _FallbackAscendBlockStackGraphs:
    """Eager / NPUGraph fallback matching S3's AscendBlockStackGraphs contract."""

    def __init__(self, blocks: Any, block_fn: Callable, *, enable_graph: bool = True, compact: bool = True):
        self.blocks = blocks
        self.block_fn = block_fn
        self.enable_graph = enable_graph
        self.compact = compact
        self.captures = 0
        self.replays = 0
        self._entries: dict[tuple, tuple] = {}
        self._bound: tuple[torch.Tensor, ...] = ()

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._bound = ()

    def _run_stack(
        self,
        layers: list[Any],
        plan: Any,
        x: torch.Tensor,
        e: torch.Tensor,
        rotations: torch.Tensor,
        kv_only: bool,
        sink_rotations: torch.Tensor | None,
    ) -> torch.Tensor:
        last = len(self.blocks) - 1
        for idx, (block, layer) in enumerate(zip(self.blocks, layers)):
            x = self.block_fn(
                block,
                x,
                e,
                rotations,
                layer.cache_k,
                layer.cache_v,
                plan.start,
                plan.end,
                plan.window_start,
                layer.cross_k,
                layer.cross_v,
                stop_after_kv=kv_only and idx == last,
                sink_k=layer.sink_k,
                sink_rotations=sink_rotations,
            )
        return x

    def run(
        self,
        layers: list[Any],
        plan: Any,
        x: torch.Tensor,
        e: torch.Tensor,
        rotations: torch.Tensor,
        *,
        kv_only: bool = False,
        sink_rotations: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # In fallback mode on CPU or when graph capture is disabled, run eagerly.
        if not self.enable_graph or not is_npu_device(x.device):
            return self._run_stack(layers, plan, x, e, rotations, kv_only, sink_rotations)
        # Live NPU graph capture should come from S3's fia_npu_graph; keep safe eager fallback here.
        return self._run_stack(layers, plan, x, e, rotations, kv_only, sink_rotations)


def _fallback_audit_and_patch_taehv(
    taehv_module: nn.Module,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    enable_graph: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    del device, dtype, enable_graph
    return taehv_module, {"backend": "fallback_passthrough", "patched_ops": [], "aicpu_risks_remaining": 0}


def _fallback_verify_zero_aicpu_ops(profiler_dir_or_csv: Any) -> dict[str, Any]:
    """Minimal CSV/JSON parser fallback for 0 AI_CPU gate when S3's module is absent."""
    import csv
    import json
    from pathlib import Path

    p = Path(profiler_dir_or_csv)
    csv_files = [p] if p.is_file() and p.suffix == ".csv" else sorted(p.rglob("kernel_details.csv"))
    if not csv_files:
        if p.is_file() and p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            aicpu = [op for op in data.get("ops", []) if str(op.get("type", "")).upper() == "AI_CPU"]
            total = len(data.get("ops", []))
            return {
                "passed": len(aicpu) == 0 and total > 0,
                "total_ops": total,
                "aicpu_ops": aicpu,
                "aicore_ratio": (total - len(aicpu)) / total if total else 0.0,
            }
        return {"passed": False, "total_ops": 0, "aicpu_ops": [], "aicore_ratio": 0.0, "error": "no trace found"}
    total = 0
    aicpu_ops: list[dict[str, Any]] = []
    for cf in csv_files:
        with cf.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                total += 1
                op_type = str(row.get("Type") or row.get("Task Type") or row.get("Accelerator Core") or "").upper()
                if "AI_CPU" in op_type or "AICPU" in op_type:
                    aicpu_ops.append(
                        {
                            "name": row.get("Name") or row.get("Op Name") or "unknown",
                            "type": op_type,
                            "duration_us": row.get("Duration(us)") or row.get("Task Duration(us)") or "",
                        }
                    )
    return {
        "passed": len(aicpu_ops) == 0 and total > 0,
        "total_ops": total,
        "aicpu_ops": aicpu_ops,
        "aicore_ratio": (total - len(aicpu_ops)) / total if total else 0.0,
    }


# ---------------------------------------------------------------------------
# Dynamic binding to S3's mg4_ascend.ops.*
# ---------------------------------------------------------------------------

def get_ops_backend_status() -> dict[str, bool]:
    """Report which S3 ``mg4_ascend.ops.*`` modules are live-bound vs fallback."""
    return {
        "w8a8_linear": _try_import("mg4_ascend.ops.w8a8_linear") is not None,
        "fused_triton_ops": _try_import("mg4_ascend.ops.fused_triton_ops") is not None,
        "fia_npu_graph": _try_import("mg4_ascend.ops.fia_npu_graph") is not None,
        "taehv_zero_aicpu": _try_import("mg4_ascend.ops.taehv_zero_aicpu") is not None,
    }


def require_s3_ops() -> None:
    """Fail closed on live 910C runs if any S3 ops module is missing."""
    status = get_ops_backend_status()
    missing = [name for name, ok in status.items() if not ok]
    if missing:
        raise RuntimeError(
            f"Live Ascend 910C execution requires S3 mg4_ascend.ops modules; missing: {missing}"
        )


def resolve_ops() -> dict[str, Any]:
    """Resolve active ops bindings (preferring S3's ``mg4_ascend.ops.*`` when available)."""
    m_w8 = _try_import("mg4_ascend.ops.w8a8_linear")
    m_fused = _try_import("mg4_ascend.ops.fused_triton_ops")
    m_fia = _try_import("mg4_ascend.ops.fia_npu_graph")
    m_tae = _try_import("mg4_ascend.ops.taehv_zero_aicpu")

    return {
        "quantize_dit_blocks": getattr(m_w8, "quantize_dit_blocks", _fallback_quantize_dit_blocks),
        "AscendW8A8Linear": getattr(m_w8, "AscendW8A8Linear", _FallbackW8A8Linear),
        "AscendFusedQKVLinear": getattr(m_w8, "AscendFusedQKVLinear", _FallbackFusedQKVLinear),
        "rope_rotations_fp32": getattr(m_fused, "rope_rotations_fp32", _fallback_rope_rotations_fp32),
        "ln_modulate": getattr(m_fused, "ln_modulate", _fallback_ln_modulate),
        "ln_modulate_quant": getattr(m_fused, "ln_modulate_quant", None),
        "gate_ln_affine": getattr(m_fused, "gate_ln_affine", _fallback_gate_ln_affine),
        "gate_residual": getattr(m_fused, "gate_residual", _fallback_gate_residual),
        "rms_norm": getattr(m_fused, "rms_norm", _fallback_rms_norm),
        "qk_rms_rope": getattr(m_fused, "qk_rms_rope", _fallback_qk_rms_rope),
        "sink_k_rms_rope_inplace": getattr(m_fused, "sink_k_rms_rope_inplace", _fallback_sink_k_rms_rope_inplace),
        "ascend_attention": getattr(m_fia, "ascend_attention", _fallback_ascend_attention),
        "KVPlan": getattr(m_fia, "KVPlan", _FallbackKVPlan),
        "LayerBuffers": getattr(m_fia, "LayerBuffers", _FallbackLayerBuffers),
        "AscendBlockStackGraphs": getattr(m_fia, "AscendBlockStackGraphs", _FallbackAscendBlockStackGraphs),
        "audit_and_patch_taehv": getattr(m_tae, "audit_and_patch_taehv", _fallback_audit_and_patch_taehv),
        "verify_zero_aicpu_ops": getattr(m_tae, "verify_zero_aicpu_ops", _fallback_verify_zero_aicpu_ops),
        "patch_model_conv3d_zero_aicpu": getattr(m_tae, "patch_model_conv3d_zero_aicpu", None),
        "AscendStreamingVAEGraph": getattr(m_fia, "AscendStreamingVAEGraph", None),
        "get_fia_mode": getattr(m_fia, "get_fia_mode", lambda: None),
        "get_fia_inner_precise": getattr(m_fia, "get_fia_inner_precise", lambda: None),
        "get_attn_benchmark_summary": getattr(m_fia, "get_attn_benchmark_summary", lambda: {}),
        "get_rope_backend_mode": getattr(m_fused, "get_rope_backend_mode", lambda: None),
        "get_gelu_quant_mode": getattr(m_fused, "get_gelu_quant_mode", lambda: None),
        "get_w8a8_qmm_config": getattr(m_w8, "get_w8a8_qmm_config", lambda: None),
        "get_triton_kernel_health": getattr(m_fused, "get_triton_kernel_health", lambda: {}),
        "get_triton_kernel_tiers": getattr(m_fused, "get_triton_kernel_tiers", lambda: {}),
        "get_taehv_conv_format_mode": getattr(m_tae, "get_taehv_conv_format_mode", lambda: None),
        "s3_bound": get_ops_backend_status(),
    }
