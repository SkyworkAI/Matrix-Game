# Copyright (c) 2026 Matrix-Game-4-Ascend Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Zero-copy BSND Flash Infer Attention (FIA) & static NPUGraph capture/replay for Matrix-Game 4.0.

Key Ascend 910C optimizations:
  1. `ascend_attention`: invokes `torch_npu.npu_fused_infer_attention_score(..., input_layout="BSND",
     sparse_mode=0)` directly on `[B, L, H, D]` tensors — ZERO `.transpose(1, 2).contiguous()` copies!
     At `B = 1` (real-time streaming), `cache_k[:, window_start:end]` is already contiguous.
  2. `ascend_fused_block`: executes one Causal Wan2.2 DiT block with W8A8_DYNAMIC / fused QKV,
     Triton-Ascend glue kernels, `sink_k_rms_rope_inplace`, and zero-copy FIA — zero host sync.
  3. `AscendBlockStackGraphs`: captures all 30 DiT blocks into a single static `torch.npu.NPUGraph`
     per `(KVPlan, kv_only, sink_rotated, shapes)` key; once the 21-frame window fills, ONE graph
     replays at near-zero host dispatch overhead for every subsequent frame!
  4. `AscendStatefulGraph` & `AscendStreamingVAEGraph`: static `NPUGraph` wrapper for streaming TAEHV.
"""

from __future__ import annotations

import math
import os
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple
import warnings

import torch
import torch.nn.functional as F

from .fused_triton_ops import (
    _cleanup_failed_npu_capture,
    _is_in_graph_capture,
    _probe_npu_graph_capturable,
    _time_device_callable_us,
    gate_ln_affine,
    gate_residual,
    is_npu_graph_allocator_poisoned,
    ln_modulate,
    ln_modulate_quant,
    lse_merge_split_kv,
    qk_rms_rope,
    rms_norm,
    rope_unpack_scope,
    sink_k_rms_rope_inplace,
)
from .w8a8_linear import AscendFusedQKVLinear, AscendW8A8Linear

try:
    import torch_npu  # type: ignore[import-not-found]

    HAS_TORCH_NPU = True
except Exception:  # pragma: no cover
    torch_npu = None  # type: ignore[assignment]
    HAS_TORCH_NPU = False

_FIA_UNBOUNDED_TOKENS = 2147483647

# One-time dense attention calling-convention cache on NPU:
#   FIA: "bsnd_tensor" | "fia_bsh" | "bsnd_list" | "bsnd_seqlen_tensor" | "bsnd_seqlen_list" |
#        "bnsd_tensor" | "bnsd_list"
#   PFA: "pfa_bsnd" | "pfa_bsh" | "pfa_bnsd"
#   FA:  "fa_v3_bsnd" | "fa_v3_bsh" | "fa_v3_bnsd" | "fa_bsnd" | "fa_bsh" | "fa_bnsd"
#   Ref: "sdpa"
_NPU_FIA_MODE: Optional[str] = None
_NPU_FIA_INNER_PRECISE: int = 0
_NPU_ATTN_BUCKET_CACHE: Dict[Tuple[Any, ...], Tuple[str, int]] = {}
_NPU_ATTN_BENCH_SUMMARY: Dict[str, Dict[str, Any]] = {}
_FA_TOKEN_KWARG_STYLE: Dict[str, str] = {}  # "tockens" | "tokens" | "default"


def get_fia_mode() -> Optional[str]:
    """Return the active Ascend attention mode (prefers steady-state `'long'` bucket winner if probed)."""
    return _NPU_FIA_MODE


def get_fia_inner_precise() -> int:
    """Return the active attention `inner_precise` setting (`0` high precision, `1` high performance)."""
    return _NPU_FIA_INNER_PRECISE


def get_attn_benchmark_summary() -> Dict[str, Dict[str, Any]]:
    """Return per-bucket (`'short'` / `'long'`) on-device attention benchmark timings (us) and winners."""
    return {k: dict(v) for k, v in _NPU_ATTN_BENCH_SUMMARY.items()}


def _is_npu_device(device: torch.device) -> bool:
    return bool(HAS_TORCH_NPU and device.type == "npu")


def _sdpa_bsnd_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    enable_gqa = k.shape[2] != q.shape[2]
    if enable_gqa:
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale, enable_gqa=True
        )
    else:
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
        )
    return out.transpose(1, 2).contiguous()


def _fia_parity_ok(out: torch.Tensor, ref: torch.Tensor, *, strict: bool = False) -> bool:
    if out.shape != ref.shape or not torch.isfinite(out).all():
        return False
    ref_f = ref.float()
    out_f = out.float()
    max_diff = float(torch.max(torch.abs(out_f - ref_f)).item())
    if float(ref_f.norm().item()) < 1e-6:
        return max_diff < 1e-4
    cos = float(F.cosine_similarity(out_f.reshape(-1), ref_f.reshape(-1), dim=0).item())
    if strict:
        return (cos > 0.999) and (max_diff < 0.05)
    return (cos > 0.995) and (max_diff < 0.15)


_FA_MAX_AUX_SOFTMAX_ELEMS = 4_000_000  # Reject FA candidate if training `softmax_out` materializes >8 MB!


def _extract_fa_out(res: Any, *, check_aux_mem: bool = False) -> torch.Tensor:
    if isinstance(res, (tuple, list)):
        if check_aux_mem and len(res) >= 4 and isinstance(res[3], torch.Tensor):
            if int(res[3].numel()) > _FA_MAX_AUX_SOFTMAX_ELEMS:
                raise MemoryError(
                    f"npu_fusion_attention materialized oversized softmax_out ({int(res[3].numel())} elems)"
                )
        return res[0]
    return res


def _call_fa_op(
    fa_name: str,
    fa_fn: Callable,
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    num_heads: int,
    layout: str,
    scale: float,
    inner_precise: int,
    *,
    check_aux_mem: bool = False,
) -> torch.Tensor:
    """Invoke `npu_fusion_attention` or `npu_fusion_attention_v3`, handling Huawei's `pre_tockens` spelling."""
    style = _FA_TOKEN_KWARG_STYLE.get(fa_name)
    base_kw: Dict[str, Any] = dict(
        scale=float(scale),
        keep_prob=1.0,
        inner_precise=int(inner_precise),
        sparse_mode=0,
    )
    if style == "tockens":
        res = fa_fn(
            q_in,
            k_in,
            v_in,
            num_heads,
            layout,
            pre_tockens=_FIA_UNBOUNDED_TOKENS,
            next_tockens=_FIA_UNBOUNDED_TOKENS,
            **base_kw,
        )
        return _extract_fa_out(res, check_aux_mem=check_aux_mem)
    if style == "tokens":
        res = fa_fn(
            q_in,
            k_in,
            v_in,
            num_heads,
            layout,
            pre_tokens=_FIA_UNBOUNDED_TOKENS,
            next_tokens=_FIA_UNBOUNDED_TOKENS,
            **base_kw,
        )
        return _extract_fa_out(res, check_aux_mem=check_aux_mem)
    if style == "default":
        res = fa_fn(q_in, k_in, v_in, num_heads, layout, **base_kw)
        return _extract_fa_out(res, check_aux_mem=check_aux_mem)

    for cand_style, extra in (
        ("tockens", {"pre_tockens": _FIA_UNBOUNDED_TOKENS, "next_tockens": _FIA_UNBOUNDED_TOKENS}),
        ("tokens", {"pre_tokens": _FIA_UNBOUNDED_TOKENS, "next_tokens": _FIA_UNBOUNDED_TOKENS}),
        ("default", {}),
    ):
        try:
            res = fa_fn(q_in, k_in, v_in, num_heads, layout, **extra, **base_kw)
            _FA_TOKEN_KWARG_STYLE[fa_name] = cand_style
            return _extract_fa_out(res, check_aux_mem=check_aux_mem)
        except TypeError:
            continue
    raise TypeError(f"{fa_name} rejected all token-bound keyword conventions")


_SPLIT_KV_CANDIDATES: Tuple[int, ...] = (3, 5, 7, 9, 15)


def _parse_split_kv_mode(mode: str) -> Optional[Tuple[str, int]]:
    """Parse `'fia_split5'` -> `('BSND', 5)` or `'fia_bsh_split5'` -> `('BSH', 5)`, else `None`."""
    if mode.startswith("fia_bsh_split"):
        tail = mode[len("fia_bsh_split") :]
        if tail.isdigit() and int(tail) >= 2:
            return "BSH", int(tail)
    elif mode.startswith("fia_split"):
        tail = mode[len("fia_split") :]
        if tail.isdigit() and int(tail) >= 2:
            return "BSND", int(tail)
    return None


def _call_attn_mode(
    mode: str,
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    scale: float,
    inner_precise: int = 0,
    *,
    check_aux_mem: bool = False,
) -> torch.Tensor:
    b, sq, _, head_dim = [int(d) for d in q_c.shape]
    skv = int(k_c.shape[1])

    # 0. Split-KV FIA (`fia_split{P}` / `fia_bsh_split{P}`): zero-copy K/V split along KV dim
    #    eliminating Ascend 910C's 24-head / 20-AIC wave-quantization cliff (`P=5 -> 120/20=6.0 waves`!).
    split_spec = _parse_split_kv_mode(mode)
    if split_spec is not None:
        layout, parts = split_spec
        if skv % parts != 0:
            # Crash-proof layout-preserving fallback if an unexpected non-divisible KV length arrives.
            fb_mode = "fia_bsh" if layout == "BSH" else "bsnd_tensor"
            try:
                return _call_attn_mode(
                    fb_mode, q_c, k_c, v_c, num_heads, num_kv_heads, scale, inner_precise=inner_precise
                )
            except Exception:
                alt_mode = "bsnd_tensor" if fb_mode == "fia_bsh" else "fia_bsh"
                return _call_attn_mode(
                    alt_mode, q_c, k_c, v_c, num_heads, num_kv_heads, scale, inner_precise=inner_precise
                )
        fia_fn = getattr(torch_npu, "npu_fused_infer_attention_score", None)
        if fia_fn is None:
            raise RuntimeError("npu_fused_infer_attention_score unavailable")
        chunk_kv = skv // parts
        # Zero-copy reshape of contiguous K/V [B, P*chunk_kv, H_kv, D] -> [B*P, chunk_kv, H_kv, D]
        k_p = k_c.reshape(b * parts, chunk_kv, num_kv_heads, head_dim)
        v_p = v_c.reshape(b * parts, chunk_kv, num_kv_heads, head_dim)
        if b == 1:
            q_p = q_c.expand(parts, sq, num_heads, head_dim).contiguous()
        else:
            q_p = (
                q_c.unsqueeze(1)
                .expand(b, parts, sq, num_heads, head_dim)
                .reshape(b * parts, sq, num_heads, head_dim)
                .contiguous()
            )
        common_split: Dict[str, Any] = dict(
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            scale=float(scale),
            pre_tokens=_FIA_UNBOUNDED_TOKENS,
            next_tokens=_FIA_UNBOUNDED_TOKENS,
            sparse_mode=0,
            softmax_lse_flag=True,
        )
        if inner_precise != 0:
            common_split["inner_precise"] = int(inner_precise)
        if layout == "BSH":
            res = fia_fn(
                q_p.reshape(b * parts, sq, num_heads * head_dim),
                k_p.reshape(b * parts, chunk_kv, num_kv_heads * head_dim),
                v_p.reshape(b * parts, chunk_kv, num_kv_heads * head_dim),
                input_layout="BSH",
                **common_split,
            )
        else:
            res = fia_fn(q_p, k_p, v_p, input_layout="BSND", **common_split)
        if (
            not isinstance(res, (tuple, list))
            or len(res) < 2
            or not isinstance(res[1], torch.Tensor)
            or int(res[1].numel()) == 0
        ):
            raise RuntimeError("npu_fused_infer_attention_score(softmax_lse_flag=True) returned empty/missing LSE")
        out_p, lse_p = res[0], res[1]
        if layout == "BSH":
            out_p = out_p.reshape(b * parts, sq, num_heads, head_dim)
        return lse_merge_split_kv(out_p, lse_p, parts, lse_layout="auto")

    # 1. npu_fused_infer_attention_score (FIA)
    if mode in (
        "bsnd_tensor",
        "fia_bsh",
        "bsnd_list",
        "bsnd_seqlen_tensor",
        "bsnd_seqlen_list",
        "bnsd_tensor",
        "bnsd_list",
    ):
        fia_fn = getattr(torch_npu, "npu_fused_infer_attention_score", None)
        if fia_fn is None:
            raise RuntimeError("npu_fused_infer_attention_score unavailable")
        common: Dict[str, Any] = dict(
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            scale=float(scale),
            pre_tokens=_FIA_UNBOUNDED_TOKENS,
            next_tokens=_FIA_UNBOUNDED_TOKENS,
            sparse_mode=0,
        )
        if inner_precise != 0:
            common["inner_precise"] = int(inner_precise)
        if mode == "bsnd_tensor":
            res = fia_fn(q_c, k_c, v_c, input_layout="BSND", **common)
            return res[0] if isinstance(res, (tuple, list)) else res
        if mode == "fia_bsh":
            qb = q_c.reshape(b, sq, num_heads * head_dim)
            kb = k_c.reshape(b, skv, num_kv_heads * head_dim)
            vb = v_c.reshape(b, skv, num_kv_heads * head_dim)
            res = fia_fn(qb, kb, vb, input_layout="BSH", **common)
            out = res[0] if isinstance(res, (tuple, list)) else res
            return out.reshape(b, sq, num_heads, head_dim)
        if mode == "bsnd_list":
            res = fia_fn(q_c, [k_c], [v_c], input_layout="BSND", **common)
            return res[0] if isinstance(res, (tuple, list)) else res
        if mode == "bsnd_seqlen_tensor":
            res = fia_fn(
                q_c,
                k_c,
                v_c,
                input_layout="BSND",
                actual_seq_lengths=[int(sq)] * int(b),
                actual_seq_lengths_kv=[skv] * int(b),
                **common,
            )
            return res[0] if isinstance(res, (tuple, list)) else res
        if mode == "bsnd_seqlen_list":
            res = fia_fn(
                q_c,
                [k_c],
                [v_c],
                input_layout="BSND",
                actual_seq_lengths=[int(sq)] * int(b),
                actual_seq_lengths_kv=[skv] * int(b),
                **common,
            )
            return res[0] if isinstance(res, (tuple, list)) else res
        if mode == "bnsd_tensor":
            qb = q_c.transpose(1, 2).contiguous()
            kb = k_c.transpose(1, 2).contiguous()
            vb = v_c.transpose(1, 2).contiguous()
            res = fia_fn(qb, kb, vb, input_layout="BNSD", **common)
            out = res[0] if isinstance(res, (tuple, list)) else res
            return out.transpose(1, 2).contiguous()
        if mode == "bnsd_list":
            qb = q_c.transpose(1, 2).contiguous()
            kb = k_c.transpose(1, 2).contiguous()
            vb = v_c.transpose(1, 2).contiguous()
            res = fia_fn(qb, [kb], [vb], input_layout="BNSD", **common)
            out = res[0] if isinstance(res, (tuple, list)) else res
            return out.transpose(1, 2).contiguous()

    # 2. npu_prompt_flash_attention (PFA — dedicated prefill / large-Sq FlashAttention!)
    if mode in ("pfa_bsnd", "pfa_bsh", "pfa_bnsd"):
        pfa_fn = getattr(torch_npu, "npu_prompt_flash_attention", None)
        if pfa_fn is None:
            raise RuntimeError("npu_prompt_flash_attention unavailable")
        pfa_kw: Dict[str, Any] = dict(
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            scale_value=float(scale),
            pre_tokens=_FIA_UNBOUNDED_TOKENS,
            next_tokens=_FIA_UNBOUNDED_TOKENS,
            sparse_mode=0,
        )
        if mode == "pfa_bsnd":
            res = pfa_fn(q_c, k_c, v_c, input_layout="BSND", **pfa_kw)
            return res[0] if isinstance(res, (tuple, list)) else res
        if mode == "pfa_bsh":
            qb = q_c.reshape(b, sq, num_heads * head_dim)
            kb = k_c.reshape(b, skv, num_kv_heads * head_dim)
            vb = v_c.reshape(b, skv, num_kv_heads * head_dim)
            res = pfa_fn(qb, kb, vb, input_layout="BSH", **pfa_kw)
            out = res[0] if isinstance(res, (tuple, list)) else res
            return out.reshape(b, sq, num_heads, head_dim)
        qb = q_c.transpose(1, 2).contiguous()
        kb = k_c.transpose(1, 2).contiguous()
        vb = v_c.transpose(1, 2).contiguous()
        res = pfa_fn(qb, kb, vb, input_layout="BNSD", **pfa_kw)
        out = res[0] if isinstance(res, (tuple, list)) else res
        return out.transpose(1, 2).contiguous()

    # 3. npu_fusion_attention_v3 (ACLGraph-native FlashAttention — legacy non-v3 FA removed from auto
    #    because torch_npu 2.7.1 legacy npu_fusion_attention can poison NPUCachingAllocator captures!)
    if mode in ("fa_v3_bsnd", "fa_v3_bsh", "fa_v3_bnsd", "fa_bsnd", "fa_bsh", "fa_bnsd"):
        if num_kv_heads != num_heads:
            raise ValueError(
                f"{mode} does not accept num_key_value_heads for GQA ({num_heads} != {num_kv_heads})"
            )
        is_v3 = mode.startswith("fa_v3_")
        fa_name = "npu_fusion_attention_v3" if is_v3 else "npu_fusion_attention"
        fa_fn = getattr(torch_npu, fa_name, None)
        if fa_fn is None:
            raise RuntimeError(f"{fa_name} unavailable")
        if mode.endswith("_bsnd"):
            return _call_fa_op(
                fa_name, fa_fn, q_c, k_c, v_c, num_heads, "BSND", scale, inner_precise, check_aux_mem=check_aux_mem
            )
        if mode.endswith("_bsh"):
            qb = q_c.reshape(b, sq, num_heads * head_dim)
            kb = k_c.reshape(b, skv, num_kv_heads * head_dim)
            vb = v_c.reshape(b, skv, num_kv_heads * head_dim)
            out = _call_fa_op(
                fa_name, fa_fn, qb, kb, vb, num_heads, "BSH", scale, inner_precise, check_aux_mem=check_aux_mem
            )
            return out.reshape(b, sq, num_heads, head_dim)
        qb = q_c.transpose(1, 2).contiguous()
        kb = k_c.transpose(1, 2).contiguous()
        vb = v_c.transpose(1, 2).contiguous()
        out = _call_fa_op(
            fa_name, fa_fn, qb, kb, vb, num_heads, "BNSD", scale, inner_precise, check_aux_mem=check_aux_mem
        )
        return out.transpose(1, 2).contiguous()

    raise ValueError(f"Unknown attention mode: {mode}")


def _attn_candidate_list(
    want_backend: str,
    want_ip1: bool,
    *,
    is_gqa: bool = False,
    skv: int = 0,
    bucket: str = "short",
) -> List[Tuple[str, int]]:
    ip_order = (0, 1) if want_ip1 else (0,)
    fia_fast = [("bsnd_tensor", ip) for ip in ip_order] + [("fia_bsh", ip) for ip in ip_order]
    pfa_cands = [("pfa_bsnd", 0), ("pfa_bsh", 0)]
    # Graph-safe ACLGraph FA_v3 only (legacy non-v3 npu_fusion_attention excluded to prevent
    # torch_npu 2.7.1 `captures_underway.empty()` allocator poisoning!). MHA only (no GQA).
    fa_v3_cands = [] if is_gqa else [(m, ip) for m in ("fa_v3_bsnd", "fa_v3_bsh") for ip in ip_order]
    fia_fallback = [
        (m, ip)
        for m in ("bsnd_list", "bsnd_seqlen_tensor", "bsnd_seqlen_list", "bnsd_tensor", "bnsd_list")
        for ip in ip_order
    ]

    # Split-KV FIA candidates for long steady-state KV windows (e.g. skv=8505 -> P in {3,5,7,9,15}!)
    split_env = os.environ.get("MG4_ATTN_SPLIT_KV", "auto").strip().lower()
    split_cands: List[Tuple[str, int]] = []
    if bucket == "long" and split_env not in ("0", "false", "off", "no"):
        if split_env.isdigit():
            p_req = int(split_env)
            if p_req >= 2 and skv % p_req == 0:
                split_cands = [(f"fia_split{p_req}", 0), (f"fia_bsh_split{p_req}", 0)]
        else:
            for p in _SPLIT_KV_CANDIDATES:
                if skv % p == 0:
                    split_cands.append((f"fia_split{p}", 0))
            if skv % 5 == 0:
                split_cands.append(("fia_bsh_split5", 0))

    if want_backend == "fia":
        return fia_fast + split_cands + fia_fallback
    if want_backend == "split":
        return split_cands + fia_fast + fia_fallback
    if want_backend == "pfa":
        return pfa_cands + fia_fast + fia_fallback
    if want_backend == "fa_v3":
        return fa_v3_cands + fia_fast + fia_fallback
    if want_backend != "auto":
        req_split = _parse_split_kv_mode(want_backend)
        if req_split is not None and (skv <= 0 or skv % req_split[1] != 0):
            # Do not falsely select/report a Split-KV mode for non-divisible KV buckets (e.g. cross 512).
            return fia_fast + fia_fallback
        return [(want_backend, ip) for ip in ip_order] + fia_fast + fia_fallback
    if bucket == "long":
        # Long KV (8505): FIA + Split-KV FIA (FA_v3/PFA already proven 31-50% slower on 405x8505!)
        return fia_fast + split_cands + fia_fallback
    if bucket == "cross":
        # Cross-attn (512): compare FIA vs graph-safe FA_v3 directly on exact 405x512!
        return fia_fast + fa_v3_cands + fia_fallback
    return fia_fast + pfa_cands + fa_v3_cands + fia_fallback


def _probe_npu_attention_mode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    scale: float,
) -> Tuple[str, int]:
    """Auto-probe and time graph-safe dense Ascend attention backends per KV-length bucket:
      - `"long"` (`skv >= 8192`, keyed by exact `skv`): benchmarks `FIA` (`BSND`/`BSH`) +
        zero-copy `Split-KV FIA` (`P in {3, 5, 7, 9, 15}`) directly on steady-state `405 x 8505`!
      - `"cross"` (`skv == 512`): benchmarks `FIA` vs graph-safe `FA_v3` directly on exact `405 x 512`.
      - `"short"` (other `skv < 8192`): benchmarks graph-safe `FIA`/`PFA`/`FA_v3` (zero legacy `fa_*`).

    Enforces three gates before accepting any candidate:
      1. Odd-shape unmasked parity vs FP32 SDPA (`cos > 0.999, max_diff < 0.05`) using `lk_probe=p*17`
         for Split-KV modes and `17x65` for single-shot modes.
      2. Real-shape parity against an `inner_precise=0` reference + `softmax_out` memory guard +
         `torch.npu.Event` timing on the actual `(q, k, v)` shape.
      3. Real-shape 1-op `NPUGraph` capture+replay probe in sorted speed order before latching!
    """
    global _NPU_FIA_MODE, _NPU_FIA_INNER_PRECISE
    # Preserve backward compatibility with tests that reset `_NPU_FIA_MODE = None`.
    if _NPU_FIA_MODE is None and _NPU_ATTN_BUCKET_CACHE:
        _NPU_ATTN_BUCKET_CACHE.clear()
        _NPU_ATTN_BENCH_SUMMARY.clear()
        _FA_TOKEN_KWARG_STYLE.clear()

    skv = int(k.shape[1])
    if skv >= 8192:
        bucket = "long"
    elif skv == 512:
        bucket = "cross"
    else:
        bucket = "short"
    head_dim = int(q.shape[3])
    bkey = (num_heads, num_kv_heads, head_dim, str(q.dtype), bucket, skv if bucket == "long" else 0)
    cached = _NPU_ATTN_BUCKET_CACHE.get(bkey)
    if cached is not None:
        return cached

    if _is_in_graph_capture(q.device):
        if _NPU_FIA_MODE is not None:
            return _NPU_FIA_MODE, _NPU_FIA_INNER_PRECISE
        return "sdpa", 0

    want_backend = os.environ.get("MG4_ATTN_BACKEND", "auto").strip().lower()
    want_ip1 = os.environ.get("MG4_FIA_INNER_PRECISE", "1").strip() != "0"

    explicit_legacy_fa = want_backend.startswith("fa_") and not want_backend.startswith("fa_v3_")
    attn_op_names = (
        "npu_fused_infer_attention_score",
        "npu_prompt_flash_attention",
        "npu_fusion_attention_v3",
    ) + (("npu_fusion_attention",) if explicit_legacy_fa else ())
    has_any_npu_attn = any(callable(getattr(torch_npu, fn_name, None)) for fn_name in attn_op_names)
    if not has_any_npu_attn:
        _NPU_ATTN_BUCKET_CACHE[bkey] = ("sdpa", 0)
        _NPU_FIA_MODE = "sdpa"
        _NPU_FIA_INNER_PRECISE = 0
        warnings.warn(
            "No Ascend FlashAttention op found on torch_npu; falling back to PyTorch SDPA.",
            RuntimeWarning,
            stacklevel=2,
        )
        return "sdpa", 0

    gen = torch.Generator(device="cpu").manual_seed(2027)
    dq = torch.randn((1, 17, num_heads, head_dim), generator=gen, dtype=torch.float32).to(
        device=q.device, dtype=q.dtype
    )
    small_kv_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_small_kv(lk_s: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        entry = small_kv_cache.get(lk_s)
        if entry is None:
            dk_s = torch.randn((1, lk_s, num_kv_heads, head_dim), generator=gen, dtype=torch.float32).to(
                device=q.device, dtype=q.dtype
            )
            dv_s = torch.randn((1, lk_s, num_kv_heads, head_dim), generator=gen, dtype=torch.float32).to(
                device=q.device, dtype=q.dtype
            )
            ref_s = _sdpa_bsnd_ref(dq, dk_s, dv_s, float(scale))
            entry = (dk_s, dv_s, ref_s)
            small_kv_cache[lk_s] = entry
        return entry

    is_gqa = num_kv_heads != num_heads
    candidates = _attn_candidate_list(want_backend, want_ip1, is_gqa=is_gqa, skv=skv, bucket=bucket)
    fallback_modes = {"bsnd_list", "bsnd_seqlen_tensor", "bsnd_seqlen_list", "bnsd_tensor", "bnsd_list"}
    passing_primary: List[Tuple[str, int]] = []
    seen_pair: set[Tuple[str, int]] = set()
    seen_fallback_mode: set[str] = set()

    for mode, ip in candidates:
        if (mode, ip) in seen_pair:
            continue
        is_primary = mode not in fallback_modes
        if (not is_primary) and (passing_primary or mode in seen_fallback_mode):
            continue
        try:
            split_spec = _parse_split_kv_mode(mode)
            lk_probe = (split_spec[1] * 17) if split_spec is not None else 65
            dk, dv, ref_small = _get_small_kv(lk_probe)
            out_small = _call_attn_mode(
                mode, dq, dk, dv, num_heads, num_kv_heads, float(scale), inner_precise=ip, check_aux_mem=True
            )
            strict_chk = (ip != 0) or (not mode.startswith("bsnd") and not mode.startswith("bnsd"))
            if not _fia_parity_ok(out_small, ref_small, strict=strict_chk):
                continue
            seen_pair.add((mode, ip))
            if not is_primary:
                if (not is_npu_graph_allocator_poisoned()) and (
                    not _probe_npu_graph_capturable(
                        lambda _m=mode, _ip=ip: _call_attn_mode(
                            _m, q, k, v, num_heads, num_kv_heads, float(scale), inner_precise=_ip
                        ),
                        q.device,
                    )
                ):
                    if not is_npu_graph_allocator_poisoned():
                        continue
                seen_fallback_mode.add(mode)
                _NPU_ATTN_BUCKET_CACHE[bkey] = (mode, int(ip))
                _NPU_FIA_MODE = mode
                _NPU_FIA_INNER_PRECISE = int(ip)
                _NPU_ATTN_BENCH_SUMMARY[bucket] = {
                    "selected": mode,
                    "inner_precise": int(ip),
                    "shape": [int(q.shape[1]), skv],
                    "timings_us": {},
                }
                return mode, int(ip)
            passing_primary.append((mode, int(ip)))
            if want_backend not in ("auto", "split"):
                break
        except Exception:
            continue

    if passing_primary:
        timings_us: Dict[str, float] = {}
        ranked: List[Tuple[float, str, int]] = []

        if len(passing_primary) == 1:
            m0, ip0 = passing_primary[0]
            ranked.append((0.0, m0, ip0))
        else:
            # Anchor real-shape reference on an `inner_precise=0` single-shot op (never ip=1!) so Split-KV
            # and high-perf modes are validated against full-precision dense attention at real (q, k, v) shape.
            ref_real: Optional[torch.Tensor] = None
            ref_pair = next(
                ((m, ip) for (m, ip) in passing_primary if ip == 0 and _parse_split_kv_mode(m) is None),
                next(((m, ip) for (m, ip) in passing_primary if ip == 0), passing_primary[0]),
            )
            try:
                ref_real = _call_attn_mode(
                    ref_pair[0],
                    q,
                    k,
                    v,
                    num_heads,
                    num_kv_heads,
                    float(scale),
                    inner_precise=ref_pair[1],
                    check_aux_mem=True,
                )
            except Exception:
                ref_real = None

            for mode, ip in passing_primary:
                try:
                    out_r = _call_attn_mode(
                        mode, q, k, v, num_heads, num_kv_heads, float(scale), inner_precise=ip, check_aux_mem=True
                    )
                    if ref_real is not None and not _fia_parity_ok(out_r, ref_real, strict=True):
                        continue
                    avg_us = _time_device_callable_us(
                        lambda _m=mode, _ip=ip: _call_attn_mode(
                            _m, q, k, v, num_heads, num_kv_heads, float(scale), inner_precise=_ip
                        ),
                        q.device,
                        warmup=4,
                        iters=10,
                    )
                    timings_us[f"{mode}:ip{ip}"] = round(avg_us, 2)
                    ranked.append((avg_us, mode, ip))
                except Exception:
                    continue
            ranked.sort(key=lambda item: item[0])

        # Verify REAL-SHAPE NPUGraph capture+replay in speed order so the selected op is proven
        # graph-capturable at the exact steady-state shape (e.g. 405x8505) before latching!
        for _avg_us, mode, ip in ranked:
            if is_npu_graph_allocator_poisoned():
                break
            if _probe_npu_graph_capturable(
                lambda _m=mode, _ip=ip: _call_attn_mode(
                    _m, q, k, v, num_heads, num_kv_heads, float(scale), inner_precise=_ip
                ),
                q.device,
            ):
                _NPU_ATTN_BUCKET_CACHE[bkey] = (mode, int(ip))
                if bucket == "long" or _NPU_FIA_MODE is None:
                    _NPU_FIA_MODE = mode
                    _NPU_FIA_INNER_PRECISE = int(ip)
                _NPU_ATTN_BENCH_SUMMARY[bucket] = {
                    "selected": mode,
                    "inner_precise": int(ip),
                    "shape": [int(q.shape[1]), skv],
                    "timings_us": timings_us,
                }
                return mode, int(ip)

        # If allocator was poisoned during a probe, keep the fastest parity-verified eager NPU op
        # (never drop to slow SDPA!) — graphs already degrade to eager when poisoned.
        if is_npu_graph_allocator_poisoned() and ranked:
            _, mode, ip = ranked[0]
            warnings.warn(
                f"NPUGraph allocator poisoned during attention probe; keeping parity-verified eager op "
                f"{mode} (ip={ip}) for bucket={bucket!r}.",
                RuntimeWarning,
                stacklevel=2,
            )
            _NPU_ATTN_BUCKET_CACHE[bkey] = (mode, int(ip))
            if bucket == "long" or _NPU_FIA_MODE is None:
                _NPU_FIA_MODE = mode
                _NPU_FIA_INNER_PRECISE = int(ip)
            _NPU_ATTN_BENCH_SUMMARY[bucket] = {
                "selected": mode,
                "inner_precise": int(ip),
                "shape": [int(q.shape[1]), skv],
                "timings_us": timings_us,
            }
            return mode, int(ip)

    _NPU_ATTN_BUCKET_CACHE[bkey] = ("sdpa", 0)
    _NPU_FIA_MODE = "sdpa"
    _NPU_FIA_INNER_PRECISE = 0
    _NPU_ATTN_BENCH_SUMMARY[bucket] = {
        "selected": "sdpa",
        "inner_precise": 0,
        "shape": [int(q.shape[1]), skv],
        "timings_us": {},
    }
    warnings.warn(
        "All Ascend FlashAttention (FIA/PFA/FA_v3) numeric parity or NPUGraph probes failed; "
        "falling back to PyTorch SDPA (BNSD transpose).",
        RuntimeWarning,
        stacklevel=2,
    )
    return "sdpa", 0


def ascend_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: Optional[float] = None,
    strict_fia: bool = False,
) -> torch.Tensor:
    """Unmasked multi-head attention in `BSND` layout: `q [B, Lq, H, D]`, `k/v [B, Lk, H_kv, D]` -> `[B, Lq, H, D]`.

    On Ascend 910C NPU, auto-selects the fastest parity- & `NPUGraph`-verified dense attention op
    (`npu_fused_infer_attention_score` incl. Split-KV FIA, `npu_prompt_flash_attention`, or
    `npu_fusion_attention_v3` in `BSND`/`BSH`) per KV-length bucket (`long`/`cross`/`short`), with
    `sparse_mode=0` and unbounded `pre_tokens`/`next_tokens`. Raises `RuntimeError` if `strict_fia=True`
    and all NPU flash-attention ops fall back to `'sdpa'`.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D BSND tensors, got q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)}")
    num_heads = int(q.shape[2])
    num_kv_heads = int(k.shape[2])
    head_dim = int(q.shape[3])
    if scale is None:
        scale = 1.0 / math.sqrt(float(head_dim))

    if _is_npu_device(q.device):
        # At B=1, cache_k[:, window_start:end] is already contiguous (0 copies!).
        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if k.is_contiguous() else k.contiguous()
        v_c = v if v.is_contiguous() else v.contiguous()
        mode, ip = _probe_npu_attention_mode(q_c, k_c, v_c, num_heads, num_kv_heads, float(scale))
        if mode != "sdpa":
            return _call_attn_mode(
                mode,
                q_c,
                k_c,
                v_c,
                num_heads,
                num_kv_heads,
                float(scale),
                inner_precise=ip,
            )
        if strict_fia:
            raise RuntimeError("strict_fia=True requested, but Ascend attention probe fell back to 'sdpa'")

    return _sdpa_bsnd_ref(q, k, v, float(scale))


class KVPlan(NamedTuple):
    """Placement of the current block in every layer's K/V buffer, in tokens."""

    start: int
    end: int
    window_start: int


class LayerBuffers(NamedTuple):
    cache_k: torch.Tensor
    cache_v: torch.Tensor
    cross_k: torch.Tensor
    cross_v: torch.Tensor
    sink_k: torch.Tensor


class _GraphEntry(NamedTuple):
    graph: Any
    x: torch.Tensor
    e: torch.Tensor
    rotations: torch.Tensor
    sink_rotations: Optional[torch.Tensor]
    output: torch.Tensor


def _default_project_qkv(self_attn, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if hasattr(self_attn, "qkv"):
        return self_attn.qkv.project(z)
    return self_attn.q(z), self_attn.k(z), self_attn.v(z)


def ascend_fused_block(
    block,
    x: torch.Tensor,
    e: torch.Tensor,
    rotations: torch.Tensor,
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    start: int,
    end: int,
    window_start: int,
    cross_k: torch.Tensor,
    cross_v: torch.Tensor,
    self_attention: Optional[Callable] = None,
    stop_after_kv: bool = False,
    sink_k: Optional[torch.Tensor] = None,
    sink_rotations: Optional[torch.Tensor] = None,
    project_qkv: Optional[Callable] = None,
    cross_attention: Optional[Callable] = None,
) -> torch.Tensor:
    """One Causal Wan2.2 DiT block on the Ascend 910C fused path (zero host sync, NPUGraph-safe)."""
    b, s = x.shape[:2]
    modulation = block.modulation

    # 1. Self-attention prologue: fused ln_modulate_quant when self_attn.qkv is W8A8 (0 DynamicQuant!)
    attn = block.self_attn
    qkv_mod = getattr(attn, "qkv", None)
    if project_qkv is None and isinstance(qkv_mod, AscendFusedQKVLinear) and qkv_mod.mode == "w8a8":
        qx, xs, _ = ln_modulate_quant(x, e, modulation, block.norm1.eps, 0, 1)
        q, k, v = qkv_mod.project_prequant(qx, xs, (b, s))
    else:
        z, _ = ln_modulate(x, e, modulation, block.norm1.eps, 0, 1)
        if project_qkv is None:
            q, k, v = _default_project_qkv(attn, z)
        else:
            q, k, v = project_qkv(attn, z)

    # Single-launch RMSNorm + pack + fused strided `v -> cache_v[:, start:end]` copy (eliminates Slice!)
    q = qk_rms_rope(
        q,
        k,
        attn.norm_q.weight,
        attn.norm_k.weight,
        rotations,
        cache_k,
        start,
        attn.num_heads,
        attn.norm_q.eps,
        v=v,
        cache_v=cache_v,
    )
    if start == 0 and sink_k is not None:
        sink_k.copy_(k)
    if stop_after_kv:
        return x
    if sink_rotations is not None:
        if sink_k is None:
            raise ValueError("sink_rotations requires non-None sink_k buffer")
        sink_k_rms_rope_inplace(
            sink_k,
            attn.norm_k.weight,
            sink_rotations,
            cache_k,
            attn.num_heads,
            attn.norm_k.eps,
        )

    if self_attention is None:
        y = ascend_attention(q, cache_k[:, window_start:end], cache_v[:, window_start:end])
    else:
        v_4d = v.unflatten(-1, (attn.num_heads, attn.head_dim))
        y = self_attention(q, v_4d, cache_k, cache_v, start, end, window_start, sink_rotations is not None)
    y = attn.o(y.flatten(2))

    # 2. Gated self-attention residual + affine LayerNorm before cross-attention
    z, x = gate_ln_affine(
        x, y, e, modulation, 2, block.norm3.weight, block.norm3.bias, block.norm3.eps
    )

    # 3. Cross-attention over cached text K/V (cross_q stays BF16 by default)
    cross = block.cross_attn
    q_cross = rms_norm(cross.q(z), cross.norm_q.weight, cross.norm_q.eps)
    q_cross = q_cross.view(b, s, cross.num_heads, cross.head_dim)
    if cross_attention is None:
        y = ascend_attention(q_cross, cross_k, cross_v)
    else:
        y = cross_attention(q_cross, cross_k, cross_v)
    y = cross.o(y.flatten(2))

    # 4. Cross-attention residual + pre-FFN LN modulation (+ fused DynamicQuant when ffn[0] is W8A8!)
    if len(block.ffn) >= 1 and isinstance(block.ffn[0], AscendW8A8Linear):
        qx_ffn, xs_ffn, x = ln_modulate_quant(x, e, modulation, block.norm2.eps, 3, 4, residual=y)
        ffn_out = block.ffn((qx_ffn, xs_ffn, (b, s)))
    else:
        z, x = ln_modulate(x, e, modulation, block.norm2.eps, 3, 4, residual=y)
        ffn_out = block.ffn(z)

    # 5. FFN gated residual
    return gate_residual(x, ffn_out, e, modulation, 5)


def run_block_stack(
    blocks,
    layers: List[LayerBuffers],
    plan: KVPlan,
    x: torch.Tensor,
    e: torch.Tensor,
    rotations: torch.Tensor,
    block_fn: Callable = ascend_fused_block,
    kv_only: bool = False,
    sink_rotations: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute all DiT blocks sequentially (reusing unpacked RoPE cos/sin once per stack call)."""
    last = len(blocks) - 1
    with rope_unpack_scope():
        for index, (block, layer) in enumerate(zip(blocks, layers)):
            x = block_fn(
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
                stop_after_kv=kv_only and index == last,
                sink_k=layer.sink_k,
                sink_rotations=sink_rotations,
            )
    return x


def _device_graph_backend(device: torch.device):
    """Return `(mod, graph_cls)` for static graph capture on NPU or CUDA, else `None`."""
    if _is_npu_device(device) and hasattr(torch, "npu") and hasattr(torch.npu, "NPUGraph"):
        return torch.npu, torch.npu.NPUGraph
    if device.type == "cuda" and hasattr(torch.cuda, "CUDAGraph"):
        return torch.cuda, torch.cuda.CUDAGraph
    return None


def _enter_graph_context(dev_mod, graph, *, pool=None, stream=None):
    """Construct `torch.npu.graph` / `torch.cuda.graph` context manager cleanly across versions."""
    kwargs: Dict[str, Any] = {}
    if pool is not None:
        kwargs["pool"] = pool
    if stream is not None:
        kwargs["stream"] = stream
    return dev_mod.graph(graph, **kwargs)


class AscendBlockStackGraphs:
    """Static `NPUGraph` capture-on-first-use cache for the entire 30-block DiT stack.

    By default (`full_window_only=True`), runs eagerly while the 21-frame KV window is filling
    and captures ONLY the 2 steady-state full-window graphs (`kv_only=False` denoise + `kv_only=True`
    clean pass) once `plan.end == cache_k.shape[1]`. Automatically degrades to eager execution on
    CPU or when `enable_graph=False`.
    """

    def __init__(
        self,
        blocks,
        block_fn: Callable = ascend_fused_block,
        *,
        enable_graph: bool = True,
        compact: bool = True,
        full_window_only: bool = True,
    ):
        self.blocks = blocks
        self.block_fn = block_fn
        self.enable_graph = bool(enable_graph)
        self.compact = bool(compact)
        self.full_window_only = bool(full_window_only)
        self._pool = None
        self._stream = None
        self._entries: Dict[tuple, _GraphEntry] = {}
        self._bound: Tuple[torch.Tensor, ...] = ()
        self._bound_device: Optional[torch.device] = None
        self.captures: int = 0
        self.replays: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        if self._entries and self._bound_device is not None:
            backend = _device_graph_backend(self._bound_device)
            if backend is not None:
                backend[0].synchronize(self._bound_device)
        for entry in self._entries.values():
            reset_fn = getattr(entry.graph, "reset", None)
            if callable(reset_fn):
                reset_fn()
        self._entries.clear()
        self._bound = ()
        self._bound_device = None
        self._pool = None
        self._stream = None

    def run(
        self,
        layers: List[LayerBuffers],
        plan: KVPlan,
        x: torch.Tensor,
        e: torch.Tensor,
        rotations: torch.Tensor,
        *,
        kv_only: bool = False,
        sink_rotations: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run all DiT blocks via static `NPUGraph` replay (or eager fallback on CPU / ramp-up).

        Note: On graph replay, the returned tensor is the graph's persistent static output buffer,
        which is overwritten on the next replay of the same key (consume before next `.run()`).
        """
        backend = _device_graph_backend(x.device) if self.enable_graph else None
        if backend is not None and is_npu_graph_allocator_poisoned():
            warnings.warn(
                "Skipping AscendBlockStackGraphs capture because NPUCachingAllocator is poisoned; running eager.",
                RuntimeWarning,
                stacklevel=2,
            )
            backend = None
        capacity = int(layers[0].cache_k.shape[1]) if layers else 0
        if backend is None or (self.full_window_only and capacity > 0 and plan.end != capacity):
            return run_block_stack(
                self.blocks,
                layers,
                plan,
                x.contiguous(),
                e,
                rotations,
                self.block_fn,
                kv_only,
                sink_rotations,
            )

        buffers = tuple(tensor for layer in layers for tensor in layer)
        if len(buffers) != len(self._bound) or any(a is not b for a, b in zip(buffers, self._bound)):
            self.clear()
            self._bound = buffers
            self._bound_device = x.device

        key = (
            plan,
            bool(kv_only),
            sink_rotations is not None,
            tuple(x.shape),
            x.dtype,
            tuple(e.shape),
            e.dtype,
            tuple(rotations.shape),
            rotations.dtype,
            None if sink_rotations is None else (tuple(sink_rotations.shape), sink_rotations.dtype),
        )
        entry = self._entries.get(key)
        if entry is None:
            captured = self._capture(
                backend, layers, plan, x, e, rotations, kv_only, sink_rotations
            )
            if captured is None:
                return run_block_stack(
                    self.blocks,
                    layers,
                    plan,
                    x.contiguous(),
                    e,
                    rotations,
                    self.block_fn,
                    kv_only,
                    sink_rotations,
                )
            entry = self._entries[key] = captured

        entry.x.copy_(x)
        entry.e.copy_(e)
        entry.rotations.copy_(rotations)
        if sink_rotations is not None and entry.sink_rotations is not None:
            entry.sink_rotations.copy_(sink_rotations)
        entry.graph.replay()
        self.replays += 1
        return entry.output

    def _capture(
        self,
        backend,
        layers: List[LayerBuffers],
        plan: KVPlan,
        x: torch.Tensor,
        e: torch.Tensor,
        rotations: torch.Tensor,
        kv_only: bool,
        sink_rotations: Optional[torch.Tensor],
    ) -> Optional[_GraphEntry]:
        dev_mod, graph_cls = backend
        static_x = x.clone(memory_format=torch.contiguous_format)
        static_e = e.clone(memory_format=torch.contiguous_format)
        static_rot = rotations.clone(memory_format=torch.contiguous_format)
        static_sink = (
            None if sink_rotations is None else sink_rotations.clone(memory_format=torch.contiguous_format)
        )

        if not self.compact:
            stream = dev_mod.Stream(device=x.device)
        else:
            if self._stream is None:
                self._stream = dev_mod.Stream(device=x.device)
            stream = self._stream

        current_stream = dev_mod.current_stream(x.device)
        stream.wait_stream(current_stream)
        # Warm up eagerly on the capture stream so Triton JIT, CANN operator workspace setup,
        # and W8A8/FIA numeric probes complete strictly outside graph capture.
        with dev_mod.stream(stream):
            run_block_stack(
                self.blocks,
                layers,
                plan,
                static_x,
                static_e,
                static_rot,
                self.block_fn,
                kv_only,
                static_sink,
            )
        if hasattr(stream, "synchronize"):
            stream.synchronize()
        current_stream.wait_stream(stream)
        dev_mod.synchronize(x.device)

        if is_npu_graph_allocator_poisoned():
            warnings.warn(
                "Aborting AscendBlockStackGraphs capture because NPUCachingAllocator became poisoned during warmup.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None

        if self.compact and self._pool is None and hasattr(dev_mod, "graph_pool_handle"):
            self._pool = dev_mod.graph_pool_handle()

        graph = graph_cls()
        in_capture = False
        try:
            with dev_mod.stream(stream):
                in_capture = True
                with _enter_graph_context(dev_mod, graph, pool=self._pool, stream=stream):
                    output = run_block_stack(
                        self.blocks,
                        layers,
                        plan,
                        static_x,
                        static_e,
                        static_rot,
                        self.block_fn,
                        kv_only,
                        static_sink,
                    )
                in_capture = False
            if hasattr(stream, "synchronize"):
                stream.synchronize()
            current_stream.wait_stream(stream)
            self.captures += 1
            return _GraphEntry(graph, static_x, static_e, static_rot, static_sink, output)
        except Exception as exc:
            _cleanup_failed_npu_capture(x.device, graph, stream, in_capture, exc, reset_graph=True)
            warnings.warn(
                f"AscendBlockStackGraphs capture failed ({exc!r}); degrading cleanly to eager execution.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None


class AscendStatefulGraph:
    """Static `NPUGraph` wrapper around a stateful `(value, memory_dict) -> output` step (e.g. TAEHV).

    Captures AND replays on the same dedicated stream (`self._stream`) with explicit
    `wait_stream` handshakes to the caller stream, eliminating cross-stream races even when
    invoked from a side upload/encode stream or default stream.
    """

    def __init__(self, fn: Callable, example: torch.Tensor, memory: Dict[int, torch.Tensor]):
        self.fn = fn
        self.device = example.device
        self.memory = {i: v.clone() for i, v in memory.items()}
        self.input = torch.empty_like(example)
        self.input.copy_(example)
        self.replays = 0

        backend = _device_graph_backend(self.device)
        self._dev_mod = None
        self._stream = None
        self.graph = None
        self.output: Optional[torch.Tensor] = None
        if backend is None:
            return
        if is_npu_graph_allocator_poisoned():
            warnings.warn(
                "Skipping AscendStatefulGraph capture because NPUCachingAllocator is poisoned; running eager.",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        dev_mod, graph_cls = backend
        self._dev_mod = dev_mod
        saved = {i: v.clone() for i, v in self.memory.items()}
        side = dev_mod.Stream(device=self.device)
        self._stream = side
        current = dev_mod.current_stream(self.device)
        side.wait_stream(current)
        in_capture = False
        try:
            with dev_mod.stream(side):
                for _ in range(3):
                    fn(self.input, self.memory)
            if hasattr(side, "synchronize"):
                side.synchronize()
            current.wait_stream(side)
            dev_mod.synchronize(self.device)
            if is_npu_graph_allocator_poisoned():
                warnings.warn(
                    "Skipping AscendStatefulGraph capture (allocator poisoned during warmup); running eager.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._stream = None
                return
            self.graph = graph_cls()
            with dev_mod.stream(side):
                in_capture = True
                with _enter_graph_context(dev_mod, self.graph, stream=side):
                    self.output = fn(self.input, self.memory)
                in_capture = False
            if hasattr(side, "synchronize"):
                side.synchronize()
            current.wait_stream(side)
        except Exception as exc:
            _cleanup_failed_npu_capture(self.device, self.graph, side, in_capture, exc, reset_graph=True)
            self.graph = None
            self._stream = None
            self.output = None
            warnings.warn(
                f"AscendStatefulGraph capture failed ({exc!r}); degrading cleanly to eager execution.",
                RuntimeWarning,
                stacklevel=2,
            )
        finally:
            if hasattr(side, "synchronize"):
                try:
                    side.synchronize()
                except Exception:
                    pass
            for i, v in saved.items():
                self.memory[i].copy_(v)

    def reset(self) -> None:
        if self.graph is not None:
            if self._dev_mod is not None:
                self._dev_mod.synchronize(self.device)
            reset_fn = getattr(self.graph, "reset", None)
            if callable(reset_fn):
                reset_fn()
        self.graph = None
        self._stream = None
        self.output = None

    def __call__(self, value: torch.Tensor, memory: Dict[int, torch.Tensor]) -> torch.Tensor:
        if (
            value.shape != self.input.shape
            or value.dtype != self.input.dtype
            or value.device != self.input.device
        ):
            raise ValueError(
                f"VAE graph signature changed: expected {tuple(self.input.shape)} {self.input.dtype} "
                f"on {self.input.device}, got {tuple(value.shape)} {value.dtype} on {value.device}"
            )
        if self.graph is None or self._dev_mod is None or self._stream is None:
            return self.fn(value, memory)

        dev_mod = self._dev_mod
        stream = self._stream
        caller = dev_mod.current_stream(self.device)
        stream.wait_stream(caller)
        with dev_mod.stream(stream):
            for i, persistent in self.memory.items():
                if memory[i] is not persistent:
                    if memory[i].device.type != "cpu" and hasattr(memory[i], "record_stream"):
                        memory[i].record_stream(stream)
                    persistent.copy_(memory[i])
                    memory[i] = persistent
            if value.device.type != "cpu" and hasattr(value, "record_stream"):
                value.record_stream(stream)
            self.input.copy_(value)
            self.graph.replay()
            assert self.output is not None
            out = self.output.clone()
        caller.wait_stream(stream)
        if out.device.type != "cpu" and hasattr(out, "record_stream"):
            out.record_stream(caller)
        self.replays += 1
        return out


class AscendStreamingVAEGraph(torch.nn.Module):
    """`NPUGraph` wrapper around streaming `TAEHV` (batch=1, 1-latent chunk) matching `vae_graph.py`."""

    def __init__(self, base: torch.nn.Module, *, enable_graph: bool = True):
        super().__init__()
        self.base = base
        self.enable_graph = bool(enable_graph)
        self.encoder_graph: Optional[AscendStatefulGraph] = None
        self.decoder_graph: Optional[AscendStatefulGraph] = None

    def _apply(self, fn, *args, **kwargs):
        self.reset_graphs()
        return super()._apply(fn, *args, **kwargs)

    def reset_graphs(self) -> None:
        if self.encoder_graph is not None or self.decoder_graph is not None:
            p = next(self.parameters(), None)
            if p is not None:
                backend = _device_graph_backend(p.device)
                if backend is not None:
                    backend[0].synchronize(p.device)
        if self.encoder_graph is not None:
            self.encoder_graph.reset()
        if self.decoder_graph is not None:
            self.decoder_graph.reset()
        self.encoder_graph = None
        self.decoder_graph = None

    def clear_cache(self) -> None:
        self.base.clear_cache()

    def prime(self) -> None:
        if hasattr(self.base, "prime"):
            self.base.prime()

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            base = self._modules.get("base")
            if base is not None and hasattr(base, name):
                return getattr(base, name)
            raise

    def encode(self, *args, **kwargs):
        return self.base.encode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.base.decode(*args, **kwargs)

    @torch.no_grad()
    def encode_stream(self, pixels: torch.Tensor):
        if (not self.enable_graph) or (_device_graph_backend(pixels.device) is None):
            return self.base.encode_stream(pixels)
        if pixels.ndim != 5 or pixels.shape[0] != 1 or pixels.shape[1] != 3 or pixels.shape[2] != 4:
            return self.base.encode_stream(pixels)
        if not getattr(self.base, "_streaming_encode_memory", None):
            return self.base.encode_stream(pixels)

        memory = self.base._streaming_encode_memory
        if self.encoder_graph is None:

            def _encode_step(value: torch.Tensor, persistent: Dict[int, torch.Tensor]) -> torch.Tensor:
                work = dict(persistent)
                video = value.permute(0, 2, 1, 3, 4).add(1).mul(0.5)
                out = self.base._encode_parallel_chunk(video, work).permute(0, 2, 1, 3, 4).contiguous()
                for idx, tensor in persistent.items():
                    tensor.copy_(work[idx])
                return out

            self.encoder_graph = AscendStatefulGraph(_encode_step, pixels, memory)
        latent = self.encoder_graph(pixels, memory)
        self.base._streaming_encode_frames += int(pixels.shape[2])
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

    @torch.no_grad()
    def decode_stream(self, latent: torch.Tensor):
        if (not self.enable_graph) or (_device_graph_backend(latent.device) is None):
            return self.base.decode_stream(latent)
        if latent.ndim != 5 or latent.shape[:3] != (1, 48, 1):
            return self.base.decode_stream(latent)
        state = getattr(self.base, "_streaming_decoder", None)
        frames_to_trim = int(getattr(getattr(self.base, "core", None), "frames_to_trim", 3))
        if state is None or state.decoder_work_queue or state.n_frames_decoded < frames_to_trim:
            return self.base.decode_stream(latent)

        memory = {i: v for i, v in enumerate(state.decoder_memory) if isinstance(v, torch.Tensor)}
        if not memory:
            return self.base.decode_stream(latent)
        if self.decoder_graph is None:
            core = self.base.core
            import inspect

            taehv_mod = inspect.getmodule(type(state))
            t_work_item = getattr(taehv_mod, "TWorkItem", None) if taehv_mod is not None else None
            step_fn = (
                getattr(taehv_mod, "apply_model_with_memblocks_sequential_single_step", None)
                if taehv_mod is not None
                else None
            )
            if t_work_item is None or step_fn is None:
                return self.base.decode_stream(latent)

            def _decode_step(value: torch.Tensor, persistent: Dict[int, torch.Tensor]) -> torch.Tensor:
                work_mem = [persistent.get(i) for i in range(len(core.decoder))]
                queue = [t_work_item(value[:, :, 0], 0)]
                frames = []
                while queue:
                    frame = step_fn(core.decoder, work_mem, queue)
                    if frame is not None:
                        frames.append(core.postprocess_output_frames(frame))
                for idx, tensor in persistent.items():
                    tensor.copy_(work_mem[idx])
                return torch.cat(frames, dim=1).mul(2).sub(1).permute(0, 2, 1, 3, 4).contiguous()

            self.decoder_graph = AscendStatefulGraph(_decode_step, latent, memory)

        pixels = self.decoder_graph(latent, memory)
        for idx, value in memory.items():
            state.decoder_memory[idx] = value
        t_upscale = int(getattr(getattr(self.base, "core", None), "t_upscale", 4))
        state.n_frames_decoded += t_upscale
        return SimpleNamespace(sample=pixels)


__all__ = [
    "get_fia_mode",
    "get_fia_inner_precise",
    "get_attn_benchmark_summary",
    "ascend_attention",
    "KVPlan",
    "LayerBuffers",
    "ascend_fused_block",
    "run_block_stack",
    "AscendBlockStackGraphs",
    "AscendStatefulGraph",
    "AscendStreamingVAEGraph",
]
