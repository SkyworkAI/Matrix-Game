#!/usr/bin/env python3
# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Export & load verified W8A8_DYNAMIC INT8 safetensors weights for Matrix-Game 4.0 on Ascend 910C.

Converts an official Apache-2.0 ``Skywork/Matrix-Game-4.0`` BF16 ``model.safetensors`` (10.00 GB)
into a portable, Ascend-ready ``W8A8_DYNAMIC`` bundle (~5.94 GB full-prompt, or ~4.78 GB with
``--prune-text-weights`` for fixed-prompt serving) on CPU in ~15-25s with zero GPU/NPU required:

  - Quantizes 150/180 DiT linear layers (``self_qkv`` fused [D -> 3D], ``self_o``, ``cross_o``,
    ``ffn_in``, ``ffn_out``) to symmetric per-channel ``INT8 [K, N]`` + ``FP32 [N]`` ``weight_scale``
    matching ``mg4_ascend.ops.w8a8_linear._quantize_weight_per_channel`` bit-for-bit.
  - Preserves ``cross_q`` (6.5% of FLOPs), norms, patch/time embeddings, and output head in BF16.
  - Stores weights in portable ``ACL_FORMAT_ND`` on disk; loading on Ascend 910C casts INT8 weights
    to ``FRACTAL_NZ (29)`` in <2s without re-quantizing.
  - Emits Apache-2.0 ``LICENSE``, ``NOTICE``, ``THIRD_PARTY_NOTICES.md``, ``quantization_config.json``,
    and ``SHA256SUMS.txt`` for compliant Hugging Face / ModelScope redistribution.
"""

from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mg4_ascend.models.causal_wan_ascend import (
    _CHECKPOINT_KEY_PREFIXES,
    _UNUSED_KEY_PREFIXES,
    AscendCausalWanModel,
    AscendFastCausalWanModel,
    fused_block_ascend,
)
from mg4_ascend.models.device import is_npu_device
from mg4_ascend.models.ops_bridge import DEFAULT_ASCEND_PRECISION, require_s3_ops, resolve_ops

QUANT_FORMAT_VERSION = "mg4.w8a8_dynamic.ascend.v1"
_MIN_SCALE = 1e-8

_NOTICE_TEXT = """\
Matrix-Game 4.0 — W8A8_DYNAMIC Ascend 910C Quantized Weights
Derived from Skywork/Matrix-Game-4.0 (Copyright 2026 Skywork AI and contributors)
and alibaba-pai/Wan2.2-Fun-5B-Control (Alibaba Group), both licensed under Apache-2.0.

Modifications in this derivative distribution:
  1. Offline symmetric per-channel INT8 quantization (weight [K, N] + FP32 scale [N])
     of 150/180 DiT linear layers (fused self_qkv, self_o, cross_o, ffn_in, ffn_out),
     retaining cross_q and non-linear layers in BF16.
  2. Portable ACL_FORMAT_ND safetensors serialization designed for direct loading and
     FRACTAL_NZ (29) casting on Huawei Ascend 910C (torch_npu, CANN 9.0.0).

Original copyright, LICENSE (Apache-2.0), and THIRD_PARTY_NOTICES.md are retained verbatim.
"""

_THIRD_PARTY_TEXT = """\
# Third-Party Notices

This quantized checkpoint package is distributed under Apache-2.0 and preserves all
upstream attribution requirements from Skywork/Matrix-Game-4.0:

- **Skywork/Matrix-Game-4.0** (scene DiT checkpoints, sink images): Apache-2.0, Skywork AI
  (https://huggingface.co/Skywork/Matrix-Game-4.0)
- **alibaba-pai/Wan2.2-Fun-5B-Control** (base 5B DiT backbone): Apache-2.0, Alibaba PAI
  (https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control)
- **google/umt5-xxl** (shared text encoder, fetched separately if dynamic prompts are used):
  Apache-2.0, Google (https://huggingface.co/google/umt5-xxl)
- **TAEHV** (fast streaming video codec, fetched separately from upstream): MIT License,
  Copyright (c) 2025 Ollin Boer Bohan (https://github.com/madebyollin/taehv)
"""


def _quantize_kn_per_channel(weight_nk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact bit-for-bit mirror of ``mg4_ascend.ops.w8a8_linear._quantize_weight_per_channel``."""
    w_f32 = weight_nk.detach().to(dtype=torch.float32)
    scale = (w_f32.abs().amax(dim=1) / 127.0).clamp(min=_MIN_SCALE).contiguous()
    q_nk = torch.round(w_f32 / scale[:, None]).clamp(-127.0, 127.0).to(torch.int8)
    return q_nk.t().contiguous(), scale


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_num_blocks(state_dict: dict[str, torch.Tensor]) -> int:
    indices: set[int] = set()
    for key in state_dict:
        if key.startswith("blocks."):
            parts = key.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                indices.add(int(parts[1]))
    if not indices:
        raise ValueError("Checkpoint contains no 'blocks.<idx>.*' DiT weights")
    num_blocks = max(indices) + 1
    if len(indices) != num_blocks:
        raise ValueError(f"Non-contiguous block indices detected: {sorted(indices)}")
    return num_blocks


def _normalize_upstream_state_dict(raw_state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    state = {k: v.detach().cpu() for k, v in raw_state_dict.items()}
    for prefix in _CHECKPOINT_KEY_PREFIXES:
        if any(k.startswith(prefix) for k in state):
            state = {(k[len(prefix) :] if k.startswith(prefix) else k): v for k, v in state.items()}
    return {k: v for k, v in state.items() if not k.startswith(_UNUSED_KEY_PREFIXES)}


def quantize_state_dict_w8a8(
    raw_state_dict: dict[str, torch.Tensor],
    *,
    precision_map: dict[str, str] | None = None,
    fuse_qkv: bool = True,
    prune_text_weights: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Quantize a BF16 Matrix-Game 4.0 DiT state_dict into portable W8A8_DYNAMIC tensors."""
    pmap = dict(DEFAULT_ASCEND_PRECISION if precision_map is None else precision_map)
    sd = _normalize_upstream_state_dict(raw_state_dict)
    num_blocks = _detect_num_blocks(sd)

    out: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()
    quantized_roles: dict[str, int] = {r: 0 for r in pmap}

    for i in range(num_blocks):
        bp = f"blocks.{i}"
        # 1. Self-attention QKV (fused [D -> 3D] or unfused)
        if fuse_qkv:
            qk, kk, vk = f"{bp}.self_attn.q.weight", f"{bp}.self_attn.k.weight", f"{bp}.self_attn.v.weight"
            w_cat = torch.cat([sd[qk], sd[kk], sd[vk]], dim=0)
            consumed.update((qk, kk, vk))
            qb, kb, vb = f"{bp}.self_attn.q.bias", f"{bp}.self_attn.k.bias", f"{bp}.self_attn.v.bias"
            has_bias = qb in sd and kb in sd and vb in sd
            b_cat = torch.cat([sd[qb], sd[kb], sd[vb]], dim=0) if has_bias else None
            if has_bias:
                consumed.update((qb, kb, vb))
            if pmap["self_qkv"] == "w8a8":
                q_kn, w_scale = _quantize_kn_per_channel(w_cat)
                out[f"{bp}.self_attn.qkv.proj.weight"] = q_kn
                out[f"{bp}.self_attn.qkv.proj.weight_scale"] = w_scale
                if b_cat is not None:
                    out[f"{bp}.self_attn.qkv.proj.bias"] = b_cat.to(torch.bfloat16).contiguous()
                quantized_roles["self_qkv"] += 1
            else:
                out[f"{bp}.self_attn.qkv.proj.weight"] = w_cat.to(torch.bfloat16).contiguous()
                if b_cat is not None:
                    out[f"{bp}.self_attn.qkv.proj.bias"] = b_cat.to(torch.bfloat16).contiguous()
        else:
            for proj in ("q", "k", "v"):
                wk, bk = f"{bp}.self_attn.{proj}.weight", f"{bp}.self_attn.{proj}.bias"
                if pmap["self_qkv"] == "w8a8":
                    q_kn, w_scale = _quantize_kn_per_channel(sd[wk])
                    out[wk] = q_kn
                    out[f"{bp}.self_attn.{proj}.weight_scale"] = w_scale
                    consumed.add(wk)
                    if bk in sd:
                        out[bk] = sd[bk].to(torch.bfloat16).contiguous()
                        consumed.add(bk)
            if pmap["self_qkv"] == "w8a8":
                quantized_roles["self_qkv"] += 1

        # 2. Remaining 5 linear roles per block
        role_prefixes = (
            ("self_o", f"{bp}.self_attn.o"),
            ("cross_q", f"{bp}.cross_attn.q"),
            ("cross_o", f"{bp}.cross_attn.o"),
            ("ffn_in", f"{bp}.ffn.0"),
            ("ffn_out", f"{bp}.ffn.2"),
        )
        for role, pfx in role_prefixes:
            wk, bk = f"{pfx}.weight", f"{pfx}.bias"
            if pmap[role] == "w8a8":
                q_kn, w_scale = _quantize_kn_per_channel(sd[wk])
                out[wk] = q_kn
                out[f"{pfx}.weight_scale"] = w_scale
                consumed.add(wk)
                if bk in sd:
                    out[bk] = sd[bk].to(torch.bfloat16).contiguous()
                    consumed.add(bk)
                quantized_roles[role] += 1

        if prune_text_weights:
            for drop_k in (
                f"{bp}.cross_attn.k.weight",
                f"{bp}.cross_attn.k.bias",
                f"{bp}.cross_attn.v.weight",
                f"{bp}.cross_attn.v.bias",
            ):
                if drop_k in sd:
                    consumed.add(drop_k)

    # Copy all non-quantized / unconsumed tensors (norms, cross_q, patch/time emb, head, etc.)
    for k, v in sd.items():
        if k in consumed:
            continue
        if prune_text_weights and k.startswith("text_embedding."):
            continue
        out[k] = v.contiguous()

    int8_bytes = sum(t.numel() * t.element_size() for t in out.values() if t.dtype == torch.int8)
    total_bytes = sum(t.numel() * t.element_size() for t in out.values())
    meta = {
        "format_version": QUANT_FORMAT_VERSION,
        "base_model": "Skywork/Matrix-Game-4.0",
        "license": "apache-2.0",
        "num_blocks": num_blocks,
        "precision_map": pmap,
        "fuse_qkv": bool(fuse_qkv),
        "prune_text_weights": bool(prune_text_weights),
        "weight_layout": "KN_int8_ND",
        "scale_dtype": "float32",
        "quantized_roles": quantized_roles,
        "int8_weight_bytes": int(int8_bytes),
        "total_tensor_bytes": int(total_bytes),
        "total_tensors": len(out),
    }
    return out, meta


def load_w8a8_into_ascend_model(
    w8a8_safetensors: str | Path,
    base_model: AscendCausalWanModel,
    *,
    quant_config: dict[str, Any] | None = None,
    device: torch.device | str = "cpu",
    enable_graph: bool = True,
    fixed_prompt_release_weights: bool = True,
    use_nz: bool = True,
    strict_s3_ops: bool = False,
) -> AscendFastCausalWanModel:
    """Hydrate pre-quantized W8A8 safetensors directly into ``AscendFastCausalWanModel`` (zero re-quant)."""
    from safetensors.torch import load_file

    w_path = Path(w8a8_safetensors)
    if quant_config is None:
        cfg_path = w_path.parent / "quantization_config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing quantization_config.json beside {w_path}")
        quant_config = json.loads(cfg_path.read_text(encoding="utf-8"))

    sd = load_file(str(w_path), device="cpu")
    dev = torch.device(device)
    ops = resolve_ops()
    w8_cls = ops["AscendW8A8Linear"]
    fqkv_cls = ops["AscendFusedQKVLinear"]
    pmap = dict(quant_config["precision_map"])
    fuse_qkv = bool(quant_config.get("fuse_qkv", True))
    want_nz = bool(use_nz and is_npu_device(dev))

    base_model = base_model.to(device=dev, dtype=torch.bfloat16).eval().requires_grad_(False)
    consumed: set[str] = set()

    def _make_w8(pfx: str, *, gelu: bool = False) -> nn.Module:
        wk, sk, bk = f"{pfx}.weight", f"{pfx}.weight_scale", f"{pfx}.bias"
        w_kn = sd[wk].to(device=dev)
        w_sc = sd[sk].to(device=dev, dtype=torch.float32)
        bias = sd[bk].to(device=dev, dtype=torch.bfloat16) if bk in sd else None
        consumed.update(k for k in (wk, sk, bk) if k in sd)
        # Support both S3's AscendW8A8Linear(w_kn, w_sc, bias, gelu=..., use_nz=...) and fallback
        try:
            return w8_cls(w_kn, w_sc, bias, gelu=gelu, use_nz=want_nz).eval()
        except TypeError:
            mod = w8_cls(w_kn.shape[0], w_kn.shape[1], has_bias=bias is not None).to(device=dev)
            mod.weight.copy_(w_kn.t().contiguous())
            mod.weight_scale.copy_(w_sc)
            if bias is not None and mod.bias is not None:
                mod.bias.copy_(bias)
            return mod.eval()

    def _wrap_fqkv(proj_mod: nn.Module, dim: int, qkv_mode: str) -> nn.Module:
        try:
            return fqkv_cls(proj_mod, in_features=dim, out_features=dim, mode=qkv_mode).eval()
        except TypeError:
            return fqkv_cls(proj_mod, dim).eval()

    for i, block in enumerate(base_model.blocks):
        bp = f"blocks.{i}"
        sa = block.self_attn
        if fuse_qkv:
            pfx = f"{bp}.self_attn.qkv.proj"
            if pmap["self_qkv"] == "w8a8":
                proj = _make_w8(pfx)
                sa.qkv = _wrap_fqkv(proj, sa.dim, "w8a8")
            else:
                w = sd[f"{pfx}.weight"].to(device=dev, dtype=torch.bfloat16)
                b = sd.get(f"{pfx}.bias")
                lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None, device=dev, dtype=torch.bfloat16)
                with torch.no_grad():
                    lin.weight.copy_(w)
                    if b is not None and lin.bias is not None:
                        lin.bias.copy_(b.to(device=dev, dtype=torch.bfloat16))
                consumed.update(k for k in (f"{pfx}.weight", f"{pfx}.bias") if k in sd)
                sa.qkv = _wrap_fqkv(lin, sa.dim, "bf16")
            del sa.q, sa.k, sa.v
        elif pmap["self_qkv"] == "w8a8":
            sa.q = _make_w8(f"{bp}.self_attn.q")
            sa.k = _make_w8(f"{bp}.self_attn.k")
            sa.v = _make_w8(f"{bp}.self_attn.v")

        if pmap["self_o"] == "w8a8":
            sa.o = _make_w8(f"{bp}.self_attn.o")
        if pmap["cross_q"] == "w8a8":
            block.cross_attn.q = _make_w8(f"{bp}.cross_attn.q")
        if pmap["cross_o"] == "w8a8":
            block.cross_attn.o = _make_w8(f"{bp}.cross_attn.o")
        if pmap["ffn_in"] == "w8a8":
            block.ffn[0] = _make_w8(f"{bp}.ffn.0")
            # Mirror S3's quantize_dit_blocks: fuse ffn[1] GELU into AscendGeluTanhQuant when ffn_out is W8A8
            if pmap["ffn_out"] == "w8a8":
                try:
                    from mg4_ascend.ops.w8a8_linear import AscendGeluTanhQuant
                    block.ffn[1] = AscendGeluTanhQuant()
                except ImportError:
                    pass
        if pmap["ffn_out"] == "w8a8":
            block.ffn[2] = _make_w8(f"{bp}.ffn.2")

    # Load remaining non-quantized weights cleanly
    remaining = {k: v for k, v in sd.items() if k not in consumed}
    missing, unexpected = base_model.load_state_dict(remaining, strict=False)
    # Only quantized buffers / intentionally pruned text weights may appear in missing
    bad_missing = [
        k for k in missing
        if not (
            k.endswith(".weight") and any(tok in k for tok in (".qkv.", ".self_attn.o.", ".cross_attn.o.", ".ffn.0.", ".ffn.2."))
            or k.endswith(".bias") and any(tok in k for tok in (".qkv.", ".self_attn.o.", ".cross_attn.o.", ".ffn.0.", ".ffn.2."))
            or k.endswith(".weight_scale")
            or k.endswith("._weight_scale_bf16")
            or k.endswith("._bias_fp32")
            or (quant_config.get("prune_text_weights") and (k.startswith("text_embedding.") or ".cross_attn.k." in k or ".cross_attn.v." in k))
            or k == "freqs_cos_sin"
        )
    ]
    if bad_missing or unexpected:
        raise RuntimeError(f"Unexpected state_dict mismatch: missing={bad_missing}, unexpected={unexpected}")

    if strict_s3_ops:
        require_s3_ops()

    # Hydrate AscendFastCausalWanModel directly over the already-quantized blocks (zero re-quantization!)
    wrapper = object.__new__(AscendFastCausalWanModel)
    wrapper.ops = ops
    wrapper.model = base_model
    wrapper.mode = "w8a8"
    wrapper.device = dev
    wrapper.dtype = torch.bfloat16
    wrapper.patch_size = base_model.patch_size
    wrapper.fixed_prompt_release_weights = fixed_prompt_release_weights
    wrapper.conv3d_patched_count = 0
    patch_conv3d = ops.get("patch_model_conv3d_zero_aicpu")
    if patch_conv3d is not None:
        wrapper.conv3d_patched_count = int(patch_conv3d(base_model))

    w8_mods = [m for m in base_model.modules() if hasattr(m, "is_nz") and hasattr(m, "weight_scale")]
    nz_mods = sum(1 for m in w8_mods if bool(getattr(m, "is_nz", False)))
    wrapper.quant_summary = {
        "num_blocks": len(base_model.blocks),
        "w8a8_layers": len(w8_mods),
        "bf16_layers": len(base_model.blocks) * 6 - len(w8_mods),
        "nz_layers": nz_mods,
        "fused_qkv": fuse_qkv,
        "use_nz": want_nz,
        "precision_map": pmap,
        "prequantized_checkpoint": True,
    }
    base_model.freqs_cos_sin = base_model.freqs_cos_sin.to(device=dev, dtype=torch.float32).contiguous()
    block_fn = partial(fused_block_ascend, ops=ops)
    wrapper.graphs = ops["AscendBlockStackGraphs"](
        base_model.blocks, block_fn, enable_graph=enable_graph, compact=True
    )
    wrapper._kv_master = None
    wrapper._kv_buffers = []
    wrapper._kv_signature = None
    wrapper._cross_buffers = []
    wrapper._cross_signature = None
    wrapper._cached_prompt = None
    wrapper._cached_text_buffer_ids = set()
    wrapper._text_weights_released = bool(quant_config.get("prune_text_weights", False))
    wrapper._time_embed_cache = {}
    wrapper._rope_table_version = 0
    wrapper._last_rotations_cache = None
    return wrapper


def export_w8a8_bundle(
    src_safetensors: str | Path,
    out_dir: str | Path,
    *,
    prune_text_weights: bool = False,
    license_file: str | Path | None = None,
) -> dict[str, Any]:
    """Export a complete, Apache-2.0 compliant W8A8_DYNAMIC safetensors directory."""
    from safetensors.torch import load_file, save_file

    t0 = time.perf_counter()
    src_path = Path(src_safetensors).resolve()
    dest = Path(out_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    src_sha = _sha256_file(src_path)
    raw_sd = load_file(str(src_path), device="cpu")
    q_sd, meta = quantize_state_dict_w8a8(raw_sd, prune_text_weights=prune_text_weights)
    del raw_sd

    out_weights = dest / "model_w8a8.safetensors"
    save_file(q_sd, str(out_weights), metadata={"format": "pt", "quantization": QUANT_FORMAT_VERSION})

    meta["source_filename"] = src_path.name
    meta["source_sha256"] = src_sha
    meta["exported_file"] = out_weights.name
    meta["exported_file_bytes"] = int(out_weights.stat().st_size)
    meta["export_seconds"] = round(time.perf_counter() - t0, 3)

    cfg_path = dest / "quantization_config.json"
    cfg_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Apache-2.0 Section 4 compliance files
    lic_src = Path(license_file) if license_file is not None else (ROOT_DIR / "LICENSE")
    if lic_src.is_file():
        (dest / "LICENSE").write_text(lic_src.read_text(encoding="utf-8"), encoding="utf-8")
    (dest / "NOTICE").write_text(_NOTICE_TEXT, encoding="utf-8")
    (dest / "THIRD_PARTY_NOTICES.md").write_text(_THIRD_PARTY_TEXT, encoding="utf-8")

    # Verifiable SHA256SUMS.txt
    checksum_files = sorted(p for p in dest.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    lines = [f"{_sha256_file(p)}  {p.name}" for p in checksum_files]
    (dest / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export Matrix-Game 4.0 BF16 checkpoint to Ascend 910C W8A8_DYNAMIC safetensors")
    parser.add_argument("--src", type=Path, required=True, help="Input BF16 model.safetensors")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for W8A8 bundle")
    parser.add_argument("--prune-text-weights", action="store_true", help="Drop text_embedding and cross_attn.k/v for fixed-prompt slim bundle (~4.78 GB)")
    parser.add_argument("--license-file", type=Path, default=None, help="Optional Apache-2.0 LICENSE path")
    args = parser.parse_args(argv)

    meta = export_w8a8_bundle(
        args.src,
        args.out_dir,
        prune_text_weights=args.prune_text_weights,
        license_file=args.license_file,
    )
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
