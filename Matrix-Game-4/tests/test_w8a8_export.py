# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline bit-exact round-trip & compliance tests for scripts/export_w8a8_safetensors.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mg4_ascend.models.causal_wan_ascend import AscendCausalWanModel, AscendFastCausalWanModel
from scripts.export_w8a8_safetensors import (
    QUANT_FORMAT_VERSION,
    export_w8a8_bundle,
    load_w8a8_into_ascend_model,
)


def _tiny_cfg() -> dict:
    return dict(
        in_dim=148,
        dim=96,
        ffn_dim=256,
        freq_dim=32,
        text_dim=64,
        out_dim=48,
        num_heads=4,
        num_layers=2,
        text_len=16,
        patch_size=(1, 2, 2),
        local_attn_size=5,
        sink_size=1,
        rope_max_positions=64,
    )


def test_w8a8_export_roundtrip_bit_exact_and_apache2_bundle(tmp_path: Path) -> None:
    """Export BF16 safetensors -> W8A8 bundle -> load back and verify 0.0 bit-exact parity vs live quantization."""
    from safetensors.torch import save_file

    torch.manual_seed(2027)
    cfg = _tiny_cfg()
    src_model = AscendCausalWanModel(**cfg).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    # Save raw BF16 weights (excluding freqs_cos_sin buffer just like upstream model.safetensors)
    raw_sd = {k: v.detach().cpu() for k, v in src_model.state_dict().items() if k != "freqs_cos_sin"}
    src_file = tmp_path / "model.safetensors"
    save_file(raw_sd, str(src_file))

    out_dir = tmp_path / "mg4_w8a8_bundle"
    meta = export_w8a8_bundle(src_file, out_dir, prune_text_weights=False)
    assert meta["format_version"] == QUANT_FORMAT_VERSION
    assert meta["quantized_roles"] == {
        "self_qkv": 2,
        "self_o": 2,
        "cross_q": 0,
        "cross_o": 2,
        "ffn_in": 2,
        "ffn_out": 2,
    }
    assert meta["exported_file_bytes"] < src_file.stat().st_size

    # Verify Apache-2.0 compliance files & SHA256SUMS.txt integrity
    for fname in ("model_w8a8.safetensors", "quantization_config.json", "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "SHA256SUMS.txt"):
        assert (out_dir / fname).is_file(), f"Missing bundle artifact: {fname}"
    sums = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(sums) >= 5
    for line in sums:
        expected_hash, name = line.split("  ", 1)
        actual_hash = hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"Checksum mismatch for {name}"
    assert "Skywork" in (out_dir / "NOTICE").read_text(encoding="utf-8")
    assert "Apache" in (out_dir / "LICENSE").read_text(encoding="utf-8")
    assert ("/" + "Users/") not in (out_dir / "quantization_config.json").read_text(encoding="utf-8")

    # Compare hydrated W8A8 model vs live-quantized model: MUST BE BIT-EXACT (0.0 diff)!
    live_base = AscendCausalWanModel(**cfg).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    live_base.load_state_dict(raw_sd, strict=False)
    tr_live = AscendFastCausalWanModel(live_base, mode="w8a8", enable_graph=False, strict_s3_ops=True)

    loaded_base = AscendCausalWanModel(**cfg).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    tr_loaded = load_w8a8_into_ascend_model(
        out_dir / "model_w8a8.safetensors",
        loaded_base,
        device="cpu",
        enable_graph=False,
        strict_s3_ops=True,
    )

    x = torch.randn(1, 48, 1, 4, 6, dtype=torch.bfloat16)
    y = torch.randn(1, 100, 1, 4, 6, dtype=torch.bfloat16)
    ctx = torch.randn(1, 16, 64, dtype=torch.bfloat16)
    t = torch.tensor([[1000.0]], dtype=torch.float32)

    kv_a = tr_live.init_kv_cache(1, 6, "cpu", torch.bfloat16)
    xc_a = tr_live.init_crossattn_cache(1, "cpu", torch.bfloat16)
    kv_b = tr_loaded.init_kv_cache(1, 6, "cpu", torch.bfloat16)
    xc_b = tr_loaded.init_crossattn_cache(1, "cpu", torch.bfloat16)

    out_live = tr_live(x, t, ctx, y, kv_a, xc_a, 0, t_scalar=1000.0)
    out_loaded = tr_loaded(x, t, ctx, y, kv_b, xc_b, 0, t_scalar=1000.0)
    assert out_live is not None and out_loaded is not None
    assert torch.equal(out_live, out_loaded), (
        f"Loaded W8A8 bundle diverged from live quantization: max_diff={(out_live - out_loaded).abs().max().item()}"
    )


def test_w8a8_export_prune_text_weights_smaller(tmp_path: Path) -> None:
    """Verify --prune-text-weights drops text_embedding + cross_attn.k/v cleanly for fixed-prompt slim bundle."""
    from safetensors.torch import load_file, save_file

    torch.manual_seed(7)
    src_model = AscendCausalWanModel(**_tiny_cfg()).to(dtype=torch.bfloat16).eval()
    raw_sd = {k: v.detach().cpu() for k, v in src_model.state_dict().items() if k != "freqs_cos_sin"}
    src_file = tmp_path / "model.safetensors"
    save_file(raw_sd, str(src_file))

    full_meta = export_w8a8_bundle(src_file, tmp_path / "full", prune_text_weights=False)
    slim_meta = export_w8a8_bundle(src_file, tmp_path / "slim", prune_text_weights=True)
    assert slim_meta["exported_file_bytes"] < full_meta["exported_file_bytes"]
    slim_sd = load_file(str(tmp_path / "slim" / "model_w8a8.safetensors"), device="cpu")
    assert not any(k.startswith("text_embedding.") for k in slim_sd)
    assert not any(".cross_attn.k." in k or ".cross_attn.v." in k for k in slim_sd)
