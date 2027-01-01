# Copyright (c) 2026 Matrix-Game-4-Ascend Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive 0-GPU offline parity, mock-NPU dispatch, BiShengHIR AST, and clean-room tests
for S3's Ascend 910C acceleration layer (`mg4_ascend/ops/`).
"""

from __future__ import annotations

import ast
import importlib.util
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mg4_ascend.models.causal_wan_ascend import AscendCausalWanModel
from mg4_ascend.ops import (
    DEFAULT_ASCEND_PRECISION,
    LINEAR_ROLES,
    AscendBF16Linear,
    AscendBlockStackGraphs,
    AscendFusedQKVLinear,
    AscendGeluTanhQuant,
    AscendStatefulGraph,
    AscendStreamingVAEGraph,
    AscendW8A8Linear,
    Conv3dToConv2dAdapter,
    KVPlan,
    LayerBuffers,
    Upsample2dZeroAiCpu,
    ascend_attention,
    ascend_fused_block,
    audit_and_patch_taehv,
    gate_ln_affine,
    gate_residual,
    gelu_tanh_quant,
    get_attn_benchmark_summary,
    get_fia_inner_precise,
    get_gelu_quant_mode,
    get_rope_backend_mode,
    get_taehv_conv_format_mode,
    is_npu_graph_allocator_poisoned,
    ln_modulate,
    ln_modulate_quant,
    lse_merge_split_kv,
    patch_model_conv3d_zero_aicpu,
    pixel_shuffle_5d_zero_aicpu,
    pixel_unshuffle_5d_zero_aicpu,
    precompute_rope_freqs_fp32,
    qk_rms_rope,
    quantize_dit_blocks,
    rms_norm,
    rope_rotations_fp32,
    rope_unpack_scope,
    run_block_stack,
    sink_k_rms_rope_inplace,
    sinusoidal_embedding_fp32,
    verify_zero_aicpu_ops,
)
from mg4_ascend.ops import fia_npu_graph as fia_mod
from mg4_ascend.ops import fused_triton_ops as fused_mod
from mg4_ascend.ops import taehv_zero_aicpu as taehv_mod
from mg4_ascend.ops import w8a8_linear as w8_mod

OPS_DIR = Path(__file__).resolve().parents[1] / "mg4_ascend" / "ops"
_UPSTREAM_ENV = os.environ.get("UPSTREAM_MG4_ROOT", "").strip()
UPSTREAM_MG4_ROOT: Path | None = Path(_UPSTREAM_ENV) if _UPSTREAM_ENV else None


def _load_upstream_rtx5090_base():
    if UPSTREAM_MG4_ROOT is None:
        pytest.skip("UPSTREAM_MG4_ROOT env var not set")
    base_path = UPSTREAM_MG4_ROOT / "matrix_game/inference/rtx5090/base_model.py"
    if not base_path.is_file():
        pytest.skip("Upstream Matrix-Game-4 reference checkout not present")
    pkg_name = "_upstream_rtx5090_pkg"
    if f"{pkg_name}.base_model" in sys.modules:
        return sys.modules[f"{pkg_name}.base_model"]

    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(base_path.parent)]
    attn_mod = types.ModuleType(f"{pkg_name}.attention")

    def _sdpa_attention(q, k, v):
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return out.transpose(1, 2).contiguous()

    attn_mod.attention = _sdpa_attention  # type: ignore[attr-defined]
    sys.modules[pkg_name] = pkg
    sys.modules[f"{pkg_name}.attention"] = attn_mod

    spec = importlib.util.spec_from_file_location(f"{pkg_name}.base_model", str(base_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"{pkg_name}.base_model"] = mod
    spec.loader.exec_module(mod)
    return mod


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())


# ----------------------------------------------------------------------------------------------
# 1. W8A8_DYNAMIC Linear, Fused QKV, Dtype Protection & Mocked torch_npu Dispatch
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize("gelu", [False, True])
def test_w8a8_linear_parity_and_zero_row(has_bias: bool, gelu: bool):
    torch.manual_seed(42)
    linear = nn.Linear(256, 384, bias=has_bias).to(torch.bfloat16).eval()
    q_lin = AscendW8A8Linear.from_linear(linear, gelu=gelu, use_nz=False)

    assert q_lin.weight.dtype == torch.int8
    assert q_lin.weight.shape == (256, 384)
    assert q_lin.weight_scale.dtype == torch.float32
    assert q_lin.weight_scale.shape == (384,)

    x = torch.randn(2, 16, 256, dtype=torch.bfloat16)
    x[0, 3].zero_()  # All-zero row edge case (must not produce NaN/Inf!)

    ref = F.linear(x, linear.weight, linear.bias)
    if gelu:
        ref = F.gelu(ref, approximate="tanh")
    out = q_lin(x)

    assert out.dtype == torch.bfloat16
    assert out.shape == ref.shape
    assert torch.isfinite(out).all()
    assert _cos_sim(out, ref) > 0.999
    rel_err = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
    assert rel_err < 0.035

    # Exact zero-row check: quantized 0 * W = 0 -> output equals bias (or gelu(bias))
    expected_zero = torch.zeros(384, dtype=torch.bfloat16)
    if has_bias:
        expected_zero = linear.bias.detach().to(torch.bfloat16)
    if gelu:
        expected_zero = F.gelu(expected_zero, approximate="tanh")
    assert torch.allclose(out[0, 3].float(), expected_zero.float(), atol=1e-2, rtol=1e-2)


def test_w8a8_linear_apply_protects_int8_and_fp32_scale():
    torch.manual_seed(7)
    lin = nn.Linear(64, 64, bias=True).to(torch.bfloat16)
    wrapper = nn.Sequential(AscendW8A8Linear.from_linear(lin, use_nz=False))

    # Parent `.to(torch.bfloat16)` / `.float()` / `.half()` MUST NEVER corrupt INT8 weight or FP32 scale!
    for dt in (torch.bfloat16, torch.float32, torch.float16):
        wrapper.to(dtype=dt)
        q_lin = wrapper[0]
        assert q_lin.weight.dtype == torch.int8
        assert q_lin.weight_scale.dtype == torch.float32
        assert q_lin.bias.dtype == torch.bfloat16
        assert q_lin._bias_fp32.dtype == torch.float32


@pytest.mark.parametrize("mode", ["w8a8", "bf16"])
def test_fused_qkv_zero_copy_views_and_parity(mode: str):
    torch.manual_seed(11)
    dim, num_heads = 128, 4
    q_lin = nn.Linear(dim, dim).to(torch.bfloat16)
    k_lin = nn.Linear(dim, dim).to(torch.bfloat16)
    v_lin = nn.Linear(dim, dim).to(torch.bfloat16)
    fused = AscendFusedQKVLinear.from_qkv(q_lin, k_lin, v_lin, mode=mode, use_nz=False)

    z = torch.randn(1, 12, dim, dtype=torch.bfloat16)
    q, k, v = fused.project(z)
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    assert q.stride(1) == 3 * dim  # Confirms zero-copy split view!

    q_ref, k_ref, v_ref = q_lin(z), k_lin(z), v_lin(z)
    tol_cos = 0.99999 if mode == "bf16" else 0.999
    assert _cos_sim(q, q_ref) > tol_cos
    assert _cos_sim(k, k_ref) > tol_cos
    assert _cos_sim(v, v_ref) > tol_cos

    # Confirm zero-copy strided q, k, v flow straight into qk_rms_rope and unflatten without error
    freqs = precompute_rope_freqs_fp32(16, dim // num_heads)
    rots = rope_rotations_fp32(freqs, 0, 1, 3, 4)
    wq = torch.ones(dim, dtype=torch.bfloat16)
    wk = torch.ones(dim, dtype=torch.bfloat16)
    cache_k_strided = torch.zeros(1, 16, num_heads, dim // num_heads, dtype=torch.bfloat16)
    cache_k_contig = torch.zeros_like(cache_k_strided)

    q_out_s = qk_rms_rope(q, k, wq, wk, rots, cache_k_strided, 2, num_heads, 1e-6)
    q_out_c = qk_rms_rope(q.contiguous(), k.contiguous(), wq, wk, rots, cache_k_contig, 2, num_heads, 1e-6)
    assert torch.equal(q_out_s, q_out_c)
    assert torch.equal(cache_k_strided, cache_k_contig)
    v_4d = v.unflatten(-1, (num_heads, dim // num_heads))
    assert v_4d.shape == (1, 12, num_heads, dim // num_heads)


def test_quantize_dit_blocks_default_and_bf16_baseline():
    torch.manual_seed(13)
    m_w8 = AscendCausalWanModel(
        in_dim=32, dim=64, ffn_dim=128, freq_dim=32, text_dim=64, out_dim=16, num_heads=4, num_layers=2
    ).to(torch.bfloat16).eval()
    summary = quantize_dit_blocks(m_w8, precision_map=None, fuse_qkv=True, use_nz=False)
    assert summary["num_blocks"] == 2
    assert summary["w8a8_layers"] == 10  # 5/6 roles * 2 blocks
    assert summary["bf16_layers"] == 2  # cross_q * 2 blocks
    assert summary["precision_map"] == DEFAULT_ASCEND_PRECISION
    for blk in m_w8.blocks:
        assert isinstance(blk.self_attn.qkv, AscendFusedQKVLinear)
        assert isinstance(blk.self_attn.qkv.proj, AscendW8A8Linear)
        assert isinstance(blk.self_attn.o, AscendW8A8Linear)
        assert isinstance(blk.cross_attn.q, AscendBF16Linear)  # Outlier-safe BF16!
        assert isinstance(blk.cross_attn.o, AscendW8A8Linear)
        # Run-2: ffn[1] fuses Gelu(approximate="tanh") + DynamicQuant into ffn[2] W8A8!
        assert isinstance(blk.ffn[0], AscendW8A8Linear) and blk.ffn[0].gelu is False
        assert isinstance(blk.ffn[1], AscendGeluTanhQuant)
        assert isinstance(blk.ffn[2], AscendW8A8Linear)

    # Verify fused FFN (AscendW8A8Linear -> AscendGeluTanhQuant -> AscendW8A8Linear) accuracy!
    z_ffn = torch.randn(1, 12, 64, dtype=torch.bfloat16)
    y_ffn = m_w8.blocks[0].ffn(z_ffn)
    assert y_ffn.shape == z_ffn.shape and y_ffn.dtype == torch.bfloat16 and torch.isfinite(y_ffn).all()

    # Full BF16 apples-to-apples baseline (unfused QKV; ffn[1] stays folded into ffn[0] + Identity)
    m_bf16 = AscendCausalWanModel(
        in_dim=32, dim=64, ffn_dim=128, freq_dim=32, text_dim=64, out_dim=16, num_heads=4, num_layers=2
    ).to(torch.bfloat16).eval()
    bf16_map = dict.fromkeys(LINEAR_ROLES, "bf16")
    summary_b = quantize_dit_blocks(m_bf16, precision_map=bf16_map, fuse_qkv=False, use_nz=False)
    assert summary_b["w8a8_layers"] == 0
    assert summary_b["bf16_layers"] == 16  # 8 linears * 2 blocks
    assert isinstance(m_bf16.blocks[0].ffn[1], nn.Identity) and m_bf16.blocks[0].ffn[0].gelu is True

    with pytest.raises(ValueError):
        quantize_dit_blocks(m_bf16, precision_map={"self_qkv": "w8a8"})


@pytest.mark.parametrize("scale_dtype", ["fp32", "bf16"])
@pytest.mark.parametrize("bias_mode", ["fused_bf16", "fused_fp32", "external"])
@pytest.mark.parametrize("accept_nz", [True, False])
def test_w8a8_mock_npu_dispatch_and_fractal_nz(monkeypatch, scale_dtype: str, bias_mode: str, accept_nz: bool):
    torch.manual_seed(99)
    calls = {"format_cast_nz": 0, "format_cast_nd": 0, "empty_with_format": 0, "dynamic_quant": 0, "quant_matmul": 0}
    nz_ids = set()
    cfg_obj = SimpleNamespace(allow_internal_format=False)
    c_opts = {}

    def fake_set_option(opt_dict):
        c_opts.update(opt_dict)

    def fake_get_npu_format(t: torch.Tensor) -> int:
        return w8_mod.ACL_FORMAT_FRACTAL_NZ if id(t) in nz_ids else w8_mod.ACL_FORMAT_ND

    def fake_format_cast(t: torch.Tensor, fmt: int) -> torch.Tensor:
        assert t.dtype == torch.int8
        out = t.clone()
        if fmt == w8_mod.ACL_FORMAT_FRACTAL_NZ:
            assert cfg_obj.allow_internal_format is True
            assert c_opts.get("ALLOW_INTERNAL_FORMAT") == "enable"
            calls["format_cast_nz"] += 1
            nz_ids.add(id(out))
        elif fmt == w8_mod.ACL_FORMAT_ND:
            calls["format_cast_nd"] += 1
        else:
            raise AssertionError(f"Unexpected format {fmt}")
        return out

    def fake_empty_with_format(shape, *, dtype, device, acl_format):
        out = torch.empty(shape, dtype=dtype, device=device)
        if acl_format == w8_mod.ACL_FORMAT_FRACTAL_NZ:
            calls["empty_with_format"] += 1
            nz_ids.add(id(out))
        return out

    def fake_dynamic_quant(x: torch.Tensor):
        assert x.dtype == torch.bfloat16 and x.ndim == 2
        calls["dynamic_quant"] += 1
        return w8_mod._dynamic_quant_per_token_ref(x)

    def fake_quant_matmul(qx, w_kn, w_scale, *, pertoken_scale, bias=None, output_dtype=None):
        assert qx.dtype == torch.int8 and w_kn.dtype == torch.int8
        assert pertoken_scale.dtype == torch.float32
        assert output_dtype == torch.bfloat16
        if (not accept_nz) and (id(w_kn) in nz_ids):
            raise RuntimeError("reject FRACTAL_NZ")
        if scale_dtype == "fp32" and w_scale.dtype != torch.float32:
            raise RuntimeError("expect fp32 scale")
        if scale_dtype == "bf16" and w_scale.dtype != torch.bfloat16:
            raise RuntimeError("expect bf16 scale")
        if bias is not None:
            if bias_mode == "fused_bf16" and bias.dtype != torch.bfloat16:
                raise RuntimeError("reject non-bf16 bias")
            if bias_mode == "fused_fp32" and bias.dtype != torch.float32:
                raise RuntimeError("reject non-fp32 bias")
            if bias_mode == "external":
                raise RuntimeError("reject fused bias")
        calls["quant_matmul"] += 1
        acc = torch.matmul(qx.to(torch.int32), w_kn.to(torch.int32)).to(torch.float32)
        out = acc * pertoken_scale[:, None] * w_scale.to(torch.float32)[None, :]
        if bias is not None:
            out = out + bias.to(torch.float32)[None, :]
        return out.to(torch.bfloat16)

    fake_npu = SimpleNamespace(
        npu=SimpleNamespace(config=cfg_obj),
        _C=SimpleNamespace(_npu_setOption=fake_set_option),
        get_npu_format=fake_get_npu_format,
        npu_format_cast=fake_format_cast,
        empty_with_format=fake_empty_with_format,
        npu_dynamic_quant=fake_dynamic_quant,
        npu_quant_matmul=fake_quant_matmul,
    )
    monkeypatch.setattr(w8_mod, "HAS_TORCH_NPU", True)
    monkeypatch.setattr(w8_mod, "torch_npu", fake_npu)
    monkeypatch.setattr(w8_mod, "_is_npu_tensor", lambda _t: True)
    monkeypatch.setattr(w8_mod, "_NPU_QMM_CONFIG", None)

    # N=48 is NOT divisible by 32 -> must NOT cast to FRACTAL_NZ (K%16==0, N%32==0)!
    lin_unaligned = nn.Linear(64, 48, bias=True).to(torch.bfloat16)
    q_unaligned = AscendW8A8Linear.from_linear(lin_unaligned, use_nz=True)
    assert q_unaligned.is_nz is False

    # K=48 (div by 16), N=64 (div by 32) -> casts to FRACTAL_NZ inside scoped internal-format
    # context and RESTORES allow_internal_format=False afterward (so TAEHV Conv2D avoids aclop)!
    lin = nn.Linear(48, 64, bias=True).to(torch.bfloat16)
    q_lin = AscendW8A8Linear.from_linear(lin, use_nz=True)
    assert q_lin.is_nz is True
    assert cfg_obj.allow_internal_format is False
    assert c_opts.get("ALLOW_INTERNAL_FORMAT") == "disable"
    assert calls["format_cast_nz"] == 1

    x = torch.randn(2, 5, 48, dtype=torch.bfloat16)
    out_npu = q_lin(x)
    qmm_cfg = w8_mod.get_w8a8_qmm_config()
    assert qmm_cfg == {"use_nz": accept_nz, "scale_dtype": scale_dtype, "bias_mode": bias_mode}
    assert q_lin.is_nz is accept_nz  # Fell back to ND cleanly when accept_nz=False!

    # Empty M=0 guard must not call npu_dynamic_quant
    dq_before = calls["dynamic_quant"]
    empty_out = q_lin(torch.empty(0, 48, dtype=torch.bfloat16))
    assert empty_out.shape == (0, 64) and empty_out.dtype == torch.bfloat16
    assert calls["dynamic_quant"] == dq_before

    # Compare against CPU reference path (disable NPU mock)
    monkeypatch.setattr(w8_mod, "_is_npu_tensor", lambda _t: False)
    out_cpu = q_lin(x)
    assert torch.allclose(out_npu.float(), out_cpu.float(), atol=2e-2, rtol=2e-2)


def test_w8a8_nz_aclops_500001_fallback_to_empty_with_format(monkeypatch):
    """If npu_format_cast raises aclops 500001, retry via empty_with_format + get_npu_format==29."""
    nz_ids = set()

    def failing_cast(_t, _fmt):
        raise RuntimeError("aclops 500001")

    def ok_empty_fmt(shape, *, dtype, device, acl_format):
        t = torch.empty(shape, dtype=dtype, device=device)
        if acl_format == w8_mod.ACL_FORMAT_FRACTAL_NZ:
            nz_ids.add(id(t))
        return t

    fake_npu = SimpleNamespace(
        npu=SimpleNamespace(config=SimpleNamespace(allow_internal_format=False)),
        get_npu_format=lambda t: w8_mod.ACL_FORMAT_FRACTAL_NZ if id(t) in nz_ids else w8_mod.ACL_FORMAT_ND,
        npu_format_cast=failing_cast,
        empty_with_format=ok_empty_fmt,
    )
    monkeypatch.setattr(w8_mod, "HAS_TORCH_NPU", True)
    monkeypatch.setattr(w8_mod, "torch_npu", fake_npu)
    monkeypatch.setattr(w8_mod, "_is_npu_tensor", lambda _t: True)

    w = torch.randint(-10, 10, (32, 64), dtype=torch.int8)
    nz, is_nz = w8_mod._try_cast_fractal_nz(w)
    assert is_nz is True
    assert torch.equal(nz, w)

    # If get_npu_format reports ND (2), MUST honestly return is_nz=False!
    fake_npu.get_npu_format = lambda _t: w8_mod.ACL_FORMAT_ND
    _, is_nz_bad = w8_mod._try_cast_fractal_nz(w)
    assert is_nz_bad is False


# ----------------------------------------------------------------------------------------------
# 2. Fused Triton Ops Parity (vs Upstream rtx5090/base_model.py) & BiShengHIR AST Static Audit
# ----------------------------------------------------------------------------------------------


def test_rope_and_sinusoidal_fp32_match_upstream_fp64():
    up = _load_upstream_rtx5090_base()

    # 1. 3D RoPE table parity against upstream complex128 rope_params
    head_dim = 128
    max_pos = 32
    d_t = head_dim - 4 * (head_dim // 6)
    d_s = 2 * (head_dim // 6)
    up_freqs = torch.cat(
        [up.rope_params(max_pos, d_t), up.rope_params(max_pos, d_s), up.rope_params(max_pos, d_s)], dim=1
    )
    our_freqs = precompute_rope_freqs_fp32(max_pos, head_dim)
    assert our_freqs.dtype == torch.float32
    up_real = torch.view_as_real(up_freqs).to(torch.float32)
    assert torch.max(torch.abs(our_freqs - up_real)).item() < 1e-6

    # Check rope_rotations_fp32 accepts BOTH FP32 and legacy complex tables
    rot_fp32 = rope_rotations_fp32(our_freqs, start_frame=3, f=2, h=4, w=5)
    rot_from_complex = rope_rotations_fp32(up_freqs, start_frame=3, f=2, h=4, w=5)
    assert rot_fp32.shape == (40, head_dim // 2, 2)
    assert rot_fp32.dtype == torch.float32
    assert torch.max(torch.abs(rot_fp32 - rot_from_complex)).item() < 1e-6

    # 2. Sinusoidal embedding parity against upstream float64 sinusoidal_embedding
    pos = torch.tensor([0.0, 12.5, 250.0, 999.0, 1000.0], dtype=torch.float32)
    ref_sin = up.sinusoidal_embedding(256, pos).to(torch.float32)
    our_sin = sinusoidal_embedding_fp32(256, pos)
    assert our_sin.dtype == torch.float32
    assert torch.max(torch.abs(our_sin - ref_sin)).item() < 1e-4
    assert _cos_sim(our_sin.to(torch.bfloat16), ref_sin.to(torch.bfloat16)) > 0.999999


def test_fused_ops_exact_and_sink_k_inplace_parity():
    torch.manual_seed(21)
    b, f, h, w = 2, 2, 3, 4
    s = f * h * w
    num_heads, head_dim = 4, 32
    c = num_heads * head_dim

    x = torch.randn(b, s, c, dtype=torch.bfloat16)
    y = torch.randn(b, s, c, dtype=torch.bfloat16)
    e = torch.randn(b, f, 6, c, dtype=torch.bfloat16) * 0.2
    mod = torch.randn(1, 6, c, dtype=torch.bfloat16) * 0.2
    ln_w = torch.randn(c, dtype=torch.bfloat16)
    ln_b = torch.randn(c, dtype=torch.bfloat16)
    eps = 1e-6

    # ln_modulate without residual
    z0, x0 = ln_modulate(x, e, mod, eps, 0, 1)
    assert x0 is x
    assert z0.shape == x.shape and z0.dtype == torch.bfloat16

    # ln_modulate with residual
    z1, x1 = ln_modulate(x, e, mod, eps, 3, 4, residual=y)
    assert torch.allclose(x1.float(), (x.float() + y.float()).to(torch.bfloat16).float(), atol=0.0)
    assert torch.isfinite(z1).all()

    # gate_ln_affine & gate_residual
    z2, x2 = gate_ln_affine(x, y, e, mod, 2, ln_w, ln_b, eps)
    x2_check = gate_residual(x, y, e, mod, 2)
    assert torch.equal(x2, x2_check)
    assert torch.isfinite(z2).all()

    # rms_norm
    rw = torch.randn(c, dtype=torch.bfloat16)
    rn = rms_norm(x, rw, eps)
    ref_rn = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(torch.bfloat16) * rw
    assert torch.allclose(rn.float(), ref_rn.float(), atol=2e-2, rtol=2e-2)

    # sink_k_rms_rope_inplace must match qk_rms_rope(sink_k, sink_k, ...) and NOT mutate cache_k[:, s:]
    freqs = precompute_rope_freqs_fp32(16, head_dim)
    sink_rot = rope_rotations_fp32(freqs, start_frame=5, f=1, h=h, w=w)
    sink_s = h * w
    sink_k = torch.randn(b, sink_s, c, dtype=torch.bfloat16)
    wk = torch.randn(c, dtype=torch.bfloat16)

    cache_a = torch.randn(b, sink_s * 3, num_heads, head_dim, dtype=torch.bfloat16)
    cache_b = cache_a.clone()
    tail_before = cache_a[:, sink_s:].clone()

    sink_k_rms_rope_inplace(sink_k, wk, sink_rot, cache_a, num_heads, eps)
    _ = qk_rms_rope(sink_k, sink_k, wk, wk, sink_rot, cache_b, 0, num_heads, eps)
    assert torch.equal(cache_a[:, :sink_s], cache_b[:, :sink_s])
    assert torch.equal(cache_a[:, sink_s:], tail_before)

    # Empty sequence (total_rows == 0) guard
    empty_x = torch.empty(1, 0, c, dtype=torch.bfloat16)
    empty_e = torch.empty(1, 1, 6, c, dtype=torch.bfloat16)
    ez, ex = ln_modulate(empty_x, empty_e, mod, eps, 0, 1)
    assert ez.shape == (1, 0, c) and ex.shape == (1, 0, c)


def test_bishenghir_triton_ast_safety_and_zero_cuda():
    fused_src = (OPS_DIR / "fused_triton_ops.py").read_text(encoding="utf-8")
    tree = ast.parse(fused_src)

    jit_names = set()
    jit_nodes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                is_bare_jit = isinstance(dec, ast.Attribute) and dec.attr == "jit"
                is_call_jit = (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "jit"
                )
                if is_bare_jit or is_call_jit:
                    jit_names.add(node.name)
                    jit_nodes.append((node, dec))

    assert len(jit_nodes) == 15, f"Expected 15 @triton.jit kernels, found {sorted(jit_names)}"
    assert "_mg4_gelu_tanh_quant_kernel" not in jit_names, "Slow 2-pass Triton GELU kernel must be removed!"
    for expected_3x in (
        "_mg4_ln_modulate_3x1024_kernel",
        "_mg4_ln_modulate_quant_3x1024_kernel",
        "_mg4_gate_ln_affine_3x1024_kernel",
        "_mg4_gate_residual_3x1024_kernel",
        "_mg4_qk_rms_norm_pack_3x1024_kernel",
        "_mg4_lse_merge_split_kv_kernel",
    ):
        assert expected_3x in jit_names, f"Missing Run-3/3c kernel {expected_3x}"

    for fn, dec in jit_nodes:
        # Every @triton.jit kernel MUST specify do_not_specialize for dynamic ints/strides/floats
        assert isinstance(dec, ast.Call) and any(kw.arg == "do_not_specialize" for kw in dec.keywords), (
            f"{fn.name} missing do_not_specialize=(...)"
        )
        # Collect tl.constexpr parameter names to forbid tl.cast(<constexpr>, ...)
        constexpr_params = set()
        for arg in fn.args.args:
            if arg.annotation is not None and "constexpr" in ast.unparse(arg.annotation):
                constexpr_params.add(arg.arg)

        for sub in ast.walk(fn):
            # 1. Zero bit-shifts (LShift / RShift)
            assert not isinstance(sub, (ast.LShift, ast.RShift)), f"Bit-shift in {fn.name}"
            # 2. Zero tl.float64, tl.bitcast, tl.rsqrt (0-D forbidden on BiShengIR), tl.split/join/reshape
            if isinstance(sub, ast.Attribute):
                assert sub.attr not in (
                    "float64",
                    "bitcast",
                    "rsqrt",
                    "split",
                    "join",
                    "reshape",
                ), f"Forbidden tl.{sub.attr} in {fn.name}"
            # 3. Zero helper @triton.jit sub-calls (0 tt.call) & zero tl.cast(<tl.constexpr>, ...)
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name):
                    assert sub.func.id not in jit_names, f"Helper @triton.jit call {sub.func.id} in {fn.name}"
                if isinstance(sub.func, ast.Attribute) and sub.func.attr == "cast" and sub.args:
                    if isinstance(sub.args[0], ast.Name):
                        assert sub.args[0].id not in constexpr_params, (
                            f"Forbidden tl.cast on tl.constexpr {sub.args[0].id} in {fn.name}"
                        )
                for kw in sub.keywords:
                    assert kw.arg != "enable_fp_fusion", f"CUDA-only enable_fp_fusion in {fn.name}"


def test_triton_per_spec_health_latch_and_silent_miscompile_catch(monkeypatch):
    """Verify per-specialization Triton tiering (1-pass -> tiled fallback -> eager) prevents
    cross-spec crashes and catches silent BiShengHIR numeric corruption on first launch."""
    torch.manual_seed(404)
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_HEALTHY", {})
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_TIER", {})
    monkeypatch.setattr(fused_mod, "_use_triton", lambda _dev: True)
    monkeypatch.setattr(fused_mod, "triton", SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()))

    b, s, c = 1, 4, 64
    x = torch.randn(b, s, c, dtype=torch.bfloat16)
    res = torch.randn(b, s, c, dtype=torch.bfloat16)
    e = torch.randn(b, 1, 6, c, dtype=torch.bfloat16) * 0.2
    mod = torch.randn(1, 6, c, dtype=torch.bfloat16) * 0.2

    # 1-pass kernel: succeeds accurately when ADD_RES=False, raises when ADD_RES=True!
    class _Fake1PassLNKernel:
        def __getitem__(self, _grid):
            def _run(x_ptr, y_ptr, e_ptr, mod_ptr, z_ptr, xo_ptr, *_args, **kw):
                if kw["ADD_RES"]:
                    raise RuntimeError("simulated BiShengIR 1-pass UB overflow on ADD_RES=True")
                z_ref, _ = fused_mod._ln_modulate_ref(x_ptr, e_ptr, mod_ptr, 1e-6, kw["SHIFT_K"], kw["SCALE_K"])
                z_ptr.copy_(z_ref)
            return _run

    # Tiled kernel: silently scrambles output on ADD_RES=True -> must be caught by parity check!
    class _BadTiledLNKernel:
        def __getitem__(self, _grid):
            def _run(x_ptr, y_ptr, e_ptr, mod_ptr, z_ptr, xo_ptr, *_args, **_kw):
                z_ptr.fill_(999.0)
                xo_ptr.fill_(-999.0)
            return _run

    monkeypatch.setattr(fused_mod, "_mg4_ln_modulate_1pass_kernel", _Fake1PassLNKernel(), raising=False)
    monkeypatch.setattr(fused_mod, "_mg4_ln_modulate_kernel", _BadTiledLNKernel(), raising=False)

    z0, _ = ln_modulate(x, e, mod, 1e-6, 0, 1, residual=None)
    spec0 = ("ln_modulate", False, 0, 1, True, 64, 4)
    assert fused_mod.get_triton_kernel_health()[spec0] is True
    assert fused_mod._TRITON_SPEC_TIER[spec0] == "1pass"

    # Spec (ADD_RES=True): 1-pass raises, tiled scrambles -> caught by parity check & returns exact ref!
    with pytest.warns(RuntimeWarning):
        z1, x1 = ln_modulate(x, e, mod, 1e-6, 3, 4, residual=res)
    spec1 = ("ln_modulate", True, 3, 4, True, 64, 4)
    assert fused_mod.get_triton_kernel_health()[spec1] is False
    z1_ref, x1_ref = fused_mod._ln_modulate_ref(x, e, mod, 1e-6, 3, 4, residual=res)
    assert torch.equal(z1, z1_ref) and torch.equal(x1, x1_ref)


def test_run2_ln_modulate_quant_and_gelu_tanh_quant_parity():
    """Verify fused ln_modulate_quant & gelu_tanh_quant match unfused BF16 ops + DynamicQuant."""
    torch.manual_seed(505)
    b, s, c = 1, 12, 128
    x = torch.randn(b, s, c, dtype=torch.bfloat16)
    res = torch.randn(b, s, c, dtype=torch.bfloat16)
    e = torch.randn(b, 1, 6, c, dtype=torch.bfloat16) * 0.2
    mod = torch.randn(1, 6, c, dtype=torch.bfloat16) * 0.2

    qx0, xs0, x_new0 = ln_modulate_quant(x, e, mod, 1e-6, 0, 1, residual=None)
    z0_ref, _ = ln_modulate(x, e, mod, 1e-6, 0, 1, residual=None)
    assert x_new0 is x and qx0.dtype == torch.int8 and xs0.dtype == torch.float32
    assert _cos_sim(qx0.float() * xs0[:, None], z0_ref.reshape(-1, c)) > 0.999

    qx1, xs1, x_new1 = ln_modulate_quant(x, e, mod, 1e-6, 3, 4, residual=res)
    z1_ref, x1_ref = ln_modulate(x, e, mod, 1e-6, 3, 4, residual=res)
    assert torch.equal(x_new1, x1_ref)
    assert _cos_sim(qx1.float() * xs1[:, None], z1_ref.reshape(-1, c)) > 0.999

    # gelu_tanh_quant parity (including extreme +/-50 values for overflow-free tanh check!)
    xg = torch.randn(1, 8, 256, dtype=torch.bfloat16) * 3.0
    xg[0, 0, 0] = 50.0
    xg[0, 0, 1] = -50.0
    qxg, xsg, lead = gelu_tanh_quant(xg)
    assert lead == (1, 8) and qxg.shape == (8, 256) and qxg.dtype == torch.int8
    ref_g = F.gelu(xg, approximate="tanh").reshape(8, 256)
    assert _cos_sim(qxg.float() * xsg[:, None], ref_g) > 0.999


@pytest.mark.parametrize(
    "rope_mode",
    ["rotary_mul_batched_bf16", "rotary_mul_single_bf16", "apply_rope_bf16", "rotary_mul_batched_fp32"],
)
def test_run2_native_ascendc_rope_and_unpack_scope_mock(monkeypatch, rope_mode: str):
    """Verify Run-2 native AscendC npu_rms_norm + npu_rotary_mul/npu_apply_rotary_pos_emb
    interleaved RoPE parity and per-stack rope_unpack_scope reuse."""
    torch.manual_seed(606)
    calls = {"rms_norm": 0, "rotary_mul": 0, "apply_rope": 0}

    def _ref_interleave_rot(x_in, r1, r2):
        xf = x_in.float()
        x_even = xf[..., 0::2]
        x_odd = xf[..., 1::2]
        x_rot = torch.stack((-x_odd, x_even), dim=-1).reshape_as(xf)
        return (xf * r1.float() + x_rot * r2.float()).to(x_in.dtype)

    def fake_rms_norm(x_in, w_in, eps):
        calls["rms_norm"] += 1
        return (fused_mod._rms_norm_torch_ref(x_in, w_in, eps), None)

    def fake_rotary_mul(x_in, r1, r2, mode):
        assert mode == "interleave"
        if rope_mode == "apply_rope_bf16":
            raise RuntimeError("force apply_rope")
        if rope_mode == "rotary_mul_single_bf16" and x_in.shape[0] > 1:
            raise RuntimeError("reject batched")
        if rope_mode == "rotary_mul_batched_fp32" and x_in.dtype != torch.float32:
            raise RuntimeError("expect fp32")
        calls["rotary_mul"] += 1
        return _ref_interleave_rot(x_in, r1, r2)

    def fake_apply_rope(q_in, k_in, r1, r2, *, layout, rotary_mode):
        assert layout == "BSND" and rotary_mode == "interleave"
        if rope_mode != "apply_rope_bf16":
            raise RuntimeError("reject apply_rope")
        # Simulate real CANN in-place mutation on BOTH q_in and k_in!
        # If q_in and k_in alias the same storage, this would double-rotate and fail parity!
        assert q_in.data_ptr() != k_in.data_ptr(), "npu_apply_rotary_pos_emb args must NOT alias!"
        calls["apply_rope"] += 1
        q_in.copy_(_ref_interleave_rot(q_in, r1, r2))
        k_in.copy_(_ref_interleave_rot(k_in, r1, r2))
        return q_in, k_in

    fake_npu = SimpleNamespace(
        npu_rms_norm=fake_rms_norm,
        npu_rotary_mul=fake_rotary_mul,
        npu_apply_rotary_pos_emb=fake_apply_rope,
    )
    monkeypatch.setattr(fused_mod, "HAS_TORCH_NPU", True)
    monkeypatch.setattr(fused_mod, "torch_npu", fake_npu)
    monkeypatch.setattr(fused_mod, "_is_npu_device", lambda _d: True)
    monkeypatch.setattr(fused_mod, "_use_triton", lambda _d: False)
    monkeypatch.setattr(fused_mod, "_NPU_RMS_NORM_HEALTHY", None)
    monkeypatch.setattr(fused_mod, "_NPU_ROPE_MODE", None)
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_HEALTHY", {})

    b, s, num_heads, head_dim = 1, 15, 4, 32  # Odd S=15 matching odd S=405!
    c = num_heads * head_dim
    q = torch.randn(b, s, c, dtype=torch.bfloat16)
    k = torch.randn(b, s, c, dtype=torch.bfloat16)
    wq = torch.randn(c, dtype=torch.bfloat16)
    wk = torch.randn(c, dtype=torch.bfloat16)
    freqs = precompute_rope_freqs_fp32(16, head_dim)
    rot = rope_rotations_fp32(freqs, 2, 1, 3, 5)

    cache_npu = torch.zeros(b, 30, num_heads, head_dim, dtype=torch.bfloat16)
    with rope_unpack_scope():
        q_npu = qk_rms_rope(q, k, wq, wk, rot, cache_npu, 15, num_heads, 1e-6)
        # Verify _probe_npu_rope_mode did NOT pollute active rope_unpack_scope cache with dummy tensors!
        active_cache = getattr(fused_mod._ROPE_SCOPE_TLS, "cache")
        assert len(active_cache) == 1
        # Second call inside same rope_unpack_scope reuses unpacked (r1, r2) and writes non-overlapping [0:15]!
        sink_k_rms_rope_inplace(k, wk, rot, cache_npu, num_heads, 1e-6)
        assert len(active_cache) == 1

    assert get_rope_backend_mode() == rope_mode

    # Compare against golden CPU FP32 reference
    q_ref = fused_mod._rms_rope_single_ref(q, wq, rot, num_heads, 1e-6)
    k_ref = fused_mod._rms_rope_single_ref(k, wk, rot, num_heads, 1e-6)
    assert _cos_sim(q_npu, q_ref) > 0.9999
    assert _cos_sim(cache_npu[:, 15 : 15 + s], k_ref) > 0.9999
    assert _cos_sim(cache_npu[:, :s], k_ref) > 0.9999


def test_run2_rope_ref_fallback_flags_unhealthy(monkeypatch):
    """If all native AscendC RoPE probes fail on NPU, _TRITON_SPEC_HEALTHY must flag False."""
    monkeypatch.setattr(fused_mod, "HAS_TORCH_NPU", True)
    monkeypatch.setattr(fused_mod, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(fused_mod, "_is_npu_device", lambda _d: True)
    monkeypatch.setattr(fused_mod, "_NPU_ROPE_MODE", None)
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_HEALTHY", {})

    with pytest.warns(RuntimeWarning):
        mode = fused_mod._probe_npu_rope_mode(torch.device("cpu"), 4, 32, seq_len=15)
    assert mode == "ref"
    assert fused_mod.get_triton_kernel_health()[("rope_ascendc", 4, 32)] is False

    # Zero `.is_cuda` hard assumptions across all S3 ops files
    for py_file in OPS_DIR.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert ".is_cuda" not in src, f"Forbidden .is_cuda in {py_file.name}"
        assert "SPDX-License-Identifier: Apache-2.0" in src, f"Missing Apache-2.0 SPDX in {py_file.name}"


# ----------------------------------------------------------------------------------------------
# 3. Zero-Copy BSND FIA, ascend_fused_block Parity & Mocked NPUGraph Capture/Replay
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fia_mode",
    ["bsnd_tensor", "bsnd_list", "bsnd_seqlen_tensor", "bsnd_seqlen_list", "bnsd_tensor", "bnsd_list"],
)
def test_ascend_attention_sdpa_and_mock_fia(monkeypatch, fia_mode: str):
    torch.manual_seed(31)
    q = torch.randn(1, 16, 4, 32, dtype=torch.bfloat16)
    k = torch.randn(1, 48, 4, 32, dtype=torch.bfloat16)
    v = torch.randn(1, 48, 4, 32, dtype=torch.bfloat16)

    ref = ascend_attention(q, k, v)
    assert ref.shape == q.shape and ref.dtype == torch.bfloat16

    # GQA path on CPU SDPA
    k_gqa = torch.randn(1, 48, 2, 32, dtype=torch.bfloat16)
    v_gqa = torch.randn(1, 48, 2, 32, dtype=torch.bfloat16)
    out_gqa = ascend_attention(q, k_gqa, v_gqa)
    assert out_gqa.shape == q.shape and torch.isfinite(out_gqa).all()

    # Mock Ascend NPU FIA dispatch enforcing pre_tokens/next_tokens=2147483647 & numeric check
    fia_calls = []

    def fake_fia(
        q_in,
        k_in,
        v_in,
        *,
        num_heads,
        num_key_value_heads,
        input_layout,
        scale,
        pre_tokens,
        next_tokens,
        sparse_mode,
        inner_precise=0,
        actual_seq_lengths=None,
        actual_seq_lengths_kv=None,
    ):
        assert pre_tokens == 2147483647 and next_tokens == 2147483647
        assert sparse_mode == 0
        assert inner_precise in (0, 1)
        assert num_heads == 4 and num_key_value_heads == 4
        want_layout = "BNSD" if fia_mode.startswith("bnsd") else "BSND"
        want_list = fia_mode.endswith("_list")
        want_seqlen = "seqlen" in fia_mode
        if input_layout != want_layout:
            raise TypeError(f"expect {want_layout}")
        if want_list != isinstance(k_in, list):
            raise TypeError("k/v list mismatch")
        if want_seqlen != (actual_seq_lengths is not None):
            raise TypeError("seqlen mismatch")

        kt = k_in[0] if isinstance(k_in, list) else k_in
        vt = v_in[0] if isinstance(v_in, list) else v_in
        assert q_in.is_contiguous() and kt.is_contiguous() and vt.is_contiguous()
        fia_calls.append((fia_mode, kt.shape))
        if input_layout == "BSND":
            out = F.scaled_dot_product_attention(q_in.transpose(1, 2), kt.transpose(1, 2), vt.transpose(1, 2), scale=scale)
            return (out.transpose(1, 2).contiguous(), None)
        out = F.scaled_dot_product_attention(q_in, kt, vt, scale=scale)
        return (out.contiguous(), None)

    monkeypatch.setattr(fia_mod, "HAS_TORCH_NPU", True)
    monkeypatch.setattr(fia_mod, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score=fake_fia))
    monkeypatch.setattr(fia_mod, "_is_npu_device", lambda _d: True)
    monkeypatch.setattr(fia_mod, "_NPU_FIA_MODE", None)

    # Confirm B=1 slice from larger cache is ALREADY contiguous (0 copy!)
    big_k = torch.randn(1, 100, 4, 32, dtype=torch.bfloat16)
    big_v = torch.randn(1, 100, 4, 32, dtype=torch.bfloat16)
    big_k[:, 10:58].copy_(k)
    big_v[:, 10:58].copy_(v)
    k_slice = big_k[:, 10:58]
    v_slice = big_v[:, 10:58]
    assert k_slice.is_contiguous() and v_slice.is_contiguous()

    out_npu = ascend_attention(q, k_slice, v_slice)
    assert fia_mod.get_fia_mode() == fia_mode
    assert len(fia_calls) >= 2  # 1 probe + 1 live call
    assert torch.equal(out_npu, ref)


def test_ascend_attention_sdpa_fallback_warns_and_strict_fia(monkeypatch):
    def failing_fia(*_a, **_kw):
        raise RuntimeError("fia unavailable")

    monkeypatch.setattr(fia_mod, "HAS_TORCH_NPU", True)
    monkeypatch.setattr(fia_mod, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score=failing_fia))
    monkeypatch.setattr(fia_mod, "_is_npu_device", lambda _d: True)
    monkeypatch.setattr(fia_mod, "_NPU_FIA_MODE", None)

    q = torch.randn(1, 8, 4, 16, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 4, 16, dtype=torch.bfloat16)
    v = torch.randn(1, 16, 4, 16, dtype=torch.bfloat16)

    with pytest.warns(RuntimeWarning):
        out = ascend_attention(q, k, v, strict_fia=False)
    assert out.shape == q.shape
    assert fia_mod.get_fia_mode() == "sdpa"
    with pytest.raises(RuntimeError):
        ascend_attention(q, k, v, strict_fia=True)


def test_ascend_fused_block_matches_upstream_causal_attention_block():
    up = _load_upstream_rtx5090_base()

    torch.manual_seed(77)
    dim, ffn_dim, num_heads = 64, 128, 4
    head_dim = dim // num_heads
    f, h, w = 1, 2, 3
    s = f * h * w
    text_len = 8

    # Build identical upstream block & BF16 quantized Ascend block
    up_block = up.CausalAttentionBlock(dim, ffn_dim, num_heads, eps=1e-6, local_attn_size=4, sink_size=1)
    up_block = up_block.to(torch.bfloat16).eval()

    asc_model = AscendCausalWanModel(
        in_dim=32, dim=dim, ffn_dim=ffn_dim, freq_dim=32, text_dim=64, out_dim=16,
        num_heads=num_heads, num_layers=1, text_len=text_len, local_attn_size=4, sink_size=1,
    ).to(torch.bfloat16).eval()
    asc_model.blocks[0].load_state_dict(up_block.state_dict(), strict=True)
    quantize_dit_blocks(asc_model, precision_map=dict.fromkeys(LINEAR_ROLES, "bf16"), fuse_qkv=True, use_nz=False)

    d_t = head_dim - 4 * (head_dim // 6)
    d_s = 2 * (head_dim // 6)
    up_freqs = torch.cat([up.rope_params(16, d_t), up.rope_params(16, d_s), up.rope_params(16, d_s)], dim=1)
    our_freqs = precompute_rope_freqs_fp32(16, head_dim)

    x = torch.randn(1, s, dim, dtype=torch.bfloat16)
    e = torch.randn(1, f, 6, dim, dtype=torch.bfloat16) * 0.2
    ctx_k = torch.randn(1, text_len, num_heads, head_dim, dtype=torch.bfloat16)
    ctx_v = torch.randn(1, text_len, num_heads, head_dim, dtype=torch.bfloat16)

    up_kv = {"k": torch.zeros(1, 4 * s, num_heads, head_dim, dtype=torch.bfloat16),
             "v": torch.zeros(1, 4 * s, num_heads, head_dim, dtype=torch.bfloat16),
             "global_end_index": 0, "local_end_index": 0}
    up_cross = {"k": ctx_k.clone(), "v": ctx_v.clone(), "is_init": True}

    asc_k = torch.zeros_like(up_kv["k"])
    asc_v = torch.zeros_like(up_kv["v"])
    sink_k = torch.zeros(1, s, dim, dtype=torch.bfloat16)

    # Step 0 (start=0)
    grid = (f, h, w)
    out_up = up_block(x, e, grid, up_freqs, torch.zeros(1, text_len, dim, dtype=torch.bfloat16), up_kv, up_cross, 0)
    rot0 = rope_rotations_fp32(our_freqs, 0, f, h, w)
    out_asc = ascend_fused_block(
        asc_model.blocks[0], x, e, rot0, asc_k, asc_v, 0, s, 0, ctx_k, ctx_v, sink_k=sink_k
    )
    assert _cos_sim(out_asc, out_up) > 0.9999
    assert torch.allclose(asc_k[:, :s].float(), up_kv["k"][:, :s].float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(asc_v[:, :s], up_kv["v"][:, :s])

    # Step 1 (start=s, with sink_rotations tested via kv_only=False)
    x2 = torch.randn_like(x)
    out_up2 = up_block(x2, e, grid, up_freqs, torch.zeros(1, text_len, dim, dtype=torch.bfloat16), up_kv, up_cross, s)
    rot1 = rope_rotations_fp32(our_freqs, 1, f, h, w)
    out_asc2 = ascend_fused_block(
        asc_model.blocks[0], x2, e, rot1, asc_k, asc_v, s, 2 * s, 0, ctx_k, ctx_v, sink_k=sink_k
    )
    assert _cos_sim(out_asc2, out_up2) > 0.9999

    # Test kv_only=True writes KV and returns x unmodified on last block
    graphs = AscendBlockStackGraphs(asc_model.blocks, ascend_fused_block, enable_graph=False)
    layers = [LayerBuffers(asc_k, asc_v, ctx_k, ctx_v, sink_k)]
    rot2 = rope_rotations_fp32(our_freqs, 2, f, h, w)
    out_kvo = graphs.run(layers, KVPlan(2 * s, 3 * s, 0), x2, e, rot2, kv_only=True)
    assert torch.equal(out_kvo, x2)
    assert asc_k[:, 2 * s : 3 * s].abs().sum() > 0


def test_block_stack_graphs_and_stateful_graph_mock_npu(monkeypatch):
    """Verify full-window-only 2-graph capture, stream sync, graph.reset(), rebind invalidation,
    and stream-aligned AscendStatefulGraph."""
    torch.manual_seed(55)
    events = {"stream_sync": 0, "graph_resets": 0, "stream_enters": 0}

    class _FakeStream:
        def __init__(self, device=None):
            self.device = device

        def wait_stream(self, _other):
            pass

        def synchronize(self):
            events["stream_sync"] += 1

    class _FakeGraph:
        def __init__(self):
            self.replayed = 0
            self.reset_called = False

        def replay(self):
            self.replayed += 1

        def reset(self):
            self.reset_called = True
            events["graph_resets"] += 1

    class _FakeStreamCtx:
        def __init__(self, _s):
            pass

        def __enter__(self):
            events["stream_enters"] += 1
            return self

        def __exit__(self, *args):
            return False

    class _FakeGraphCtx:
        def __init__(self, g, **_kwargs):
            self.g = g

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_dev_mod = SimpleNamespace(
        Stream=_FakeStream,
        current_stream=lambda _dev: _FakeStream(_dev),
        stream=lambda s: _FakeStreamCtx(s),
        synchronize=lambda _dev=None: None,
        graph_pool_handle=lambda: object(),
        graph=lambda g, **kw: _FakeGraphCtx(g, **kw),
    )

    monkeypatch.setattr(fia_mod, "_device_graph_backend", lambda _dev: (fake_dev_mod, _FakeGraph))

    # 1. AscendBlockStackGraphs default full_window_only=True: ramp-up runs eager (0 captures),
    # full-window (plan.end == capacity) captures ONLY 2 graphs (denoise + kv_only)!
    m = AscendCausalWanModel(
        in_dim=32, dim=64, ffn_dim=128, freq_dim=32, text_dim=64, out_dim=16, num_heads=4, num_layers=1
    ).to(torch.bfloat16).eval()
    graphs = AscendBlockStackGraphs(m.blocks, ascend_fused_block, enable_graph=True)
    s = 6
    cap = 24
    layers1 = [
        LayerBuffers(
            torch.zeros(1, cap, 4, 16, dtype=torch.bfloat16),
            torch.zeros(1, cap, 4, 16, dtype=torch.bfloat16),
            torch.zeros(1, 8, 4, 16, dtype=torch.bfloat16),
            torch.zeros(1, 8, 4, 16, dtype=torch.bfloat16),
            torch.zeros(1, s, 64, dtype=torch.bfloat16),
        )
    ]
    freqs = precompute_rope_freqs_fp32(16, 16)
    rot = rope_rotations_fp32(freqs, 0, 1, 2, 3)
    x = torch.randn(1, s, 64, dtype=torch.bfloat16)
    e = torch.randn(1, 1, 6, 64, dtype=torch.bfloat16)

    # Ramp-up plans (plan.end < cap): must stay eager (0 captures!)
    _ = graphs.run(layers1, KVPlan(0, s, 0), x, e, rot)
    _ = graphs.run(layers1, KVPlan(s, 2 * s, 0), x, e, rot)
    assert graphs.captures == 0 and graphs.replays == 0 and len(graphs) == 0

    # Full-window steady plans (plan.end == cap): captures 2 graphs (denoise + kv_only)
    full_plan = KVPlan(cap - s, cap, 0)
    out1 = graphs.run(layers1, full_plan, x, e, rot, kv_only=False)
    out2 = graphs.run(layers1, full_plan, x, e, rot, kv_only=False)
    _ = graphs.run(layers1, full_plan, x, e, rot, kv_only=True)
    assert out1.shape == x.shape and out2.shape == x.shape
    assert graphs.captures == 2
    assert graphs.replays == 3
    assert len(graphs) == 2
    assert events["stream_sync"] >= 4  # warmup sync + post-capture sync per graph!

    # Rebind to new KV buffers -> must auto-clear (calling graph.reset() on both!) and recapture
    layers2 = [
        LayerBuffers(
            torch.zeros_like(layers1[0].cache_k),
            torch.zeros_like(layers1[0].cache_v),
            layers1[0].cross_k,
            layers1[0].cross_v,
            layers1[0].sink_k,
        )
    ]
    graphs.run(layers2, full_plan, x, e, rot, kv_only=False)
    assert events["graph_resets"] == 2
    assert graphs.captures == 3
    assert graphs.replays == 4

    # 2. AscendStatefulGraph warmup restores saved memory, aligns capture/replay stream, and resets cleanly
    mem = {0: torch.tensor([10.0])}

    def _step(val, mdict):
        mdict[0].add_(1.0)
        return val + mdict[0]

    sg = AscendStatefulGraph(_step, torch.tensor([1.0]), mem)
    assert torch.equal(sg.memory[0], torch.tensor([10.0]))
    _ = sg(torch.tensor([2.0]), mem)
    assert sg.replays == 1
    sg.reset()
    assert events["graph_resets"] == 3
    with pytest.raises(ValueError):
        sg(torch.tensor([1.0, 2.0]), mem)


# ----------------------------------------------------------------------------------------------
# 4. TAEHV, Conv3d/CausalConv3d Zero-AI_CPU Adapters & Fail-Closed Profiler Gate
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cfg",
    [
        dict(in_c=16, out_c=32, k=(1, 2, 2), s=(1, 2, 2), p=(0, 0, 0), d=(1, 1, 1), g=1, causal=False),
        dict(in_c=8, out_c=12, k=(3, 3, 3), s=(1, 1, 1), p=(1, 1, 1), d=(1, 1, 1), g=1, causal=False),
        dict(in_c=8, out_c=12, k=(3, 3, 3), s=(2, 2, 2), p=(1, 1, 1), d=(1, 1, 1), g=1, causal=False),
        dict(in_c=8, out_c=16, k=(2, 3, 3), s=(1, 1, 1), p=(0, 1, 1), d=(2, 1, 1), g=2, causal=False),
    ],
)
def test_conv3d_to_conv2d_adapter_bit_exact(cfg: dict):
    torch.manual_seed(101)
    conv3d = nn.Conv3d(
        cfg["in_c"], cfg["out_c"], kernel_size=cfg["k"], stride=cfg["s"],
        padding=cfg["p"], dilation=cfg["d"], groups=cfg["g"], bias=True,
    ).eval()
    adapter = Conv3dToConv2dAdapter(conv3d, causal=cfg["causal"]).eval()

    x = torch.randn(2, cfg["in_c"], 5, 8, 10, dtype=torch.float32)
    ref = conv3d(x)
    out = adapter(x)
    assert out.shape == ref.shape
    assert torch.max(torch.abs(out - ref)).item() < 1e-5


def test_causal_conv3d_streaming_cache_x_parity():
    """Verify exact Wan2.2 CausalConv3d semantics (asymmetric 6-tuple `_padding` + `cache_x`)."""

    class _RefCausalConv3d(nn.Conv3d):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._padding = (
                self.padding[2],
                self.padding[2],
                self.padding[1],
                self.padding[1],
                2 * self.padding[0],
                0,
            )
            self.padding = (0, 0, 0)

        def forward(self, x, cache_x=None):
            padding = list(self._padding)
            if cache_x is not None and self._padding[4] > 0:
                cache_x = cache_x.to(x.device)
                x = torch.cat([cache_x, x], dim=2)
                padding[4] -= cache_x.shape[2]
            x = F.pad(x, padding)
            return super().forward(x)

    torch.manual_seed(202)
    c_conv = _RefCausalConv3d(8, 12, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)).eval()
    adapter = Conv3dToConv2dAdapter(c_conv).eval()
    assert adapter.causal is True

    # Chunk 0 (no cache_x)
    x0 = torch.randn(1, 8, 3, 6, 8)
    assert torch.max(torch.abs(adapter(x0) - c_conv(x0))).item() < 1e-5

    # Chunk 1 (with 2-frame cache_x)
    cache = x0[:, :, -2:].clone()
    x1 = torch.randn(1, 8, 4, 6, 8)
    assert torch.max(torch.abs(adapter(x1, cache_x=cache) - c_conv(x1, cache_x=cache))).item() < 1e-5

    # Chunk 2 (with 1-frame partial cache_x -> remaining left temporal pad == 1)
    cache1 = x0[:, :, -1:].clone()
    assert torch.max(torch.abs(adapter(x1, cache_x=cache1) - c_conv(x1, cache_x=cache1))).item() < 1e-5

    # Oversized cache_x (> pad_t_left) and non-zeros padding_mode must fail closed
    with pytest.raises(ValueError):
        adapter(x1, cache_x=torch.randn(1, 8, 5, 6, 8))
    with pytest.raises(ValueError):
        Conv3dToConv2dAdapter(nn.Conv3d(4, 4, 3, padding=1, padding_mode="reflect"))


def test_pixel_shuffle_upsample_and_taehv_audit_patch():
    torch.manual_seed(303)
    # 5D pixel_unshuffle & pixel_shuffle bit-exact match
    x5 = torch.randn(2, 4, 3, 16, 20, dtype=torch.bfloat16)
    pu_ref = F.pixel_unshuffle(x5, 2)
    pu_out = pixel_unshuffle_5d_zero_aicpu(x5, 2)
    assert torch.equal(pu_out, pu_ref)

    ps_ref = F.pixel_shuffle(pu_ref, 2)
    ps_out = pixel_shuffle_5d_zero_aicpu(pu_out, 2)
    assert torch.equal(ps_out, ps_ref)
    assert torch.equal(ps_out, x5)

    # Upsample2dZeroAiCpu bit-exact match vs nn.Upsample(scale_factor=2, mode="nearest")
    x4 = torch.randn(3, 16, 15, 27, dtype=torch.bfloat16)
    up_ref = nn.Upsample(scale_factor=2, mode="nearest")(x4)
    up_out = Upsample2dZeroAiCpu(2, 2)(x4)
    assert torch.equal(up_out, up_ref)

    # Audit & patch real upstream `_TAEHVCore(checkpoint_path=None, arch_name="taew2_2")` when available
    if UPSTREAM_MG4_ROOT is not None and (UPSTREAM_MG4_ROOT / "matrix_game/inference/taehv.py").is_file():
        taehv_path = UPSTREAM_MG4_ROOT / "matrix_game/inference/taehv.py"
        src = taehv_path.read_text(encoding="utf-8")
        core_src = src.split("# Diffusers/Wan adapter")[0]
        ns: dict = {}
        exec(compile(core_src, str(taehv_path), "exec"), ns)
        core_ref = ns["_TAEHVCore"](checkpoint_path=None, arch_name="taew2_2").eval()
        core_patched = ns["_TAEHVCore"](checkpoint_path=None, arch_name="taew2_2").eval()
        core_patched.load_state_dict(core_ref.state_dict(), strict=True)

        patched_mod, audit = audit_and_patch_taehv(core_patched, device="cpu", dtype=torch.float32)
        assert audit["upsample_patched"] == 3
        assert audit["remaining_conv3d"] == 0
        assert audit["remaining_nearest_upsample"] == 0
        assert audit["zero_aicpu_ready"] is True
        assert "preprocess_input_frames" in audit["core_methods_patched"]
        assert "postprocess_output_frames" in audit["core_methods_patched"]

        vid = torch.rand(1, 4, 3, 32, 32, dtype=torch.float32)
        with torch.no_grad():
            lat_ref = core_ref.encode_video(vid, parallel=True, show_progress_bar=False)
            lat_pat = patched_mod.encode_video(vid, parallel=True, show_progress_bar=False)
            assert torch.max(torch.abs(lat_pat - lat_ref)).item() < 1e-5

            rec_ref = core_ref.decode_video(lat_ref, parallel=True, show_progress_bar=False)
            rec_pat = patched_mod.decode_video(lat_pat, parallel=True, show_progress_bar=False)
            assert torch.max(torch.abs(rec_pat - rec_ref)).item() < 1e-5

    # Also verify patch_model_conv3d_zero_aicpu patches AscendCausalWanModel.patch_embedding
    wan = AscendCausalWanModel(
        in_dim=32, dim=64, ffn_dim=128, freq_dim=32, text_dim=64, out_dim=16, num_heads=4, num_layers=1
    ).eval()
    x_vid = torch.randn(1, 32, 2, 8, 8)
    ref_pe = wan.patch_embedding(x_vid)
    n_rep = patch_model_conv3d_zero_aicpu(wan)
    assert n_rep == 1
    assert isinstance(wan.patch_embedding, Conv3dToConv2dAdapter)
    assert torch.max(torch.abs(wan.patch_embedding(x_vid) - ref_pe)).item() < 1e-5


def test_verify_zero_aicpu_ops_fail_closed(tmp_path: Path):
    # 1. Clean CANN kernel_details.csv (Accelerator Core column) -> PASS
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "kernel_details.csv").write_text(
        "Name,Type,Accelerator Core,Duration(us)\n"
        "QuantBatchMatmulV3,QuantBatchMatmulV3,AI_CORE,82.1\n"
        "FusedInferAttentionScore,FusedInferAttentionScore,AI_CORE,110.4\n"
        "_mg4_qk_rms_rope_kernel,Triton,AI_VECTOR_CORE,12.3\n"
        "MemcpyAsync,Memcpy,SDMA,2.0\n",
        encoding="utf-8",
    )
    res_clean = verify_zero_aicpu_ops(clean_dir)
    assert res_clean["passed"] is True
    assert res_clean["total_ops"] == 3
    assert res_clean["aicpu_ops"] == []
    assert res_clean["aicore_ratio"] == pytest.approx(1.0)

    # 2. Simplified dry-run CSV with Name,Type,Duration(us) -> PASS
    dry_csv = tmp_path / "dryrun_kernel_details.csv"
    dry_csv.write_text(
        "Name,Type,Duration(us)\n"
        "npu_quant_matmul_nz,AI_CORE,120.5\n"
        "qk_rms_rope_fp32,AI_VECTOR_CORE,14.8\n",
        encoding="utf-8",
    )
    res_dry = verify_zero_aicpu_ops(dry_csv)
    assert res_dry["passed"] is True
    assert res_dry["total_ops"] == 2

    # 3. Any AI_CPU row -> FAIL with exact offending op reported
    bad_csv = tmp_path / "bad_kernel_details.csv"
    bad_csv.write_text(
        "Name,Type,Accelerator Core,Duration(us)\n"
        "QuantBatchMatmulV3,QuantBatchMatmulV3,AI_CORE,82.1\n"
        "Conv3D,Conv3D,AI_CPU,4500.0\n",
        encoding="utf-8",
    )
    res_bad = verify_zero_aicpu_ops(bad_csv)
    assert res_bad["passed"] is False
    assert len(res_bad["aicpu_ops"]) == 1
    assert res_bad["aicpu_ops"][0]["name"] == "Conv3D"
    assert res_bad["aicore_ratio"] == pytest.approx(0.5)

    # 4. Missing directory -> FAIL CLOSED
    assert verify_zero_aicpu_ops(tmp_path / "does_not_exist")["passed"] is False

    # 5. Empty CSV -> FAIL CLOSED
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("Name,Type,Accelerator Core,Duration(us)\n", encoding="utf-8")
    assert verify_zero_aicpu_ops(empty_csv)["passed"] is False

    # 6. Missing core column -> FAIL CLOSED
    nocol_csv = tmp_path / "nocol.csv"
    nocol_csv.write_text("Name,Duration(us)\nop1,10.0\n", encoding="utf-8")
    assert verify_zero_aicpu_ops(nocol_csv)["passed"] is False

    # 7. Unrecognized op names in fallback Type column (must FAIL CLOSED, not pass with aicore_ratio=0!)
    optype_csv = tmp_path / "optype_kernel_details.csv"
    optype_csv.write_text("Name,Type,Duration(us)\nMatMulV2,MatMulV2,10.0\n", encoding="utf-8")
    res_optype = verify_zero_aicpu_ops(optype_csv)
    assert res_optype["passed"] is False
    assert res_optype["aicore_ratio"] == 0.0
    assert len(res_optype["unknown_ops"]) == 1

    # 8. UTF-8 BOM CSV must parse Name column cleanly
    bom_csv = tmp_path / "bom_kernel_details.csv"
    bom_csv.write_text("\ufeffName,Accelerator Core,Duration(us)\nOpA,AI_CORE,5.0\n", encoding="utf-8")
    res_bom = verify_zero_aicpu_ops(bom_csv)
    assert res_bom["passed"] is True
    assert res_bom["total_ops"] == 1


def test_clean_room_hygiene_ops_dir():
    assert not (OPS_DIR / ".git").exists()
    py_files = sorted(OPS_DIR.glob("*.py"))
    assert len(py_files) == 5
    for p in py_files:
        text = p.read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: Apache-2.0" in text
        assert ".is_cuda" not in text


# ----------------------------------------------------------------------------------------------
# 5. Run-3 50+ FPS Upgrades: Native gelu_tanh_quant, Auto-Bench Attention (FIA/PFA/FA_v3),
#    Unmasked 3x1024 Pure-FP32 & Branchless Quant, Fused v->cache_v, and FRACTAL_Z Probe
# ----------------------------------------------------------------------------------------------


def test_run3_branchless_int8_round_math_and_3x1024_auto_tier(monkeypatch):
    # 1. Verify exact branchless rounding formula ((clamp(q, -127, 127) + 128.5).to(int32) - 128).to(int8)
    vals = torch.tensor(
        [-130.0, -127.0, -126.6, -2.7, -2.3, -0.7, -0.3, 0.0, 0.3, 0.7, 2.3, 2.7, 126.6, 127.0, 130.0],
        dtype=torch.float32,
    )
    clamped = vals.clamp(-127.0, 127.0)
    got = ((clamped + 128.5).to(torch.int32) - 128).to(torch.int8)
    expected = torch.tensor([-127, -127, -127, -3, -2, -1, 0, 0, 0, 1, 2, 3, 127, 127, 127], dtype=torch.int8)
    assert torch.equal(got, expected)

    # 2. Verify C=3072 ln_modulate_quant auto-benchmarks 3x1024_fused vs 3x1024_split and picks faster tier
    torch.manual_seed(701)
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_HEALTHY", {})
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_TIER", {})
    monkeypatch.setattr(fused_mod, "_use_triton", lambda _dev: True)
    monkeypatch.setattr(fused_mod, "triton", SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()))

    c = 3072
    x = torch.randn(1, 4, c, dtype=torch.bfloat16)
    e = torch.randn(1, 1, 6, c, dtype=torch.bfloat16) * 0.2
    mod = torch.randn(1, 6, c, dtype=torch.bfloat16) * 0.2

    class _FakeLN3x:
        def __getitem__(self, _grid):
            def _run(x_ptr, y_ptr, e_ptr, mod_ptr, z_ptr, xo_ptr, *_a, **kw):
                zr, xr = fused_mod._ln_modulate_ref(
                    x_ptr, e_ptr, mod_ptr, 1e-6, kw["SHIFT_K"], kw["SCALE_K"],
                    residual=(y_ptr if kw["ADD_RES"] else None),
                )
                z_ptr.copy_(zr)
                if kw["ADD_RES"]:
                    xo_ptr.copy_(xr)
            return _run

    class _FakeLNQ3x:
        def __getitem__(self, _grid):
            def _run(x_ptr, y_ptr, e_ptr, mod_ptr, xo_ptr, qz_ptr, qs_ptr, *_a, **kw):
                zr, xr = fused_mod._ln_modulate_ref(
                    x_ptr, e_ptr, mod_ptr, 1e-6, kw["SHIFT_K"], kw["SCALE_K"],
                    residual=(y_ptr if kw["ADD_RES"] else None),
                )
                qx, qs = fused_mod._dynamic_quant_ref(zr.reshape(-1, c))
                qz_ptr.copy_(qx)
                qs_ptr.copy_(qs)
                if kw["ADD_RES"]:
                    xo_ptr.copy_(xr)
            return _run

    monkeypatch.setattr(fused_mod, "_mg4_ln_modulate_3x1024_kernel", _FakeLN3x(), raising=False)
    monkeypatch.setattr(fused_mod, "_mg4_ln_modulate_quant_3x1024_kernel", _FakeLNQ3x(), raising=False)

    # Default at C=3072: native_dq_split (fast Triton ln_modulate + native DynamicQuant, avoiding BiShengIR INT8 narrow!)
    monkeypatch.delenv("MG4_LN_QUANT_BACKEND", raising=False)
    qx_def, qs_def, _ = ln_modulate_quant(x, e, mod, 1e-6, 0, 1)
    spec = ("ln_modulate_quant", False, 0, 1, 3072, 4)
    assert fused_mod.get_triton_kernel_tiers()[spec] == "native_dq_split"
    assert fused_mod.get_triton_kernel_health()[spec] is True

    # Case A (MG4_LN_QUANT_BACKEND=auto): fused is faster (22 us vs 36 us) -> latches 3x1024_fused
    monkeypatch.setenv("MG4_LN_QUANT_BACKEND", "auto")
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_TIER", {})
    times = iter([22.0, 36.0])
    monkeypatch.setattr(fused_mod, "_time_device_callable_us", lambda *_a, **_kw: next(times))
    qx, qs, _ = ln_modulate_quant(x, e, mod, 1e-6, 0, 1)
    assert fused_mod.get_triton_kernel_tiers()[spec] == "3x1024_fused"
    assert fused_mod.get_triton_kernel_health()[spec] is True
    assert _cos_sim(qx.float() * qs[:, None], qx_def.float() * qs_def[:, None]) > 0.9999

    # Case B (MG4_LN_QUANT_BACKEND=auto): split is faster (39 us vs 31 us) -> latches 3x1024_split
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_TIER", {})
    times2 = iter([39.0, 31.0])
    monkeypatch.setattr(fused_mod, "_time_device_callable_us", lambda *_a, **_kw: next(times2))
    qx2, qs2, _ = ln_modulate_quant(x, e, mod, 1e-6, 0, 1)
    assert fused_mod.get_triton_kernel_tiers()[spec] == "3x1024_split"
    assert _cos_sim(qx2.float() * qs2[:, None], qx.float() * qs[:, None]) > 0.9999


@pytest.mark.parametrize("case", ["fused_faster", "split_faster", "graph_fail_fallback"])
def test_run3_gelu_tanh_quant_npu_auto_bench_mock(monkeypatch, case: str):
    torch.manual_seed(702)

    def fake_gelu_quant(x_in, *, approximate="none", quant_mode="dynamic", dst_type=None):
        assert approximate == "tanh" and quant_mode == "dynamic"
        g = F.gelu(x_in, approximate="tanh")
        qx, qs = w8_mod._dynamic_quant_per_token_ref(g)
        # Simulate CANN returning [M, 1] scale shape to ensure .reshape(-1) handles it cleanly!
        return qx, qs.unsqueeze(-1)

    def fake_dq(x_in):
        return w8_mod._dynamic_quant_per_token_ref(x_in)

    fake_npu = SimpleNamespace(npu_gelu_quant=fake_gelu_quant, npu_dynamic_quant=fake_dq)
    monkeypatch.setattr(fused_mod, "HAS_TORCH_NPU", True)
    monkeypatch.setattr(fused_mod, "torch_npu", fake_npu)
    monkeypatch.setattr(fused_mod, "_is_npu_device", lambda _d: True)
    monkeypatch.setattr(fused_mod, "_GELU_QUANT_MODE", None)
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_TIER", {})
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_HEALTHY", {})
    monkeypatch.delenv("MG4_GELU_QUANT_BACKEND", raising=False)

    if case == "graph_fail_fallback":
        monkeypatch.setattr(fused_mod, "_probe_npu_graph_capturable", lambda *_a, **_kw: False)
    else:
        monkeypatch.setattr(fused_mod, "_probe_npu_graph_capturable", lambda *_a, **_kw: True)
        timings = iter([26.0, 59.0] if case == "fused_faster" else [72.0, 59.0])
        monkeypatch.setattr(fused_mod, "_time_device_callable_us", lambda *_a, **_kw: next(timings))

    x = torch.randn(1, 8, 256, dtype=torch.bfloat16) * 2.0
    qx, qs, lead = gelu_tanh_quant(x)
    assert lead == (1, 8) and qx.shape == (8, 256) and qx.dtype == torch.int8 and qs.shape == (8,)
    ref_g = F.gelu(x, approximate="tanh").reshape(8, 256)
    assert _cos_sim(qx.float() * qs[:, None], ref_g) > 0.999

    expected_mode = "npu_gelu_quant_dst" if case == "fused_faster" else "native_split"
    assert get_gelu_quant_mode() == expected_mode
    assert fused_mod.get_triton_kernel_health()[("gelu_tanh_quant", 256)] is True


def test_run3_attention_auto_bench_pfa_fa_v3_and_causal_reject_mock(monkeypatch):
    """Verify Run-3 auto-bench picks fastest verified op across FIA/PFA/FA_v3, handles Huawei's
    `pre_tockens` spelling, rejects a secretly-causal PFA, and handles all-zero inputs cleanly."""
    torch.manual_seed(703)
    pfa_causal_bug = {"enabled": False}

    def _sdpa(q_in, k_in, v_in, layout, scale, num_heads, causal=False):
        if layout == "BSH":
            b, sq, _ = q_in.shape
            skv = k_in.shape[1]
            hd = q_in.shape[2] // num_heads
            q4 = q_in.view(b, sq, num_heads, hd).transpose(1, 2)
            k4 = k_in.view(b, skv, -1, hd).transpose(1, 2)
            v4 = v_in.view(b, skv, -1, hd).transpose(1, 2)
            out = F.scaled_dot_product_attention(
                q4, k4, v4, scale=scale, is_causal=causal, enable_gqa=(k4.shape[1] != q4.shape[1])
            )
            return out.transpose(1, 2).contiguous().view(b, sq, num_heads * hd)
        if layout == "BSND":
            q4, k4, v4 = q_in.transpose(1, 2), k_in.transpose(1, 2), v_in.transpose(1, 2)
            out = F.scaled_dot_product_attention(
                q4, k4, v4, scale=scale, is_causal=causal, enable_gqa=(k4.shape[1] != q4.shape[1])
            )
            return out.transpose(1, 2).contiguous()
        out = F.scaled_dot_product_attention(
            q_in, k_in, v_in, scale=scale, is_causal=causal, enable_gqa=(k_in.shape[1] != q_in.shape[1])
        )
        return out.contiguous()

    def fake_fia(q_in, k_in, v_in, *, num_heads, num_key_value_heads, input_layout, scale, pre_tokens, next_tokens, sparse_mode, inner_precise=0):
        assert pre_tokens == 2147483647 and next_tokens == 2147483647 and sparse_mode == 0
        return (_sdpa(q_in, k_in, v_in, input_layout, scale, num_heads), None)

    def fake_pfa(q_in, k_in, v_in, *, num_heads, num_key_value_heads, input_layout, scale_value, pre_tokens, next_tokens, sparse_mode):
        assert pre_tokens == 2147483647 and next_tokens == 2147483647 and sparse_mode == 0
        return _sdpa(q_in, k_in, v_in, input_layout, scale_value, num_heads, causal=pfa_causal_bug["enabled"])

    def fake_fa_v3(q_in, k_in, v_in, head_num, input_layout, *, scale, keep_prob, pre_tockens, next_tockens, inner_precise, sparse_mode):
        # Strictly requires Huawei's `pre_tockens`/`next_tockens` spelling!
        assert pre_tockens == 2147483647 and next_tockens == 2147483647 and keep_prob == 1.0 and sparse_mode == 0
        out = _sdpa(q_in, k_in, v_in, input_layout, scale, head_num)
        return (out, None, None, None, None, None)

    fake_npu = SimpleNamespace(
        npu_fused_infer_attention_score=fake_fia,
        npu_prompt_flash_attention=fake_pfa,
        npu_fusion_attention_v3=fake_fa_v3,
    )
    monkeypatch.setattr(fia_mod, "HAS_TORCH_NPU", True)
    monkeypatch.setattr(fia_mod, "torch_npu", fake_npu)
    monkeypatch.setattr(fia_mod, "_is_npu_device", lambda _d: True)
    monkeypatch.setattr(fia_mod, "_NPU_FIA_MODE", None)
    monkeypatch.setattr(fia_mod, "_probe_npu_graph_capturable", lambda *_a, **_kw: True)
    monkeypatch.delenv("MG4_ATTN_BACKEND", raising=False)

    # Make pfa_bsnd fastest (240 us) vs fia bsnd_tensor (440 us) vs fa_v3_bsh (290 us)
    def fake_timer(fn, _dev, **_kw):
        # Inspect closure defaults `_m` to return deterministic synthetic latencies per mode
        m = fn.__defaults__[0] if fn.__defaults__ else ""
        return {
            "bsnd_tensor": 440.0,
            "fia_bsh": 430.0,
            "pfa_bsnd": 240.0,
            "pfa_bsh": 255.0,
            "pfa_bnsd": 310.0,
            "fa_v3_bsnd": 295.0,
            "fa_v3_bsh": 280.0,
            "fa_v3_bnsd": 330.0,
        }.get(m, 500.0)

    monkeypatch.setattr(fia_mod, "_time_device_callable_us", fake_timer)

    q = torch.randn(1, 16, 4, 32, dtype=torch.bfloat16)
    k_short = torch.randn(1, 48, 4, 32, dtype=torch.bfloat16)
    v_short = torch.randn(1, 48, 4, 32, dtype=torch.bfloat16)
    out = ascend_attention(q, k_short, v_short)
    ref = fia_mod._sdpa_bsnd_ref(q, k_short, v_short, 1.0 / (32 ** 0.5))
    assert torch.equal(out, ref)
    assert fia_mod.get_fia_mode() == "pfa_bsnd"
    summary = get_attn_benchmark_summary()
    assert summary["short"]["selected"] == "pfa_bsnd"
    assert summary["short"]["timings_us"]["pfa_bsnd:ip0"] == 240.0
    assert summary["short"]["timings_us"]["fa_v3_bsh:ip1"] == 280.0

    # Adversarial check: if PFA secretly applies causal mask, odd-shape (17x65) gate REJECTS it -> picks fa_v3_bsh!
    pfa_causal_bug["enabled"] = True
    monkeypatch.setattr(fia_mod, "_NPU_FIA_MODE", None)
    out2 = ascend_attention(q, k_short, v_short)
    assert torch.equal(out2, ref)
    assert fia_mod.get_fia_mode() == "fa_v3_bsh"

    # Zero-tensor parity check must NOT false-fail on zero inputs
    z = torch.zeros(1, 4, 4, 32, dtype=torch.bfloat16)
    assert fia_mod._fia_parity_ok(z, z, strict=True) is True

    # GQA guard: num_heads != num_kv_heads MUST exclude fa_*/fa_v3_* (never crash or silently corrupt!)
    monkeypatch.setattr(fia_mod, "_NPU_FIA_MODE", None)
    pfa_causal_bug["enabled"] = False
    k_gqa = torch.randn(1, 48, 2, 32, dtype=torch.bfloat16)
    v_gqa = torch.randn(1, 48, 2, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        fia_mod._call_attn_mode("fa_v3_bsh", q, k_gqa, v_gqa, 4, 2, 1.0 / (32 ** 0.5))
    out_gqa = ascend_attention(q, k_gqa, v_gqa)
    ref_gqa = fia_mod._sdpa_bsnd_ref(q, k_gqa, v_gqa, 1.0 / (32 ** 0.5))
    assert torch.equal(out_gqa, ref_gqa)
    assert fia_mod.get_fia_mode() == "pfa_bsnd"
    assert not any(k.startswith("fa_") for k in get_attn_benchmark_summary()["short"]["timings_us"])

    # Real-shape NPUGraph capture step-down: if fastest (pfa_bsnd) fails capture at real shape,
    # selector MUST step down to next-fastest verified op (pfa_bsh -> 255 us)!
    monkeypatch.setattr(fia_mod, "_NPU_FIA_MODE", None)
    def reject_pfa_bsnd_graph(fn, _dev):
        m = fn.__defaults__[0] if fn.__defaults__ else ""
        return m != "pfa_bsnd"
    monkeypatch.setattr(fia_mod, "_probe_npu_graph_capturable", reject_pfa_bsnd_graph)
    _ = ascend_attention(q, k_short, v_short)
    assert fia_mod.get_fia_mode() == "pfa_bsh"

    # Bucket threshold check: Lk=4455 stays in "short", Lk=8505 triggers "long" (FIA-only, no PFA)!
    k_4455 = torch.randn(1, 4455, 4, 32, dtype=torch.bfloat16)
    v_4455 = torch.randn(1, 4455, 4, 32, dtype=torch.bfloat16)
    _ = ascend_attention(q[:, :2], k_4455, v_4455)
    assert "long" not in get_attn_benchmark_summary()
    k_8505 = torch.randn(1, 8505, 4, 32, dtype=torch.bfloat16)
    v_8505 = torch.randn(1, 8505, 4, 32, dtype=torch.bfloat16)
    _ = ascend_attention(q[:, :1], k_8505, v_8505)
    assert get_attn_benchmark_summary()["long"]["selected"] == "fia_bsh"
    assert get_attn_benchmark_summary()["long"]["shape"] == [1, 8505]

    # Oversized FA softmax_out memory guard (>4M elems) must reject candidate!
    big_softmax = torch.empty((1, 4, 1024, 1024), dtype=torch.bfloat16)
    with pytest.raises(MemoryError):
        fia_mod._extract_fa_out((q, None, None, big_softmax, None, None), check_aux_mem=True)


def test_run3_qk_rms_rope_fused_v_copy_and_taehv_fractal_z_probe(monkeypatch):
    torch.manual_seed(704)
    b, s, num_heads, head_dim = 2, 12, 4, 32  # Multi-batch B=2 + non-zero start=6!
    c = num_heads * head_dim
    qkv = torch.randn(b, s, 3 * c, dtype=torch.bfloat16)
    q, k, v = qkv.split(c, dim=-1)
    assert v.stride(1) == 3 * c  # Strided view from fused QKV!

    wq = torch.randn(c, dtype=torch.bfloat16)
    wk = torch.randn(c, dtype=torch.bfloat16)
    freqs = precompute_rope_freqs_fp32(16, head_dim)
    rot = rope_rotations_fp32(freqs, 1, 1, 3, 4)
    cache_k = torch.zeros(b, 24, num_heads, head_dim, dtype=torch.bfloat16)
    cache_v = torch.zeros(b, 24, num_heads, head_dim, dtype=torch.bfloat16)

    q_out = qk_rms_rope(q, k, wq, wk, rot, cache_k, 6, num_heads, 1e-6, v=v, cache_v=cache_v)
    assert q_out.shape == (b, s, num_heads, head_dim)
    assert torch.equal(cache_v[:, 6 : 6 + s], v.unflatten(-1, (num_heads, head_dim)))
    assert cache_v[:, :6].abs().sum() == 0 and cache_v[:, 6 + s :].abs().sum() == 0

    # Providing only v without cache_v must fail closed
    with pytest.raises(ValueError):
        qk_rms_rope(q, k, wq, wk, rot, cache_k, 6, num_heads, 1e-6, v=v, cache_v=None)

    # gelu_tanh_quant empty M=0 and non-contiguous input edge cases
    qx_empty, qs_empty, lead_empty = gelu_tanh_quant(torch.empty(1, 0, 64, dtype=torch.bfloat16))
    assert qx_empty.shape == (0, 64) and qs_empty.shape == (0,) and lead_empty == (1, 0)
    x_nc = torch.randn(2, 64, 4, dtype=torch.bfloat16).transpose(1, 2)
    assert not x_nc.is_contiguous()
    qx_nc, qs_nc, lead_nc = gelu_tanh_quant(x_nc)
    assert qx_nc.shape == (8, 64) and qs_nc.shape == (8,) and lead_nc == (2, 4)

    # TAEHV Conv2d FRACTAL_Z probe defaults OFF (MG4_CONV2D_FRACTAL_Z=0) cleanly
    monkeypatch.delenv("MG4_CONV2D_FRACTAL_Z", raising=False)
    tiny = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1))
    _, audit = audit_and_patch_taehv(tiny, device="cpu", dtype=torch.float32)
    assert audit["conv2d_fractal_z_cast"] == 0
    assert audit["conv2d_format_mode"] == "nchw_nd"
    assert get_taehv_conv_format_mode() == "nchw_nd"


# ----------------------------------------------------------------------------------------------
# 6. Run-3c 50+ FPS Upgrades: Split-KV FIA + LSE Merge, Cross (512) Bucket, Legacy FA Exclusion,
#    and `captures_underway` Allocator Poison Guard
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("num_parts", [1, 3, 5, 7, 15])
@pytest.mark.parametrize("lse_layout", ["bhs1", "bsh1"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_run3c_lse_merge_split_kv_exact_parity(num_parts: int, lse_layout: str, batch_size: int):
    """Verify exact mathematical equivalence of Split-KV LSE merge vs full dense attention across
    P in {1, 3, 5, 7, 15}, B in {1, 2}, and both [B*P, H, S, 1] and [B*P, S, H, 1] LSE layouts."""
    torch.manual_seed(801 + num_parts * 10 + batch_size)
    sq, num_heads, head_dim = 11, 4, 32
    chunk_kv = 13
    skv = chunk_kv * num_parts
    scale = 1.0 / (head_dim ** 0.5)

    q = torch.randn(batch_size, sq, num_heads, head_dim, dtype=torch.bfloat16)
    k = torch.randn(batch_size, skv, num_heads, head_dim, dtype=torch.bfloat16)
    v = torch.randn(batch_size, skv, num_heads, head_dim, dtype=torch.bfloat16)
    ref = fia_mod._sdpa_bsnd_ref(q, k, v, scale)

    k_p = k.reshape(batch_size * num_parts, chunk_kv, num_heads, head_dim)
    v_p = v.reshape(batch_size * num_parts, chunk_kv, num_heads, head_dim)
    q_p = (
        q.unsqueeze(1)
        .expand(batch_size, num_parts, sq, num_heads, head_dim)
        .reshape(batch_size * num_parts, sq, num_heads, head_dim)
        .contiguous()
    )
    scores = torch.einsum("bshd,bkhd->bhsk", q_p.float(), k_p.float()) * scale
    lse_bhs1 = torch.logsumexp(scores, dim=-1, keepdim=True)  # [B*P, H, S, 1] FP32
    probs = torch.softmax(scores, dim=-1)
    out_p = torch.einsum("bhsk,bkhd->bshd", probs, v_p.float()).to(torch.bfloat16)
    lse_in = lse_bhs1 if lse_layout == "bhs1" else lse_bhs1.transpose(1, 2).contiguous()

    merged = lse_merge_split_kv(out_p, lse_in, num_parts)
    assert merged.shape == (batch_size, sq, num_heads, head_dim)
    assert merged.dtype == torch.bfloat16
    assert torch.isfinite(merged).all()
    assert _cos_sim(merged, ref) > 0.9999
    assert torch.max(torch.abs(merged.float() - ref.float())).item() < 0.03

    # Empty sequence S=0 edge case
    empty_o = torch.empty(batch_size * num_parts, 0, num_heads, head_dim, dtype=torch.bfloat16)
    empty_lse = torch.empty(batch_size * num_parts, num_heads, 0, 1, dtype=torch.float32)
    assert lse_merge_split_kv(empty_o, empty_lse, num_parts).shape == (batch_size, 0, num_heads, head_dim)


def test_run3c_split_kv_fia_cross_bucket_no_legacy_fa_and_poison_guard(monkeypatch):
    """Verify Split-KV FIA auto-bench on skv=8505, non-divisible fallback, independent cross (512)
    bucket, exclusion of legacy non-v3 npu_fusion_attention, and captures_underway poison guard."""
    torch.manual_seed(802)
    legacy_fa_called = {"count": 0}

    def _exact_attn_with_lse(q_in, k_in, v_in, layout, scale, num_heads, need_lse):
        if layout == "BSH":
            b, sq, _ = q_in.shape
            skv = k_in.shape[1]
            hd = q_in.shape[2] // num_heads
            q4 = q_in.view(b, sq, num_heads, hd)
            k4 = k_in.view(b, skv, -1, hd)
            v4 = v_in.view(b, skv, -1, hd)
        else:
            q4, k4, v4 = q_in, k_in, v_in
        scores = torch.einsum("bshd,bkhd->bhsk", q4.float(), k4.float()) * scale
        lse = torch.logsumexp(scores, dim=-1, keepdim=True) if need_lse else None
        probs = torch.softmax(scores, dim=-1)
        out4 = torch.einsum("bhsk,bkhd->bshd", probs, v4.float()).to(q_in.dtype)
        out = out4.reshape(q_in.shape) if layout == "BSH" else out4.contiguous()
        return out, lse

    def fake_fia(
        q_in,
        k_in,
        v_in,
        *,
        num_heads,
        num_key_value_heads,
        input_layout,
        scale,
        pre_tokens,
        next_tokens,
        sparse_mode,
        inner_precise=0,
        softmax_lse_flag=False,
    ):
        assert pre_tokens == 2147483647 and next_tokens == 2147483647 and sparse_mode == 0
        return _exact_attn_with_lse(q_in, k_in, v_in, input_layout, scale, num_heads, bool(softmax_lse_flag))

    def fake_fa_v3(q_in, k_in, v_in, head_num, input_layout, *, scale, keep_prob, pre_tockens, next_tockens, inner_precise, sparse_mode):
        out, _ = _exact_attn_with_lse(q_in, k_in, v_in, input_layout, scale, head_num, False)
        return (out, None, None, None, None, None)

    def forbidden_legacy_fa(*_a, **_kw):
        legacy_fa_called["count"] += 1
        raise AssertionError("Legacy non-v3 npu_fusion_attention MUST NEVER be called in auto mode!")

    fake_npu = SimpleNamespace(
        npu_fused_infer_attention_score=fake_fia,
        npu_fusion_attention_v3=fake_fa_v3,
        npu_fusion_attention=forbidden_legacy_fa,
    )
    monkeypatch.setattr(fia_mod, "HAS_TORCH_NPU", True)
    monkeypatch.setattr(fia_mod, "torch_npu", fake_npu)
    monkeypatch.setattr(fia_mod, "_is_npu_device", lambda _d: True)
    monkeypatch.setattr(fia_mod, "_NPU_FIA_MODE", None)
    monkeypatch.setattr(fia_mod, "_probe_npu_graph_capturable", lambda *_a, **_kw: True)
    monkeypatch.delenv("MG4_ATTN_BACKEND", raising=False)
    monkeypatch.delenv("MG4_ATTN_SPLIT_KV", raising=False)

    def fake_timer(fn, _dev, **_kw):
        m = fn.__defaults__[0] if fn.__defaults__ else ""
        return {
            "fia_split5": 295.0,
            "fia_bsh_split5": 302.0,
            "fia_split3": 340.0,
            "fia_split7": 318.0,
            "fia_split9": 325.0,
            "fia_split15": 350.0,
            "bsnd_tensor": 63.0,
            "fia_bsh": 64.0,
            "fa_v3_bsnd": 66.0,
            "fa_v3_bsh": 65.0,
        }.get(m, 500.0)

    monkeypatch.setattr(fia_mod, "_time_device_callable_us", fake_timer)

    # 1. Cross-attn (skv=512) gets its own "cross" bucket (picks bsnd_tensor 63 us vs fa_v3_bsh 65 us!)
    q_c = torch.randn(1, 5, 4, 32, dtype=torch.bfloat16)
    k_512 = torch.randn(1, 512, 4, 32, dtype=torch.bfloat16)
    v_512 = torch.randn(1, 512, 4, 32, dtype=torch.bfloat16)
    out_cross = ascend_attention(q_c, k_512, v_512)
    ref_cross = fia_mod._sdpa_bsnd_ref(q_c, k_512, v_512, 1.0 / (32 ** 0.5))
    assert _cos_sim(out_cross, ref_cross) > 0.9999
    assert get_attn_benchmark_summary()["cross"]["selected"] == "bsnd_tensor"
    assert legacy_fa_called["count"] == 0

    # 2. Long steady-state KV (skv=8505) auto-benchmarks Split-KV FIA (P=3,5,7,9,15) and picks fia_split5!
    def fake_timer_long(fn, _dev, **_kw):
        m = fn.__defaults__[0] if fn.__defaults__ else ""
        return {"bsnd_tensor": 438.0, "fia_bsh": 440.0, "fia_split5": 295.0, "fia_bsh_split5": 302.0}.get(m, 380.0)

    monkeypatch.setattr(fia_mod, "_time_device_callable_us", fake_timer_long)
    q_l = torch.randn(1, 3, 4, 32, dtype=torch.bfloat16)
    k_long = torch.randn(1, 8505, 4, 32, dtype=torch.bfloat16)
    v_long = torch.randn(1, 8505, 4, 32, dtype=torch.bfloat16)
    out_long = ascend_attention(q_l, k_long, v_long)
    ref_long = fia_mod._sdpa_bsnd_ref(q_l, k_long, v_long, 1.0 / (32 ** 0.5))
    assert _cos_sim(out_long, ref_long) > 0.9999
    assert fia_mod.get_fia_mode() == "fia_split5"
    assert get_attn_benchmark_summary()["long"]["selected"] == "fia_split5"
    assert "fia_split5:ip0" in get_attn_benchmark_summary()["long"]["timings_us"]
    assert legacy_fa_called["count"] == 0

    # 3. Crash-proof fallback when fia_split5 receives non-divisible skv (e.g. skv=48)
    k_48 = torch.randn(1, 48, 4, 32, dtype=torch.bfloat16)
    v_48 = torch.randn(1, 48, 4, 32, dtype=torch.bfloat16)
    out_fb = fia_mod._call_attn_mode("fia_split5", q_l, k_48, v_48, 4, 4, 1.0 / (32 ** 0.5))
    ref_fb = fia_mod._sdpa_bsnd_ref(q_l, k_48, v_48, 1.0 / (32 ** 0.5))
    assert _cos_sim(out_fb, ref_fb) > 0.9999

    # 4. Verify _probe_npu_graph_capturable sets _NPU_GRAPH_ALLOCATOR_POISONED and short-circuits on captures_underway
    class _FakePoisonStream:
        def __init__(self, device=None):
            pass
        def wait_stream(self, _o):
            pass
        def synchronize(self):
            pass

    class _FakePoisonCtx:
        def __init__(self, *_a, **_kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False

    class _FakePoisonGraph:
        def __init__(self):
            self.end_called = False
        def capture_end(self):
            self.end_called = True
        def reset(self):
            pass

    calls_poison = {"fn": 0}
    def _boom_fn():
        calls_poison["fn"] += 1
        raise RuntimeError("captures_underway.empty() INTERNAL ASSERT FAILED at NPUCachingAllocator.cpp:2929")

    fake_torch_npu_mod = SimpleNamespace(
        NPUGraph=_FakePoisonGraph,
        Stream=_FakePoisonStream,
        current_stream=lambda _d: _FakePoisonStream(),
        stream=lambda _s: _FakePoisonCtx(),
        graph=lambda _g, **_kw: _FakePoisonCtx(),
        synchronize=lambda _d=None: None,
        is_current_stream_capturing=lambda: False,
    )
    monkeypatch.setattr(torch, "npu", fake_torch_npu_mod, raising=False)
    monkeypatch.setattr(fused_mod, "_NPU_GRAPH_ALLOCATOR_POISONED", False)

    fake_dev = SimpleNamespace(type="npu")
    with pytest.warns(RuntimeWarning):
        assert fused_mod._probe_npu_graph_capturable(_boom_fn, fake_dev) is False
    assert is_npu_graph_allocator_poisoned() is True
    # Subsequent call MUST short-circuit without invoking fn!
    n_before = calls_poison["fn"]
    assert fused_mod._probe_npu_graph_capturable(_boom_fn, fake_dev) is False
    assert calls_poison["fn"] == n_before


def test_run3c_redteam_critical_edge_cases(monkeypatch):
    """Cover every Run-3c Pro Red-Team critical path:
    1. Split-KV FIA with GQA (num_kv_heads != num_heads) & B > 1 (BSND + BSH).
    2. MG4_ATTN_BACKEND=split / fia_split5 on skv=8505 vs non-divisible skv=512 (honest selection!).
    3. Empty/malformed/BF16 lse_p rejection & handling.
    4. lse_merge_split_kv: -inf single-shard & all-(-inf) NaN-free guard, non-contiguous inputs,
       H==S explicit lse_layout ('bhsd' vs 'bshd'), Triton launch mock & failure -> healthy=False.
    5. multibuffer=False suppresses *_mb tier; multibuffer=True compile failure falls back cleanly.
    6. MG4_FAST_GELU=1 parity + NPUGraph gate & respects MG4_GELU_QUANT_BACKEND=native_split.
    7. AscendBlockStackGraphs & AscendStatefulGraph poison/capture-error graceful eager fallback +
       --mode both cross-arm attention cache compatibility in one process.
    """
    torch.manual_seed(803)

    # --- 1. Split-KV FIA with GQA (H=4, H_kv=2) and B=2 in BSND & BSH ---
    def _exact_gqa_fia(
        q_in, k_in, v_in, *, num_heads, num_key_value_heads, input_layout, scale,
        pre_tokens, next_tokens, sparse_mode, inner_precise=0, softmax_lse_flag=False,
    ):
        if input_layout == "BSH":
            b, sq, _ = q_in.shape
            skv = k_in.shape[1]
            hd = q_in.shape[2] // num_heads
            q4 = q_in.view(b, sq, num_heads, hd)
            k4 = k_in.view(b, skv, num_key_value_heads, hd)
            v4 = v_in.view(b, skv, num_key_value_heads, hd)
        else:
            q4, k4, v4 = q_in, k_in, v_in
        rep = num_heads // num_key_value_heads
        k_exp = k4.repeat_interleave(rep, dim=2)
        v_exp = v4.repeat_interleave(rep, dim=2)
        scores = torch.einsum("bshd,bkhd->bhsk", q4.float(), k_exp.float()) * scale
        lse = torch.logsumexp(scores, dim=-1, keepdim=True) if softmax_lse_flag else None
        probs = torch.softmax(scores, dim=-1)
        out4 = torch.einsum("bhsk,bkhd->bshd", probs, v_exp.float()).to(q_in.dtype)
        out = out4.reshape(q_in.shape) if input_layout == "BSH" else out4.contiguous()
        return out, lse

    fake_npu = SimpleNamespace(npu_fused_infer_attention_score=_exact_gqa_fia)
    monkeypatch.setattr(fia_mod, "HAS_TORCH_NPU", True)
    monkeypatch.setattr(fia_mod, "torch_npu", fake_npu)
    monkeypatch.setattr(fia_mod, "_is_npu_device", lambda _d: True)
    monkeypatch.setattr(fia_mod, "_NPU_FIA_MODE", None)
    monkeypatch.setattr(fia_mod, "_probe_npu_graph_capturable", lambda *_a, **_kw: True)
    monkeypatch.setattr(fused_mod, "_NPU_GRAPH_ALLOCATOR_POISONED", False)

    q_b2 = torch.randn(2, 7, 4, 32, dtype=torch.bfloat16)
    k_b2 = torch.randn(2, 65, 2, 32, dtype=torch.bfloat16)
    v_b2 = torch.randn(2, 65, 2, 32, dtype=torch.bfloat16)
    scale = 1.0 / (32 ** 0.5)
    ref_b2 = fia_mod._sdpa_bsnd_ref(q_b2, k_b2, v_b2, scale)
    for m_split in ("fia_split5", "fia_bsh_split5"):
        out_b2 = fia_mod._call_attn_mode(m_split, q_b2, k_b2, v_b2, 4, 2, scale)
        assert _cos_sim(out_b2, ref_b2) > 0.9999
    # Non-divisible BSH fallback preserves layout (calls fia_bsh!)
    k_48 = torch.randn(2, 48, 2, 32, dtype=torch.bfloat16)
    v_48 = torch.randn(2, 48, 2, 32, dtype=torch.bfloat16)
    assert _cos_sim(
        fia_mod._call_attn_mode("fia_bsh_split5", q_b2, k_48, v_48, 4, 2, scale),
        fia_mod._sdpa_bsnd_ref(q_b2, k_48, v_48, scale),
    ) > 0.9999

    # --- 2. MG4_ATTN_BACKEND=fia_split5 must NOT falsely report fia_split5 on skv=512! ---
    monkeypatch.setenv("MG4_ATTN_BACKEND", "fia_split5")
    monkeypatch.setattr(fia_mod, "_NPU_FIA_MODE", None)
    q1 = torch.randn(1, 3, 4, 32, dtype=torch.bfloat16)
    k_512 = torch.randn(1, 512, 4, 32, dtype=torch.bfloat16)
    v_512 = torch.randn(1, 512, 4, 32, dtype=torch.bfloat16)
    _ = ascend_attention(q1, k_512, v_512)
    assert get_attn_benchmark_summary()["cross"]["selected"] == "bsnd_tensor"

    k_8505 = torch.randn(1, 8505, 4, 32, dtype=torch.bfloat16)
    v_8505 = torch.randn(1, 8505, 4, 32, dtype=torch.bfloat16)
    _ = ascend_attention(q1, k_8505, v_8505)
    assert get_attn_benchmark_summary()["long"]["selected"] == "fia_split5"
    monkeypatch.delenv("MG4_ATTN_BACKEND", raising=False)

    # --- 3. Empty/malformed LSE rejection & BF16 LSE casting ---
    def _empty_lse_fia(*_a, **_kw):
        return (torch.zeros(5, 3, 4, 32, dtype=torch.bfloat16), torch.empty(0, dtype=torch.float32))

    monkeypatch.setattr(fia_mod, "torch_npu", SimpleNamespace(npu_fused_infer_attention_score=_empty_lse_fia))
    with pytest.raises(RuntimeError, match="empty/missing LSE"):
        fia_mod._call_attn_mode("fia_split5", q1, k_8505[:, :25], v_8505[:, :25], 4, 4, scale)

    # --- 4. lse_merge_split_kv: -inf NaN-free, non-contiguous, BF16 LSE, H==S explicit layout, Triton mock ---
    # 4a. Single -inf shard with Inf payload + all -inf row -> ZERO NaN!
    out_inf = torch.randn(6, 4, 4, 16, dtype=torch.bfloat16)  # B=2, P=3, S=4, H=4 (H==S!)
    out_inf[0] = float("inf")
    lse_inf = torch.randn(6, 4, 4, 1, dtype=torch.float32)
    lse_inf[0] = float("-inf")  # Shard 0 discarded (must NOT produce 0 * inf = NaN!)
    lse_inf[3:6, :, 0, :] = float("-inf")  # Batch 1, token 0: ALL shards -inf -> must output 0, not NaN!
    merged_inf = lse_merge_split_kv(out_inf.to(torch.bfloat16), lse_inf.to(torch.bfloat16), 3, lse_layout="bhsd")
    assert torch.isfinite(merged_inf).all()
    assert torch.all(merged_inf[1, 0] == 0.0)

    # 4b. H==S explicit lse_layout disambiguation + non-contiguous out_p & lse_p
    lse_bhsd = torch.randn(3, 4, 4, 1, dtype=torch.float32)
    lse_bshd = lse_bhsd.transpose(1, 2)  # non-contiguous!
    out_nc = torch.randn(3, 4, 16, 4, dtype=torch.bfloat16).transpose(2, 3)  # non-contiguous [3, 4, 4, 16]
    assert not out_nc.is_contiguous() and not lse_bshd.is_contiguous()
    m_bhsd = lse_merge_split_kv(out_nc, lse_bhsd, 3, lse_layout="bhsd")
    m_bshd = lse_merge_split_kv(out_nc, lse_bshd, 3, lse_layout="bshd")
    assert torch.equal(m_bhsd, m_bshd)

    # 4c. Triton failure in lse_merge_split_kv MUST report healthy=False & torch_ref_fallback!
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_TIER", {})
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_HEALTHY", {})
    monkeypatch.setattr(fused_mod, "_use_triton", lambda _d: True)
    monkeypatch.setattr(fused_mod, "triton", SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()))

    class _BoomLseKernel:
        def __getitem__(self, _g):
            def _run(*_a, **_kw):
                raise RuntimeError("simulated BiShengIR lse merge failure")
            return _run

    monkeypatch.setattr(fused_mod, "_mg4_lse_merge_split_kv_kernel", _BoomLseKernel(), raising=False)
    with pytest.warns(RuntimeWarning):
        m_fb = lse_merge_split_kv(out_nc.contiguous(), lse_bhsd, 3, lse_layout="bhsd")
    assert torch.equal(m_fb, m_bhsd)
    lse_spec = ("lse_merge_split_kv", 3, 4, 16, 16)
    assert fused_mod.get_triton_kernel_tiers()[lse_spec] == "torch_ref_fallback"
    assert fused_mod.get_triton_kernel_health()[lse_spec] is False

    # --- 5. multibuffer=False suppresses *_mb; multibuffer=True UB failure falls back cleanly ---
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_TIER", {})
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_HEALTHY", {})
    monkeypatch.setattr(fused_mod, "_npu_multibuffer_supported", lambda _d: True)
    monkeypatch.setattr(
        fused_mod,
        "_triton_launch_kwargs",
        lambda _d, *, multibuffer=False: {"num_stages": 1, "multibuffer": bool(multibuffer)},
    )

    class _MbBoomLN3x:
        def __getitem__(self, _g):
            def _run(x_ptr, y_ptr, e_ptr, mod_ptr, z_ptr, xo_ptr, *_a, **kw):
                if kw.get("multibuffer"):
                    raise RuntimeError("simulated UB overflow with multibuffer=True")
                zr, _ = fused_mod._ln_modulate_ref(x_ptr, e_ptr, mod_ptr, 1e-6, kw["SHIFT_K"], kw["SCALE_K"])
                z_ptr.copy_(zr)
            return _run

    monkeypatch.setattr(fused_mod, "_mg4_ln_modulate_3x1024_kernel", _MbBoomLN3x(), raising=False)
    monkeypatch.setattr(fused_mod, "_mg4_ln_modulate_1pass_kernel", _MbBoomLN3x(), raising=False)
    x3k = torch.randn(1, 2, 3072, dtype=torch.bfloat16)
    e3k = torch.randn(1, 1, 6, 3072, dtype=torch.bfloat16) * 0.1
    m3k = torch.randn(1, 6, 3072, dtype=torch.bfloat16) * 0.1
    z_ok, _ = ln_modulate(x3k, e3k, m3k, 1e-6, 0, 1)
    assert torch.isfinite(z_ok).all()
    assert fused_mod.get_triton_kernel_tiers()[("ln_modulate", False, 0, 1, True, 3072, 2)] == "3x1024"

    # When multibuffer is unsupported, NEVER probe or latch *_mb!
    monkeypatch.setattr(fused_mod, "_TRITON_SPEC_TIER", {})
    monkeypatch.setattr(fused_mod, "_npu_multibuffer_supported", lambda _d: False)
    _ = ln_modulate(x3k, e3k, m3k, 1e-6, 0, 1)
    assert fused_mod.get_triton_kernel_tiers()[("ln_modulate", False, 0, 1, True, 3072, 2)] == "3x1024"

    # --- 6. MG4_FAST_GELU=1 parity + NPUGraph gate & respects MG4_GELU_QUANT_BACKEND=native_split ---
    fake_fg_npu = SimpleNamespace(
        npu_fast_gelu=lambda t: F.gelu(t, approximate="tanh"),
        npu_dynamic_quant=lambda t: w8_mod._dynamic_quant_per_token_ref(t),
    )
    monkeypatch.setattr(fused_mod, "HAS_TORCH_NPU", True)
    monkeypatch.setattr(fused_mod, "torch_npu", fake_fg_npu)
    monkeypatch.setattr(fused_mod, "_is_npu_device", lambda _d: True)
    monkeypatch.setattr(fused_mod, "_GELU_QUANT_MODE", None)
    monkeypatch.setattr(fused_mod, "_probe_npu_graph_capturable", lambda *_a, **_kw: True)
    monkeypatch.setenv("MG4_FAST_GELU", "1")
    monkeypatch.setenv("MG4_GELU_QUANT_BACKEND", "native_split")
    _ = gelu_tanh_quant(torch.randn(1, 4, 64, dtype=torch.bfloat16))
    assert get_gelu_quant_mode() == "native_split"  # Explicit native_split MUST override MG4_FAST_GELU!

    monkeypatch.delenv("MG4_GELU_QUANT_BACKEND", raising=False)
    monkeypatch.setattr(fused_mod, "_GELU_QUANT_MODE", None)
    _ = gelu_tanh_quant(torch.randn(1, 4, 64, dtype=torch.bfloat16))
    assert get_gelu_quant_mode() == "native_fast_gelu_split"

    # If NPUGraph probe fails for npu_fast_gelu, falls back cleanly to native_split!
    monkeypatch.setattr(fused_mod, "_GELU_QUANT_MODE", None)
    monkeypatch.setattr(fused_mod, "_probe_npu_graph_capturable", lambda *_a, **_kw: False)
    _ = gelu_tanh_quant(torch.randn(1, 4, 64, dtype=torch.bfloat16))
    assert get_gelu_quant_mode() == "native_split"
    monkeypatch.delenv("MG4_FAST_GELU", raising=False)

    # --- 7. AscendBlockStackGraphs & AscendStatefulGraph degrade cleanly when allocator is poisoned ---
    class _StubStream:
        def __init__(self, device=None):
            pass
        def wait_stream(self, _o):
            pass
        def synchronize(self):
            pass

    class _StubCtx:
        def __init__(self, *_a, **_kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False

    class _BoomGraph:
        def capture_end(self):
            pass
        def reset(self):
            pass

    def _boom_graph_ctx(_g, **_kw):
        raise RuntimeError("captures_underway.empty() simulated capture crash")

    fake_dev_mod = SimpleNamespace(
        Stream=_StubStream,
        current_stream=lambda _d: _StubStream(),
        stream=lambda _s: _StubCtx(),
        synchronize=lambda _d=None: None,
        graph_pool_handle=lambda: object(),
        graph=_boom_graph_ctx,
    )
    monkeypatch.setattr(fia_mod, "_device_graph_backend", lambda _d: (fake_dev_mod, _BoomGraph))
    monkeypatch.setattr(fused_mod, "_NPU_GRAPH_ALLOCATOR_POISONED", False)

    # 7a. AscendStatefulGraph catches capture error, marks poisoned, and runs eager cleanly!
    mem = {0: torch.tensor([5.0])}
    def _s_step(val, mdict):
        mdict[0].add_(1.0)
        return val + mdict[0]
    with pytest.warns(RuntimeWarning):
        sg = AscendStatefulGraph(_s_step, torch.tensor([2.0]), mem)
    assert sg.graph is None
    assert is_npu_graph_allocator_poisoned() is True
    assert torch.equal(sg(torch.tensor([2.0]), mem), torch.tensor([8.0]))

    # 7b. AscendBlockStackGraphs sees poisoned=True and degrades to eager (0 crash, 0 captures)!
    m_small = AscendCausalWanModel(
        in_dim=32, dim=64, ffn_dim=128, freq_dim=32, text_dim=64, out_dim=16, num_heads=4, num_layers=1
    ).to(torch.bfloat16).eval()
    monkeypatch.setattr(fused_mod, "_use_triton", lambda _d: False)
    monkeypatch.setattr(fia_mod, "_is_npu_device", lambda _d: False)
    bsg = AscendBlockStackGraphs(m_small.blocks, ascend_fused_block, enable_graph=True)
    s_tok, cap_tok = 6, 12
    lay = [
        LayerBuffers(
            torch.zeros(1, cap_tok, 4, 16, dtype=torch.bfloat16),
            torch.zeros(1, cap_tok, 4, 16, dtype=torch.bfloat16),
            torch.zeros(1, 8, 4, 16, dtype=torch.bfloat16),
            torch.zeros(1, 8, 4, 16, dtype=torch.bfloat16),
            torch.zeros(1, s_tok, 64, dtype=torch.bfloat16),
        )
    ]
    rots = rope_rotations_fp32(precompute_rope_freqs_fp32(16, 16), 0, 1, 2, 3)
    with pytest.warns(RuntimeWarning):
        out_eager = bsg.run(lay, KVPlan(cap_tok - s_tok, cap_tok, 0), torch.randn(1, s_tok, 64, dtype=torch.bfloat16), torch.randn(1, 1, 6, 64, dtype=torch.bfloat16), rots)
    assert out_eager.shape == (1, s_tok, 64) and bsg.captures == 0
    monkeypatch.setattr(fused_mod, "_NPU_GRAPH_ALLOCATOR_POISONED", False)
