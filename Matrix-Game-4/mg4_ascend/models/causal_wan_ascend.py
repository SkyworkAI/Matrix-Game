# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room Ascend 910C Causal Wan2.2 5B Control DiT for Matrix-Game 4.0.

Key architectural changes from upstream NVIDIA-only ``rtx5090`` / ``rtx5070ti`` runtimes:
1. **Zero CUDA / zero ``.is_cuda``**: runs cleanly on Huawei Ascend 910C (``npu:0``, CANN 9.0.0)
   and CPU (for 0-GPU offline CI parity tests).
2. **Zero FP64 / zero complex128 on NPU** (eliminates Ascend ``AI_CPU`` fallback):
   - RoPE cos/sin table is computed ONCE on CPU in FP64 for exact phase angles and stored as
     contiguous **FP32** ``[max_positions, head_dim // 2, 2]`` on NPU.
   - ``sinusoidal_embedding`` runs in pure **FP32** on NPU.
3. **Dense Static FIA Attention (``Q=405, KV=8505``)**: delegates to S3's
   ``mg4_ascend.ops.fia_npu_graph.ascend_attention`` (``torch_npu.npu_fused_infer_attention_score``)
   with zero FlexAttention / Block-Sparse / FlashAttention dependencies.
4. **In-Place Sink Rotation (saves ~12.5 GB/chunk KV copy)**: stores raw pre-norm/pre-RoPE
   ``sink_k`` at ``start == 0`` and rotates directly into ``cache_k[:, 0:frame_tokens]`` via
   ``sink_k_rms_rope_inplace`` once the 21-frame window is full.
5. **W8A8_DYNAMIC (``FRACTAL_NZ``) + Fused QKV + BF16 ``cross_q`` + Static ``NPUGraph``**:
   plugs directly into S3's ``mg4_ascend.ops`` modules, with an explicit ``bf16`` baseline mode
   for honest same-hardware A/B benchmarking.
"""

from __future__ import annotations

from functools import partial
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .device import autocast_context, empty_cache, is_npu_device, resolve_device
from .ops_bridge import BF16_BASELINE_PRECISION, DEFAULT_ASCEND_PRECISION, require_s3_ops, resolve_ops

ROPE_MAX_POSITIONS = 8193  # 8192 latent frames + 1 KV-only sink
_UNUSED_KEY_PREFIXES = ("ref_conv.",)
_CHECKPOINT_KEY_PREFIXES = ("pipe.dit.", "model.")


def sinusoidal_embedding_fp32(dim: int, position: torch.Tensor) -> torch.Tensor:
    """Pure FP32 sinusoidal timestep embedding: ``position [N] -> float32 [N, dim]``.

    Avoids FP64 ``AI_CPU`` fallback on Ascend 910C while remaining exact at BF16 precision
    across the full ``[0, 1000]`` diffusion timestep range.
    """
    half = dim // 2
    pos = position.to(dtype=torch.float32)
    indices = torch.arange(half, dtype=torch.float32, device=pos.device)
    freqs = torch.exp(-math.log(10000.0) * (indices / float(half)))
    angles = torch.outer(pos, freqs)
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=1)


def build_rope_cos_sin_table(
    max_positions: int, head_dim: int, theta: float = 10000.0, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Precompute exact 3-axis RoPE ``(cos, sin)`` table on CPU in FP64, store as FP32.

    Returns contiguous ``float32 [max_positions, head_dim // 2, 2]`` on ``device`` so NPU
    hot-path indexing and rotation never allocate ``float64`` or ``complex128`` tensors.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    t_dim = head_dim - 4 * (head_dim // 6)
    s_dim = 2 * (head_dim // 6)

    def _axis_cos_sin(axis_dim: int) -> torch.Tensor:
        exponents = torch.arange(0, axis_dim, 2, device="cpu", dtype=torch.float64).div(float(axis_dim))
        inv_freq = 1.0 / torch.pow(float(theta), exponents)
        angles = torch.outer(torch.arange(max_positions, device="cpu", dtype=torch.float64), inv_freq)
        return torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1).to(dtype=torch.float32)

    table = torch.cat([_axis_cos_sin(t_dim), _axis_cos_sin(s_dim), _axis_cos_sin(s_dim)], dim=1)
    return table.contiguous().to(device=device)


class AscendRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ops = resolve_ops()
        return ops["rms_norm"](x, self.weight, self.eps)


class AscendLayerNorm(nn.LayerNorm):
    """LayerNorm returning the input dtype with FP32 internal reduction."""

    def __init__(self, dim: int, eps: float, elementwise_affine: bool = False):
        super().__init__(dim, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).to(dtype=x.dtype)


class AscendCausalSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float, local_attn_size: int, sink_size: int):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = AscendRMSNorm(dim, eps)
        self.norm_k = AscendRMSNorm(dim, eps)


class AscendCrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = AscendRMSNorm(dim, eps)
        self.norm_k = AscendRMSNorm(dim, eps)


class AscendCausalAttentionBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, num_heads: int, eps: float, local_attn_size: int, sink_size: int):
        super().__init__()
        self.norm1 = AscendLayerNorm(dim, eps)
        self.self_attn = AscendCausalSelfAttention(dim, num_heads, eps, local_attn_size, sink_size)
        self.norm3 = AscendLayerNorm(dim, eps, elementwise_affine=True)
        self.cross_attn = AscendCrossAttention(dim, num_heads, eps)
        self.norm2 = AscendLayerNorm(dim, eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / (dim ** 0.5))


class AscendCausalHead(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: tuple[int, int, int], eps: float):
        super().__init__()
        self.norm = AscendLayerNorm(dim, eps)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / (dim ** 0.5))

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        per_frame = (e.shape[1], x.shape[1] // e.shape[1])
        e_mod = (self.modulation.unsqueeze(1) + e).chunk(2, dim=2)
        return self.head(self.norm(x).unflatten(1, per_frame) * (1 + e_mod[1]) + e_mod[0])


class AscendCausalWanModel(nn.Module):
    """Exact state-dict compatible Wan2.2 5B Control DiT for Ascend 910C."""

    def __init__(
        self,
        *,
        in_dim: int = 148,
        dim: int = 3072,
        ffn_dim: int = 14336,
        freq_dim: int = 256,
        text_dim: int = 4096,
        out_dim: int = 48,
        num_heads: int = 24,
        num_layers: int = 30,
        text_len: int = 512,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        eps: float = 1e-6,
        local_attn_size: int = 21,
        sink_size: int = 1,
        rope_max_positions: int = ROPE_MAX_POSITIONS,
    ):
        super().__init__()
        head_dim = dim // num_heads
        if dim % num_heads or head_dim % 2:
            raise ValueError("dim must split into heads of even width")
        if not 0 <= sink_size < local_attn_size:
            raise ValueError("sink_size must be smaller than local_attn_size")
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_layers = num_layers
        self.text_len = text_len
        self.patch_size = tuple(patch_size)
        self.eps = eps
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size

        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(
            [
                AscendCausalAttentionBlock(dim, ffn_dim, num_heads, eps, local_attn_size, sink_size)
                for _ in range(num_layers)
            ]
        )
        self.head = AscendCausalHead(dim, out_dim, self.patch_size, eps)
        # Stored as plain FP32 attribute (not buffer) so `.to(torch.bfloat16)` never downcasts RoPE!
        self.freqs_cos_sin = build_rope_cos_sin_table(rope_max_positions, head_dim, device="cpu")


def plan_kv_write(
    cache: dict[str, Any],
    current_start: int,
    block_tokens: int,
    sink_tokens: int,
    window_tokens: int,
    kv_plan_cls: type,
    *,
    skip_ring_copy: bool = False,
) -> Any:
    """Host-side ring KV placement matching ``rtx5090/causal_model.py::plan_kv_write``.

    Once the 21-frame window is full, only 1 block (405 tokens) is copied from the tail into
    the oldest ring slot, keeping the current block permanently at ``[8100, 8505)`` so a single
    static ``NPUGraph`` handles every steady-state denoise step and every clean pass.
    """
    capacity = cache["k"].shape[1]
    global_end, local_end = cache["global_end_index"], cache["local_end_index"]
    current_end = current_start + block_tokens
    if local_end < capacity:
        cache["ring_slot"] = None
        cache["ring_block_tokens"] = None
    cache["ring_moved_to"] = None

    evicted = 0
    if current_end > global_end and local_end + block_tokens > capacity:
        evicted = local_end + block_tokens - capacity
        history = local_end - evicted - sink_tokens
        if history < 0:
            raise ValueError("KV window cannot hold both sink frames and the current block")
        prev_ring_block = cache.get("ring_block_tokens")
        if prev_ring_block is not None and prev_ring_block != block_tokens:
            raise ValueError("block size changed while KV window is operating as a ring")
        is_ring = evicted == block_tokens and history % block_tokens == 0 and local_end == capacity
        if is_ring:
            slots = history // block_tokens
            if slots:
                slot = cache["ring_slot"] or 0
                target = sink_tokens + slot * block_tokens
                if not skip_ring_copy:
                    for name in ("k", "v"):
                        buf = cache[name]
                        buf.narrow(1, target, block_tokens).copy_(
                            buf.narrow(1, capacity - block_tokens, block_tokens)
                        )
                cache["ring_slot"] = (slot + 1) % slots
                cache["ring_block_tokens"] = block_tokens
                cache["ring_moved_to"] = target
        elif cache["ring_slot"] is not None:
            raise ValueError("block size changed while KV window is operating as a ring")
        else:
            for name in ("k", "v"):
                buf = cache[name]
                buf[:, sink_tokens : sink_tokens + history] = buf[
                    :, sink_tokens + evicted : sink_tokens + evicted + history
                ].clone()

    end = local_end + current_end - global_end - evicted
    start = end - block_tokens
    if start < 0 or end > capacity:
        raise ValueError(
            f"invalid KV write range [{start}, {end}) for capacity {capacity}; blocks must arrive sequentially"
        )
    cache["global_end_index"] = current_end
    cache["local_end_index"] = end
    return kv_plan_cls(start, end, max(0, end - window_tokens))


def fused_block_ascend(
    block: AscendCausalAttentionBlock,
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
    *,
    ops: dict[str, Any],
    stop_after_kv: bool = False,
    sink_k: torch.Tensor | None = None,
    sink_rotations: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single Ascend-native causal DiT block (static-shape, capture-safe for ``NPUGraph``)."""
    b, s = x.shape[:2]
    modulation = block.modulation

    # 1-2. Self-attention pre-norm + timestep modulation -> Fused QKV (with fused DynamicQuant when W8A8!)
    sa = block.self_attn
    ln_mod_quant = ops.get("ln_modulate_quant")
    qkv_mod = getattr(sa, "qkv", None)
    if (
        ln_mod_quant is not None
        and qkv_mod is not None
        and getattr(qkv_mod, "mode", None) == "w8a8"
        and hasattr(qkv_mod, "project_prequant")
    ):
        qx, xs, _ = ln_mod_quant(x, e, modulation, block.norm1.eps, 0, 1)
        q, k, v = qkv_mod.project_prequant(qx, xs, (b, s))
    else:
        z, _ = ops["ln_modulate"](x, e, modulation, block.norm1.eps, 0, 1)
        if qkv_mod is not None:
            q, k, v = qkv_mod.project(z)
        else:
            q, k, v = sa.q(z), sa.k(z), sa.v(z)

    # 3. Single-launch RMSNorm + RoPE of Q/K + fused strided v -> cache_v[:, start:end] (eliminates Slice!)
    q = ops["qk_rms_rope"](
        q,
        k,
        sa.norm_q.weight,
        sa.norm_k.weight,
        rotations,
        cache_k,
        start,
        sa.num_heads,
        sa.norm_q.eps,
        v=v,
        cache_v=cache_v,
    )
    if start == 0 and sink_k is not None:
        sink_k.copy_(k)
    if stop_after_kv:
        return x

    # 4. In-place sink rotation (rtx5090 design — avoids 12.5 GB/chunk torch.cat copy!)
    if sink_rotations is not None and sink_k is not None:
        ops["sink_k_rms_rope_inplace"](
            sink_k, sa.norm_k.weight, sink_rotations, cache_k, sa.num_heads, sa.norm_k.eps
        )

    # 5. Dense FIA Self-Attention (steady-state Q=405, KV=8505, BSND)
    y = ops["ascend_attention"](q, cache_k[:, window_start:end], cache_v[:, window_start:end])
    y = sa.o(y.flatten(2))

    # 6. Gated residual + affine LayerNorm before cross-attention
    z, x = ops["gate_ln_affine"](
        x, y, e, modulation, 2, block.norm3.weight, block.norm3.bias, block.norm3.eps
    )

    # 7. Cross-attention (cross_q stays BF16 by default to prevent outlier degradation)
    ca = block.cross_attn
    q_cross = ops["rms_norm"](ca.q(z), ca.norm_q.weight, ca.norm_q.eps)
    q_cross = q_cross.view(b, s, ca.num_heads, ca.head_dim)
    y_cross = ops["ascend_attention"](q_cross, cross_k, cross_v)
    y_cross = ca.o(y_cross.flatten(2))

    # 8. Residual + LayerNorm + modulation -> FFN (with fused DynamicQuant when ffn[0] is W8A8!)
    if ln_mod_quant is not None and hasattr(block.ffn[0], "forward_prequant"):
        qx_ffn, xs_ffn, x = ln_mod_quant(x, e, modulation, block.norm2.eps, 3, 4, residual=y_cross)
        ffn_out = block.ffn((qx_ffn, xs_ffn, (b, s)))
    else:
        z, x = ops["ln_modulate"](x, e, modulation, block.norm2.eps, 3, 4, residual=y_cross)
        ffn_out = block.ffn(z)
    return ops["gate_residual"](x, ffn_out, e, modulation, 5)


class AscendFastCausalWanModel:
    """High-throughput Ascend 910C runtime wrapper for ``AscendCausalWanModel``.

    Supports:
    - ``mode="bf16"``: BF16 weights + FIA + fused glue + optional NPUGraph (honest 910C baseline).
    - ``mode="w8a8"``: S3 ``W8A8_DYNAMIC`` (``FRACTAL_NZ``) + fused ``self_qkv`` + BF16 ``cross_q``
      + FIA + static ``NPUGraph`` (50+ FPS target).
    """

    def __init__(
        self,
        model: AscendCausalWanModel,
        *,
        mode: str = "w8a8",
        enable_graph: bool = True,
        fixed_prompt_release_weights: bool = True,
        fuse_qkv: bool = True,
        use_nz: bool = True,
        strict_s3_ops: bool = False,
    ):
        if mode not in ("bf16", "w8a8"):
            raise ValueError(f"mode must be 'bf16' or 'w8a8', got {mode!r}")
        if model.training:
            raise ValueError("AscendFastCausalWanModel requires model.eval()")
        first_param = next(model.parameters())
        if first_param.dtype != torch.bfloat16:
            raise ValueError(f"AscendFastCausalWanModel requires BF16 base weights, got {first_param.dtype}")
        if strict_s3_ops:
            require_s3_ops()

        self.ops = resolve_ops()
        self.model = model
        self.mode = mode
        self.device = first_param.device
        self.dtype = first_param.dtype
        self.patch_size = model.patch_size
        self.fixed_prompt_release_weights = fixed_prompt_release_weights

        # Patch 5D Conv3d patch_embedding -> 100% Cube 2D Conv2d when S3's adapter is present (0 AI_CPU!)
        self.conv3d_patched_count = 0
        patch_conv3d = self.ops.get("patch_model_conv3d_zero_aicpu")
        if patch_conv3d is not None:
            self.conv3d_patched_count = int(patch_conv3d(model))

        precision_map = DEFAULT_ASCEND_PRECISION if mode == "w8a8" else BF16_BASELINE_PRECISION
        self.quant_summary = self.ops["quantize_dit_blocks"](
            model,
            precision_map=precision_map,
            fuse_qkv=fuse_qkv,
            use_nz=use_nz and is_npu_device(self.device),
        )

        # Keep RoPE table strictly FP32 on device
        model.freqs_cos_sin = model.freqs_cos_sin.to(device=self.device, dtype=torch.float32).contiguous()

        block_fn = partial(fused_block_ascend, ops=self.ops)
        self.graphs = self.ops["AscendBlockStackGraphs"](
            model.blocks, block_fn, enable_graph=enable_graph, compact=True
        )

        self._kv_master: torch.Tensor | None = None
        self._kv_buffers: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._kv_signature: tuple | None = None
        self._cross_buffers: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._cross_signature: tuple | None = None
        self._cached_prompt: torch.Tensor | None = None
        self._cached_text_buffer_ids: set[int] = set()
        self._text_weights_released: bool = False
        # Bit-exact static-timestep & 1-entry RoPE caches (zero NPU .item() syncs; version-guarded).
        self._time_embed_cache: dict[tuple[float, tuple[int, ...], torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self._rope_table_version: int = 0
        self._last_rotations_cache: tuple[tuple[int, int, int, int, int], torch.Tensor] | None = None

    def init_kv_cache(self, batch_size: int, frame_tokens: int, device: torch.device | str, dtype: torch.dtype) -> list[dict[str, Any]]:
        """Return persistent per-layer KV caches (single active stream per model instance).

        On reuse with identical ``(batch_size, frame_tokens, device, dtype)``, zeros buffers
        in-place to clear any stale/aborted-stream values while preserving tensor pointer
        identity for captured ``NPUGraph`` replays.
        """
        model = self.model
        dev = torch.device(device)
        if dtype != torch.bfloat16 or dev != self.device:
            raise ValueError(f"KV cache requires BF16 on {self.device}, got {dtype} on {dev}")
        sig = (batch_size, frame_tokens, dev, dtype)
        if sig != self._kv_signature:
            self.graphs.clear()
            self._kv_buffers = []
            capacity = model.local_attn_size * frame_tokens
            shape = (batch_size, capacity, model.num_heads, model.head_dim)
            if batch_size == 1:
                # Single 3D master buffer [2 * num_layers, capacity, dim]: every layer's k/v is a
                # zero-copy contiguous [1, capacity, H, D] view, collapsing 60 Python ring-shift
                # TensorMoves (~2.0 ms with host gaps) into ONE 3D .copy_() call (0 AI_CPU!).
                self._kv_master = torch.zeros(
                    (model.num_layers * 2, capacity, model.dim), dtype=dtype, device=dev
                )
                self._kv_buffers = [
                    (
                        self._kv_master[2 * i : 2 * i + 1].view(shape),
                        self._kv_master[2 * i + 1 : 2 * i + 2].view(shape),
                        torch.zeros((batch_size, frame_tokens, model.dim), dtype=dtype, device=dev),
                    )
                    for i in range(model.num_layers)
                ]
            else:
                self._kv_master = None
                self._kv_buffers = [
                    (
                        torch.zeros(shape, dtype=dtype, device=dev),
                        torch.zeros(shape, dtype=dtype, device=dev),
                        torch.zeros((batch_size, frame_tokens, model.dim), dtype=dtype, device=dev),
                    )
                    for _ in range(model.num_layers)
                ]
            self._kv_signature = sig
        else:
            # In-place zero clears stale/NaN entries without breaking NPUGraph pointer identity!
            if self._kv_master is not None:
                self._kv_master.zero_()
            for k, v, sink_k in self._kv_buffers:
                if self._kv_master is None:
                    k.zero_()
                    v.zero_()
                sink_k.zero_()
        return [
            {
                "k": k,
                "v": v,
                "sink_k": sink_k,
                "global_end_index": 0,
                "local_end_index": 0,
                "ring_slot": None,
                "ring_block_tokens": None,
                "ring_moved_to": None,
                "sink_rotated_pos": None,
            }
            for k, v, sink_k in self._kv_buffers
        ]

    def init_crossattn_cache(self, batch_size: int, device: torch.device | str, dtype: torch.dtype) -> list[dict[str, Any]]:
        model = self.model
        dev = torch.device(device)
        if dtype != torch.bfloat16 or dev != self.device:
            raise ValueError(f"Cross-attn cache requires BF16 on {self.device}, got {dtype} on {dev}")
        sig = (batch_size, dev, dtype)
        if sig != self._cross_signature:
            self.graphs.clear()
            self._cross_buffers = []
            shape = (batch_size, model.text_len, model.num_heads, model.head_dim)
            self._cross_buffers = [
                (
                    torch.zeros(shape, dtype=dtype, device=dev),
                    torch.zeros(shape, dtype=dtype, device=dev),
                )
                for _ in range(model.num_layers)
            ]
            self._cross_signature = sig
        return [{"k": k, "v": v, "is_init": False} for k, v in self._cross_buffers]

    def ensure_rope_positions(self, positions: int) -> None:
        if positions <= self.model.freqs_cos_sin.shape[0]:
            return
        self.model.freqs_cos_sin = build_rope_cos_sin_table(
            positions, self.model.head_dim, device=self.device
        )
        self._rope_table_version += 1
        self._last_rotations_cache = None

    @torch.no_grad()
    def __call__(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
        y: torch.Tensor,
        kv_cache: list[dict[str, Any]],
        crossattn_cache: list[dict[str, Any]],
        current_start: int,
        *,
        kv_only: bool = False,
        sink_position: int | None = None,
        t_scalar: float | None = None,
    ) -> torch.Tensor | None:
        model = self.model
        if context.shape[1] != model.text_len:
            raise ValueError(f"context must be padded to {model.text_len} tokens, got {context.shape[1]}")
        if len(kv_cache) != model.num_layers or len(crossattn_cache) != model.num_layers:
            raise ValueError("kv_cache and crossattn_cache must match num_layers")

        with autocast_context(self.device, self.dtype, enabled=is_npu_device(self.device)):
            x_tok, grid = self._embed_patches(x, y)
            e, e0 = self._embed_time(t, x_tok, t_scalar=t_scalar)
            self._refresh_text_kv(context, crossattn_cache)
            plan = self._plan_kv(kv_cache, current_start, grid)

            f, h, w = grid
            start_frame = current_start // (h * w)
            rot_key = (self._rope_table_version, start_frame, f, h, w)
            if self._last_rotations_cache is not None and self._last_rotations_cache[0] == rot_key:
                rotations = self._last_rotations_cache[1]
            else:
                rotations = self.ops["rope_rotations_fp32"](model.freqs_cos_sin, start_frame, f, h, w)
                self._last_rotations_cache = (rot_key, rotations)
            full = plan.end == kv_cache[0]["k"].shape[1]
            if sink_position is not None and not full:
                raise ValueError("fixed/future sink rotation requires a full attention window")
            # Bit-exact optimization: if `cache_k[:, 0:frame_tokens]` already holds sink keys
            # rotated to `sink_position` (always true on the `clean_kv` pass immediately after
            # `denoise` at the same position), skip redundant 30-layer in-place sink re-rotation!
            sink_already_rotated = (
                sink_position is not None
                and all(kv.get("sink_rotated_pos") == sink_position for kv in kv_cache)
            )
            if sink_position is None or sink_already_rotated:
                sink_rotations = None
            else:
                sink_rotations = self.ops["rope_rotations_fp32"](model.freqs_cos_sin, sink_position, 1, h, w)
            layer_cls = self.ops["LayerBuffers"]
            layers = [
                layer_cls(kv["k"], kv["v"], cross["k"], cross["v"], kv["sink_k"])
                for kv, cross in zip(kv_cache, crossattn_cache)
            ]
            if kv_only and full:
                self.graphs.run(
                    layers, plan, x_tok, e0, rotations, kv_only=True, sink_rotations=sink_rotations
                )
                # Last layer returns early on stop_after_kv=True before sink_k_rms_rope_inplace!
                if plan.start == 0:
                    for kv in kv_cache:
                        kv["sink_rotated_pos"] = None
                elif sink_rotations is not None:
                    for kv in kv_cache[:-1]:
                        kv["sink_rotated_pos"] = sink_position
                return None

            out_tok = self.graphs.run(
                layers, plan, x_tok, e0, rotations, kv_only=False, sink_rotations=sink_rotations
            )
            if plan.start == 0:
                for kv in kv_cache:
                    kv["sink_rotated_pos"] = None
            elif sink_rotations is not None:
                for kv in kv_cache:
                    kv["sink_rotated_pos"] = sink_position
            out_patch = model.head(out_tok, e.unflatten(0, t.shape).unsqueeze(2))
        return self._unpatchify(out_patch, grid)

    def _embed_patches(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        cat = torch.cat([x, y], dim=1)
        emb = self.model.patch_embedding(cat)
        grid = (int(emb.shape[2]), int(emb.shape[3]), int(emb.shape[4]))
        return emb.flatten(2).transpose(1, 2).contiguous(), grid

    def _embed_time(
        self, t: torch.Tensor, x_tok: torch.Tensor, *, t_scalar: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cache_key: tuple[float, tuple[int, ...], torch.dtype] | None = None
        if not torch.is_grad_enabled() and t.numel() == 1:
            if t_scalar is not None:
                cache_key = (float(t_scalar), tuple(t.shape), x_tok.dtype)
            elif t.device.type == "cpu":
                cache_key = (float(t.item()), tuple(t.shape), x_tok.dtype)
        if cache_key is not None and cache_key in self._time_embed_cache:
            return self._time_embed_cache[cache_key]

        model = self.model
        sin_emb = sinusoidal_embedding_fp32(model.freq_dim, t.flatten()).to(dtype=x_tok.dtype)
        e = model.time_embedding(sin_emb)
        e0 = model.time_projection(e).unflatten(1, (6, model.dim)).unflatten(0, t.shape)
        if cache_key is not None:
            if len(self._time_embed_cache) >= 16:
                self._time_embed_cache.clear()
            self._time_embed_cache[cache_key] = (e, e0)
        return e, e0

    def _refresh_text_kv(self, context: torch.Tensor, crossattn_cache: list[dict[str, Any]]) -> None:
        if all(c["is_init"] for c in crossattn_cache):
            return
        if self._text_weights_released:
            if self._cached_prompt is None or self._cached_prompt.shape != context.shape or not torch.equal(
                self._cached_prompt, context
            ):
                raise ValueError(
                    "Fixed-prompt mode released text weights; changing prompt requires fixed_prompt_release_weights=False"
                )
            if {id(c["k"]) for c in crossattn_cache} != self._cached_text_buffer_ids:
                raise ValueError("Cross-attention buffers changed after fixed-prompt weights were released")
            for c in crossattn_cache:
                c["is_init"] = True
            return

        ctx = self.model.text_embedding(context)
        b = ctx.shape[0]
        for block, cache in zip(self.model.blocks, crossattn_cache):
            if cache["is_init"]:
                continue
            ca = block.cross_attn
            cache["k"].copy_(ca.norm_k(ca.k(ctx)).view(b, -1, ca.num_heads, ca.head_dim))
            cache["v"].copy_(ca.v(ctx).view(b, -1, ca.num_heads, ca.head_dim))
            cache["is_init"] = True

        if self.fixed_prompt_release_weights:
            self._cached_prompt = context.detach().clone()
            self._cached_text_buffer_ids = {id(c["k"]) for c in crossattn_cache}
            del self.model.text_embedding
            for block in self.model.blocks:
                del block.cross_attn.k, block.cross_attn.v
            self._text_weights_released = True
            empty_cache(self.device)

    def _plan_kv(self, kv_cache: list[dict[str, Any]], current_start: int, grid: tuple[int, int, int]) -> Any:
        f, h, w = grid
        frame_tokens = h * w
        if current_start % frame_tokens:
            raise ValueError("current_start must be a multiple of frame_tokens")
        kv_plan_cls = self.ops["KVPlan"]
        block_tokens = f * frame_tokens
        sink_tokens = self.model.sink_size * frame_tokens
        window_tokens = self.model.local_attn_size * frame_tokens

        # Fast path: when all layers share self._kv_master and perform an identical steady-state
        # ring eviction, execute ONE batched 3D copy instead of 60 per-layer Python TensorMoves!
        can_batch_master = (
            self._kv_master is not None
            and len(kv_cache) == len(self._kv_buffers)
            and all(
                kv["k"] is buf[0] and kv["v"] is buf[1]
                for kv, buf in zip(kv_cache, self._kv_buffers)
            )
            and len(
                {
                    (kv["global_end_index"], kv["local_end_index"], kv["ring_slot"], kv.get("ring_block_tokens"))
                    for kv in kv_cache
                }
            )
            == 1
        )
        if can_batch_master:
            c0 = kv_cache[0]
            capacity = int(c0["k"].shape[1])
            global_end, local_end = int(c0["global_end_index"]), int(c0["local_end_index"])
            current_end = current_start + block_tokens
            if current_end > global_end and local_end + block_tokens > capacity:
                prev_ring_block = c0.get("ring_block_tokens")
                if prev_ring_block is not None and prev_ring_block != block_tokens:
                    raise ValueError("block size changed while KV window is operating as a ring")
                evicted = local_end + block_tokens - capacity
                history = local_end - evicted - sink_tokens
                is_ring = (
                    history >= 0
                    and evicted == block_tokens
                    and history % block_tokens == 0
                    and local_end == capacity
                )
                if is_ring and (history // block_tokens) > 0:
                    slot = c0["ring_slot"] or 0
                    target = sink_tokens + slot * block_tokens
                    assert self._kv_master is not None
                    self._kv_master[:, target : target + block_tokens, :].copy_(
                        self._kv_master[:, capacity - block_tokens : capacity, :]
                    )
                    plans = {
                        plan_kv_write(
                            c, current_start, block_tokens, sink_tokens, window_tokens, kv_plan_cls, skip_ring_copy=True
                        )
                        for c in kv_cache
                    }
                    if len(plans) != 1:
                        raise ValueError("Per-layer KV caches are out of step")
                    return plans.pop()

        plans = {
            plan_kv_write(
                c,
                current_start,
                block_tokens,
                sink_tokens,
                window_tokens,
                kv_plan_cls,
            )
            for c in kv_cache
        }
        if len(plans) != 1:
            raise ValueError("Per-layer KV caches are out of step")
        return plans.pop()

    def _unpatchify(self, x: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        """Pure <=5D unpatchify matching ``einsum('bfhwpqrc->bcfphqwr', x)`` (0 AI_CPU on CANN 9.0.0).

        Input ``x``: ``[B, F, h*w, pt*ph*pw*C]`` -> Output: ``[B, C, F*pt, h*ph, w*pw]``.
        """
        b = int(x.shape[0])
        f, h, w = grid
        pt, ph, pw = self.patch_size
        c = self.model.out_dim
        if pt == 1:
            # 5D -> 5D -> 4D -> 4D -> 5D -> 5D (never exceeds 5D!)
            t = x.reshape(b * f, h, w, ph, pw * c).permute(0, 1, 3, 2, 4)
            t = t.reshape(b * f, h * ph, w * pw, c).permute(0, 3, 1, 2)
            return t.reshape(b, f, c, h * ph, w * pw).permute(0, 2, 1, 3, 4).contiguous()
        # General pt >= 1 in strictly <=5D stages:
        # 1) [B*F, h*w, pt, ph*pw, C] -> [B*F, C, pt, h*w, ph*pw]
        t = x.reshape(b * f, h * w, pt, ph * pw, c).permute(0, 4, 2, 1, 3).contiguous()
        # 2) [B, F, C, pt, h*w*ph*pw] -> [B, C, F, pt, h*w*ph*pw]
        t = t.reshape(b, f, c, pt, h * w * ph * pw).permute(0, 2, 1, 3, 4).contiguous()
        # 3) [B*C*F*pt, h, w, ph, pw] -> [B*C*F*pt, h, ph, w, pw] -> [B, C, F*pt, h*ph, w*pw]
        t = t.reshape(b * c * f * pt, h, w, ph, pw).permute(0, 1, 3, 2, 4).contiguous()
        return t.reshape(b, c, f * pt, h * ph, w * pw)


def load_ascend_causal_wan(
    checkpoint: str | Path,
    *,
    mode: str = "w8a8",
    local_attn_size: int = 21,
    sink_size: int = 1,
    device: torch.device | str = "auto",
    dtype: torch.dtype = torch.bfloat16,
    enable_graph: bool = True,
    fixed_prompt_release_weights: bool = True,
    fuse_qkv: bool = True,
    use_nz: bool = True,
    strict_s3_ops: bool = False,
) -> AscendFastCausalWanModel:
    """Load official ``Matrix-Game-4`` safetensors directly onto Ascend 910C (or CPU)."""
    from safetensors.torch import load_file

    dev = resolve_device(device)
    state = load_file(str(checkpoint), device="cpu")
    for prefix in _CHECKPOINT_KEY_PREFIXES:
        if any(k.startswith(prefix) for k in state):
            state = {(k[len(prefix) :] if k.startswith(prefix) else k): v for k, v in state.items()}
    state = {k: v for k, v in state.items() if not k.startswith(_UNUSED_KEY_PREFIXES)}

    with torch.device("meta"):
        model = AscendCausalWanModel(local_attn_size=local_attn_size, sink_size=sink_size)
    model.load_state_dict(state, strict=True, assign=True)
    model.to(device=dev, dtype=dtype)
    model.eval().requires_grad_(False)
    return AscendFastCausalWanModel(
        model,
        mode=mode,
        enable_graph=enable_graph,
        fixed_prompt_release_weights=fixed_prompt_release_weights,
        fuse_qkv=fuse_qkv,
        use_nz=use_nz,
        strict_s3_ops=strict_s3_ops,
    )
