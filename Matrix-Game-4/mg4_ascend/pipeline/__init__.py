# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend 910C streaming inference pipeline for Matrix-Game 4.0."""

from .ascend_stream import (
    CASTLE_DEFAULT_PROMPT,
    CONTROL_PAD_CHANNELS,
    DEFAULT_HEIGHT,
    DEFAULT_LATENT_CHANNELS,
    DEFAULT_WIDTH,
    TIMESTEP_SHIFT,
    WINDOW,
    AscendChunk,
    AscendFastStream,
    StubTAEHV,
    crop_and_resize_rgb,
    encode_sink_image_taehv,
    frames_to_tensor,
    load_or_encode_prompt_embeds,
    run_zero_aicpu_profiler_gate,
    tensor_to_uint8,
    warm_up_ascend_stream,
)
from .scheduler_ascend import (
    FUTURE_SINK_OFFSET,
    SINK_ROPE_MODES,
    FlowMatchSchedulerAscend,
    check_sink_rope_mode,
    rope_positions_needed,
    rotated_sink_position,
    warp_steps,
)

__all__ = [
    "AscendChunk",
    "AscendFastStream",
    "CASTLE_DEFAULT_PROMPT",
    "CONTROL_PAD_CHANNELS",
    "DEFAULT_HEIGHT",
    "DEFAULT_LATENT_CHANNELS",
    "DEFAULT_WIDTH",
    "FUTURE_SINK_OFFSET",
    "FlowMatchSchedulerAscend",
    "SINK_ROPE_MODES",
    "StubTAEHV",
    "TIMESTEP_SHIFT",
    "WINDOW",
    "check_sink_rope_mode",
    "crop_and_resize_rgb",
    "encode_sink_image_taehv",
    "frames_to_tensor",
    "load_or_encode_prompt_embeds",
    "rope_positions_needed",
    "rotated_sink_position",
    "run_zero_aicpu_profiler_gate",
    "tensor_to_uint8",
    "warm_up_ascend_stream",
    "warp_steps",
]
