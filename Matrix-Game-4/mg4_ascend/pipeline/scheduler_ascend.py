# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-FP32 FlowMatch scheduler and sink RoPE policies for Ascend 910C (zero FP64 AI_CPU)."""

from __future__ import annotations

from typing import Sequence

import torch

SINK_ROPE_MODES: tuple[str, ...] = ("absolute", "fixed", "future")
FUTURE_SINK_OFFSET: int = 11


def check_sink_rope_mode(mode: str | None) -> None:
    if mode not in (None,) + SINK_ROPE_MODES:
        raise ValueError(f"sink_rope_mode must be one of {SINK_ROPE_MODES}, got {mode!r}")


def rotated_sink_position(mode: str | None, position: int, window: int) -> int | None:
    """Return frame index to re-rotate sink keys into once the window is full, else None."""
    check_sink_rope_mode(mode)
    if mode in (None, "absolute") or position <= window:
        return None
    if mode == "fixed":
        return position - window
    return position + FUTURE_SINK_OFFSET


def rope_positions_needed(mode: str | None, positions: int) -> int:
    check_sink_rope_mode(mode)
    return positions + (FUTURE_SINK_OFFSET if mode == "future" else 0)


class FlowMatchSchedulerAscend:
    """FlowMatch scheduler matching upstream ``Matrix-Game-4`` with pure-FP32 device tables."""

    def __init__(
        self,
        num_inference_steps: int = 100,
        num_train_timesteps: int = 1000,
        shift: float = 5.0,
        sigma_max: float = 1.0,
        sigma_min: float = 0.0,
        extra_one_step: bool = True,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.shift = float(shift)
        self.sigma_max = float(sigma_max)
        self.sigma_min = float(sigma_min)
        self.extra_one_step = bool(extra_one_step)
        self.sigmas = torch.empty(0, dtype=torch.float32)
        self.timesteps = torch.empty(0, dtype=torch.float32)
        self._dev_cache: tuple[torch.device, torch.Tensor, torch.Tensor] | None = None
        self.set_timesteps(num_inference_steps)

    def set_timesteps(self, num_inference_steps: int = 1000, denoising_strength: float = 1.0) -> None:
        sigma_start = self.sigma_min + (self.sigma_max - self.sigma_min) * denoising_strength
        if self.extra_one_step:
            sigmas = torch.linspace(sigma_start, self.sigma_min, num_inference_steps + 1, dtype=torch.float32)[:-1]
        else:
            sigmas = torch.linspace(sigma_start, self.sigma_min, num_inference_steps, dtype=torch.float32)
        sigmas = self.shift * sigmas / (1.0 + (self.shift - 1.0) * sigmas)
        self.sigmas = sigmas.contiguous()
        self.timesteps = (self.sigmas * float(self.num_train_timesteps)).contiguous()
        self._dev_cache = None

    def add_noise(
        self, original_samples: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor
    ) -> torch.Tensor:
        if timestep.ndim == 2:
            timestep = timestep.flatten(0, 1)
        dev = noise.device
        if self._dev_cache is None or self._dev_cache[0] != dev:
            self._dev_cache = (
                dev,
                self.sigmas.to(device=dev, dtype=torch.float32),
                self.timesteps.to(device=dev, dtype=torch.float32),
            )
        _, sigmas, timesteps = self._dev_cache
        tid = torch.argmin((timesteps.unsqueeze(0) - timestep.float().unsqueeze(1)).abs(), dim=1)
        sigma = sigmas.index_select(0, tid).reshape(-1, 1, 1, 1)
        sample = (1.0 - sigma) * original_samples.float() + sigma * noise.float()
        return sample.to(dtype=noise.dtype)


def warp_steps(scheduler: FlowMatchSchedulerAscend, steps: Sequence[int] | None) -> torch.Tensor | None:
    """Match upstream ``warp_steps``: ``1000/750/500/250 -> scheduler.timesteps[1000 - s]``."""
    if steps is None:
        return None
    idx = torch.as_tensor(list(steps), dtype=torch.long)
    timesteps = torch.cat((scheduler.timesteps.cpu().float(), torch.tensor([0.0], dtype=torch.float32)))
    out = timesteps[1000 - idx]
    if out.numel() > 0 and out[-1] == 0:
        out = out[:-1]
    return out
