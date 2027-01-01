# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU / CPU device abstraction for Matrix-Game 4.0 (zero CUDA dependencies)."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import warnings

import torch

_TORCH_NPU_CACHE: Any = None
_TORCH_NPU_CHECKED: bool = False


def get_torch_npu() -> Any | None:
    """Lazily import ``torch_npu`` if installed; returns ``None`` on 0-GPU / CPU hosts."""
    global _TORCH_NPU_CACHE, _TORCH_NPU_CHECKED
    if not _TORCH_NPU_CHECKED:
        try:
            import torch_npu  # type: ignore[import-not-found]
            _TORCH_NPU_CACHE = torch_npu
        except ImportError:
            _TORCH_NPU_CACHE = None
        _TORCH_NPU_CHECKED = True
    return _TORCH_NPU_CACHE


def is_npu_available() -> bool:
    """Return True iff ``torch_npu`` is importable and at least one NPU is visible."""
    if get_torch_npu() is None:
        return False
    npu_mod = getattr(torch, "npu", None)
    return bool(npu_mod is not None and npu_mod.is_available())


def is_npu_device(device: torch.device | str | None) -> bool:
    if device is None:
        return False
    return torch.device(device).type == "npu"


def resolve_device(device: torch.device | str | None = None) -> torch.device:
    """Resolve explicit device string or auto-select ``npu:0`` -> ``cpu``."""
    if device is not None and str(device) != "auto":
        dev = torch.device(device)
        if dev.type == "npu" and not is_npu_available():
            raise RuntimeError(
                f"Requested device '{dev}', but torch_npu / Ascend NPU is unavailable in this environment."
            )
        return dev
    if is_npu_available():
        return torch.device("npu:0")
    return torch.device("cpu")


def device_synchronize(device: torch.device | str | None = None) -> None:
    if is_npu_device(device) and is_npu_available():
        torch.npu.synchronize(torch.device(device))


def empty_cache(device: torch.device | str | None = None) -> None:
    if is_npu_device(device) and is_npu_available():
        torch.npu.empty_cache()


def current_stream(device: torch.device | str | None = None) -> Any | None:
    if is_npu_device(device) and is_npu_available():
        return torch.npu.current_stream(torch.device(device))
    return None


def create_stream(device: torch.device | str | None = None) -> Any | None:
    if is_npu_device(device) and is_npu_available():
        return torch.npu.Stream(device=torch.device(device))
    return None


def stream_context(stream: Any | None) -> Any:
    if stream is not None and is_npu_available():
        return torch.npu.stream(stream)
    return nullcontext()


class AscendEvent:
    """Uniform timing/sync event wrapping ``torch.npu.Event`` on NPU or ``perf_counter`` on CPU."""

    def __init__(self, device: torch.device | str, *, enable_timing: bool = False):
        self._device = torch.device(device)
        self._enable_timing = enable_timing
        self._ts: float | None = None
        if is_npu_device(self._device) and is_npu_available():
            self._impl = torch.npu.Event(enable_timing=enable_timing)
        else:
            self._impl = None

    def record(self, stream: Any | None = None) -> None:
        if self._impl is not None:
            if stream is not None:
                self._impl.record(stream)
            else:
                self._impl.record()
        else:
            import time
            self._ts = time.perf_counter()

    def synchronize(self) -> None:
        if self._impl is not None:
            self._impl.synchronize()

    def elapsed_time(self, end_event: "AscendEvent") -> float:
        """Elapsed milliseconds between ``self`` and ``end_event``."""
        if self._impl is not None and end_event._impl is not None:
            return float(self._impl.elapsed_time(end_event._impl))
        if self._ts is None or end_event._ts is None:
            return 0.0
        return (end_event._ts - self._ts) * 1000.0


def autocast_context(device: torch.device | str, dtype: torch.dtype, *, enabled: bool = True) -> Any:
    dev = torch.device(device)
    if not enabled or dtype not in (torch.bfloat16, torch.float16):
        return nullcontext()
    if dev.type == "npu":
        return torch.amp.autocast(device_type="npu", dtype=dtype, enabled=True)
    if dev.type == "cpu" and dtype == torch.bfloat16:
        return torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True)
    return nullcontext()


def set_npu_deterministic_compile_flags() -> None:
    """Apply Ascend 910C recommended runtime flags.

    - ``jit_compile=False``: use CANN binary kernels (zero runtime compilation stalls).
    - ``allow_internal_format=False``: keep global ops (especially TAEHV ``Conv2D``) on modern
      ``aclnn`` so ``NPUGraph`` capture succeeds and avoids legacy ``aclop`` ``TransData`` churn.
      (S3's ``w8a8_linear.py`` scopes ``allow_internal_format=True`` strictly around one-time
      ``FRACTAL_NZ`` weight conversion and restores ``False`` immediately afterward.)
    """
    torch_npu = get_torch_npu()
    if torch_npu is None or not is_npu_available():
        return
    try:
        torch_npu.npu.set_compile_mode(jit_compile=False)
    except Exception:
        pass
    try:
        torch_npu.npu.config.allow_internal_format = False
    except Exception:
        pass
    try:
        c_mod = getattr(torch_npu, "_C", None)
        set_opt = getattr(c_mod, "_npu_setOption", None) if c_mod is not None else None
        if callable(set_opt):
            set_opt({"ALLOW_INTERNAL_FORMAT": "disable"})
    except Exception as exc:
        warnings.warn(
            f"torch_npu._C._npu_setOption(ALLOW_INTERNAL_FORMAT=disable) failed: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )


def pin_memory_if_npu(device: torch.device | str) -> bool:
    """Only request pinned host memory when running on an NPU device."""
    return is_npu_device(device) and is_npu_available()


def max_memory_allocated_mb(device: torch.device | str | None = None) -> float:
    if is_npu_device(device) and is_npu_available():
        try:
            return float(torch.npu.max_memory_allocated(torch.device(device))) / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    return 0.0


def reset_peak_memory_stats(device: torch.device | str | None = None) -> None:
    if is_npu_device(device) and is_npu_available():
        try:
            torch.npu.reset_peak_memory_stats(torch.device(device))
        except Exception:
            pass
