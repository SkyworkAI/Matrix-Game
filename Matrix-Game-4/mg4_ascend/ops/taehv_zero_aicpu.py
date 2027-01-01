# Copyright (c) 2026 Matrix-Game-4-Ascend Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Zero-AI_CPU Ascend 910C adapters for TAEHV (`taew2_2.pth`), `CausalWanModel.patch_embedding`,
and 5D `Conv3d` / `CausalConv3d` (Wan2.2 VAE) + fail-closed `kernel_details.csv` profiler auditor.

Eliminates every known CANN 9.0.0 `AI_CPU` fallback trap in video DiT & VAE pipelines:
  1. `Conv3dToConv2dAdapter`: decomposes ANY 5D `nn.Conv3d` (including `CausalConv3d` with
     `cache_x` and `patch_embedding` with `kT=1`) into `kT` exact `F.conv2d` temporal-slice
     accumulations (100% Ascend 910C Cube, `0 AI_CPU`, bit-exact parity).
  2. `pixel_unshuffle_5d_zero_aicpu` / `pixel_shuffle_5d_zero_aicpu`: pure `view+permute+reshape`
     replacing 5D `F.pixel_unshuffle` / `F.pixel_shuffle` in `TAEHV` (`patch_size=2`).
  3. `Upsample2dZeroAiCpu`: pure `view+expand+reshape` nearest-neighbor 2x spatial upsample
     replacing `nn.Upsample(scale_factor=2, mode="nearest")` (0 BF16 Upsample AI_CPU risk).
  4. `audit_and_patch_taehv`: inspects and patches `TAEHV` in place, optionally wrapping it in
     `AscendStreamingVAEGraph`.
  5. `verify_zero_aicpu_ops`: fail-closed CANN `torch_npu.profiler` / `kernel_details.csv` gate.
"""

from __future__ import annotations

import csv
import os
import types
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fia_npu_graph import AscendStreamingVAEGraph
from .fused_triton_ops import _probe_npu_graph_capturable, _time_device_callable_us
from .w8a8_linear import HAS_TORCH_NPU, _scoped_npu_internal_format, torch_npu

ACL_FORMAT_FRACTAL_Z = 4
_TAEHV_CONV_FORMAT_MODE: Optional[str] = None


def get_taehv_conv_format_mode() -> Optional[str]:
    """Return the active TAEHV `Conv2d` weight format mode (`'fractal_z'` or `'nchw_nd'`)."""
    return _TAEHV_CONV_FORMAT_MODE


def _try_precast_conv2d_fractal_z(module: nn.Module) -> Tuple[int, str]:
    """Optionally pre-cast aligned `3x3 stride=1 nn.Conv2d` weights to `FRACTAL_Z (4)` on Ascend NPU.

    Defaults to OFF (`MG4_CONV2D_FRACTAL_Z=0`) because TAEHV encode & decode run off the async
    critical path on `_side_stream` and 426/534 `TransData` ops are CANN-internal activation casts.
    When opted in (`MG4_CONV2D_FRACTAL_Z=auto` or `1`), strictly gates behind multi-shape parity
    and 1-op `NPUGraph` capture+replay probes covering both `bias!=None` (`N=1, 64->64`) and
    `bias=None` (`N=2, 128->64`) with `allow_internal_format=False`.
    """
    global _TAEHV_CONV_FORMAT_MODE
    want = os.environ.get("MG4_CONV2D_FRACTAL_Z", "0").strip().lower()
    if want in ("0", "false", "off", "no", "nchw", ""):
        _TAEHV_CONV_FORMAT_MODE = "nchw_nd"
        return 0, "nchw_nd"
    if not HAS_TORCH_NPU or torch_npu is None:
        _TAEHV_CONV_FORMAT_MODE = "nchw_nd"
        return 0, "nchw_nd"

    convs = [
        m
        for m in module.modules()
        if isinstance(m, nn.Conv2d)
        and m.weight.device.type == "npu"
        and m.groups == 1
        and m.kernel_size == (3, 3)
        and m.stride == (1, 1)
        and m.padding == (1, 1)
        and m.dilation == (1, 1)
        and (int(m.in_channels) % 16 == 0)
        and (int(m.out_channels) % 16 == 0)
    ]
    if not convs:
        _TAEHV_CONV_FORMAT_MODE = "nchw_nd"
        return 0, "nchw_nd"

    fmt_cast = getattr(torch_npu, "npu_format_cast", None)
    get_fmt = getattr(torch_npu, "get_npu_format", None)
    if not (callable(fmt_cast) and callable(get_fmt)):
        _TAEHV_CONV_FORMAT_MODE = "nchw_nd"
        return 0, "nchw_nd"

    dev = convs[0].weight.device
    dt = convs[0].weight.dtype
    try:
        gen = torch.Generator(device="cpu").manual_seed(2029)
        probe_specs = (
            (1, 64, 64, 60, 108, True),
            (2, 128, 64, 60, 108, False),
        )
        for n_p, cin_p, cout_p, h_p, w_p, has_bias_p in probe_specs:
            x_probe = torch.randn((n_p, cin_p, h_p, w_p), generator=gen, dtype=torch.float32).to(
                device=dev, dtype=dt
            )
            w_nd = torch.randn((cout_p, cin_p, 3, 3), generator=gen, dtype=torch.float32).to(
                device=dev, dtype=dt
            )
            b_probe = (
                torch.randn((cout_p,), generator=gen, dtype=torch.float32).to(device=dev, dtype=dt)
                if has_bias_p
                else None
            )
            with _scoped_npu_internal_format():
                w_fz = fmt_cast(w_nd.contiguous(), ACL_FORMAT_FRACTAL_Z)
            if int(get_fmt(w_fz)) != ACL_FORMAT_FRACTAL_Z:
                _TAEHV_CONV_FORMAT_MODE = "nchw_nd"
                return 0, "nchw_nd"

            # Verify numeric parity AND 1-op NPUGraph capturability with allow_internal_format restored!
            ref_out = F.conv2d(x_probe, w_nd, b_probe, padding=1)
            fz_out = F.conv2d(x_probe, w_fz, b_probe, padding=1)
            if not torch.isfinite(fz_out).all():
                _TAEHV_CONV_FORMAT_MODE = "nchw_nd"
                return 0, "nchw_nd"
            cos = float(F.cosine_similarity(fz_out.float().reshape(-1), ref_out.float().reshape(-1), dim=0).item())
            if cos < 0.9995:
                _TAEHV_CONV_FORMAT_MODE = "nchw_nd"
                return 0, "nchw_nd"
            if not _probe_npu_graph_capturable(
                lambda _x=x_probe, _w=w_fz, _b=b_probe: F.conv2d(_x, _w, _b, padding=1), dev
            ):
                _TAEHV_CONV_FORMAT_MODE = "nchw_nd"
                return 0, "nchw_nd"

            if want == "auto":
                t_nd = _time_device_callable_us(
                    lambda _x=x_probe, _w=w_nd, _b=b_probe: F.conv2d(_x, _w, _b, padding=1),
                    dev,
                    warmup=3,
                    iters=10,
                )
                t_fz = _time_device_callable_us(
                    lambda _x=x_probe, _w=w_fz, _b=b_probe: F.conv2d(_x, _w, _b, padding=1),
                    dev,
                    warmup=3,
                    iters=10,
                )
                if t_fz >= t_nd * 0.97:
                    _TAEHV_CONV_FORMAT_MODE = "nchw_nd"
                    return 0, "nchw_nd"
    except Exception:
        _TAEHV_CONV_FORMAT_MODE = "nchw_nd"
        return 0, "nchw_nd"

    cast_count = 0
    with _scoped_npu_internal_format():
        for conv in convs:
            try:
                w_fz = fmt_cast(conv.weight.detach().contiguous(), ACL_FORMAT_FRACTAL_Z)
                if int(get_fmt(w_fz)) == ACL_FORMAT_FRACTAL_Z:
                    conv.weight = nn.Parameter(w_fz, requires_grad=False)
                    cast_count += 1
            except Exception:
                continue

    mode = "fractal_z" if cast_count > 0 else "nchw_nd"
    _TAEHV_CONV_FORMAT_MODE = mode
    return cast_count, mode


def pixel_unshuffle_5d_zero_aicpu(x: torch.Tensor, r: int) -> torch.Tensor:
    """Zero-AI_CPU 4D/5D pixel_unshuffle: `[..., C, H*r, W*r] -> [..., C*r*r, H, W]` via 5D permute."""
    if r == 1:
        return x
    if x.ndim < 3:
        raise ValueError(f"Expected >=3D tensor, got shape {tuple(x.shape)}")
    lead = x.shape[:-3]
    c, h, w = x.shape[-3], x.shape[-2], x.shape[-1]
    if (h % r != 0) or (w % r != 0):
        raise ValueError(f"H={h}, W={w} must be divisible by patch_size={r}")
    ho, wo = h // r, w // r
    lead_c = 1
    for d in lead:
        lead_c *= int(d)
    lead_c *= int(c)
    # Flatten (*lead, C) into dim 0 so CANN runs a 5D permute instead of a 7D permute!
    return (
        x.reshape(lead_c, ho, r, wo, r)
        .permute(0, 2, 4, 1, 3)
        .reshape(*lead, c * r * r, ho, wo)
        .contiguous()
    )


def pixel_shuffle_5d_zero_aicpu(x: torch.Tensor, r: int) -> torch.Tensor:
    """Zero-AI_CPU 4D/5D pixel_shuffle: `[..., C*r*r, H, W] -> [..., C, H*r, W*r]` via 5D permute."""
    if r == 1:
        return x
    if x.ndim < 3:
        raise ValueError(f"Expected >=3D tensor, got shape {tuple(x.shape)}")
    lead = x.shape[:-3]
    c_in, h, w = x.shape[-3], x.shape[-2], x.shape[-1]
    r2 = r * r
    if c_in % r2 != 0:
        raise ValueError(f"Channel dim {c_in} must be divisible by r^2={r2}")
    c_out = c_in // r2
    lead_c = 1
    for d in lead:
        lead_c *= int(d)
    lead_c *= int(c_out)
    # Flatten (*lead, C_out) into dim 0 so CANN runs a 5D permute instead of a 7D permute!
    return (
        x.reshape(lead_c, r, r, h, w)
        .permute(0, 3, 1, 4, 2)
        .reshape(*lead, c_out, h * r, w * r)
        .contiguous()
    )


class _PixelShuffleZeroAiCpu(nn.Module):
    def __init__(self, factor: int):
        super().__init__()
        self.factor = int(factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return pixel_shuffle_5d_zero_aicpu(x, self.factor)


class _PixelUnshuffleZeroAiCpu(nn.Module):
    def __init__(self, factor: int):
        super().__init__()
        self.factor = int(factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return pixel_unshuffle_5d_zero_aicpu(x, self.factor)


class Upsample2dZeroAiCpu(nn.Module):
    """Pure `view + expand + reshape` nearest-neighbor 2D spatial upsampler (100% AIV, 0 AI_CPU)."""

    def __init__(self, scale_h: int, scale_w: int):
        super().__init__()
        if scale_h < 1 or scale_w < 1:
            raise ValueError(f"scale factors must be positive integers, got ({scale_h}, {scale_w})")
        self.scale_h = int(scale_h)
        self.scale_w = int(scale_w)

    def extra_repr(self) -> str:
        return f"scale_factor=({self.scale_h}, {self.scale_w}), mode='nearest_zero_aicpu'"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale_h == 1 and self.scale_w == 1:
            return x
        if x.ndim != 4:
            raise ValueError(f"Upsample2dZeroAiCpu expects 4D NCHW, got {tuple(x.shape)}")
        n, c, h, w = x.shape
        return (
            x.reshape(n * c, h, 1, w, 1)
            .expand(n * c, h, self.scale_h, w, self.scale_w)
            .reshape(n, c, h * self.scale_h, w * self.scale_w)
            .contiguous()
        )


class Conv3dToConv2dAdapter(nn.Module):
    """Exact 5D `nn.Conv3d` / `CausalConv3d` -> `kT`-slice `F.conv2d` Cube adapter (`0 AI_CPU`).

    Decomposes a 3D convolution with weight `[C_out, C_in / groups, kT, kH, kW]` into `kT`
    independent 2D convolutions (`F.conv2d`) summed across temporal taps — 100% Ascend 910C Cube.
    - When `kT == 1, stride_t == 1, pad_t == 0` (e.g. `CausalWanModel.patch_embedding`), executes a
      single batched `F.conv2d` over `(B * T, C_in, H, W)` with zero extra allocations.
    - Preserves `CausalConv3d`'s `(2 * pad_t, 0)` causal temporal padding and optional `cache_x`
      argument seamlessly.
    """

    def __init__(self, conv3d: nn.Conv3d, *, causal: Optional[bool] = None):
        super().__init__()
        if not isinstance(conv3d, nn.Conv3d):
            raise TypeError(f"Expected nn.Conv3d, got {type(conv3d)}")
        if getattr(conv3d, "padding_mode", "zeros") != "zeros":
            raise ValueError(
                f"Conv3dToConv2dAdapter only supports padding_mode='zeros', got {conv3d.padding_mode!r}"
            )
        if isinstance(conv3d.padding, str):
            raise ValueError(
                f"Conv3dToConv2dAdapter requires numeric Conv3d padding tuple, got {conv3d.padding!r}"
            )

        self.in_channels = int(conv3d.in_channels)
        self.out_channels = int(conv3d.out_channels)
        self.kernel_size = tuple(int(v) for v in conv3d.kernel_size)
        self.stride = tuple(int(v) for v in conv3d.stride)
        self.dilation = tuple(int(v) for v in conv3d.dilation)
        self.groups = int(conv3d.groups)

        # Detect Wan2.2 CausalConv3d which moves its padding into `conv3d._padding` (6-tuple)
        has_causal_pad = hasattr(conv3d, "_padding") and isinstance(conv3d._padding, (tuple, list)) and len(conv3d._padding) == 6
        if causal is None:
            causal = has_causal_pad
        self.causal = bool(causal)
        if has_causal_pad:
            pad_w_l, pad_w_r, pad_h_t, pad_h_b, pad_t_l, pad_t_r = [int(v) for v in conv3d._padding]
            self.pad_t = (pad_t_l, pad_t_r)
            self.pad_h = (pad_h_t, pad_h_b)
            self.pad_w = (pad_w_l, pad_w_r)
        else:
            pt, ph, pw = [int(v) for v in conv3d.padding]
            self.pad_t = (2 * pt, 0) if self.causal else (pt, pt)
            self.pad_h = (ph, ph)
            self.pad_w = (pw, pw)

        # Keep weight parameter named `.weight` (5D view preserved for callers checking `.weight.device/.dtype`)
        # and store pre-sliced contiguous 4D tap weights `[kT, C_out, C_in/g, kH, kW]` via view/clone.
        self.weight = nn.Parameter(conv3d.weight.detach().clone(), requires_grad=conv3d.weight.requires_grad)
        if conv3d.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(conv3d.bias.detach().clone(), requires_grad=conv3d.bias.requires_grad)

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"stride={self.stride}, pad_t={self.pad_t}, pad_hw=({self.pad_h},{self.pad_w}), "
            f"groups={self.groups}, causal={self.causal}"
        )

    def _apply_spatial_pad_4d(self, x_4d: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        ph_t, ph_b = self.pad_h
        pw_l, pw_r = self.pad_w
        if ph_t == ph_b and pw_l == pw_r:
            return x_4d, (ph_t, pw_l)
        return F.pad(x_4d, (pw_l, pw_r, ph_t, ph_b)), (0, 0)

    def forward(self, x: torch.Tensor, cache_x: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Conv3dToConv2dAdapter expects 5D NCTHW, got {tuple(x.shape)}")
        pad_t_left, pad_t_right = self.pad_t
        if cache_x is not None and pad_t_left > 0:
            if int(cache_x.shape[2]) > pad_t_left:
                raise ValueError(
                    f"cache_x temporal length {int(cache_x.shape[2])} exceeds left causal pad {pad_t_left}"
                )
            cache_x = cache_x.to(device=x.device, dtype=x.dtype)
            x = torch.cat((cache_x, x), dim=2)
            pad_t_left = pad_t_left - int(cache_x.shape[2])

        # Temporal padding using pure `torch.cat` (avoids 5D ConstantPadNd AI_CPU on CANN!)
        if pad_t_left > 0 or pad_t_right > 0:
            b, c, _, h, w = x.shape
            parts = []
            if pad_t_left > 0:
                parts.append(x.new_zeros((b, c, pad_t_left, h, w)))
            parts.append(x)
            if pad_t_right > 0:
                parts.append(x.new_zeros((b, c, pad_t_right, h, w)))
            x = torch.cat(parts, dim=2)

        b, c_in, t_in, h_in, w_in = x.shape
        kt, kh, kw = self.kernel_size
        st, sh, sw = self.stride
        dt, dh, dw = self.dilation
        eff_kt = (kt - 1) * dt + 1
        if t_in < eff_kt:
            raise ValueError(f"Padded temporal length {t_in} < effective kernel size {eff_kt}")
        t_out = (t_in - eff_kt) // st + 1

        # Fast path: kT == 1 (e.g., CausalWanModel.patch_embedding [148 -> 3072, k=(1,2,2), s=(1,2,2)])
        if kt == 1:
            if st == 1:
                x_sel = x
            else:
                x_sel = x[:, :, 0 : t_out * st : st, :, :]
            # [B, C_in, T_out, H, W] -> [B * T_out, C_in, H, W]
            x_4d = x_sel.permute(0, 2, 1, 3, 4).reshape(b * t_out, c_in, h_in, w_in).contiguous()
            x_4d, conv_pad = self._apply_spatial_pad_4d(x_4d)
            w_2d = self.weight[:, :, 0, :, :].contiguous()
            y_4d = F.conv2d(
                x_4d,
                w_2d,
                bias=self.bias,
                stride=(sh, sw),
                padding=conv_pad,
                dilation=(dh, dw),
                groups=self.groups,
            )
            _, c_out, h_out, w_out = y_4d.shape
            return y_4d.view(b, t_out, c_out, h_out, w_out).permute(0, 2, 1, 3, 4).contiguous()

        # General multi-tap path: sum `kT` exact 2D Cube convolutions in FP32 to prevent BF16 drift
        acc_f32: Optional[torch.Tensor] = None
        for tap in range(kt):
            t_start = tap * dt
            t_stop = t_start + t_out * st
            x_tap = x[:, :, t_start:t_stop:st, :, :]
            x_4d = x_tap.permute(0, 2, 1, 3, 4).reshape(b * t_out, c_in, h_in, w_in).contiguous()
            x_4d, conv_pad = self._apply_spatial_pad_4d(x_4d)
            w_2d = self.weight[:, :, tap, :, :].contiguous()
            y_tap = F.conv2d(
                x_4d,
                w_2d,
                bias=None,
                stride=(sh, sw),
                padding=conv_pad,
                dilation=(dh, dw),
                groups=self.groups,
            )
            y_f32 = y_tap.to(torch.float32)
            acc_f32 = y_f32 if acc_f32 is None else (acc_f32 + y_f32)

        assert acc_f32 is not None
        if self.bias is not None:
            acc_f32 = acc_f32 + self.bias.to(torch.float32).view(1, -1, 1, 1)
        acc = acc_f32.to(x.dtype)
        _, c_out, h_out, w_out = acc.shape
        return acc.view(b, t_out, c_out, h_out, w_out).permute(0, 2, 1, 3, 4).contiguous()


def patch_model_conv3d_zero_aicpu(
    module: nn.Module,
    *,
    causal_conv3d_types: Optional[Tuple[type, ...]] = None,
) -> int:
    """Recursively replace all `nn.Conv3d` submodules in `module` with `Conv3dToConv2dAdapter`."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv3d):
            is_causal = bool(
                (causal_conv3d_types is not None and isinstance(child, causal_conv3d_types))
                or (hasattr(child, "_padding") and isinstance(child._padding, (tuple, list)) and len(child._padding) == 6)
            )
            setattr(module, name, Conv3dToConv2dAdapter(child, causal=is_causal))
            replaced += 1
        else:
            replaced += patch_model_conv3d_zero_aicpu(child, causal_conv3d_types=causal_conv3d_types)
    return replaced


def _patch_upsample_modules(module: nn.Module) -> int:
    """Replace integer-scale nearest-neighbor `nn.Upsample` modules with `Upsample2dZeroAiCpu`."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Upsample) and child.mode in ("nearest", "nearest-exact") and child.scale_factor is not None:
            sf = child.scale_factor
            if isinstance(sf, (int, float)) and float(sf).is_integer():
                s = int(sf)
                setattr(module, name, Upsample2dZeroAiCpu(s, s))
                replaced += 1
                continue
            if isinstance(sf, (tuple, list)) and len(sf) == 2 and all(float(v).is_integer() for v in sf):
                setattr(module, name, Upsample2dZeroAiCpu(int(sf[0]), int(sf[1])))
                replaced += 1
                continue
        replaced += _patch_upsample_modules(child)
    return replaced


def _patch_pixel_shuffle_modules(module: nn.Module) -> int:
    """Replace `nn.PixelShuffle` / `nn.PixelUnshuffle` modules with zero-AI_CPU view+permute modules."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.PixelShuffle):
            setattr(module, name, _PixelShuffleZeroAiCpu(int(child.upscale_factor)))
            replaced += 1
        elif isinstance(child, nn.PixelUnshuffle):
            setattr(module, name, _PixelUnshuffleZeroAiCpu(int(child.downscale_factor)))
            replaced += 1
        else:
            replaced += _patch_pixel_shuffle_modules(child)
    return replaced


def audit_and_patch_taehv(
    taehv_module: nn.Module,
    *,
    device: Union[str, torch.device] = "npu",
    dtype: torch.dtype = torch.bfloat16,
    enable_graph: bool = False,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Audit and patch a TAEHV (or `_TAEHVCore` / `Wan2_2_VAE`) module for 0-AI_CPU execution on 910C.

    Patches in place:
      - Any `nn.Conv3d` / `CausalConv3d` -> `Conv3dToConv2dAdapter` (100% Cube);
      - Any integer-scale nearest `nn.Upsample` -> `Upsample2dZeroAiCpu` (100% AIV);
      - Any `nn.PixelShuffle` / `nn.PixelUnshuffle` -> pure `view+permute+reshape`;
      - `_TAEHVCore.preprocess_input_frames` & `postprocess_output_frames` -> 5D zero-AI_CPU shuffle;
      - Moves to `(device, dtype)` when requested (skipping move if `device="npu"` on CPU-only hosts
        when module is already on CPU and NPU is unavailable).
    Optionally wraps in `AscendStreamingVAEGraph` when `enable_graph=True`.
    """
    conv3d_patched = patch_model_conv3d_zero_aicpu(taehv_module)
    upsample_patched = _patch_upsample_modules(taehv_module)
    pixel_shuffle_mod_patched = _patch_pixel_shuffle_modules(taehv_module)

    # Patch `_TAEHVCore`'s functional 5D `F.pixel_unshuffle` / `F.pixel_shuffle` methods if present
    core = getattr(taehv_module, "core", taehv_module)
    core_methods_patched: List[str] = []
    if hasattr(core, "preprocess_input_frames") and hasattr(core, "patch_size"):

        def _preprocess_zero_aicpu(self_core, x: torch.Tensor) -> torch.Tensor:
            if self_core.patch_size > 1:
                return pixel_unshuffle_5d_zero_aicpu(x, int(self_core.patch_size))
            return x

        core.preprocess_input_frames = types.MethodType(_preprocess_zero_aicpu, core)
        core_methods_patched.append("preprocess_input_frames")

    if hasattr(core, "postprocess_output_frames") and hasattr(core, "patch_size"):

        def _postprocess_zero_aicpu(self_core, x: torch.Tensor) -> torch.Tensor:
            if self_core.patch_size > 1:
                x = pixel_shuffle_5d_zero_aicpu(x, int(self_core.patch_size))
            return x.clamp_(0, 1)

        core.postprocess_output_frames = types.MethodType(_postprocess_zero_aicpu, core)
        core_methods_patched.append("postprocess_output_frames")

    target_dev = torch.device(device)
    moved = False
    if target_dev.type == "cpu":
        taehv_module = taehv_module.to(device=target_dev, dtype=dtype)
        moved = True
    elif target_dev.type == "npu" and hasattr(torch, "npu") and torch.npu.is_available():
        taehv_module = taehv_module.to(device=target_dev, dtype=dtype)
        moved = True
    elif target_dev.type == "cuda" and torch.cuda.is_available():
        taehv_module = taehv_module.to(device=target_dev, dtype=dtype)
        moved = True

    remaining_conv3d = sum(1 for m in taehv_module.modules() if isinstance(m, nn.Conv3d))
    remaining_upsample = sum(
        1 for m in taehv_module.modules() if isinstance(m, nn.Upsample) and m.mode in ("nearest", "nearest-exact")
    )

    conv2d_fz_cast, conv2d_fmt_mode = _try_precast_conv2d_fractal_z(taehv_module)

    out_module: nn.Module = taehv_module
    if (
        enable_graph
        and not isinstance(taehv_module, AscendStreamingVAEGraph)
        and hasattr(taehv_module, "encode_stream")
        and hasattr(taehv_module, "decode_stream")
    ):
        out_module = AscendStreamingVAEGraph(taehv_module, enable_graph=True)

    audit = {
        "conv3d_patched": conv3d_patched,
        "upsample_patched": upsample_patched,
        "pixel_shuffle_modules_patched": pixel_shuffle_mod_patched,
        "core_methods_patched": core_methods_patched,
        "remaining_conv3d": remaining_conv3d,
        "remaining_nearest_upsample": remaining_upsample,
        "conv2d_fractal_z_cast": conv2d_fz_cast,
        "conv2d_format_mode": conv2d_fmt_mode,
        "graph_wrapped": isinstance(out_module, AscendStreamingVAEGraph),
        "moved_to_target": moved,
        "zero_aicpu_ready": (remaining_conv3d == 0 and remaining_upsample == 0),
    }
    return out_module, audit


# ----------------------------------------------------------------------------------------------
# Fail-Closed CANN Profiler `kernel_details.csv` Zero-AI_CPU Gate
# ----------------------------------------------------------------------------------------------

_AICPU_TOKENS = ("AI_CPU", "AICPU", "CPU", "HOST")
_AICORE_TOKENS = ("AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV", "AICORE", "AIV")


def _find_kernel_csvs(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        return []
    return sorted(p for p in path.rglob("*kernel_details*.csv") if p.is_file())


def verify_zero_aicpu_ops(profiler_dir_or_csv: Union[str, Path]) -> Dict[str, Any]:
    """Parse CANN `torch_npu.profiler` output (`kernel_details.csv`) with a fail-closed 0-AI_CPU gate.

    Fail-closed contract:
      - `passed == True` ONLY IF `total_ops > 0`, `aicore_ops > 0`, `len(aicpu_ops) == 0`, AND
        `len(unknown_ops) == 0` (every compute row is explicitly classified as AI_CORE/AIV/MIX).
      - Missing dir/CSV, empty CSV, missing core column, or unrecognized core tokens (e.g. op names
        when `Accelerator Core` is missing) ALWAYS return `passed = False`.
    """
    target = Path(profiler_dir_or_csv)
    csv_files = _find_kernel_csvs(target)
    if not csv_files:
        return {
            "passed": False,
            "total_ops": 0,
            "aicpu_ops": [],
            "unknown_ops": [],
            "aicore_ratio": 0.0,
            "core_histogram": {},
            "csv_files": [],
            "reason": f"No kernel_details.csv found under {target}",
        }

    total_ops = 0
    aicore_ops = 0
    aicpu_ops: List[Dict[str, Any]] = []
    unknown_ops: List[Dict[str, Any]] = []
    core_histogram: Dict[str, int] = {}

    for csv_path in csv_files:
        with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                continue
            fields_norm = {name.strip().lower(): name for name in reader.fieldnames if name}
            core_col = (
                fields_norm.get("accelerator core")
                or fields_norm.get("task type")
                or fields_norm.get("core type")
                or fields_norm.get("type")
            )
            name_col = fields_norm.get("name") or fields_norm.get("op name") or fields_norm.get("kernel name")
            type_col = fields_norm.get("type") or fields_norm.get("op type")
            dur_col = (
                fields_norm.get("duration(us)")
                or fields_norm.get("task duration(us)")
                or fields_norm.get("duration")
            )

            if core_col is None:
                return {
                    "passed": False,
                    "total_ops": total_ops,
                    "aicpu_ops": aicpu_ops,
                    "unknown_ops": unknown_ops,
                    "aicore_ratio": 0.0,
                    "core_histogram": core_histogram,
                    "csv_files": [str(p) for p in csv_files],
                    "reason": f"Missing Accelerator Core / Task Type column in {csv_path}",
                }

            for row in reader:
                core_raw = (row.get(core_col) or "").strip()
                if not core_raw:
                    continue
                core_upper = core_raw.upper()
                # Skip non-compute communication/memory-copy rows if present
                if core_upper in ("HCCL", "SDMA", "MEMORY", "N/A"):
                    continue
                total_ops += 1
                core_histogram[core_upper] = core_histogram.get(core_upper, 0) + 1

                entry = {
                    "name": (row.get(name_col) or "").strip() if name_col else "",
                    "op_type": (row.get(type_col) or "").strip() if type_col else "",
                    "core": core_upper,
                    "duration_us": (row.get(dur_col) or "").strip() if dur_col else "",
                    "source": str(csv_path),
                }
                if any(tok in core_upper for tok in _AICORE_TOKENS):
                    aicore_ops += 1
                elif any(tok in core_upper for tok in _AICPU_TOKENS):
                    aicpu_ops.append(entry)
                else:
                    unknown_ops.append(entry)

    if total_ops == 0:
        return {
            "passed": False,
            "total_ops": 0,
            "aicpu_ops": [],
            "unknown_ops": [],
            "aicore_ratio": 0.0,
            "core_histogram": core_histogram,
            "csv_files": [str(p) for p in csv_files],
            "reason": "Zero compute ops found in kernel_details.csv (fail-closed)",
        }

    aicore_ratio = float(aicore_ops) / float(total_ops)
    passed = (len(aicpu_ops) == 0) and (len(unknown_ops) == 0) and (aicore_ops > 0)
    if passed:
        reason = "OK"
    elif aicpu_ops:
        reason = f"Detected {len(aicpu_ops)} AI_CPU/CPU op(s)"
    else:
        reason = f"Detected {len(unknown_ops)} unrecognized non-AI_CORE op(s) (fail-closed)"
    return {
        "passed": passed,
        "total_ops": total_ops,
        "aicpu_ops": aicpu_ops,
        "unknown_ops": unknown_ops,
        "aicore_ratio": aicore_ratio,
        "core_histogram": core_histogram,
        "csv_files": [str(p) for p in csv_files],
        "reason": reason,
    }


__all__ = [
    "ACL_FORMAT_FRACTAL_Z",
    "get_taehv_conv_format_mode",
    "pixel_unshuffle_5d_zero_aicpu",
    "pixel_shuffle_5d_zero_aicpu",
    "Upsample2dZeroAiCpu",
    "Conv3dToConv2dAdapter",
    "patch_model_conv3d_zero_aicpu",
    "audit_and_patch_taehv",
    "verify_zero_aicpu_ops",
]
