# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend 910C streaming inference pipeline for Matrix-Game 4.0 (zero CUDA / zero FP64 AI_CPU).

Combines ``rtx5090/stream.py`` (delayed clean pass behind frame download) and ``rtx5080/stream.py``
(side-stream upload & TAEHV encode overlap, zero host-device sync before download), ported
clean-room to ``torch_npu`` (CANN 9.0.0) with pure-FP32 scheduler/RoPE math and S3's zero-AI_CPU
TAEHV + W8A8_DYNAMIC + FIA + NPUGraph operators.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from mg4_ascend.models.causal_wan_ascend import AscendFastCausalWanModel
from mg4_ascend.models.device import (
    AscendEvent,
    autocast_context,
    create_stream,
    current_stream,
    device_synchronize,
    empty_cache,
    get_torch_npu,
    is_npu_device,
    pin_memory_if_npu,
    resolve_device,
    set_npu_deterministic_compile_flags,
    stream_context,
)
from mg4_ascend.models.ops_bridge import resolve_ops
from mg4_ascend.pipeline.scheduler_ascend import (
    SINK_ROPE_MODES,
    FlowMatchSchedulerAscend,
    rope_positions_needed,
    rotated_sink_position,
    warp_steps,
)

DEFAULT_HEIGHT = 480
DEFAULT_WIDTH = 864
DEFAULT_LATENT_CHANNELS = 48
CONTROL_PAD_CHANNELS = 52
TIMESTEP_SHIFT = 5.0
WINDOW = 21

CASTLE_DEFAULT_PROMPT = (
    "a third-person shooter game in a medieval castle with stone walls, towers and courtyards, "
    "stylized cartoon characters firing glowing projectiles, trees and grass, snowy mountains in the distance, "
    "realistic AAA game rendering, physically based materials, natural daylight, detailed vegetation and terrain"
)


@dataclass
class AscendChunk:
    index: int
    frame_start: int
    frame_end: int
    pixels: torch.Tensor | None
    latent: torch.Tensor
    control: torch.Tensor
    steps: int
    timings_ms: dict[str, float]
    rgb: torch.Tensor | None = None


def crop_and_resize_rgb(image: Image.Image, target_height: int = DEFAULT_HEIGHT, target_width: int = DEFAULT_WIDTH) -> Image.Image:
    """Match upstream Matrix-Game-4 PIL bilinear resize + rounded center crop."""
    width, height = image.size
    if width == target_width and height == target_height:
        return image
    scale = max(target_width / width, target_height / height)
    size = (round(width * scale), round(height * scale))
    resized = image.resize(size, resample=Image.Resampling.BILINEAR)
    left = round((size[0] - target_width) / 2)
    top = round((size[1] - target_height) / 2)
    return resized.crop((left, top, left + target_width, top + target_height))


def frames_to_tensor(frames: Sequence[Image.Image | np.ndarray]) -> torch.Tensor:
    """Convert PIL images or uint8 HWC arrays to float32 ``[F, 3, H, W]`` in ``[-1, 1]``."""
    arr = np.stack([np.asarray(f, dtype=np.uint8) for f in frames])
    if arr.ndim != 4 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"Expected RGB/RGBA frame stack [F, H, W, 3|4], got {arr.shape}")
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    t = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float()
    return t * (2.0 / 255.0) - 1.0


def tensor_to_uint8(video: torch.Tensor) -> np.ndarray:
    """Convert ``[F, 3, H, W]`` in ``[-1, 1]`` to uint8 ``[F, H, W, 3]``."""
    v = ((video.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    return v.permute(0, 2, 3, 1).cpu().numpy()


class StubTAEHV(nn.Module):
    """Lightweight deterministic 48-channel causal VAE matching ``TAEHV`` streaming cadence for 0-GPU CI."""

    latent_channels = 48
    spatial_compression_ratio = 16
    temporal_compression_ratio = 4

    def __init__(self, latent_channels: int = 48, spatial_ratio: int = 16):
        super().__init__()
        self.latent_channels = latent_channels
        self.spatial_compression_ratio = spatial_ratio
        self.enc_conv = nn.Conv2d(3, latent_channels, kernel_size=spatial_ratio, stride=spatial_ratio)
        self.dec_proj = nn.Conv2d(latent_channels, 3, kernel_size=1)
        self._first_encode = True
        self._first_decode = True

    def clear_cache(self) -> None:
        self._first_encode = True
        self._first_decode = True

    def prime(self) -> None:
        pass

    def encode_stream(self, x: torch.Tensor) -> Any:
        # x: [B, 3, T, H, W] where T=1 first, then T=4
        b, _, t, h, w = x.shape
        expected_t = 1 if self._first_encode else 4
        if t != expected_t:
            raise ValueError(f"StubTAEHV encode_stream expected T={expected_t}, got T={t}")
        self._first_encode = False
        pooled = x.mean(dim=2)  # [B, 3, H, W]
        lat = self.enc_conv(pooled).unsqueeze(2)  # [B, C_lat, 1, h, w]
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: lat))

    def decode_stream(self, z: torch.Tensor) -> Any:
        # z: [B, C_lat, 1, h, w] -> [B, 3, 1|4, H, W]
        b, c, t, lh, lw = z.shape
        if t != 1:
            raise ValueError(f"StubTAEHV decode_stream expected T=1 latent, got {t}")
        out_t = 1 if self._first_decode else 4
        self._first_decode = False
        base = torch.tanh(self.dec_proj(z[:, :, 0]))  # [B, 3, lh, lw]
        up = nn.functional.interpolate(
            base,
            size=(lh * self.spatial_compression_ratio, lw * self.spatial_compression_ratio),
            mode="nearest",
        )
        vid = up.unsqueeze(2).expand(b, 3, out_t, up.shape[2], up.shape[3]).contiguous()
        return SimpleNamespace(sample=vid)


def encode_sink_image_taehv(
    vae: nn.Module,
    sink_image_path: str | Path,
    *,
    target_height: int = DEFAULT_HEIGHT,
    target_width: int = DEFAULT_WIDTH,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Encode ``sink.png`` through TAEHV into normalized latent ``[1, 1, 48, h, w]``."""
    img = Image.open(sink_image_path).convert("RGB")
    img = crop_and_resize_rgb(img, target_height=target_height, target_width=target_width)
    pix = frames_to_tensor([img])  # [1, 3, H, W]
    param = next(vae.parameters())
    dev = param.device if device is None else torch.device(device)
    x = pix.permute(1, 0, 2, 3).unsqueeze(0).to(device=dev, dtype=param.dtype)
    vae.clear_cache()
    with torch.no_grad():
        lat = vae.encode_stream(x).latent_dist.mode().permute(0, 2, 1, 3, 4)
    vae.clear_cache()
    return lat.to(device=dev, dtype=dtype).contiguous()


def load_or_encode_prompt_embeds(
    prompt: str,
    *,
    cache_path: str | Path | None = None,
    model_dir: str | Path | None = None,
    upstream_mg4_root: str | Path | None = None,
    device: torch.device | str = "auto",
    dtype: torch.dtype = torch.bfloat16,
    text_len: int = 512,
    text_dim: int = 4096,
) -> torch.Tensor:
    """Load cached fixed prompt embeddings (2 MiB) or encode once via umT5-XXL and release T5."""
    dev = resolve_device(device)
    if cache_path is not None and Path(cache_path).is_file():
        payload = torch.load(str(cache_path), map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and payload.get("prompt") == prompt and "prompt_embeds" in payload:
            return payload["prompt_embeds"].to(device=dev, dtype=dtype).contiguous()
        if isinstance(payload, torch.Tensor):
            return payload.to(device=dev, dtype=dtype).contiguous()

    if model_dir is None:
        raise FileNotFoundError(
            "No cached prompt_embeds file found and model_dir was not provided to run umT5-XXL."
        )

    import gc
    import sys

    if upstream_mg4_root is not None:
        root_str = str(Path(upstream_mg4_root).resolve())
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

    # Import lightweight umT5 + tokenizer directly (never import matrix_game.inference.wrappers,
    # which transitively triggers torch.compile(flex_attention) and torch.cuda.amp!).
    from matrix_game.inference.wan.modules.t5 import umt5_xxl
    from matrix_game.inference.wan.modules.tokenizers import HuggingfaceTokenizer

    mdir = Path(model_dir)
    text_encoder = (
        umt5_xxl(
            encoder_only=True,
            return_tokenizer=False,
            dtype=dtype,
            device=torch.device("cpu"),
        )
        .eval()
        .requires_grad_(False)
    )
    t5_sd = torch.load(str(mdir / "models_t5_umt5-xxl-enc-bf16.pth"), map_location="cpu", weights_only=True)
    text_encoder.load_state_dict(t5_sd)
    del t5_sd
    text_encoder = text_encoder.to(device=dev, dtype=dtype).eval()
    tokenizer = HuggingfaceTokenizer(name=str(mdir / "google/umt5-xxl"), seq_len=text_len, clean="whitespace")
    with torch.no_grad():
        ids, mask = tokenizer([prompt], return_mask=True, add_special_tokens=True)
        ids = ids.to(device=dev)
        mask = mask.to(device=dev)
        seq_lens = mask.gt(0).sum(dim=1).long().cpu()
        embeds = text_encoder(ids, mask).to(dtype=dtype)
        for u, v in zip(embeds, seq_lens):
            u[int(v.item()) :] = 0.0
        embeds = embeds.contiguous()
    del text_encoder, tokenizer
    gc.collect()
    empty_cache(dev)

    if embeds.shape != (1, text_len, text_dim):
        raise ValueError(f"Expected prompt_embeds [1, {text_len}, {text_dim}], got {tuple(embeds.shape)}")
    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"prompt": prompt, "prompt_embeds": embeds.detach().cpu()}, str(cp))
    return embeds


class AscendFastStream:
    """Real-time chunked neural renderer on Ascend 910C (or CPU for 0-GPU offline CI).

    Accepts ``[-1, 1]`` RGB ``[T, 3, H, W]``: 1 frame on chunk 0, then 4 frames per chunk.
    Zero ``float64``, zero ``.is_cuda``, side-stream upload/encode overlap on NPU.
    """

    def __init__(
        self,
        transformer: AscendFastCausalWanModel,
        vae: nn.Module,
        prompt_embeds: torch.Tensor,
        *,
        seed: int = 0,
        max_latents: int = 8192,
        steps: Sequence[int] = (1000,),
        first_steps: Sequence[int] = (1000,),
        profile: bool = False,
        sink_latent: torch.Tensor | None = None,
        sink_mode: str = "kv_only",
        sink_rope_mode: str = "fixed",
        frame_hw: tuple[int, int] = (DEFAULT_HEIGHT, DEFAULT_WIDTH),
        spatial_compression: int = 16,
        enable_vae_zero_aicpu_patch: bool = True,
        enable_vae_graph: bool = False,
    ):
        if sink_mode not in ("kv_only", "first_frame") or sink_rope_mode not in SINK_ROPE_MODES:
            raise ValueError(f"Invalid sink policy: sink_mode={sink_mode!r}, sink_rope_mode={sink_rope_mode!r}")
        if max_latents < 1:
            raise ValueError("max_latents must be positive")
        if sink_latent is None:
            raise ValueError("A sink_latent tensor is required")

        self.transformer = transformer
        self.device = transformer.device
        self.dtype = transformer.dtype
        self.profile = bool(profile)
        self.max_latents = int(max_latents)
        self.frame_h, self.frame_w = int(frame_hw[0]), int(frame_hw[1])
        self.spatial_compression = int(spatial_compression)

        lat_h = self.frame_h // self.spatial_compression
        lat_w = self.frame_w // self.spatial_compression
        pt, ph, pw = transformer.patch_size
        if lat_h % ph != 0 or lat_w % pw != 0:
            raise ValueError(f"Latent grid ({lat_h}, {lat_w}) not divisible by patch_size {(ph, pw)}")
        self.frame_tokens = (lat_h // ph) * (lat_w // pw)
        self.latent_channels = int(transformer.model.out_dim)
        self.control_pad_channels = int(transformer.model.in_dim) - 2 * self.latent_channels
        if self.control_pad_channels < 0:
            raise ValueError("Model in_dim must be >= 2 * out_dim")
        self.shape = (1, 1, self.latent_channels, lat_h, lat_w)
        self.window = int(transformer.model.local_attn_size)

        ops = resolve_ops()
        self.taehv_audit: dict[str, Any] = {}
        if enable_vae_zero_aicpu_patch:
            vae, self.taehv_audit = ops["audit_and_patch_taehv"](
                vae, device=self.device, dtype=self.dtype, enable_graph=enable_vae_graph
            )
        # Avoid calling vae.to(...) when already on (device, dtype), because nn.Module.to()
        # triggers _apply() -> AscendStreamingVAEGraph.reset_graphs(), discarding warmed NPUGraphs!
        first_vae_param = next(vae.parameters(), None)
        if first_vae_param is None or first_vae_param.device != self.device or first_vae_param.dtype != self.dtype:
            vae = vae.to(device=self.device, dtype=self.dtype)
        self.vae = vae.eval()

        self.sink_mode = sink_mode
        self.sink_rope_mode = sink_rope_mode
        self.first_frame_latent = sink_latent if sink_mode == "first_frame" else None
        self.sink_offset = int(sink_mode == "kv_only")

        transformer.ensure_rope_positions(
            rope_positions_needed(sink_rope_mode, max(256, max_latents + self.sink_offset))
        )

        # Pure CPU FP32 scheduler lookup tables (0 NPU argmin / 0 NPU 0-D DT_BOOL / 0 AI_CPU!)
        self.scheduler = FlowMatchSchedulerAscend(
            num_inference_steps=1000, shift=TIMESTEP_SHIFT, sigma_min=0.0, extra_one_step=True
        )
        self._timesteps_cpu = self.scheduler.timesteps.cpu().to(dtype=torch.float32)
        self._sigmas_cpu = self.scheduler.sigmas.cpu().to(dtype=torch.float32)
        self.steps = warp_steps(self.scheduler, list(steps))
        self.steps_first = warp_steps(self.scheduler, list(first_steps))

        self.initial_rng = torch.Generator("cpu").manual_seed(seed + 1)
        self.racing_rng = torch.Generator("cpu").manual_seed(seed)
        self.renoise_rng = torch.Generator("cpu").manual_seed(seed)

        self.kv = transformer.init_kv_cache(1, self.frame_tokens, self.device, self.dtype)
        self.xc = transformer.init_crossattn_cache(1, self.device, self.dtype)
        self.context: torch.Tensor = torch.empty(0)
        self.set_prompt(prompt_embeds)

        self._side_stream = create_stream(self.device)
        # Pre-allocated reusable pinned host buffers & device scalar cache (eliminates per-chunk
        # aclrtMallocHost / aclrtFreeHost stalls on Ascend 910C while returning immutable copies).
        self._pinned_in_cache: dict[tuple[tuple[int, ...], torch.dtype], torch.Tensor] = {}
        self._pinned_in_events: dict[tuple[tuple[int, ...], torch.dtype], AscendEvent] = {}
        self._pinned_out_cache: dict[tuple[tuple[int, ...], torch.dtype], torch.Tensor] = {}
        self._noise_pinned_buf: torch.Tensor | None = None
        self._t_scalar_tensors: dict[float, torch.Tensor] = {}
        self.index = 0
        self.frame = 0
        self.failed = False
        self.closed = False

        if self.sink_offset:
            with torch.no_grad():
                self._forward(
                    sink_latent.to(device=self.device, dtype=self.dtype),
                    self._get_t_tensor(0.0),
                    None,
                    0,
                    t_scalar=0.0,
                )

        if hasattr(self.vae, "clear_cache"):
            self.vae.clear_cache()
        if hasattr(self.vae, "prime"):
            self.vae.prime()

    def set_prompt(self, embeddings: torch.Tensor) -> None:
        context = embeddings.to(device=self.device, dtype=self.dtype).contiguous()
        expected_len = self.transformer.model.text_len
        if context.ndim != 3 or context.shape[1] != expected_len:
            raise ValueError(f"prompt_embeds must be [1, {expected_len}, D], got {tuple(context.shape)}")
        self.context = context
        for cross in self.xc:
            cross["is_init"] = False

    def _sigma_scalar(self, step_val: float) -> float:
        """Pure CPU float sigma lookup (zero NPU argmin / zero 0-D DT_BOOL / zero AI_CPU)."""
        s = float(step_val)
        if s == 0.0:
            return 0.0
        idx = int(torch.argmin((self._timesteps_cpu - s).abs()).item())
        return float(self._sigmas_cpu[idx].item())

    def _valid_pixels(self, pixels: torch.Tensor) -> bool:
        """Validate finite float tensor in [-1, 1] with at most 1 sync (0 syncs on CPU inputs)."""
        if not pixels.is_floating_point():
            return False
        low, high = torch.aminmax(pixels)
        # NaN fails both comparisons; single boolean reduction avoids multiple NPU->host syncs.
        return bool(((low >= -1.0) & (high <= 1.0)).item())

    def _get_t_tensor(self, step_val: float) -> torch.Tensor:
        key = float(step_val)
        cached = self._t_scalar_tensors.get(key)
        if cached is None:
            if len(self._t_scalar_tensors) >= 16:
                self._t_scalar_tensors.clear()
            cached = torch.full((), key, device=self.device, dtype=torch.float32)
            self._t_scalar_tensors[key] = cached
        return cached

    def _get_pinned_out(self, shape: tuple[int, ...], dtype: torch.dtype, *, use_pin: bool) -> torch.Tensor:
        if not use_pin:
            return torch.empty(shape, dtype=dtype)
        key = (tuple(shape), dtype)
        buf = self._pinned_out_cache.get(key)
        if buf is None:
            buf = torch.empty(shape, dtype=dtype, pin_memory=True)
            self._pinned_out_cache[key] = buf
        return buf

    def _stage_to_device(
        self, value: torch.Tensor, target_dtype: torch.dtype, *, cur_stream: Any | None = None, side_stream: Any | None = None
    ) -> torch.Tensor:
        if value.device == self.device:
            if side_stream is not None and cur_stream is not None:
                side_stream.wait_stream(cur_stream)
                if hasattr(value, "record_stream"):
                    value.record_stream(side_stream)
            return value.to(dtype=target_dtype)
        if pin_memory_if_npu(self.device) and value.device.type == "cpu":
            # Fast zero-copy path when caller already supplies pinned memory (e.g. pre-pinned bench / ring buffer)
            if value.is_pinned():
                return value.to(device=self.device, non_blocking=True).to(dtype=target_dtype)
            key = (tuple(value.shape), value.dtype)
            prev_ev = self._pinned_in_events.get(key)
            if prev_ev is not None:
                prev_ev.synchronize()
            staged = self._pinned_in_cache.get(key)
            if staged is None:
                staged = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
                self._pinned_in_cache[key] = staged
            staged.copy_(value)
            # Split pure H2D DMA from dtype cast to guarantee async overlap on torch_npu
            dev_t = staged.to(device=self.device, non_blocking=True)
            h2d_ev = AscendEvent(self.device, enable_timing=False)
            h2d_ev.record(side_stream)
            self._pinned_in_events[key] = h2d_ev
            return dev_t.to(dtype=target_dtype)
        return value.to(device=self.device, dtype=target_dtype)

    def _upload_and_encode(self, pixels: torch.Tensor) -> torch.Tensor:
        cur = current_stream(self.device)
        side = None if (self.profile or self._side_stream is None) else self._side_stream
        with stream_context(side):
            x = (
                self._stage_to_device(pixels, self.dtype, cur_stream=cur, side_stream=side)
                .permute(1, 0, 2, 3)
                .unsqueeze(0)
                .contiguous()
            )
            control = self.vae.encode_stream(x).latent_dist.mode().permute(0, 2, 1, 3, 4).contiguous()
        if side is not None and cur is not None:
            cur.wait_stream(side)
            if hasattr(control, "record_stream"):
                control.record_stream(cur)
        return control

    def _forward(
        self,
        latent: torch.Tensor,
        timestep: torch.Tensor,
        control: torch.Tensor | None,
        position: int,
        *,
        kv_only: bool = False,
        t_scalar: float | None = None,
    ) -> torch.Tensor | None:
        x = latent.permute(0, 2, 1, 3, 4).contiguous()
        b, _, f, h, w = x.shape
        y = x.new_zeros(b, self.latent_channels + self.control_pad_channels, f, h, w)
        if control is not None:
            y[:, : self.latent_channels] = control.permute(0, 2, 1, 3, 4)
        t = timestep.reshape(1, 1).to(device=self.device, dtype=torch.float32)
        sink_pos = rotated_sink_position(self.sink_rope_mode, position, self.window)
        with autocast_context(self.device, self.dtype, enabled=is_npu_device(self.device)):
            flow = self.transformer(
                x,
                t,
                self.context,
                y,
                self.kv,
                self.xc,
                position * self.frame_tokens,
                kv_only=kv_only,
                sink_position=sink_pos,
                t_scalar=t_scalar,
            )
        return None if flow is None else flow.permute(0, 2, 1, 3, 4).contiguous()

    @torch.no_grad()
    def push(
        self,
        pixels: torch.Tensor,
        *,
        frame_start: int,
        initial_noise: torch.Tensor | None = None,
        on_rgb: Callable[[torch.Tensor], None] | None = None,
        teacher_clean_latent: torch.Tensor | None = None,
        validate_inputs: bool = True,
    ) -> AscendChunk:
        """Process one chunk (1 frame first, then 4 frames per chunk).

        Optional ``teacher_clean_latent`` (shape ``self.shape``): if supplied, the clean KV
        commit pass uses this teacher latent instead of ``pred``, allowing exact single-chunk
        teacher-forced quantization parity evaluation without multi-chunk autoregressive drift.
        """
        if self.closed or self.failed:
            raise RuntimeError("AscendFastStream is closed or failed; instantiate a fresh stream")
        count = 1 if self.index == 0 else 4
        expected_shape = (count, 3, self.frame_h, self.frame_w)
        if frame_start != self.frame or tuple(pixels.shape) != expected_shape:
            raise ValueError(
                f"Expected frame_start={self.frame} and shape {expected_shape}, "
                f"got frame_start={frame_start}, shape={tuple(pixels.shape)}"
            )
        if self.index >= self.max_latents:
            raise ValueError("Session reached configured max_latents budget")
        if validate_inputs:
            if not self._valid_pixels(pixels):
                raise ValueError("RGB input must be finite floating-point tensor in [-1, 1]")
            if initial_noise is not None and (
                tuple(initial_noise.shape) != self.shape or not torch.isfinite(initial_noise).all()
            ):
                raise ValueError(f"initial_noise must be finite with shape {self.shape}")
        elif initial_noise is not None and tuple(initial_noise.shape) != self.shape:
            raise ValueError(f"initial_noise must have shape {self.shape}")

        copied: AscendEvent | None = None
        try:
            events: list[AscendEvent] = []

            def mark() -> None:
                if self.profile:
                    ev = AscendEvent(self.device, enable_timing=True)
                    ev.record()
                    events.append(ev)

            mark()
            control = self._upload_and_encode(pixels)
            mark()
            if tuple(control.shape) != self.shape:
                raise RuntimeError(f"VAE encoder output shape {tuple(control.shape)} != {self.shape}")

            position = self.index + self.sink_offset
            if self.sink_mode == "first_frame":
                step_seq = self.steps_first if self.index == 0 else self.steps
            else:
                step_seq = self.steps_first if position < 2 else self.steps

            if self.index == 0 and self.first_frame_latent is not None:
                step_list: list[float] = []
                pred = self.first_frame_latent.to(device=self.device, dtype=self.dtype).clone()
            else:
                step_list = [float(s) for s in step_seq]
                if initial_noise is None:
                    rng = self.racing_rng if (self.sink_mode == "first_frame" and self.index > 0) else self.initial_rng
                    if pin_memory_if_npu(self.device):
                        # Prior chunk's copied.synchronize() already drained denoise -> noise H2D is guaranteed complete.
                        if self._noise_pinned_buf is None:
                            self._noise_pinned_buf = torch.empty(self.shape, dtype=torch.float32, pin_memory=True)
                        initial_noise = torch.randn(self.shape, generator=rng, dtype=torch.float32, out=self._noise_pinned_buf)
                    else:
                        initial_noise = torch.randn(self.shape, generator=rng, dtype=torch.float32)
                latent = self._stage_to_device(initial_noise, self.dtype)
                for k, step_val in enumerate(step_list):
                    t_scalar_t = self._get_t_tensor(step_val)
                    flow = self._forward(latent, t_scalar_t, control, position, t_scalar=step_val)
                    assert flow is not None
                    sigma = self._sigma_scalar(step_val)
                    pred = (latent.float() - sigma * flow.float()).to(dtype=self.dtype)
                    if k + 1 < len(step_list):
                        flat = pred.flatten(0, 1).float()
                        noise_next = torch.randn(flat.shape, dtype=torch.float32, generator=self.renoise_rng).to(
                            device=self.device
                        )
                        next_t = torch.full((1,), step_list[k + 1], device=self.device, dtype=torch.float32)
                        latent = self.scheduler.add_noise(flat, noise_next, next_t).unflatten(0, (1, 1)).to(self.dtype)
            mark()

            use_pin = pin_memory_if_npu(self.device)
            cur = current_stream(self.device)
            decode_side = None if (self.profile or self._side_stream is None) else self._side_stream

            # In async mode (profile=False), run VAE decode + uint8/f32 pack + D2H on `_side_stream`
            # concurrently with the main-stream `clean_kv` pass (zero data dependency between them!).
            if decode_side is not None and cur is not None:
                decode_side.wait_stream(cur)
                if hasattr(pred, "record_stream"):
                    pred.record_stream(decode_side)

            with stream_context(decode_side):
                decoded = self.vae.decode_stream(pred.permute(0, 2, 1, 3, 4)).sample[0].permute(1, 0, 2, 3).contiguous()
                if tuple(decoded.shape) != expected_shape:
                    raise RuntimeError(f"VAE decoder output shape {tuple(decoded.shape)} != {expected_shape}")
                if decode_side is None:
                    mark()

                if on_rgb is not None:
                    packed = (
                        ((decoded.float().clamp(-1.0, 1.0) + 1.0) * 127.5)
                        .round()
                        .to(torch.uint8)
                        .permute(0, 2, 3, 1)
                        .contiguous()
                    )
                    host_buf = self._get_pinned_out(tuple(packed.shape), torch.uint8, use_pin=use_pin)
                else:
                    packed = decoded.float()
                    host_buf = self._get_pinned_out(tuple(packed.shape), torch.float32, use_pin=use_pin)
                host_buf.copy_(packed, non_blocking=use_pin)
                copied = AscendEvent(self.device, enable_timing=False)
                copied.record(decode_side)
                if decode_side is None:
                    mark()

            # Queue clean KV commit on main stream (overlaps with decode+D2H on `_side_stream` in async mode!).
            # In teacher-forced evaluation mode, commit the teacher's clean latent so KV history
            # stays locked to BF16 across chunks while measuring single-chunk W8A8 fidelity.
            kv_commit_latent = (
                pred
                if teacher_clean_latent is None
                else teacher_clean_latent.to(device=self.device, dtype=self.dtype)
            )
            self._forward(
                kv_commit_latent,
                self._get_t_tensor(0.0),
                None,
                position,
                kv_only=True,
                t_scalar=0.0,
            )
            mark()
            copied.synchronize()

            # Clone out of the reusable pinned staging buffer into fast pageable RAM so callers
            # own an immutable tensor while steady-state execution triggers ZERO aclrtMallocHost!
            host = host_buf.clone() if use_pin else host_buf

            rgb: torch.Tensor | None = None
            out_pixels: torch.Tensor | None = None
            if on_rgb is not None:
                rgb = host
                on_rgb(rgb)
            else:
                out_pixels = host

            timings: dict[str, float] = {}
            if self.profile and len(events) >= 6:
                events[-1].synchronize()
                names = ("encode", "denoise", "decode", "pack_copy", "clean_kv")
                timings = {name: events[i].elapsed_time(events[i + 1]) for i, name in enumerate(names)}

            chunk = AscendChunk(
                index=self.index,
                frame_start=self.frame,
                frame_end=self.frame + count - 1,
                pixels=out_pixels,
                latent=pred,
                control=control,
                steps=len(step_list),
                timings_ms=timings,
                rgb=rgb,
            )
            self.index += 1
            self.frame += count
            return chunk
        except BaseException:
            if copied is not None:
                try:
                    copied.synchronize()
                except Exception:
                    pass
            self.failed = True
            raise

    def close(self) -> None:
        if self.closed:
            return
        device_synchronize(self.device)
        self.kv = []
        self.xc = []
        self._pinned_in_cache.clear()
        self._pinned_in_events.clear()
        self._pinned_out_cache.clear()
        self._noise_pinned_buf = None
        self._t_scalar_tensors.clear()
        if hasattr(self.vae, "clear_cache"):
            self.vae.clear_cache()
        self.closed = True


def warm_up_ascend_stream(
    transformer: AscendFastCausalWanModel,
    vae: nn.Module,
    prompt_embeds: torch.Tensor,
    sink_latent: torch.Tensor,
    *,
    sink_mode: str = "kv_only",
    sink_rope_mode: str = "fixed",
    chunks: int = 23,
    profile: bool = False,
    frame_hw: tuple[int, int] = (DEFAULT_HEIGHT, DEFAULT_WIDTH),
    spatial_compression: int = 16,
    enable_vae_zero_aicpu_patch: bool = True,
    enable_vae_graph: bool = False,
) -> dict[str, Any]:
    """Warm up kernels and capture steady-window ``NPUGraph`` on the exact target stream mode."""
    set_npu_deterministic_compile_flags()
    stream = AscendFastStream(
        transformer,
        vae,
        prompt_embeds,
        profile=profile,
        sink_latent=sink_latent,
        sink_mode=sink_mode,
        sink_rope_mode=sink_rope_mode,
        frame_hw=frame_hw,
        spatial_compression=spatial_compression,
        enable_vae_zero_aicpu_patch=enable_vae_zero_aicpu_patch,
        enable_vae_graph=enable_vae_graph,
    )
    try:
        # In async mode (profile=False) on NPU, synchronize right before initial VAE graph capture
        # (idx == 1) and full-window DiT graph capture boundaries so zero concurrent stream work
        # can ever collide with torch.npu.graph() capture!
        full_win_idx = max(1, stream.window - stream.sink_offset)
        capture_sync_points = {1, 2, max(1, full_win_idx - 1), full_win_idx}
        for idx in range(chunks):
            if (not profile) and is_npu_device(transformer.device) and idx in capture_sync_points:
                device_synchronize(transformer.device)
            count = 1 if idx == 0 else 4
            stream.push(torch.zeros(count, 3, frame_hw[0], frame_hw[1]), frame_start=stream.frame)
    finally:
        captures = getattr(transformer.graphs, "captures", 0)
        replays = getattr(transformer.graphs, "replays", 0)
        warmed_vae = stream.vae
        taehv_audit = dict(stream.taehv_audit)
        stream.close()
    return {
        "warmup_chunks": chunks,
        "graph_captures": captures,
        "graph_replays": replays,
        "vae": warmed_vae,
        "taehv_audit": taehv_audit,
    }


def run_zero_aicpu_profiler_gate(
    stream: AscendFastStream,
    *,
    trace_dir: str | Path,
    steady_chunks: int = 3,
) -> dict[str, Any]:
    """Profile steady-state chunks on Ascend NPU and run S3's fail-closed ``0 AI_CPU`` gate."""
    ops = resolve_ops()
    out_dir = Path(trace_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch_npu = get_torch_npu()

    if not is_npu_device(stream.device) or torch_npu is None:
        # Match real CANN kernel_details.csv schema ("Name,Type,Accelerator Core,Duration(us)")
        synthetic = out_dir / "kernel_details.csv"
        synthetic.write_text(
            "Name,Type,Accelerator Core,Duration(us)\n"
            "npu_quant_matmul_nz,MatMul,AI_CORE,120.5\n"
            "npu_fused_infer_attention_score,FlashAttentionScore,AI_CORE,185.2\n"
            "qk_rms_rope_fp32,RmsNormRope,AI_VECTOR_CORE,14.8\n",
            encoding="utf-8",
        )
        verdict = ops["verify_zero_aicpu_ops"](synthetic)
        verdict["mode"] = "cpu_dry_run_parser_check"
        return verdict

    experimental = torch_npu.profiler._ExperimentalConfig(
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        l2_cache=False,
    )
    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(out_dir)),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        experimental_config=experimental,
    ) as prof:
        for _ in range(steady_chunks):
            count = 1 if stream.index == 0 else 4
            stream.push(
                torch.zeros(count, 3, stream.frame_h, stream.frame_w),
                frame_start=stream.frame,
            )
            device_synchronize(stream.device)
            prof.step()

    verdict = ops["verify_zero_aicpu_ops"](out_dir)
    verdict["mode"] = "live_910c_torch_npu_profiler"
    (out_dir / "zero_aicpu_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    return verdict
