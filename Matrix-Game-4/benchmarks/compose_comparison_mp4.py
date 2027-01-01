# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compose side-by-side comparison MP4 videos (Low-Poly | 910C BF16 | 910C W8A8+NPUGraph)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _draw_banner(width: int, height: int, panels: Sequence[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
    """Render a crisp dark top header bar labeling each side-by-side video panel."""
    banner = Image.new("RGB", (width, height), (14, 18, 28))
    draw = ImageDraw.Draw(banner)
    font = ImageFont.load_default()
    n = len(panels)
    panel_w = width // n
    for idx, (label, accent) in enumerate(panels):
        x0 = idx * panel_w
        draw.rectangle([x0, 0, x0 + panel_w - 1, 4], fill=accent)
        if idx > 0:
            draw.line([(x0, 0), (x0, height)], fill=(45, 55, 72), width=2)
        draw.text((x0 + 14, max(8, (height - 14) // 2)), label, fill=(241, 245, 249), font=font)
    return np.asarray(banner, dtype=np.uint8)


def compose_side_by_side_mp4(
    streams: Sequence[tuple[str, np.ndarray, tuple[int, int, int]]],
    output_mp4: str | Path,
    *,
    fps: float = 40.0,
    banner_height: int = 36,
    crf: int = 18,
) -> Path:
    """Write an H.264 MP4 placing multiple ``[T, H, W, 3]`` uint8 streams side by side.

    Args:
        streams: Sequence of ``(label, frames_thwc, accent_rgb)`` tuples with equal ``(T, H, W)``.
        output_mp4: Destination ``.mp4`` path.
        fps: Output frame rate.
    """
    if not streams:
        raise ValueError("At least one stream is required")
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary not found in PATH; install ffmpeg to export comparison MP4")

    first = np.asarray(streams[0][1], dtype=np.uint8)
    if first.ndim != 4 or first.shape[-1] != 3:
        raise ValueError(f"Expected uint8 [T, H, W, 3] stream, got {first.shape}")
    num_frames, h, w, _ = first.shape
    arrays: list[np.ndarray] = []
    panel_meta: list[tuple[str, tuple[int, int, int]]] = []
    for label, arr, accent in streams:
        a = np.asarray(arr, dtype=np.uint8)
        if a.shape != (num_frames, h, w, 3):
            raise ValueError(f"Stream {label!r} shape {a.shape} != {(num_frames, h, w, 3)}")
        arrays.append(a)
        panel_meta.append((label, accent))

    out_w = w * len(arrays)
    out_h = h + banner_height
    # Ensure even height for yuv420p
    if out_h % 2 != 0:
        banner_height += 1
        out_h = h + banner_height
    banner = _draw_banner(out_w, banner_height, panel_meta)

    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".partial.mp4")

    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{out_w}x{out_h}",
        "-r", f"{fps:.3f}",
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", str(int(crf)),
        "-preset", "fast",
        "-movflags", "+faststart",
        str(tmp_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for t in range(num_frames):
            row = np.concatenate([a[t] for a in arrays], axis=1)
            frame = np.concatenate([banner, row], axis=0)
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {rc}")
        tmp_path.replace(out_path)
    except BaseException:
        try:
            proc.kill()
            proc.wait(timeout=2)
        except Exception:
            pass
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path
