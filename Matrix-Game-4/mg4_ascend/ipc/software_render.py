# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mode 1 (No-OpenGL Ascend Host): Headless ``llvmpipe`` software rendering at 864x480 + synthetic source."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import queue
import socket
import subprocess
import threading
from typing import Any

import numpy as np
from PIL import Image

from mg4_ascend.ipc.protocol import decode_rgb_frames, read_tcp_packet, send_tcp_packet
from mg4_ascend.pipeline.ascend_stream import (
    CASTLE_DEFAULT_PROMPT,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    crop_and_resize_rgb,
)

LOG = logging.getLogger("mg4_ascend.software_render")
_SOFTWARE_RENDERER_MARKERS = ("llvmpipe", "softpipe", "software rasterizer", "swrast")


def validate_renderer_ascend(hello: dict[str, Any], *, allow_software_rendering: bool = False) -> str:
    """Validate OpenGL renderer string; allows Mesa ``llvmpipe`` only when explicitly opted in."""
    name = str(hello.get("renderer", "unknown"))
    if any(marker in name.lower() for marker in _SOFTWARE_RENDERER_MARKERS):
        if not allow_software_rendering:
            raise RuntimeError(
                f"Game is using software OpenGL ({name!r}). On headless Ascend 910C hosts without "
                "a graphics GPU, pass --allow-software-rendering (llvmpipe at 864x480) OR use "
                "RemoteGameBridge (Mode 2) with your local Mac 60 FPS client."
            )
        LOG.warning("Software OpenGL enabled via --allow-software-rendering: %s", name)
    return name


def build_software_render_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build Mesa ``llvmpipe`` headless EGL environment for OpenGL-less Ascend 910C hosts."""
    env = dict(os.environ if base_env is None else base_env)
    env["CASTLE_EGL"] = "1"
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    env["GALLIUM_DRIVER"] = "llvmpipe"
    env.setdefault("MESA_GL_VERSION_OVERRIDE", "3.3")
    env.setdefault("MESA_GLSL_VERSION_OVERRIDE", "330")
    # Limit llvmpipe worker threads so software rasterizer does not starve NPU host dispatch
    env.setdefault("LP_NUM_THREADS", "4")
    return env


def normalize_chunk_to_864x480(frames_thwc: np.ndarray, *, target_h: int = DEFAULT_HEIGHT, target_w: int = DEFAULT_WIDTH) -> np.ndarray:
    """Resize/crop ``[T, H, W, 3]`` uint8 frames to ``[T, 480, 864, 3]`` matching upstream preprocessing."""
    if frames_thwc.shape[1] == target_h and frames_thwc.shape[2] == target_w and frames_thwc.shape[3] == 3:
        return np.ascontiguousarray(frames_thwc)
    out = [
        np.asarray(crop_and_resize_rgb(Image.fromarray(f[..., :3], mode="RGB"), target_h, target_w), dtype=np.uint8)
        for f in frames_thwc
    ]
    return np.stack(out, axis=0)


class SoftwareRenderCastleGame:
    """Drop-in ``CastleGame`` launcher enabling ``llvmpipe`` native ``864x480`` capture on Ascend 910C."""

    def __init__(
        self,
        game_root: str | Path,
        *,
        fps: int = 40,
        log_path: str | Path = "/tmp/mg4_castle_sw.log",
        seed: int = 1729,
        scene: str = "castle",
        asset_root: str | Path | None = None,
        allow_software_rendering: bool = True,
        native_864x480_flag: bool = False,
        capture_width: int = DEFAULT_WIDTH,
        capture_height: int = DEFAULT_HEIGHT,
        continuous_pacing: bool = False,
    ):
        self.root = Path(game_root)
        self.asset_root = Path(asset_root) if asset_root is not None else self.root
        self.fps = int(fps)
        self.capture_width = int(capture_width)
        self.capture_height = int(capture_height)
        self.closed = threading.Event()
        self.lock = threading.Lock()
        self.credit = threading.Semaphore(1)
        self.queue: queue.Queue = queue.Queue(maxsize=1)
        self.error: BaseException | None = None
        self.ended: dict[str, Any] | None = None
        self.received = 0
        self.thread: threading.Thread | None = None
        self.process: subprocess.Popen | None = None
        self.log = None

        parent, child = socket.socketpair()
        self.socket = parent
        env = build_software_render_env() if allow_software_rendering else os.environ.copy()
        if os.uname().sysname == "Linux":
            env["CASTLE_EGL"] = "1"

        cmd = [
            str(self.root / "bin/CastleReferenceServer"),
            "--data-dir", str(self.asset_root),
            "--ipc-fd", str(child.fileno()),
            "--fps", str(self.fps),
            "--seed", str(seed),
            "--scene", scene,
            "--frame-packets", "0",
            "--capture-mode", "color",
            "--continuous-pacing", str(int(continuous_pacing)),
        ]
        if native_864x480_flag:
            cmd.extend(["--width", str(self.capture_width), "--height", str(self.capture_height)])

        try:
            self.log = open(log_path, "wb")
            self.process = subprocess.Popen(
                cmd, env=env, pass_fds=(child.fileno(),), stdout=self.log, stderr=self.log
            )
            child.close()
            self.socket.settimeout(30.0)
            hello, payload = read_tcp_packet(self.socket)
            if payload or hello.get("type") != "hello" or hello.get("schema") != 1:
                raise ValueError(f"Unexpected CastleReferenceServer handshake: {hello!r}")
            validate_renderer_ascend(hello, allow_software_rendering=allow_software_rendering)
            self.hello = hello
            self.src_width = int(hello.get("width", 1280))
            self.src_height = int(hello.get("height", 720))
            self.socket.settimeout(None)
            self.thread = threading.Thread(target=self._produce, name="castle-sw-render", daemon=True)
            self.thread.start()
        except BaseException:
            try:
                child.close()
            except OSError:
                pass
            self.close()
            raise

    def send(self, value: dict[str, Any]) -> None:
        with self.lock:
            if self.closed.is_set() or self.ended is not None:
                return
            try:
                send_tcp_packet(self.socket, value)
            except (BrokenPipeError, ConnectionResetError):
                if value.get("type") != "controls":
                    raise

    def _produce(self) -> None:
        try:
            while not self.closed.is_set():
                self.credit.acquire()
                if self.closed.is_set():
                    return
                self.send({"type": "request", "frame_start": self.received})
                meta, payload = read_tcp_packet(self.socket)
                if meta.get("type") == "end":
                    self.ended = meta
                    return
                expected_count = 1 if self.received == 0 else 4
                count = int(meta.get("count", -1))
                states = meta.get("states", [])
                if (
                    meta.get("type") != "chunk"
                    or meta.get("frame_start") != self.received
                    or count != expected_count
                    or [s.get("frame") for s in states] != list(range(self.received, self.received + count))
                ):
                    raise ValueError(f"Castle software-render chunk alignment mismatch: {meta!r}")
                rgb = decode_rgb_frames(
                    payload, count=count, height=self.src_height, width=self.src_width, codec="rgba"
                )
                rgb_864 = normalize_chunk_to_864x480(rgb, target_h=DEFAULT_HEIGHT, target_w=DEFAULT_WIDTH)
                self.received += count
                self.queue.put_nowait((rgb_864, states))
        except BaseException as exc:
            if not self.closed.is_set():
                self.error = exc

    def next(self, cancel: threading.Event) -> tuple[np.ndarray, list[dict[str, Any]]] | None:
        while not cancel.is_set() and not self.closed.is_set():
            if self.error is not None:
                raise RuntimeError(f"Software-render game failed: {self.error}") from self.error
            if self.ended is not None:
                return None
            try:
                val = self.queue.get(timeout=0.1)
                self.credit.release()
                return val
            except queue.Empty:
                continue
        return None

    def close(self) -> None:
        if self.closed.is_set():
            return
        self.closed.set()
        self.credit.release()
        try:
            self.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.socket.close()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
        if self.process is not None:
            try:
                self.process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=2.0)
        if self.log is not None:
            self.log.close()


class SyntheticLowPolyGame:
    """Zero-OpenGL deterministic low-poly castle procedural generator for 910C FPS & CI testing.

    Implements the exact ``CastleGame`` interface (``.hello``, ``.next(cancel)``, ``.send(...)``,
    ``.close()``) producing 1 frame on chunk 0, then 4 frames per chunk at native ``864x480`` RGB.
    """

    def __init__(
        self,
        *,
        fps: int = 40,
        scene: str = "castle",
        total_chunks: int = 35,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        prompt: str = CASTLE_DEFAULT_PROMPT,
    ):
        self.fps = int(fps)
        self.scene = scene
        self.total_chunks = int(total_chunks)
        self.width = int(width)
        self.height = int(height)
        self.chunk_idx = 0
        self.frame = 0
        self.closed = False
        self.last_controls: dict[str, Any] | None = None
        self.hello = {
            "type": "hello",
            "schema": 1,
            "scene": scene,
            "prompt": prompt,
            "prompt_verified": True,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "first_chunk": 1,
            "chunk": 4,
            "renderer": "synthetic-lowpoly-cpu",
            "capture_mode": "color",
            "continuous_pacing": False,
        }
        # Precompute base sky/ground/castle-silhouette coordinates for fast generation
        yy, xx = np.mgrid[0 : self.height, 0 : self.width]
        self._sky_r = (80 + 70 * (yy / self.height)).astype(np.float32)
        self._sky_g = (130 + 60 * (yy / self.height)).astype(np.float32)
        self._sky_b = (210 - 40 * (yy / self.height)).astype(np.float32)
        self._ground_mask = yy >= (self.height * 58 // 100)
        self._xx = xx
        self._yy = yy

    def _render_frame(self, frame_idx: int) -> np.ndarray:
        img = np.empty((self.height, self.width, 3), dtype=np.uint8)
        pan = (frame_idx * 7) % self.width
        img[..., 0] = self._sky_r.astype(np.uint8)
        img[..., 1] = self._sky_g.astype(np.uint8)
        img[..., 2] = self._sky_b.astype(np.uint8)
        # Ground courtyard
        img[self._ground_mask, 0] = 92
        img[self._ground_mask, 1] = 112
        img[self._ground_mask, 2] = 74
        # Moving low-poly castle tower & wall silhouette responding to frame index / controls
        yaw_shift = int(float((self.last_controls or {}).get("look_x", 0.0)) * 0.25)
        cx = (self.width // 2 + ((pan - self.width // 2) // 3) + yaw_shift) % self.width
        x0, x1 = max(0, cx - 90), min(self.width, cx + 90)
        y0, y1 = self.height * 22 // 100, self.height * 62 // 100
        img[y0:y1, x0:x1] = (145, 138, 128)
        # Glowing projectile dot
        px = (cx + (frame_idx * 13) % 160 - 80) % self.width
        py = self.height * 46 // 100
        img[max(0, py - 8) : min(self.height, py + 8), max(0, px - 8) : min(self.width, px + 8)] = (255, 180, 40)
        return img

    def send(self, value: dict[str, Any]) -> None:
        if value.get("type") == "controls":
            self.last_controls = dict(value)

    def next(self, cancel: threading.Event) -> tuple[np.ndarray, list[dict[str, Any]]] | None:
        if cancel.is_set() or self.closed or self.chunk_idx >= self.total_chunks:
            return None
        count = 1 if self.chunk_idx == 0 else 4
        frames = np.stack([self._render_frame(self.frame + i) for i in range(count)], axis=0)
        states = [
            {
                "frame": self.frame + i,
                "simulation_time": (self.frame + i + 1) / float(self.fps),
                "input_sequence": int((self.last_controls or {}).get("sequence", 0)),
            }
            for i in range(count)
        ]
        self.frame += count
        self.chunk_idx += 1
        return frames, states

    def close(self) -> None:
        self.closed = True
