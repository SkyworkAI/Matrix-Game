# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mode 2 Server (Ascend 910C side): Remote Mac 60 FPS Client <-> 910C 50+ FPS Neural Render Bridge.

Exposes Matrix-Game 4.0's JSON+RGB IPC over loopback-only TCP (default ``127.0.0.1:18800``,
intended for SSH port forwarding ``ssh -L 18800:127.0.0.1:18800``) OR zero-dependency RFC 6455
WebSocket (``ws://127.0.0.1:18801/ws``).

Security posture (aligned with Matrix-Game-4 ``SECURITY.md``):
- Binds strictly to ``127.0.0.1`` by default; non-loopback bind requires explicit
  ``allow_remote_bind=True`` and is never silently exposed to the public Internet.
"""

from __future__ import annotations

import logging
import queue
import socket
import threading
import time
from typing import Any, Callable

import numpy as np

from mg4_ascend.ipc.protocol import (
    decode_rgb_frames,
    encode_rgb_frames,
    read_tcp_packet,
    read_ws_packet,
    send_tcp_packet,
    send_ws_packet,
    ws_server_handshake,
)
from mg4_ascend.ipc.software_render import normalize_chunk_to_864x480
from mg4_ascend.pipeline.ascend_stream import DEFAULT_HEIGHT, DEFAULT_WIDTH, frames_to_tensor, tensor_to_uint8

LOG = logging.getLogger("mg4_ascend.remote_bridge")


class RemoteGameBridge:
    """Drop-in replacement for ``CastleGame`` accepting a remote Mac client over TCP or WebSocket."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 18800,
        transport: str = "tcp",
        allow_remote_bind: bool = False,
        accept_timeout: float = 120.0,
        return_codec: str = "jpeg",
        return_jpeg_quality: int = 85,
    ):
        if transport not in ("tcp", "ws"):
            raise ValueError(f"transport must be 'tcp' or 'ws', got {transport!r}")
        if host not in ("127.0.0.1", "localhost", "::1"):
            if not allow_remote_bind:
                raise ValueError(
                    f"Refusing non-loopback bind {host!r} without allow_remote_bind=True (use SSH tunnel instead)"
                )
            LOG.warning(
                "SECURITY WARNING: Binding unauthenticated %s IPC bridge to non-loopback host %r; "
                "use SSH port forwarding over loopback whenever possible.",
                transport,
                host,
            )
        self.host = host
        self.transport = transport
        self.return_codec = return_codec
        self.return_jpeg_quality = int(return_jpeg_quality)

        self.closed = threading.Event()
        self.send_lock = threading.Lock()
        self.credit = threading.Semaphore(1)
        self.queue: queue.Queue = queue.Queue(maxsize=2)
        self.error: BaseException | None = None
        self.ended: dict[str, Any] | None = None
        self.received = 0
        self.hello: dict[str, Any] = {}
        self.client_addr: tuple[str, int] | None = None

        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        self._server_sock = socket.socket(family, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((host, int(port)))
        self._server_sock.listen(1)
        self.bound_port: int = int(self._server_sock.getsockname()[1])
        self._server_sock.settimeout(accept_timeout)
        self._client_sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

    def _send_raw(self, meta: dict[str, Any], payload: bytes = b"") -> None:
        assert self._client_sock is not None
        with self.send_lock:
            if self.closed.is_set():
                return
            if self.transport == "ws":
                send_ws_packet(self._client_sock, meta, payload, mask=False)
            else:
                send_tcp_packet(self._client_sock, meta, payload)

    def _read_raw(self) -> tuple[dict[str, Any], bytes]:
        assert self._client_sock is not None
        if self.transport == "ws":
            return read_ws_packet(self._client_sock, mask_pong=False, send_lock=self.send_lock)
        return read_tcp_packet(self._client_sock)

    def accept(self) -> dict[str, Any]:
        """Wait for one remote Mac client, complete handshake, and start background chunk reader."""
        conn, addr = self._server_sock.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._client_sock = conn
        self.client_addr = addr
        try:
            conn.settimeout(20.0)
            if self.transport == "ws":
                ws_server_handshake(conn)
            hello, payload = self._read_raw()
            if payload or hello.get("type") != "hello" or hello.get("schema") != 1:
                raise ValueError(f"Invalid remote client hello packet: {hello!r}")
            self.hello = hello
            self._send_raw(
                {
                    "type": "hello_ack",
                    "schema": 1,
                    "backend": "ascend910c",
                    "target_width": DEFAULT_WIDTH,
                    "target_height": DEFAULT_HEIGHT,
                    "return_codec": self.return_codec,
                }
            )
            conn.settimeout(None)
            self._thread = threading.Thread(
                target=self._produce, name=f"mg4-remote-{self.transport}", daemon=True
            )
            self._thread.start()
            return self.hello
        except BaseException:
            self.close()
            raise

    def send(self, value: dict[str, Any]) -> None:
        """Send control or protocol message back to the remote Mac game client."""
        if self._client_sock is None or self.ended is not None:
            return
        try:
            self._send_raw(value)
        except (BrokenPipeError, ConnectionResetError, OSError):
            if value.get("type") != "controls":
                raise

    def send_rendered_chunk(
        self,
        frame_start: int,
        rgb_thwc: np.ndarray,
        *,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        """Push neural-rendered ``[T, H, W, 3]`` uint8 frames back to the remote Mac client."""
        if self._client_sock is None or self.closed.is_set():
            return
        arr = np.asarray(rgb_thwc, dtype=np.uint8)
        payload, codec = encode_rgb_frames(
            arr, codec=self.return_codec, jpeg_quality=self.return_jpeg_quality
        )
        meta = {
            "type": "rendered_chunk",
            "frame_start": int(frame_start),
            "count": int(arr.shape[0]),
            "width": int(arr.shape[2]),
            "height": int(arr.shape[1]),
            "codec": codec,
            "metrics": metrics or {},
        }
        self._send_raw(meta, payload)

    def _produce(self) -> None:
        try:
            while not self.closed.is_set():
                self.credit.acquire()
                if self.closed.is_set():
                    return
                self._send_raw({"type": "request", "frame_start": self.received})
                meta, payload = self._read_raw()
                mtype = meta.get("type")
                if mtype in ("end", "stop"):
                    self.ended = meta
                    return
                if mtype not in ("chunk", "frame"):
                    raise ValueError(f"Unexpected remote client packet type: {mtype!r}")
                count = int(meta["count"])
                frame_start = int(meta["frame_start"])
                if frame_start != self.received:
                    raise ValueError(f"Remote frame_start mismatch: got {frame_start}, expected {self.received}")
                width = int(meta.get("width", self.hello.get("width", DEFAULT_WIDTH)))
                height = int(meta.get("height", self.hello.get("height", DEFAULT_HEIGHT)))
                codec = str(meta.get("codec", "rgba"))
                rgb = decode_rgb_frames(payload, count=count, height=height, width=width, codec=codec)
                rgb_864 = normalize_chunk_to_864x480(rgb, target_h=DEFAULT_HEIGHT, target_w=DEFAULT_WIDTH)
                states = meta.get("states", [{"frame": frame_start + i} for i in range(count)])
                self.received += count
                self.queue.put_nowait((rgb_864, states))
        except BaseException as exc:
            if not self.closed.is_set():
                self.error = exc

    def next(self, cancel: threading.Event) -> tuple[np.ndarray, list[dict[str, Any]]] | None:
        while not cancel.is_set() and not self.closed.is_set():
            # Always drain queued final chunks before checking self.ended!
            try:
                item = self.queue.get_nowait()
                self.credit.release()
                return item
            except queue.Empty:
                pass
            if self.error is not None:
                raise RuntimeError(f"Remote Mac bridge failed: {self.error}") from self.error
            if self.ended is not None:
                return None
            try:
                item = self.queue.get(timeout=0.05)
                self.credit.release()
                return item
            except queue.Empty:
                continue
        return None

    def close(self) -> None:
        if self.closed.is_set():
            return
        self.closed.set()
        self.credit.release()
        if self._client_sock is not None:
            try:
                self._client_sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._client_sock.close()
        try:
            self._server_sock.close()
        except OSError:
            pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)


def run_remote_neural_server(
    bridge: RemoteGameBridge,
    render_chunk_fn: Callable[[np.ndarray, int], tuple[np.ndarray, dict[str, float]]],
    *,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Serve one remote Mac session: receive low-poly chunks, render on 910C, stream frames back."""
    stop_ev = cancel if cancel is not None else threading.Event()
    chunks_served = 0
    frames_served = 0
    steady_frames = 0
    steady_seconds = 0.0
    t_start = time.perf_counter()

    while not stop_ev.is_set():
        item = bridge.next(stop_ev)
        if item is None:
            break
        lowpoly_rgb, states = item
        if not states or not isinstance(states[0], dict) or "frame" not in states[0]:
            raise ValueError(f"Remote chunk missing valid states[0]['frame']: {states!r}")
        frame_start = int(states[0]["frame"])
        t0 = time.perf_counter()
        rendered_rgb, timings = render_chunk_fn(lowpoly_rgb, frame_start)
        dt = time.perf_counter() - t0
        if chunks_served >= 2:
            steady_frames += int(rendered_rgb.shape[0])
            steady_seconds += dt
        server_fps = (steady_frames / steady_seconds) if steady_seconds > 0 else (rendered_rgb.shape[0] / max(dt, 1e-6))
        metrics = {
            **timings,
            "chunk_ms": dt * 1000.0,
            "server_fps": server_fps,
            "chunk_index": chunks_served,
        }
        bridge.send_rendered_chunk(frame_start, rendered_rgb, metrics=metrics)
        chunks_served += 1
        frames_served += int(rendered_rgb.shape[0])

    total_s = time.perf_counter() - t_start
    return {
        "chunks_served": chunks_served,
        "frames_served": frames_served,
        "steady_frames": steady_frames,
        "steady_fps": (steady_frames / steady_seconds) if steady_seconds > 0 else 0.0,
        "wall_seconds": total_s,
    }


def make_ascend_stream_renderer(stream: Any) -> Callable[[np.ndarray, int], tuple[np.ndarray, dict[str, float]]]:
    """Wrap an ``AscendFastStream`` into the ``render_chunk_fn`` callback for ``run_remote_neural_server``."""

    def _render(lowpoly_rgb: np.ndarray, frame_start: int) -> tuple[np.ndarray, dict[str, float]]:
        pixels = frames_to_tensor([frame for frame in lowpoly_rgb])
        chunk = stream.push(pixels, frame_start=frame_start)
        assert chunk.pixels is not None
        return tensor_to_uint8(chunk.pixels), dict(chunk.timings_ms)

    return _render
