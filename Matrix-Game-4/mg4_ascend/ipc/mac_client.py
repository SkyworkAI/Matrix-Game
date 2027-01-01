# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mode 2 Client (Local Mac 60 FPS low-poly <-> Remote Ascend 910C 50+ FPS neural renderer).

Connects over SSH-tunneled TCP (``127.0.0.1:18800``) or pure-stdlib RFC 6455 WebSocket
(``ws://127.0.0.1:18801/ws``). Streams low-poly ``864x480`` frames from either:
1. Local macOS native ``CastleReferenceServer`` binary (60 FPS Metal/OpenGL!),
2. A local low-poly ``.mp4`` recording, OR
3. Built-in ``SyntheticLowPolyGame`` (0-dependency smoke test),

and receives real-time 50+ FPS neural-rendered frames back from Ascend 910C!
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import socket
import threading
import time
from typing import Any

import numpy as np

from mg4_ascend.ipc.protocol import (
    decode_rgb_frames,
    encode_rgb_frames,
    read_tcp_packet,
    read_ws_packet,
    send_tcp_packet,
    send_ws_packet,
    ws_client_handshake,
)
from mg4_ascend.ipc.software_render import SyntheticLowPolyGame, normalize_chunk_to_864x480
from mg4_ascend.pipeline.ascend_stream import DEFAULT_HEIGHT, DEFAULT_WIDTH


class MacGameClient:
    """Bidirectional TCP/WebSocket client running on macOS talking to Ascend 910C ``RemoteGameBridge``."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 18800,
        transport: str = "tcp",
        ws_path: str = "/ws",
        upload_codec: str = "jpeg",
        jpeg_quality: int = 85,
        timeout: float = 30.0,
    ):
        if transport not in ("tcp", "ws"):
            raise ValueError(f"transport must be 'tcp' or 'ws', got {transport!r}")
        self.host = host
        self.port = int(port)
        self.transport = transport
        self.ws_path = ws_path
        self.upload_codec = upload_codec
        self.jpeg_quality = int(jpeg_quality)
        self.timeout = float(timeout)
        self._sock: socket.socket | None = None
        self.server_ack: dict[str, Any] = {}

    def connect(self, hello: dict[str, Any]) -> dict[str, Any]:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = sock
        try:
            if self.transport == "ws":
                ws_client_handshake(sock, self.host, self.port, path=self.ws_path)
            self._send(hello)
            ack, payload = self._read()
            if payload or ack.get("type") != "hello_ack":
                raise ConnectionError(f"Unexpected server handshake response: {ack!r}")
            sock.settimeout(None)
            self.server_ack = ack
            return ack
        except BaseException:
            self.close()
            raise

    def _send(self, meta: dict[str, Any], payload: bytes = b"") -> None:
        assert self._sock is not None
        if self.transport == "ws":
            send_ws_packet(self._sock, meta, payload, mask=True)
        else:
            send_tcp_packet(self._sock, meta, payload)

    def _read(self) -> tuple[dict[str, Any], bytes]:
        assert self._sock is not None
        if self.transport == "ws":
            return read_ws_packet(self._sock, mask_pong=True)
        return read_tcp_packet(self._sock)

    def run_session(
        self,
        source_game: Any,
        *,
        on_rendered: Any | None = None,
        cancel: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Pump low-poly chunks from ``source_game`` to 910C and receive rendered chunks back."""
        stop_ev = cancel if cancel is not None else threading.Event()
        self.connect(source_game.hello)

        chunks_completed = 0
        frames_completed = 0
        rtt_ms_list: list[float] = []
        server_fps_samples: list[float] = []
        pending_requests: deque[dict[str, Any]] = deque()
        t_session_start = time.perf_counter()

        while not stop_ev.is_set():
            if pending_requests:
                req = pending_requests.popleft()
            else:
                req, _ = self._read()
            rtype = req.get("type")
            if rtype == "controls":
                source_game.send(req)
                continue
            if rtype == "stop":
                break
            if rtype != "request":
                raise ValueError(f"Unexpected server message: {rtype!r}")

            item = source_game.next(stop_ev)
            if item is None:
                self._send({"type": "end", "reason": "completed", "frame_start": int(req["frame_start"])})
                break

            lowpoly_raw, states = item
            lowpoly_864 = normalize_chunk_to_864x480(lowpoly_raw, target_h=DEFAULT_HEIGHT, target_w=DEFAULT_WIDTH)
            payload, codec = encode_rgb_frames(
                lowpoly_864, codec=self.upload_codec, jpeg_quality=self.jpeg_quality
            )
            frame_start = int(states[0]["frame"])
            t0 = time.perf_counter()
            self._send(
                {
                    "type": "chunk",
                    "frame_start": frame_start,
                    "count": int(lowpoly_864.shape[0]),
                    "width": DEFAULT_WIDTH,
                    "height": DEFAULT_HEIGHT,
                    "codec": codec,
                    "states": states,
                },
                payload,
            )

            # Wait for matching rendered_chunk (queuing pipelined next-chunk requests & controls)
            while True:
                resp, resp_payload = self._read()
                mtype = resp.get("type")
                if mtype == "controls":
                    source_game.send(resp)
                    continue
                if mtype == "request":
                    pending_requests.append(resp)
                    continue
                if mtype != "rendered_chunk":
                    raise ValueError(f"Expected rendered_chunk from 910C server, got {mtype!r}")
                break

            rtt_ms = (time.perf_counter() - t0) * 1000.0
            rendered_rgb = decode_rgb_frames(
                resp_payload,
                count=int(resp["count"]),
                height=int(resp["height"]),
                width=int(resp["width"]),
                codec=str(resp["codec"]),
            )
            rtt_ms_list.append(rtt_ms)
            srv_fps = float(resp.get("metrics", {}).get("server_fps", 0.0))
            if srv_fps > 0:
                server_fps_samples.append(srv_fps)

            if on_rendered is not None:
                on_rendered(lowpoly_864, rendered_rgb, resp.get("metrics", {}), rtt_ms)

            chunks_completed += 1
            frames_completed += int(rendered_rgb.shape[0])

        wall_s = time.perf_counter() - t_session_start
        return {
            "transport": self.transport,
            "upload_codec": self.upload_codec,
            "return_codec": self.server_ack.get("return_codec"),
            "chunks_completed": chunks_completed,
            "frames_completed": frames_completed,
            "client_wall_fps": frames_completed / max(wall_s, 1e-6),
            "mean_rtt_ms": float(np.mean(rtt_ms_list)) if rtt_ms_list else 0.0,
            "p95_rtt_ms": float(np.percentile(rtt_ms_list, 95)) if rtt_ms_list else 0.0,
            "last_server_fps": server_fps_samples[-1] if server_fps_samples else 0.0,
        }

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._sock.close()
            self._sock = None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Mac 60 FPS low-poly <-> Ascend 910C 50+ FPS neural render client")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18800)
    parser.add_argument("--transport", choices=("tcp", "ws"), default="tcp")
    parser.add_argument("--upload-codec", choices=("jpeg", "rgb24", "rgba"), default="jpeg")
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--castle-root", type=Path, default=None, help="Path to local macOS Matrix-Game-4/game build root (containing bin/CastleReferenceServer)")
    parser.add_argument("--asset-root", type=Path, default=None, help="Path to Matrix-Game-4 resources/game assets")
    parser.add_argument("--scene", default="castle")
    parser.add_argument("--synthetic-chunks", type=int, default=35)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--save-side-by-side", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.castle_root is not None:
        from mg4_ascend.ipc.software_render import SoftwareRenderCastleGame

        source: Any = SoftwareRenderCastleGame(
            args.castle_root,
            fps=args.fps,
            scene=args.scene,
            asset_root=args.asset_root,
            allow_software_rendering=False,
            native_864x480_flag=False,
            continuous_pacing=False,
        )
    else:
        source = SyntheticLowPolyGame(fps=args.fps, scene=args.scene, total_chunks=args.synthetic_chunks)

    collected_pairs: list[tuple[np.ndarray, np.ndarray]] = []

    def _on_rendered(lowpoly: np.ndarray, rendered: np.ndarray, metrics: dict[str, Any], rtt_ms: float) -> None:
        if args.save_side_by_side is not None:
            collected_pairs.append((lowpoly, rendered))
        print(
            f"[MacClient] chunk={metrics.get('chunk_index')} frames={len(rendered)} "
            f"rtt={rtt_ms:.1f}ms server_fps={metrics.get('server_fps', 0.0):.1f}",
            flush=True,
        )

    client = MacGameClient(
        host=args.host,
        port=args.port,
        transport=args.transport,
        upload_codec=args.upload_codec,
        jpeg_quality=args.jpeg_quality,
    )
    try:
        summary = client.run_session(source, on_rendered=_on_rendered)
        if args.save_side_by_side is not None and collected_pairs:
            from benchmarks.compose_comparison_mp4 import compose_side_by_side_mp4

            lp_vid = np.concatenate([p[0] for p in collected_pairs], axis=0)
            rd_vid = np.concatenate([p[1] for p in collected_pairs], axis=0)
            compose_side_by_side_mp4(
                [
                    (f"Mac Local Low-Poly ({args.fps} FPS)", lp_vid, (148, 163, 184)),
                    (f"Remote Ascend 910C ({summary['last_server_fps']:.1f} FPS)", rd_vid, (16, 185, 129)),
                ],
                args.save_side_by_side,
                fps=float(min(args.fps, 40)),
            )
            summary["saved_side_by_side_mp4"] = str(args.save_side_by_side)
        print(json.dumps(summary, indent=2))
    finally:
        client.close()
        source.close()


if __name__ == "__main__":
    main()
