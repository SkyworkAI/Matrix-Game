# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Wire-compatible Matrix-Game 4.0 IPC framing + zero-dep RFC 6455 WebSocket binary codec.

Matches ``Matrix-Game-4/matrix_game/server/game.py`` and ``game/src/ReferenceServerMain.cpp``:
- Binary frame header: ``HEADER = struct.Struct("!II")`` -> ``(json_len, payload_len)``
- JSON metadata UTF-8 bytes followed immediately by raw binary pixel payload (``rgba``, ``rgb24``,
  or length-prefixed multi-frame ``jpeg`` for low-bandwidth Mac <-> 910C SSH/WAN streaming).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import socket
import struct
import threading
from typing import Any

import numpy as np
from PIL import Image

HEADER = struct.Struct("!II")
FRAME_LEN_HDR = struct.Struct("!I")
MAX_JSON_BYTES = 65536
MAX_PAYLOAD_BYTES = 4 * 1280 * 720 * 4  # 4 frames of 720p RGBA (~14.7 MB)
_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def recv_exact(sock: socket.socket, size: int) -> bytearray:
    """Read exactly ``size`` bytes from a stream socket or raise ``EOFError``."""
    data = bytearray(size)
    view = memoryview(data)
    while view:
        n = sock.recv_into(view)
        if n == 0:
            raise EOFError("IPC peer disconnected unexpectedly")
        view = view[n:]
    return data


def pack_packet(meta: dict[str, Any], payload: bytes | bytearray | memoryview = b"") -> bytes:
    """Encode ``(meta, payload)`` into Matrix-Game 4.0 ``!II`` framed packet bytes."""
    meta_bytes = json.dumps(meta, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if not 0 < len(meta_bytes) <= MAX_JSON_BYTES:
        raise ValueError(f"IPC JSON header length out of bounds: {len(meta_bytes)}")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError(f"IPC payload exceeds max size ({len(payload)} > {MAX_PAYLOAD_BYTES})")
    return HEADER.pack(len(meta_bytes), len(payload)) + meta_bytes + bytes(payload)


def unpack_packet_bytes(raw: bytes | bytearray | memoryview) -> tuple[dict[str, Any], bytes]:
    if len(raw) < HEADER.size:
        raise ValueError("Truncated IPC packet header")
    json_len, payload_len = HEADER.unpack_from(raw, 0)
    if not 0 < json_len <= MAX_JSON_BYTES or payload_len > MAX_PAYLOAD_BYTES:
        raise ValueError(f"Invalid IPC packet lengths: json={json_len}, payload={payload_len}")
    expected_total = HEADER.size + json_len + payload_len
    if len(raw) != expected_total:
        raise ValueError(f"IPC packet length mismatch: got {len(raw)}, expected {expected_total}")
    meta = json.loads(bytes(raw[HEADER.size : HEADER.size + json_len]).decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"IPC JSON header must be a JSON object, got {type(meta).__name__}")
    payload = bytes(raw[HEADER.size + json_len :])
    return meta, payload


def send_tcp_packet(sock: socket.socket, meta: dict[str, Any], payload: bytes | bytearray | memoryview = b"") -> None:
    sock.sendall(pack_packet(meta, payload))


def read_tcp_packet(sock: socket.socket) -> tuple[dict[str, Any], bytes]:
    json_len, payload_len = HEADER.unpack(recv_exact(sock, HEADER.size))
    if not 0 < json_len <= MAX_JSON_BYTES or payload_len > MAX_PAYLOAD_BYTES:
        raise ValueError(f"Invalid TCP IPC packet sizes: json={json_len}, payload={payload_len}")
    meta = json.loads(bytes(recv_exact(sock, json_len)).decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"TCP IPC JSON header must be a JSON object, got {type(meta).__name__}")
    payload = bytes(recv_exact(sock, payload_len)) if payload_len else b""
    return meta, payload


def encode_rgb_frames(
    frames_thwc: np.ndarray, *, codec: str = "jpeg", jpeg_quality: int = 85
) -> tuple[bytes, str]:
    """Encode uint8 ``[T, H, W, 3|4]`` frames into ``rgba``, ``rgb24``, or length-prefixed ``jpeg``."""
    arr = np.asarray(frames_thwc, dtype=np.uint8)
    if arr.ndim != 4 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"Expected uint8 [T, H, W, 3|4], got {arr.shape} {arr.dtype}")
    if codec == "rgba":
        if arr.shape[-1] == 3:
            alpha = np.full((*arr.shape[:3], 1), 255, dtype=np.uint8)
            arr = np.concatenate((arr, alpha), axis=-1)
        return np.ascontiguousarray(arr).tobytes(), "rgba"
    rgb = arr[..., :3]
    if codec == "rgb24":
        return np.ascontiguousarray(rgb).tobytes(), "rgb24"
    if codec == "jpeg":
        parts: list[bytes] = []
        for frame in rgb:
            buf = io.BytesIO()
            Image.fromarray(frame, mode="RGB").save(buf, format="JPEG", quality=int(jpeg_quality), subsampling=0)
            blob = buf.getvalue()
            parts.append(FRAME_LEN_HDR.pack(len(blob)) + blob)
        return b"".join(parts), "jpeg"
    raise ValueError(f"Unsupported pixel codec: {codec!r} (expected rgba|rgb24|jpeg)")


def decode_rgb_frames(
    payload: bytes | bytearray | memoryview,
    *,
    count: int,
    height: int,
    width: int,
    codec: str = "rgba",
) -> np.ndarray:
    """Decode ``rgba``, ``rgb24``, or length-prefixed ``jpeg`` payload to uint8 ``[T, H, W, 3]``."""
    if count < 1 or height < 1 or width < 1:
        raise ValueError(f"Frame dimensions must be >= 1, got count={count}, height={height}, width={width}")
    if codec == "rgba":
        expected = count * height * width * 4
        if len(payload) != expected:
            raise ValueError(f"RGBA payload mismatch: got {len(payload)}, expected {expected}")
        rgba = np.frombuffer(payload, dtype=np.uint8).reshape(count, height, width, 4)
        return np.ascontiguousarray(rgba[..., :3])
    if codec == "rgb24":
        expected = count * height * width * 3
        if len(payload) != expected:
            raise ValueError(f"RGB24 payload mismatch: got {len(payload)}, expected {expected}")
        return np.frombuffer(payload, dtype=np.uint8).reshape(count, height, width, 3).copy()
    if codec == "jpeg":
        frames: list[np.ndarray] = []
        offset = 0
        total = len(payload)
        raw_bytes = bytes(payload)
        for _ in range(count):
            if offset + FRAME_LEN_HDR.size > total:
                raise ValueError("Truncated JPEG frame length prefix")
            (flen,) = FRAME_LEN_HDR.unpack_from(raw_bytes, offset)
            offset += FRAME_LEN_HDR.size
            if offset + flen > total:
                raise ValueError("Truncated JPEG frame body")
            img = Image.open(io.BytesIO(raw_bytes[offset : offset + flen])).convert("RGB")
            if img.size != (width, height):
                raise ValueError(f"Decoded JPEG size {img.size} != ({width}, {height})")
            frames.append(np.asarray(img, dtype=np.uint8))
            offset += flen
        if offset != total:
            raise ValueError(f"Trailing bytes after JPEG bundle: {total - offset}")
        return np.stack(frames, axis=0)
    raise ValueError(f"Unsupported pixel codec: {codec!r}")


# ---------------------------------------------------------------------------
# Pure-stdlib RFC 6455 WebSocket binary framing (zero external packages!)
# ---------------------------------------------------------------------------

def _xor_mask_bytes(data: bytes, mask_key: bytes) -> bytes:
    """RFC 6455 4-byte cyclic XOR masking in pure uint8 (zero int64 index allocation)."""
    if not data:
        return b""
    arr = np.frombuffer(data, dtype=np.uint8)
    key = np.frombuffer(mask_key, dtype=np.uint8)
    n4 = (len(arr) // 4) * 4
    out = np.empty_like(arr)
    if n4:
        np.bitwise_xor(arr[:n4].reshape(-1, 4), key[None, :], out=out[:n4].reshape(-1, 4))
    rem = len(arr) - n4
    if rem:
        np.bitwise_xor(arr[n4:], key[:rem], out=out[n4:])
    return out.tobytes()


def _read_http_headers(sock: socket.socket, max_bytes: int = 16384) -> bytes:
    """Read HTTP upgrade header strictly up to ``\\r\\n\\r\\n`` without consuming pipelined WS bytes."""
    buf = bytearray()
    while not buf.endswith(b"\r\n\r\n"):
        b = sock.recv(1)
        if not b:
            raise EOFError("Socket closed during WebSocket HTTP upgrade handshake")
        buf.extend(b)
        if len(buf) > max_bytes:
            raise ValueError("WebSocket HTTP upgrade header too large")
    return bytes(buf)


def ws_server_handshake(sock: socket.socket) -> str:
    """Perform RFC 6455 server-side WebSocket handshake; returns requested path."""
    raw = _read_http_headers(sock).decode("utf-8", errors="replace")
    lines = raw.split("\r\n")
    req_parts = lines[0].split(" ")
    if len(req_parts) < 2 or req_parts[0] != "GET":
        raise ValueError(f"Invalid WebSocket HTTP request line: {lines[0]!r}")
    path = req_parts[1]
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    key = headers.get("sec-websocket-key")
    if not key:
        raise ValueError("Missing Sec-WebSocket-Key header")
    accept = base64.b64encode(hashlib.sha1((key + _WS_MAGIC_GUID).encode("ascii")).digest()).decode("ascii")
    resp = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
    ).encode("ascii")
    sock.sendall(resp)
    return path


def ws_client_handshake(sock: socket.socket, host: str, port: int, path: str = "/ws") -> None:
    """Perform RFC 6455 client-side WebSocket handshake."""
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    expected_accept = base64.b64encode(
        hashlib.sha1((key + _WS_MAGIC_GUID).encode("ascii")).digest()
    ).decode("ascii")
    req = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    ).encode("ascii")
    sock.sendall(req)
    raw = _read_http_headers(sock).decode("utf-8", errors="replace")
    lines = raw.split("\r\n")
    if "101" not in lines[0]:
        raise ConnectionError(f"WebSocket handshake rejected: {lines[0]!r}")
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    if headers.get("sec-websocket-accept") != expected_accept:
        raise ConnectionError("Invalid Sec-WebSocket-Accept from WebSocket server")


def _build_ws_frame(opcode: int, data: bytes, *, mask: bool = False) -> bytes:
    length = len(data)
    header = bytearray([0x80 | (opcode & 0x0F)])
    mask_bit = 0x80 if mask else 0x00
    if length < 126:
        header.append(mask_bit | length)
    elif length < 65536:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))
    if mask:
        mask_key = os.urandom(4)
        header.extend(mask_key)
        return bytes(header) + _xor_mask_bytes(data, mask_key)
    return bytes(header) + data


def ws_send_binary(sock: socket.socket, data: bytes, *, mask: bool = False) -> None:
    """Send a single FIN RFC 6455 binary frame (opcode 0x2)."""
    sock.sendall(_build_ws_frame(0x2, data, mask=mask))


def ws_recv_binary(
    sock: socket.socket,
    *,
    max_bytes: int = MAX_PAYLOAD_BYTES + MAX_JSON_BYTES + 16,
    mask_pong: bool = False,
    send_lock: threading.Lock | None = None,
) -> bytes:
    """Receive one RFC 6455 binary message (with RFC-compliant masked/locked control frames)."""
    while True:
        b1, b2 = recv_exact(sock, 2)
        fin = bool(b1 & 0x80)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        is_control = bool(opcode & 0x08)
        if is_control:
            if not fin or length > 125:
                raise ValueError(f"Illegal RFC 6455 control frame: opcode={opcode}, fin={fin}, len={length}")
        if length == 126:
            (length,) = struct.unpack("!H", recv_exact(sock, 2))
        elif length == 127:
            (length,) = struct.unpack("!Q", recv_exact(sock, 8))
        if length > max_bytes:
            raise ValueError(f"WebSocket frame too large: {length} > {max_bytes}")
        mask_key = bytes(recv_exact(sock, 4)) if masked else b""
        payload = bytes(recv_exact(sock, length)) if length else b""
        if masked and payload:
            payload = _xor_mask_bytes(payload, mask_key)
        if opcode == 0x8:  # Close -> echo valid 2-byte status code (or empty) under lock before EOF
            close_body = payload[:2] if len(payload) >= 2 else b""
            close_frame = _build_ws_frame(0x8, close_body, mask=mask_pong)
            try:
                if send_lock is not None:
                    with send_lock:
                        sock.sendall(close_frame)
                else:
                    sock.sendall(close_frame)
            except OSError:
                pass
            raise EOFError("WebSocket peer sent close frame")
        if opcode == 0x9:  # Ping -> RFC 6455 compliant Pong under send_lock
            pong_frame = _build_ws_frame(0xA, payload, mask=mask_pong)
            if send_lock is not None:
                with send_lock:
                    sock.sendall(pong_frame)
            else:
                sock.sendall(pong_frame)
            continue
        if opcode == 0xA:  # Pong
            continue
        if not fin:
            raise ValueError("Fragmented WebSocket frames are not supported on binary IPC stream")
        if opcode != 0x2:
            raise ValueError(f"Expected binary WebSocket frame (0x2), got opcode={opcode}")
        return payload


def send_ws_packet(
    sock: socket.socket,
    meta: dict[str, Any],
    payload: bytes | bytearray | memoryview = b"",
    *,
    mask: bool = False,
) -> None:
    ws_send_binary(sock, pack_packet(meta, payload), mask=mask)


def read_ws_packet(
    sock: socket.socket, *, mask_pong: bool = False, send_lock: threading.Lock | None = None
) -> tuple[dict[str, Any], bytes]:
    return unpack_packet_bytes(ws_recv_binary(sock, mask_pong=mask_pong, send_lock=send_lock))
