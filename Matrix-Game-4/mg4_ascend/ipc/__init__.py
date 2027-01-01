# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""No-OpenGL Ascend host dual-playable IPC: Mode 1 (llvmpipe 864x480) & Mode 2 (Mac <-> 910C TCP/WS)."""

from .mac_client import MacGameClient
from .protocol import (
    HEADER,
    decode_rgb_frames,
    encode_rgb_frames,
    pack_packet,
    read_tcp_packet,
    read_ws_packet,
    send_tcp_packet,
    send_ws_packet,
    unpack_packet_bytes,
    ws_client_handshake,
    ws_recv_binary,
    ws_send_binary,
    ws_server_handshake,
)
from .remote_bridge import RemoteGameBridge, make_ascend_stream_renderer, run_remote_neural_server
from .software_render import (
    SoftwareRenderCastleGame,
    SyntheticLowPolyGame,
    build_software_render_env,
    normalize_chunk_to_864x480,
    validate_renderer_ascend,
)

__all__ = [
    "HEADER",
    "MacGameClient",
    "RemoteGameBridge",
    "SoftwareRenderCastleGame",
    "SyntheticLowPolyGame",
    "build_software_render_env",
    "decode_rgb_frames",
    "encode_rgb_frames",
    "make_ascend_stream_renderer",
    "normalize_chunk_to_864x480",
    "pack_packet",
    "read_tcp_packet",
    "read_ws_packet",
    "run_remote_neural_server",
    "send_tcp_packet",
    "send_ws_packet",
    "unpack_packet_bytes",
    "validate_renderer_ascend",
    "ws_client_handshake",
    "ws_recv_binary",
    "ws_send_binary",
    "ws_server_handshake",
]
