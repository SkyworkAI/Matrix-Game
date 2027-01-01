#!/usr/bin/env bash
# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Mac 60 FPS Low-Poly <-> Remote Ascend 910C 50+ FPS Neural Render Demo Recorder
#
# Usage:
#   # 0-GPU local loopback self-test (spawns mock synthetic server + Mac client -> MP4):
#   DRY_RUN=1 bash scripts/record_mac_910c_demo.sh --out /tmp/mac_910c_demo_dry.mp4
#
#   # Live demo against Ascend 910C (after establishing: ssh -N -L 18800:127.0.0.1:18800 <910c>):
#   bash scripts/record_mac_910c_demo.sh --host 127.0.0.1 --port 18800 --out ./mac_vs_910c_live.mp4

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18800}"
TRANSPORT="${TRANSPORT:-tcp}"
UPLOAD_CODEC="${UPLOAD_CODEC:-jpeg}"
CHUNKS="${CHUNKS:-35}"
FPS="${FPS:-60}"
OUT_MP4="${OUT_MP4:-/tmp/mac_vs_910c_live_demo.mp4}"
CASTLE_ROOT="${CASTLE_ROOT:-}"
ASSET_ROOT="${ASSET_ROOT:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DRY_RUN="${DRY_RUN:-0}"

while [ $# -gt 0 ]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --transport) TRANSPORT="$2"; shift 2 ;;
    --codec) UPLOAD_CODEC="$2"; shift 2 ;;
    --chunks) CHUNKS="$2"; shift 2 ;;
    --fps) FPS="$2"; shift 2 ;;
    --out) OUT_MP4="$2"; shift 2 ;;
    --castle-root) CASTLE_ROOT="$2"; shift 2 ;;
    --asset-root) ASSET_ROOT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift 1 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done

if [ "$DRY_RUN" = "1" ]; then
  echo "=== [DRY-RUN] Local Loopback Mac <-> 910C Bridge Self-Test ==="
  PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}" "$PYTHON_BIN" - "$OUT_MP4" "$TRANSPORT" "$UPLOAD_CODEC" <<'PY'
import sys, threading
import numpy as np
from mg4_ascend.ipc.remote_bridge import RemoteGameBridge, run_remote_neural_server
from mg4_ascend.ipc.mac_client import MacGameClient
from mg4_ascend.ipc.software_render import SyntheticLowPolyGame
from benchmarks.compose_comparison_mp4 import compose_side_by_side_mp4

out_mp4, transport, codec = sys.argv[1], sys.argv[2], sys.argv[3]
bridge = RemoteGameBridge(host="127.0.0.1", port=0, transport=transport, accept_timeout=10.0, return_codec=codec)

def _srv():
    try:
        bridge.accept()
        run_remote_neural_server(
            bridge,
            lambda lp, fs: (np.clip(lp.astype(np.int16) + 18, 0, 255).astype(np.uint8), {"denoise": 10.5}),
        )
    finally:
        bridge.close()

t = threading.Thread(target=_srv, daemon=True)
t.start()
pairs = []
src = SyntheticLowPolyGame(fps=60, total_chunks=4)
cli = MacGameClient(host="127.0.0.1", port=bridge.bound_port, transport=transport, upload_codec=codec)
try:
    summary = cli.run_session(src, on_rendered=lambda lp, rd, m, rtt: pairs.append((lp, rd)))
finally:
    cli.close()
    src.close()
    t.join(timeout=10.0)

lp_vid = np.concatenate([p[0] for p in pairs], axis=0)
rd_vid = np.concatenate([p[1] for p in pairs], axis=0)
compose_side_by_side_mp4(
    [
        ("Mac Local Low-Poly (60 FPS)", lp_vid, (148, 163, 184)),
        (f"Ascend 910C Dry-Run ({summary['last_server_fps']:.1f} FPS)", rd_vid, (16, 185, 129)),
    ],
    out_mp4,
    fps=40.0,
)
print("MAC_910C_DEMO_DRY_RUN=PASS", out_mp4, summary["frames_completed"], "frames")
PY
  exit 0
fi

CLI_ARGS=(
  -m mg4_ascend.ipc.mac_client
  --host "$HOST"
  --port "$PORT"
  --transport "$TRANSPORT"
  --upload-codec "$UPLOAD_CODEC"
  --synthetic-chunks "$CHUNKS"
  --fps "$FPS"
  --save-side-by-side "$OUT_MP4"
)
if [ -n "$CASTLE_ROOT" ]; then
  CLI_ARGS+=(--castle-root "$CASTLE_ROOT")
fi
if [ -n "$ASSET_ROOT" ]; then
  CLI_ARGS+=(--asset-root "$ASSET_ROOT")
fi

echo "=== Connecting Mac Client -> Ascend 910C ($TRANSPORT://$HOST:$PORT, codec=$UPLOAD_CODEC) ==="
PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}" "$PYTHON_BIN" "${CLI_ARGS[@]}"
echo "SAVED_DEMO_MP4=$OUT_MP4"
