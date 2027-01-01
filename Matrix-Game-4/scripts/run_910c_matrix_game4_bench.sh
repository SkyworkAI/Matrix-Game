#!/usr/bin/env bash
# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
#
# One-click Ascend 910C Matrix-Game 4.0 full bring-up, BF16 vs W8A8+NPUGraph A/B benchmark,
# fail-closed 0-AI_CPU profiler gate, and side-by-side comparison MP4 exporter.
#
# Usage:
#   # 0-GPU offline verification:
#   DRY_RUN=1 bash scripts/run_910c_matrix_game4_bench.sh
#
#   # Live Ascend 910C (single scene fps-castle):
#   RESOURCES_DIR=/data/mg4_resources UPSTREAM_MG4_ROOT=/data/Matrix-Game/Matrix-Game-4 \
#     bash scripts/run_910c_matrix_game4_bench.sh

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RESOURCES_DIR="${RESOURCES_DIR:-$REPO_ROOT/resources}"
UPSTREAM_MG4_ROOT="${UPSTREAM_MG4_ROOT:-}"
OUT_DIR="${OUT_DIR:-/tmp/mg4_910c_receipts}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CHUNKS="${CHUNKS:-35}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"

mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/run_910c.log"

# Deterministic FIFO tee flush (no lost trailing log lines!)
LOG_FIFO="$OUT_DIR/.log_fifo.$$"
rm -f "$LOG_FIFO"
if ! mkfifo "$LOG_FIFO"; then
  echo "ERROR: failed to create log FIFO at $LOG_FIFO" >&2
  exit 1
fi
tee "$LOG_FILE" < "$LOG_FIFO" &
TEE_PID=$!
exec 3>&1 4>&2
exec >"$LOG_FIFO" 2>&1

cleanup() {
  exec 1>&3 2>&4
  exec 3>&- 4>&-
  wait "$TEE_PID" 2>/dev/null || true
  rm -f "$LOG_FIFO"
}
trap cleanup EXIT

echo "=== Matrix-Game 4.0 Ascend 910C One-Click Benchmark & 0-AI_CPU Gate ==="
date -u
echo "REPO_ROOT=$REPO_ROOT | OUT_DIR=$OUT_DIR | DRY_RUN=$DRY_RUN | CHUNKS=$CHUNKS"
df -h "$OUT_DIR" | head -n 2

if [ "$DRY_RUN" != "1" ]; then
  echo "--- [PROBE] Ascend 910C Hardware & CANN Environment ---"
  npu-smi info 2>/dev/null | head -n 30 || echo "WARN: npu-smi not found"
  env | grep -E "^(ASCEND_|CANN_|HCCL_|PYTORCH_NPU)" | sort || true
  "$PYTHON_BIN" -c "import torch, torch_npu; print('torch:', torch.__version__, 'torch_npu:', torch_npu.__version__, 'npu_avail:', torch.npu.is_available(), 'dev:', torch.npu.get_device_name(0) if torch.npu.is_available() else 'none')"
  echo "--- [PREFLIGHT] Fail-fast runtime dependency check BEFORE 21.4 GB download ---"
  if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "ERROR: ffmpeg binary not found in PATH; install ffmpeg before downloading weights."
    exit 1
  fi
  PYTHONPATH="${UPSTREAM_MG4_ROOT:+${UPSTREAM_MG4_ROOT}:}${PYTHONPATH:-}" "$PYTHON_BIN" - <<'PY'
import importlib, sys
required = [
    "safetensors", "huggingface_hub", "diffusers", "transformers",
    "sentencepiece", "ftfy", "regex", "PIL", "triton",
    "matrix_game.inference.taehv",
    "matrix_game.inference.wan.modules.t5",
    "matrix_game.inference.wan.modules.tokenizers",
]
missing = []
for mod in required:
    try:
        importlib.import_module(mod)
    except Exception as exc:
        missing.append(f"{mod} ({exc})")
if missing:
    print("ERROR: Missing required 910C runtime dependencies BEFORE download:", file=sys.stderr)
    for item in missing:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(1)
print("PREFLIGHT_DEPS_CHECK=PASS")
PY
  if [ $? -ne 0 ]; then
    exit 1
  fi
else
  echo "[DRY-RUN] Skipping live npu-smi / torch_npu / 910C dep probe (0-GPU offline check)."
fi

EC_DL=0
if [ "$SKIP_DOWNLOAD" != "1" ]; then
  echo ""
  echo "=== 1. VERIFY / DOWNLOAD SINGLE SCENE (fps-castle, ~21.4 GB) ==="
  DRY_RUN="$DRY_RUN" PYTHON_BIN="$PYTHON_BIN" \
    bash "$SCRIPT_DIR/download_castle_910c.sh" --resources "$RESOURCES_DIR"
  EC_DL=$?
fi

EC_BENCH=0
if [ "$EC_DL" -ne 0 ]; then
  echo "ERROR: Download/verify stage failed (EC_DL=$EC_DL); aborting benchmark."
  EC_BENCH=1
else
  echo ""
  echo "=== 2. RUN BF16 BASELINE vs W8A8_DYNAMIC+NPUGraph BENCHMARK + 0-AI_CPU GATE + MP4 ==="
  BENCH_ARGS=(
    "$REPO_ROOT/benchmarks/bench_910c_matrix_game4.py"
    --mode both
    --out-dir "$OUT_DIR"
    --profile-aicpu
  )

  if [ "$DRY_RUN" = "1" ]; then
    BENCH_ARGS+=(--device cpu --synthetic-model --chunks 8)
    if command -v ffmpeg >/dev/null 2>&1; then
      BENCH_ARGS+=(--export-mp4)
    fi
  else
    BENCH_ARGS+=(
      --device npu:0
      --scene castle
      --resources "$RESOURCES_DIR"
      --chunks "$CHUNKS"
      --enable-vae-graph
      --strict-s3-ops
      --export-mp4
    )
    if [ -n "$UPSTREAM_MG4_ROOT" ]; then
      BENCH_ARGS+=(--upstream-mg4-root "$UPSTREAM_MG4_ROOT")
    fi
  fi

  PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}" "$PYTHON_BIN" "${BENCH_ARGS[@]}"
  EC_BENCH=$?
fi

echo ""
echo "=== 3. TAMPER-EVIDENT SHA-256 RECEIPT ==="
(
  cd "$OUT_DIR"
  TARGETS=()
  [ -f bench_910c_report.json ] && TARGETS+=(bench_910c_report.json)
  [ -f matrix_game4_910c_comparison.mp4 ] && TARGETS+=(matrix_game4_910c_comparison.mp4)
  if [ "${#TARGETS[@]}" -gt 0 ]; then
    shasum -a 256 "${TARGETS[@]}" 2>/dev/null > RECEIPT_SHA256.txt || sha256sum "${TARGETS[@]}" > RECEIPT_SHA256.txt
    cat RECEIPT_SHA256.txt
  fi
)

echo "MG4_910C_SUMMARY: DL=$EC_DL BENCH=$EC_BENCH OUT_DIR=$OUT_DIR"
if [ "$EC_DL" -ne 0 ] || [ "$EC_BENCH" -ne 0 ]; then
  exit 1
fi
exit 0
