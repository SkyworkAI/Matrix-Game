#!/usr/bin/env bash
# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
#
# One-click single-scene (fps-castle, ~21.4 GB fast path / ~24.2 GB with Wan VAE)
# weight downloader & SHA-256 verifier for Ascend 910C (cloud disk >= 45 GiB free).
#
# Usage:
#   bash scripts/download_castle_910c.sh --resources /data/mg4_resources
#   INCLUDE_WAN_VAE=1 bash scripts/download_castle_910c.sh --resources /data/mg4_resources
#   DRY_RUN=1 bash scripts/download_castle_910c.sh --resources /tmp/mg4_res_dry

set -euo pipefail

RESOURCES_DIR="${RESOURCES_DIR:-./resources}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
INCLUDE_WAN_VAE="${INCLUDE_WAN_VAE:-0}"
DRY_RUN="${DRY_RUN:-0}"
MIN_FREE_GB="${MIN_FREE_GB:-45}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

while [ $# -gt 0 ]; do
  case "$1" in
    --resources) [ $# -ge 2 ] || { echo "Missing value for --resources"; exit 2; }; RESOURCES_DIR="$2"; shift 2 ;;
    --hf-endpoint) [ $# -ge 2 ] || { echo "Missing value for --hf-endpoint"; exit 2; }; HF_ENDPOINT="$2"; shift 2 ;;
    --include-wan-vae) INCLUDE_WAN_VAE=1; shift 1 ;;
    --dry-run) DRY_RUN=1; shift 1 ;;
    *) echo "Unknown arg: $1"; exit 2 ;;
  esac
done

if [ "$INCLUDE_WAN_VAE" = "1" ] && [ "$MIN_FREE_GB" -lt 50 ]; then
  MIN_FREE_GB=50
fi

export HF_ENDPOINT
mkdir -p "$RESOURCES_DIR/base/google/umt5-xxl" "$RESOURCES_DIR/models/castle"

echo "=== Matrix-Game 4.0 Ascend 910C Single-Scene Downloader (fps-castle) ==="
echo "RESOURCES_DIR=$RESOURCES_DIR | HF_ENDPOINT=$HF_ENDPOINT | INCLUDE_WAN_VAE=$INCLUDE_WAN_VAE | DRY_RUN=$DRY_RUN"

AVAIL_KB=$(df -k "$RESOURCES_DIR" | awk 'NR==2 {print $4}')
AVAIL_GB=$((AVAIL_KB / 1024 / 1024))
echo "Available disk at $RESOURCES_DIR: ${AVAIL_GB} GiB (min required: ${MIN_FREE_GB} GiB)"
if [ "$DRY_RUN" != "1" ] && [ "$AVAIL_GB" -lt "$MIN_FREE_GB" ]; then
  echo "ERROR: Insufficient disk space (${AVAIL_GB} GiB < ${MIN_FREE_GB} GiB)."
  exit 1
fi

"$PYTHON_BIN" - "$RESOURCES_DIR" "$INCLUDE_WAN_VAE" "$DRY_RUN" <<'PY'
import hashlib
import os
from pathlib import Path
import shutil
import sys

res_dir = Path(sys.argv[1]).resolve()
include_wan = sys.argv[2] == "1"
dry_run = sys.argv[3] == "1"

# Exact pinned revisions & SHA-256 digests from SkyworkAI/Matrix-Game/Matrix-Game-4/releases/models.json
MG4_REPO = "Skywork/Matrix-Game-4.0"
MG4_REV = "2c53100457da7abcf0e966f75637c644d3423a63"
WAN_REPO = "alibaba-pai/Wan2.2-Fun-5B-Control"
WAN_REV = "b8bc1a65ab71d054ba4636dc0dac104aa4df2686"

FILES = [
    # Core fps-castle DiT checkpoint (~10.00 GB) + sink.png
    (MG4_REPO, MG4_REV, "fps-castle/model.safetensors", "models/castle/model.safetensors",
     "f57a4e964535f3bda80210bc1333e8364827a2e06b46d8154fbbe1c455b29c16", 10002122256),
    (MG4_REPO, MG4_REV, "fps-castle/sink.png", "models/castle/sink.png",
     "3ebfd83095f2bf159d17ce2e71e50238a78c2080dd147db28e79fabc5a7b73b7", 1753604),
    (MG4_REPO, MG4_REV, "fps-castle/model.json", "models/castle/model.json",
     "b7347751e629a0579a68f13e0294d378f51078cfc787630f63f8e24c84ca9dee", 213),
    (MG4_REPO, MG4_REV, "fps-castle/inference.json", "models/castle/inference.json",
     "3be7e4065a9257a45fe6a89587ab23338697d40207b7649c24dc904bfc270d51", 807),
    # Fast TAEHV codec (~22.88 MB)
    (MG4_REPO, MG4_REV, "base/taew2_2.pth", "base/taew2_2.pth",
     "d053e216ca50e2bb837bbcd79b85f0366bea00e5938025572382a773b74c559a", 22884021),
    # Shared umT5-XXL (~11.36 GB) + tokenizer (~21 MB)
    (WAN_REPO, WAN_REV, "models_t5_umt5-xxl-enc-bf16.pth", "base/models_t5_umt5-xxl-enc-bf16.pth",
     "7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d", 11361920418),
    (WAN_REPO, WAN_REV, "google/umt5-xxl/special_tokens_map.json", "base/google/umt5-xxl/special_tokens_map.json",
     "7b8a9f5040adb67b5805abdfd42c1f8d0f3d0e711f10726580eb3789cd0ad61d", 6623),
    (WAN_REPO, WAN_REV, "google/umt5-xxl/spiece.model", "base/google/umt5-xxl/spiece.model",
     "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458", 4548313),
    (WAN_REPO, WAN_REV, "google/umt5-xxl/tokenizer.json", "base/google/umt5-xxl/tokenizer.json",
     "6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b", 16837417),
    (WAN_REPO, WAN_REV, "google/umt5-xxl/tokenizer_config.json", "base/google/umt5-xxl/tokenizer_config.json",
     "ed9a3a8b0faa71a70a32847e0435fe036e6e112d4df4edb7bb48a921e344dc05", 61728),
]

if include_wan:
    FILES.append(
        (WAN_REPO, WAN_REV, "Wan2.2_VAE.pth", "base/Wan2.2_VAE.pth",
         "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36", 2818839170)
    )

total_gb = sum(item[5] for item in FILES) / (1024 ** 3)
print(f"Manifest entries: {len(FILES)} | Total exact bytes: {total_gb:.2f} GiB")

if dry_run:
    for repo, rev, rpath, lpath, sha, sz in FILES:
        print(f"  [DRY-RUN] {repo}@{rev[:8]}:{rpath} -> {res_dir / lpath} ({sz / 1e6:.2f} MB, sha256={sha[:12]}...)")
    print("DOWNLOAD_DRY_RUN=PASS")
    sys.exit(0)

from huggingface_hub import hf_hub_download

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

cache_dir = res_dir / ".hf_cache"
cache_dir.mkdir(parents=True, exist_ok=True)

for repo, rev, rpath, lpath, expected_sha, expected_size in FILES:
    dst = res_dir / lpath
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size == expected_size:
        got = sha256_file(dst)
        if got == expected_sha:
            print(f"[SKIP OK] {lpath} ({expected_size / 1e6:.2f} MB)")
            continue
        print(f"[REDOWNLOAD] SHA mismatch on existing {lpath}")
    print(f"[FETCH] {repo}:{rpath} -> {lpath} ({expected_size / 1e6:.2f} MB)...", flush=True)
    cached = Path(
        hf_hub_download(
            repo_id=repo,
            filename=rpath,
            revision=rev,
            repo_type="model",
            cache_dir=str(cache_dir),
            endpoint=os.environ.get("HF_ENDPOINT"),
        )
    )
    shutil.copy2(cached, dst)
    # Remove cached blob immediately after copying so peak disk never doubles!
    try:
        real_blob = cached.resolve()
        if cache_dir in real_blob.parents:
            real_blob.unlink(missing_ok=True)
        if cached.is_symlink() or cached.is_file():
            cached.unlink(missing_ok=True)
    except OSError:
        pass
    if dst.stat().st_size != expected_size:
        raise RuntimeError(f"Size mismatch for {lpath}: {dst.stat().st_size} != {expected_size}")
    got_sha = sha256_file(dst)
    if got_sha != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {lpath}: {got_sha} != {expected_sha}")
    print(f"[VERIFIED] {lpath} sha256={got_sha[:16]}...")

# Purge duplicate HF cache after verified copies so cloud disk stays clean!
shutil.rmtree(cache_dir, ignore_errors=True)
print("CASTLE_910C_DOWNLOAD_AND_VERIFY=PASS")
PY
