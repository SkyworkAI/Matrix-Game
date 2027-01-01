# Mac 60 FPS Low-Poly <-> Remote Huawei Ascend 910C 50+ FPS Neural Render Live Demo SOP

This guide records the signature cross-device showcase proving that a headless Huawei Ascend 910C (with **zero OpenGL graphics GPU**) can serve **50+ FPS photorealistic real-time neural rendering** to a MacBook running the native 60 FPS low-poly 3D game.

---

## Architecture (Zero Public Exposure — SSH Loopback Tunnel Only)

```text
[Local MacBook: Native 60 FPS Low-Poly Castle (Metal/GL)]
        │  864x480 JPEG (~40 KB/frame -> ~2 MB/s @ 50 FPS)
        ▼  SSH Port Forward (-L 18800:127.0.0.1:18800)
[Ascend 910C Server: serve_remote_910c.py (127.0.0.1:18800)]
        │  W8A8_DYNAMIC (150/150 FRACTAL_NZ) + FIA + Static NPUGraph + 0-AI_CPU TAEHV
        ▼  50+ FPS Photorealistic 864x480 RGB returned over same TCP/WebSocket stream
[Local MacBook: Live Side-by-Side Recording -> mac_vs_910c_live_demo.mp4]
```

---

## Step 1: Launch Neural Renderer Server on Ascend 910C Host

```bash
cd /tmp/mg4/matrix_game4_ascend
PYTHONPATH=/tmp/mg4/matrix_game4_ascend:/tmp/mg4/Matrix-Game-main/Matrix-Game-4 \
python3 scripts/serve_remote_910c.py \
  --resources /data/mg4_resources \
  --upstream-mg4-root /tmp/mg4/Matrix-Game-main/Matrix-Game-4 \
  --mode w8a8 \
  --device npu:0 \
  --transport tcp \
  --port 18800 \
  --return-codec jpeg \
  --return-jpeg-quality 88
```

*(Server prints `[MG4-910C-SERVER] Listening on tcp://127.0.0.1:18800` once warmup & static `NPUGraph` capture finish.)*

---

## Step 2: Open SSH Loopback Tunnel on Local Mac

```bash
ssh -N -L 18800:127.0.0.1:18800 <user>@<ascend-910c-host>
```

---

## Step 3: Stream & Record Side-by-Side Demo on Local Mac

### Option A: Native macOS 60 FPS `CastleReferenceServer` (after `bash scripts/build_game.sh` on Mac)
```bash
bash scripts/record_mac_910c_demo.sh \
  --host 127.0.0.1 --port 18800 \
  --castle-root /path/to/Matrix-Game-4/game \
  --asset-root /path/to/Matrix-Game-4/resources/game \
  --fps 60 \
  --out ./mac_vs_910c_live_demo.mp4
```

### Option B: Zero-Build Deterministic Courtyard Stream (Instant Verification)
```bash
bash scripts/record_mac_910c_demo.sh \
  --host 127.0.0.1 --port 18800 \
  --chunks 45 --fps 60 \
  --out ./mac_vs_910c_live_demo.mp4
```

---

## Output Verification
- Side-by-side H.264 MP4 (`1728×516` with live FPS title banners: `Mac Local Low-Poly (60 FPS)` | `Remote Ascend 910C (XX.X FPS)`).
- JSON telemetry printed to stdout (`mean_rtt_ms`, `p95_rtt_ms`, `last_server_fps`, `frames_completed`).
