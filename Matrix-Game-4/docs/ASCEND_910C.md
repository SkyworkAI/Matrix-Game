# Matrix-Game 4.0 on Huawei Ascend 910C (`1×910C`, `47.07 FPS` W8A8 / `41.68 FPS` BF16)

Clean-room **Apache-2.0** port and high-throughput Huawei Ascend 910C (`torch_npu`, CANN `9.0.0`) inference runtime for [`SkyworkAI/Matrix-Game`](https://github.com/SkyworkAI/Matrix-Game) (`Matrix-Game-4`), surpassing the official single-card NVIDIA A100-80GB reference (`38.5 FPS` at `864×480`) in **both W8A8_DYNAMIC (`47.07 FPS`, `+22.3%`) and pure BF16 (`41.68 FPS`, `+8.3%`)** with **`37.32 dB` PSNR / `0.9740` SSIM** and **`0 AI_CPU`** across all `4,400` kernels (`aicore_ratio = 1.0`).

## Live Ascend 910C Benchmarks (`864×480`, `fps-castle`, 35 Chunks)

| Mode (`1× Ascend 910C`, CANN `9.0.0`) | Steady FPS | Chunk (ms) | Peak HBM | vs A100 (`38.5 FPS`) | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Official Reference (`realtime`, `1× A100-80GB`) | `38.50` | `103.90` | — | `1.000×` | Upstream README baseline |
| Ascend W8A8 Serial + Profiler | **`38.94`** | `102.73` | **`9.80 GiB`** | **`1.011×`** | `0 / 4,400 AI_CPU` (`aicore_ratio = 1.0`), `150/150 FRACTAL_NZ` |
| Ascend BF16 Async + VAE Graph | **`41.68`** | `95.97` | `12.56 GiB` | **`1.083× (+8.3%)`** | Pure unquantized BF16 beats A100 |
| **Ascend W8A8 Async + VAE Graph** | **`47.07`** | **`84.98`** | **`9.80 GiB`** | **`1.223× (+22.3%)`** | **`37.32 dB` PSNR / `0.9740` SSIM / `0.9960` cos** (teacher-forced); `79.54 ms` (`50.29 FPS`) pure DiT compute |

## Architecture Highlights
1. **Zero CUDA / Zero FP64 `AI_CPU` Traps**:
   - Completely strips `.is_cuda` / `torch.cuda.*` / FlashAttention / SageAttention / FlexAttention dependencies.
   - Precomputes 3-axis RoPE phase angles on CPU in FP64 once and stores contiguous **FP32 `(cos, sin)`** `[max_pos, 64, 2]` on NPU; `sinusoidal_embedding` runs in **FP32**; `FlowMatchScheduler` uses pure-CPU scalar sigma lookup; `_unpatchify` is pure `<=5D` (bit-exact vs 8D `einsum`).
   - Replaces 5D `Conv3d` `patch_embedding` and TAEHV 5D ops via `mg4_ascend.ops.taehv_zero_aicpu` for **0 `AI_CPU`** steady-state execution (`aicore_ratio = 1.0`).
2. **3-Bucket Auto-Benchmarked Attention + W8A8_DYNAMIC (`FRACTAL_NZ`) + 3D Master KV + Static `NPUGraph`**:
   - Auto-selects the fastest parity- & graph-verified dense attention kernel per KV bucket: `long [405, 8505]` -> `npu_fused_infer_attention_score` (`fia_bsh`, `425.7 us`), `cross [405, 512]` -> `npu_fusion_attention_v3` (`fa_v3_bsnd`, `57.2 us`), `short [405, 405]` -> `fa_v3_bsnd` (`65.2 us`).
   - Native AscendC `RotaryPositionEmbedding` (`2.91 ms/chunk`, `11.0×` faster than initial Triton RoPE), `multibuffer` Triton DiT glue + `native_dq_split` (`aclnnDynamicQuantV2`), fused strided `v -> cache_v`, and `rtx5090`-style in-place sink rotation with `sink_rotated_pos` deduplication.
   - Single contiguous 3D `_kv_master [2*L, capacity, dim]` collapses 60 per-layer KV ring shifts into one 3D `.copy_()`, paired with static 30-block DiT `NPUGraph` + streaming TAEHV VAE `NPUGraph` (`--enable-vae-graph`, `allow_internal_format=False`), reusable pinned buffers, `uint8` D2H, and dual-stream `decode ↔ clean_kv` overlap.
   - Block linears use `W8A8_DYNAMIC` (`150/150` `FRACTAL_NZ`) + fused `self_qkv` (`[3072 -> 9216]`) while keeping `cross_q` in **BF16** for `37.32 dB` PSNR / `0.9740` SSIM fidelity.
3. **Breakthrough No-OpenGL Ascend Host Dual-Playable Architecture (`mg4_ascend/ipc/`)**:
   - **Mode 1 (`--allow-software-rendering`)**: Headless Mesa `llvmpipe` EGL launcher with optional native `864×480` capture patch ([`scripts/patches/castle_software_render_864x480.patch`](scripts/patches/castle_software_render_864x480.patch)) + zero-GL `SyntheticLowPolyGame`.
   - **Mode 2 (Remote Mac 60 FPS <-> 910C Real-Time Neural Render Bridge)**: Loopback-bound TCP (`127.0.0.1:18800`) and zero-dep RFC 6455 WebSocket (`ws://127.0.0.1:18801/ws`) over SSH tunnel (`ssh -L 18800:127.0.0.1:18800 <910c>`). Local macOS runs the 60 FPS low-poly 3D game and receives real-time neural-rendered `864×480` frames from a single Ascend 910C (`47.07 FPS` W8A8 model throughput).

## Quickstart

### 1. 0-GPU Offline Verification (Mac / Linux CPU — `99` Automated Tests)
```bash
pytest -v tests/test_mg4_port_offline.py tests/test_mg4_ops_parity.py tests/test_w8a8_export.py
DRY_RUN=1 bash scripts/run_910c_matrix_game4_bench.sh
```

### 2. Live Ascend 910C One-Click Bring-Up (`fps-castle` ~21.4 GB)
```bash
# Download & SHA-256 verify single scene (uses https://hf-mirror.com by default)
bash scripts/download_castle_910c.sh --resources /data/mg4_resources

# Run BF16 vs W8A8_DYNAMIC+NPUGraph async A/B + VAE Graph + Teacher-Forced parity + 3-panel MP4
# Tip: set MG4_ATTN_SPLIT_KV=0 in production to skip Split-KV warmup probing (~15s faster cold start).
MG4_ATTN_SPLIT_KV=0 python3 benchmarks/bench_910c_matrix_game4.py \
  --mode both --graph-policy always --device npu:0 --scene castle \
  --resources /data/mg4_resources --upstream-mg4-root /data/Matrix-Game/Matrix-Game-4 \
  --chunks 35 --enable-vae-graph --no-stage-profile --export-mp4 --strict-s3-ops \
  --out-dir /data/mg4_910c_receipts
```

### 3. Export Portable W8A8_DYNAMIC Safetensors (~5.94 GB Full / ~4.78 GB Fixed-Prompt)
```bash
python3 scripts/export_w8a8_safetensors.py \
  --src /data/mg4_resources/models/castle/model.safetensors \
  --out-dir /data/mg4_w8a8_castle
```

### 4. Live Mac 60 FPS Low-Poly <-> Remote 910C Real-Time Neural Render
```bash
# On Ascend 910C:
python3 scripts/serve_remote_910c.py --resources /data/mg4_resources --transport tcp --port 18800

# On Local Mac (SSH tunnel):
ssh -N -L 18800:127.0.0.1:18800 user@<ascend-910c-host>
python3 -m mg4_ascend.ipc.mac_client --host 127.0.0.1 --port 18800 --transport tcp --upload-codec jpeg
```
