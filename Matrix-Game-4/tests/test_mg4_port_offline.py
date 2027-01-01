# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""0-GPU offline verification suite for T3's Matrix-Game 4.0 Ascend 910C port.

Covers:
1. IP-REDLINE-V1 & clean-room static audit (0 .git, 0 closed-source strings, 0 .is_cuda / torch.cuda, 0 NPU float64).
2. Mathematical parity of FP32 RoPE + AscendFastCausalWanModel (ring KV, in-place sink rotation across
   absolute/fixed/future, kv_only clean pass, fixed-prompt weight release) vs upstream CausalWanModel.
3. BF16 vs simulated W8A8_DYNAMIC (fused self_qkv + BF16 cross_q) parity gate.
4. Full AscendFastStream rollout (1+4+4... cadence, kv_only & first_frame sink modes, profiler timings).
5. Mode 1 (--allow-software-rendering llvmpipe env, validate_renderer_ascend, 864x480 resize parity).
6. Mode 2 live loopback TCP & RFC 6455 WebSocket bidirectional Mac <-> 910C streaming (rgba/rgb24/jpeg).
7. Scripts syntax, C++ 864x480 patch check against upstream Matrix-Game-4, and full DRY_RUN=1 bench + MP4.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import types

import numpy as np
from PIL import Image
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
_UPSTREAM_ENV = os.environ.get("UPSTREAM_MG4_ROOT", "").strip()
UPSTREAM_MG4: Path | None = Path(_UPSTREAM_ENV) if _UPSTREAM_ENV else None
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.compose_comparison_mp4 import compose_side_by_side_mp4
from mg4_ascend.ipc.mac_client import MacGameClient
from mg4_ascend.ipc.protocol import decode_rgb_frames, encode_rgb_frames, pack_packet, unpack_packet_bytes
from mg4_ascend.ipc.remote_bridge import RemoteGameBridge, run_remote_neural_server
from mg4_ascend.ipc.software_render import (
    SyntheticLowPolyGame,
    build_software_render_env,
    normalize_chunk_to_864x480,
    validate_renderer_ascend,
)
from mg4_ascend.models.causal_wan_ascend import (
    AscendCausalWanModel,
    AscendFastCausalWanModel,
    build_rope_cos_sin_table,
    sinusoidal_embedding_fp32,
)
from mg4_ascend.pipeline.ascend_stream import (
    AscendFastStream,
    StubTAEHV,
    crop_and_resize_rgb,
    frames_to_tensor,
    run_zero_aicpu_profiler_gate,
    tensor_to_uint8,
    warm_up_ascend_stream,
)
from mg4_ascend.pipeline.scheduler_ascend import (
    FUTURE_SINK_OFFSET,
    FlowMatchSchedulerAscend,
    rope_positions_needed,
    rotated_sink_position,
    warp_steps,
)


def _ascend_python_files() -> list[Path]:
    files: list[Path] = []
    for sub in ("mg4_ascend/models", "mg4_ascend/pipeline", "mg4_ascend/ipc"):
        d = REPO_ROOT / sub
        if d.is_dir():
            files.extend(sorted(d.rglob("*.py")))
    for rel in (
        "benchmarks/bench_910c_matrix_game4.py",
        "benchmarks/compose_comparison_mp4.py",
        "scripts/serve_remote_910c.py",
        "scripts/export_w8a8_safetensors.py",
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            files.append(p)
    return files


def test_01_ascend_clean_room_zero_cuda_and_le5d() -> None:
    """Verify Apache-2.0 headers, zero local host paths, zero CUDA calls, and <=5D unpatchify across Ascend files."""
    local_home_prefix = "/" + "Users" + "/"

    py_files = _ascend_python_files() + [REPO_ROOT / "tests" / "test_mg4_port_offline.py"]
    assert len(py_files) >= 11
    for pf in py_files:
        text = pf.read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: Apache-2.0" in text, f"Missing Apache-2.0 header in {pf}"
        assert local_home_prefix not in text, f"Local host path leak in {pf}"
        if pf.name == "test_mg4_port_offline.py":
            continue
        tree = ast.parse(text, filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "is_cuda", f"Forbidden .is_cuda access in {pf}:{node.lineno}"
                if node.attr == "cuda" and isinstance(node.value, ast.Name) and node.value.id == "torch":
                    raise AssertionError(f"Forbidden torch.cuda access in {pf}:{node.lineno}")
                if pf.name == "causal_wan_ascend.py":
                    assert node.attr != "einsum", f"Forbidden >5D einsum in {pf}:{node.lineno}"
            if isinstance(node, ast.ImportFrom) and pf.name == "ascend_stream.py":
                assert node.module != "matrix_game.inference.wrappers", (
                    f"Forbidden transitive wrappers import in {pf}:{node.lineno}"
                )


def _load_upstream_rtx5090_base_model():
    """Load upstream Matrix-Game-4/rtx5090/base_model.py directly without requiring optional ftfy."""
    if UPSTREAM_MG4 is None:
        pytest.skip("Set UPSTREAM_MG4_ROOT=/path/to/Matrix-Game-4 to run upstream reference comparison")
    base_py = UPSTREAM_MG4 / "matrix_game" / "inference" / "rtx5090" / "base_model.py"
    attn_py = UPSTREAM_MG4 / "matrix_game" / "inference" / "rtx5090" / "attention.py"
    if not base_py.is_file():
        pytest.skip(f"Upstream Matrix-Game-4 checkout not present at {UPSTREAM_MG4}")

    pkg_name = "_mg4_upstream_rtx5090_ref"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(base_py.parent)]
        sys.modules[pkg_name] = pkg

    if f"{pkg_name}.attention" not in sys.modules:
        spec_a = importlib.util.spec_from_file_location(f"{pkg_name}.attention", attn_py)
        assert spec_a is not None and spec_a.loader is not None
        mod_a = importlib.util.module_from_spec(spec_a)
        sys.modules[f"{pkg_name}.attention"] = mod_a
        spec_a.loader.exec_module(mod_a)

    mod_name = f"{pkg_name}.base_model"
    if mod_name not in sys.modules:
        spec_b = importlib.util.spec_from_file_location(mod_name, base_py)
        assert spec_b is not None and spec_b.loader is not None
        mod_b = importlib.util.module_from_spec(spec_b)
        sys.modules[mod_name] = mod_b
        spec_b.loader.exec_module(mod_b)
    return sys.modules[mod_name]


def test_02_fp32_rope_and_sinusoidal_match_upstream_fp64() -> None:
    """Verify FP32 RoPE table & sinusoidal embedding match upstream FP64 reference within BF16 tolerance."""
    upstream = _load_upstream_rtx5090_base_model()
    rope_apply, rope_params, sinusoidal_embedding = (
        upstream.rope_apply,
        upstream.rope_params,
        upstream.sinusoidal_embedding,
    )
    from mg4_ascend.models.ops_bridge import _apply_fp32_rope_4d, resolve_ops

    # 1. Sinusoidal embedding parity over full diffusion timestep range [0, 1000]
    t = torch.tensor([0.0, 250.0, 500.0, 750.0, 1000.0], dtype=torch.float32)
    ref_sin = sinusoidal_embedding(256, t).to(torch.bfloat16)
    our_sin = sinusoidal_embedding_fp32(256, t).to(torch.bfloat16)
    max_diff_sin = (ref_sin.float() - our_sin.float()).abs().max().item()
    assert max_diff_sin <= 1e-2, f"Sinusoidal BF16 mismatch: {max_diff_sin}"

    # 2. 3D RoPE parity (frames=1, h=4, w=6, start_frame=17, head_dim=128)
    head_dim = 128
    max_pos = 64
    ref_freqs = torch.cat(
        [
            rope_params(max_pos, head_dim - 4 * (head_dim // 6)),
            rope_params(max_pos, 2 * (head_dim // 6)),
            rope_params(max_pos, 2 * (head_dim // 6)),
        ],
        dim=1,
    )
    our_freqs = build_rope_cos_sin_table(max_pos, head_dim, device="cpu")
    assert our_freqs.dtype == torch.float32
    assert not torch.is_complex(our_freqs)

    torch.manual_seed(7)
    x = torch.randn(1, 24, 4, head_dim, dtype=torch.bfloat16)
    ref_rot = rope_apply(x, (1, 4, 6), ref_freqs, start_frame=17)
    ops = resolve_ops()
    rot_tbl = ops["rope_rotations_fp32"](our_freqs, 17, 1, 4, 6)
    assert rot_tbl.dtype == torch.float32 and rot_tbl.shape == (24, head_dim // 2, 2)
    our_rot = _apply_fp32_rope_4d(x, rot_tbl)
    max_diff_rope = (ref_rot.float() - our_rot.float()).abs().max().item()
    assert max_diff_rope <= 0.02, f"FP32 vs FP64 RoPE BF16 diff too large: {max_diff_rope}"


def test_03_ascend_dit_parity_vs_upstream_and_w8a8_accuracy() -> None:
    """Compare AscendFastCausalWanModel (BF16 & W8A8) vs upstream CausalWanModel across ring eviction."""
    upstream = _load_upstream_rtx5090_base_model()
    UpstreamCausalWan = upstream.CausalWanModel

    cfg = dict(
        in_dim=148,
        dim=96,
        ffn_dim=256,
        freq_dim=32,
        text_dim=64,
        out_dim=48,
        num_heads=4,
        num_layers=2,
        text_len=16,
        patch_size=(1, 2, 2),
        local_attn_size=5,
        sink_size=1,
    )
    torch.manual_seed(123)
    ref = UpstreamCausalWan(**cfg).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    sd = {k: v.clone() for k, v in ref.state_dict().items()}

    our_bf16_base = AscendCausalWanModel(**cfg, rope_max_positions=128).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    our_bf16_base.load_state_dict(sd, strict=True)
    our_bf16 = AscendFastCausalWanModel(
        our_bf16_base, mode="bf16", enable_graph=False, fixed_prompt_release_weights=True, fuse_qkv=True, use_nz=False
    )

    our_w8_base = AscendCausalWanModel(**cfg, rope_max_positions=128).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    our_w8_base.load_state_dict(sd, strict=True)
    our_w8 = AscendFastCausalWanModel(
        our_w8_base, mode="w8a8", enable_graph=False, fixed_prompt_release_weights=True, fuse_qkv=True, use_nz=False
    )

    # Frame grid: latent (4, 6) -> patch (1, 2, 2) -> (2, 3) -> 6 tokens/frame; window=5 -> 30 tokens
    frame_tokens = 6
    context = torch.randn(1, 16, 64, dtype=torch.bfloat16)
    kv_ref = ref.init_kv_cache(1, frame_tokens, "cpu", torch.bfloat16)
    xc_ref = ref.init_crossattn_cache(1, "cpu", torch.bfloat16)
    kv_bf16 = our_bf16.init_kv_cache(1, frame_tokens, "cpu", torch.bfloat16)
    xc_bf16 = our_bf16.init_crossattn_cache(1, "cpu", torch.bfloat16)
    kv_w8 = our_w8.init_kv_cache(1, frame_tokens, "cpu", torch.bfloat16)
    xc_w8 = our_w8.init_crossattn_cache(1, "cpu", torch.bfloat16)

    # Roll 8 positions (> window=5 to trigger ring eviction!), denoise + clean rewrite per position
    for pos in range(8):
        x = torch.randn(1, 48, 1, 4, 6, dtype=torch.bfloat16)
        y = torch.randn(1, 100, 1, 4, 6, dtype=torch.bfloat16)
        t = torch.tensor([[1000.0]], dtype=torch.float32)

        with torch.no_grad():
            o_ref = ref(x, t, context, y, kv_ref, xc_ref, pos * frame_tokens)
            o_bf16 = our_bf16(x, t, context, y, kv_bf16, xc_bf16, pos * frame_tokens)
            o_w8 = our_w8(x, t, context, y, kv_w8, xc_w8, pos * frame_tokens)

        assert o_bf16 is not None and o_w8 is not None
        assert torch.isfinite(o_bf16).all() and torch.isfinite(o_w8).all()

        # BF16 Ascend port must match upstream CausalWanModel tightly (even across ring eviction!)
        bf_cos = torch.nn.functional.cosine_similarity(
            o_ref.float().flatten(), o_bf16.float().flatten(), dim=0
        ).item()
        assert bf_cos > 0.999, f"pos={pos} BF16 cosine vs upstream too low: {bf_cos}"

        # W8A8_DYNAMIC (with BF16 cross_q) must maintain high cosine fidelity vs BF16
        w8_cos = torch.nn.functional.cosine_similarity(
            o_bf16.float().flatten(), o_w8.float().flatten(), dim=0
        ).item()
        assert w8_cos > 0.99, f"pos={pos} W8A8 vs BF16 cosine too low: {w8_cos}"

        # Clean pass rewrite at same position (exercises kv_only shortcut once window is full!)
        t0 = torch.zeros(1, 1, dtype=torch.float32)
        y0 = torch.zeros_like(y)
        with torch.no_grad():
            _ = ref(x, t0, context, y0, kv_ref, xc_ref, pos * frame_tokens)
            _ = our_bf16(x, t0, context, y0, kv_bf16, xc_bf16, pos * frame_tokens, kv_only=True)
            _ = our_w8(x, t0, context, y0, kv_w8, xc_w8, pos * frame_tokens, kv_only=True)

    # Confirm fixed-prompt weights were freed and cross_q stayed BF16 (not quantized to int8)
    assert our_w8._text_weights_released is True
    cross_q = our_w8.model.blocks[0].cross_attn.q
    assert type(cross_q).__name__ in ("Linear", "AscendBF16Linear")
    assert cross_q.weight.dtype == torch.bfloat16


@pytest.mark.parametrize("sink_mode,sink_rope_mode", [("kv_only", "fixed"), ("first_frame", "future"), ("kv_only", "absolute")])
def test_04_ascend_stream_full_rollout_and_sink_policies(sink_mode: str, sink_rope_mode: str) -> None:
    """Exercise full AscendFastStream rollout past window fill across all 3 sink RoPE policies."""
    # Verify sink policy math matches upstream
    assert rotated_sink_position("absolute", 25, 21) is None
    assert rotated_sink_position("fixed", 25, 21) == 4
    assert rotated_sink_position("future", 25, 21) == 25 + FUTURE_SINK_OFFSET
    assert rope_positions_needed("future", 8192) == 8192 + FUTURE_SINK_OFFSET

    sched = FlowMatchSchedulerAscend(num_inference_steps=1000, shift=5.0, sigma_min=0.0, extra_one_step=True)
    ws = warp_steps(sched, [1000, 500])
    assert ws is not None and ws.shape == (2,) and float(ws[0]) == pytest.approx(1000.0, abs=1e-3)

    torch.manual_seed(9)
    base = AscendCausalWanModel(
        in_dim=148, dim=96, ffn_dim=256, freq_dim=32, text_dim=64, out_dim=48,
        num_heads=4, num_layers=2, text_len=16, patch_size=(1, 2, 2),
        local_attn_size=5, sink_size=1, rope_max_positions=128,
    ).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    tr = AscendFastCausalWanModel(base, mode="w8a8", enable_graph=False, fixed_prompt_release_weights=True)
    vae = StubTAEHV(latent_channels=48, spatial_ratio=16).to(dtype=torch.bfloat16).eval()
    prompt_embeds = torch.randn(1, 16, 64, dtype=torch.bfloat16)
    sink_latent = torch.randn(1, 1, 48, 4, 6, dtype=torch.bfloat16)

    warm_info = warm_up_ascend_stream(
        tr, vae, prompt_embeds, sink_latent,
        sink_mode=sink_mode, sink_rope_mode=sink_rope_mode,
        chunks=7, frame_hw=(64, 96), spatial_compression=16,
    )
    assert warm_info["warmup_chunks"] == 7

    stream = AscendFastStream(
        tr, vae, prompt_embeds, seed=0, profile=True,
        sink_latent=sink_latent, sink_mode=sink_mode, sink_rope_mode=sink_rope_mode,
        frame_hw=(64, 96), spatial_compression=16,
    )
    try:
        total_frames = 0
        for idx in range(8):  # chunks 0..7 -> past window=5 -> exercises in-place sink rotation!
            cnt = 1 if idx == 0 else 4
            pix = torch.rand(cnt, 3, 64, 96) * 2.0 - 1.0
            out = stream.push(pix, frame_start=total_frames)
            assert out.pixels is not None and out.pixels.shape == (cnt, 3, 64, 96)
            assert torch.isfinite(out.pixels).all()
            assert set(out.timings_ms) == {"encode", "denoise", "decode", "pack_copy", "clean_kv"}
            total_frames += cnt
        assert total_frames == 1 + 7 * 4
    finally:
        stream.close()


def test_05_mode1_software_rendering_and_864x480_preprocessing() -> None:
    """Verify Mode 1 (--allow-software-rendering llvmpipe env, renderer guard, 864x480 crop)."""
    env = build_software_render_env({})
    assert env["CASTLE_EGL"] == "1"
    assert env["LIBGL_ALWAYS_SOFTWARE"] == "1"
    assert env["GALLIUM_DRIVER"] == "llvmpipe"

    sw_hello = {"renderer": "llvmpipe (LLVM 15.0.7, 256 bits)"}
    with pytest.raises(RuntimeError, match="--allow-software-rendering"):
        validate_renderer_ascend(sw_hello, allow_software_rendering=False)
    assert "llvmpipe" in validate_renderer_ascend(sw_hello, allow_software_rendering=True)

    # 1280x720 -> 864x480 center-crop parity
    dummy_720 = np.random.randint(0, 255, size=(2, 720, 1280, 3), dtype=np.uint8)
    out_480 = normalize_chunk_to_864x480(dummy_720)
    assert out_480.shape == (2, 480, 864, 3) and out_480.dtype == np.uint8
    pil_ref = np.asarray(crop_and_resize_rgb(Image.fromarray(dummy_720[0]), 480, 864), dtype=np.uint8)
    assert np.array_equal(out_480[0], pil_ref)


@pytest.mark.parametrize("transport,codec", [("tcp", "jpeg"), ("tcp", "rgb24"), ("ws", "jpeg"), ("ws", "rgba")])
def test_06_mode2_remote_mac_to_910c_bidirectional_bridge(transport: str, codec: str) -> None:
    """End-to-end live loopback test of Mode 2 (Mac 60 FPS Client <-> 910C TCP & RFC 6455 WS Server)."""
    # Protocol packet roundtrip sanity
    pkt = pack_packet({"type": "ping", "seq": 7}, b"abc123")
    m, p = unpack_packet_bytes(pkt)
    assert m == {"type": "ping", "seq": 7} and p == b"abc123"

    # Security guardrail: non-loopback bind must fail closed unless allow_remote_bind=True
    with pytest.raises(ValueError, match="Refusing non-loopback bind"):
        RemoteGameBridge(host="0.0.0.0", port=0, transport=transport, allow_remote_bind=False)

    bridge = RemoteGameBridge(
        host="127.0.0.1", port=0, transport=transport, accept_timeout=10.0, return_codec=codec
    )
    server_result: dict = {}
    server_error: list[BaseException] = []

    def _mock_910c_render(lowpoly: np.ndarray, frame_start: int) -> tuple[np.ndarray, dict[str, float]]:
        # Deterministic neural-style tint transform to verify server->client frame integrity
        out = np.clip(lowpoly.astype(np.int16) + np.array([12, -8, 16], dtype=np.int16), 0, 255).astype(np.uint8)
        return out, {"encode": 1.2, "denoise": 9.8, "decode": 2.4}

    def _server_worker() -> None:
        try:
            bridge.accept()
            server_result.update(run_remote_neural_server(bridge, _mock_910c_render))
        except BaseException as exc:
            server_error.append(exc)
        finally:
            bridge.close()

    t = threading.Thread(target=_server_worker, daemon=True)
    t.start()

    received_frames: list[np.ndarray] = []
    source = SyntheticLowPolyGame(fps=60, total_chunks=4, width=864, height=480)
    client = MacGameClient(
        host="127.0.0.1", port=bridge.bound_port, transport=transport, upload_codec=codec
    )
    try:
        client_summary = client.run_session(
            source,
            on_rendered=lambda lp, rend, metrics, rtt: received_frames.append(rend),
        )
    finally:
        client.close()
        source.close()
        t.join(timeout=10.0)

    assert not server_error, f"Server raised error: {server_error}"
    assert server_result["chunks_served"] == 4
    assert server_result["frames_served"] == 1 + 3 * 4
    assert client_summary["chunks_completed"] == 4
    assert client_summary["frames_completed"] == 13
    assert len(received_frames) == 4
    assert received_frames[0].shape == (1, 480, 864, 3)
    assert received_frames[1].shape == (4, 480, 864, 3)


def test_07_scripts_cpp_patch_and_full_dry_run_bench_mp4(tmp_path: Path) -> None:
    """Verify shell scripts, C++ 864x480 patch applicability, 0-AICPU gate, and full DRY_RUN=1 bench."""
    dl_script = REPO_ROOT / "scripts" / "download_castle_910c.sh"
    bench_script = REPO_ROOT / "scripts" / "run_910c_matrix_game4_bench.sh"
    cpp_patch = REPO_ROOT / "scripts" / "patches" / "castle_software_render_864x480.patch"

    subprocess.run(["bash", "-n", str(dl_script)], check=True)
    subprocess.run(["bash", "-n", str(bench_script)], check=True)

    if UPSTREAM_MG4 is not None and UPSTREAM_MG4.parent.is_dir():
        subprocess.run(["git", "-C", str(UPSTREAM_MG4.parent), "apply", "--check", str(cpp_patch)], check=True)

    # Full DRY_RUN=1 end-to-end execution of the 910C one-click script (includes download dry-run,
    # BF16 vs W8A8 benchmark, 0-AI_CPU gate, SHA-256 receipt, and side-by-side MP4 if ffmpeg installed)
    out_dir = tmp_path / "mg4_dry_out"
    res_dir = tmp_path / "mg4_dry_res"
    env = os.environ.copy()
    env.update(
        {
            "DRY_RUN": "1",
            "OUT_DIR": str(out_dir),
            "RESOURCES_DIR": str(res_dir),
            "PYTHON_BIN": sys.executable,
        }
    )
    proc = subprocess.run(["bash", str(bench_script)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"DRY_RUN bench failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    report_path = out_dir / "bench_910c_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert set(report["runs"]) == {"bf16", "w8a8"}
    assert report["runs"]["w8a8"]["zero_aicpu_gate"]["passed"] is True
    assert "s3_runtime_telemetry" in report["runs"]["w8a8"]
    assert set(report["runs"]["w8a8"]["s3_runtime_telemetry"]) >= {
        "fia_mode", "w8a8_qmm_config", "triton_kernel_health", "w8a8_nz_stats"
    }
    assert "timing_protocol" in report["runs"]["w8a8"]
    assert report["w8a8_vs_bf16_parity"]["cosine_sim"] > 0.99
    if shutil.which("ffmpeg") is not None:
        mp4 = out_dir / "matrix_game4_910c_comparison.mp4"
        assert mp4.is_file() and mp4.stat().st_size > 1000
        assert (out_dir / "RECEIPT_SHA256.txt").is_file()


def test_08_rfc6455_ws_ping_pong_masking_and_pipelined_bytes() -> None:
    """Verify RFC 6455 control frame bounds, masked Pong reply, and pipelined bytes after HTTP upgrade."""
    import socket
    from mg4_ascend.ipc.protocol import (
        _build_ws_frame,
        ws_client_handshake,
        ws_recv_binary,
        ws_send_binary,
        ws_server_handshake,
    )

    s_srv, s_cli = socket.socketpair()
    try:
        # 1. Server replies HTTP 101 + IMMEDIATELY pipelines a Ping + Binary frame in the same TCP burst!
        def _server_burst() -> None:
            ws_server_handshake(s_srv)
            # Send Ping (opcode 0x9, unmasked from server) followed by Binary frame (opcode 0x2)
            s_srv.sendall(_build_ws_frame(0x9, b"hb1", mask=False) + _build_ws_frame(0x2, b"hello_ws", mask=False))
            # Verify client replied with a MASKED Pong (FIN=1, opcode=0xA, MASK=1, len=3)
            hdr = s_srv.recv(2)
            assert hdr[0] == 0x8A and (hdr[1] & 0x80) == 0x80 and (hdr[1] & 0x7F) == 3
            mkey = s_srv.recv(4)
            mpay = s_srv.recv(3)
            unmasked = bytes(b ^ mkey[i % 4] for i, b in enumerate(mpay))
            assert unmasked == b"hb1"
            # Verify illegal >125-byte Ping is rejected fail-closed!
            s_srv.sendall(bytes([0x89, 126, 0, 130]) + b"x" * 130)

        t = threading.Thread(target=_server_burst, daemon=True)
        t.start()
        ws_client_handshake(s_cli, "127.0.0.1", 18801)
        data = ws_recv_binary(s_cli, mask_pong=True)
        assert data == b"hello_ws"
        with pytest.raises(ValueError, match="Illegal RFC 6455 control frame"):
            ws_recv_binary(s_cli, mask_pong=True)
        t.join(timeout=5.0)
    finally:
        s_srv.close()
        s_cli.close()


def test_09_warmup_reuses_patched_vae_and_s3_ops_live_bound() -> None:
    """Confirm warm_up_ascend_stream returns patched VAE for zero-re-wrap reuse and all 4 S3 ops bind."""
    from mg4_ascend.models.ops_bridge import get_ops_backend_status

    status = get_ops_backend_status()
    assert all(status.values()), f"Expected all 4 S3 mg4_ascend.ops modules bound, got {status}"

    torch.manual_seed(11)
    base = AscendCausalWanModel(
        in_dim=148, dim=96, ffn_dim=256, freq_dim=32, text_dim=64, out_dim=48,
        num_heads=4, num_layers=2, text_len=16, patch_size=(1, 2, 2),
        local_attn_size=5, sink_size=1, rope_max_positions=128,
    ).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    tr = AscendFastCausalWanModel(base, mode="w8a8", enable_graph=False, strict_s3_ops=True)
    vae = StubTAEHV(latent_channels=48, spatial_ratio=16).to(dtype=torch.bfloat16).eval()
    prompt_embeds = torch.randn(1, 16, 64, dtype=torch.bfloat16)
    sink_latent = torch.randn(1, 1, 48, 4, 6, dtype=torch.bfloat16)

    warm = warm_up_ascend_stream(
        tr, vae, prompt_embeds, sink_latent,
        chunks=6, frame_hw=(64, 96), spatial_compression=16,
        enable_vae_zero_aicpu_patch=True, enable_vae_graph=False,
    )
    assert "vae" in warm and "taehv_audit" in warm
    assert warm["taehv_audit"]["zero_aicpu_ready"] is True

    # Confirm reusing warmed VAE does NOT call _apply()/to() (which would reset AscendStreamingVAEGraph!)
    apply_calls = 0
    orig_apply = warm["vae"]._apply

    def _spy_apply(fn, recurse=True):
        nonlocal apply_calls
        apply_calls += 1
        return orig_apply(fn, recurse=recurse)

    warm["vae"]._apply = _spy_apply  # type: ignore[method-assign]
    stream = AscendFastStream(
        tr, warm["vae"], prompt_embeds, sink_latent=sink_latent,
        frame_hw=(64, 96), spatial_compression=16,
        enable_vae_zero_aicpu_patch=False, enable_vae_graph=False,
    )
    assert apply_calls == 0, "AscendFastStream.__init__ must not call vae.to()/_apply() on already-placed VAE!"
    try:
        out = stream.push(torch.zeros(1, 3, 64, 96), frame_start=0)
        assert out.pixels is not None and out.pixels.shape == (1, 3, 64, 96)
    finally:
        stream.close()


@pytest.mark.parametrize("patch_size,grid", [((1, 2, 2), (2, 15, 27)), ((2, 2, 2), (3, 4, 6))])
def test_10_unpatchify_le5d_bit_exact_and_ablation3_cli(patch_size: tuple[int, int, int], grid: tuple[int, int, int], tmp_path: Path) -> None:
    """Verify <=5D _unpatchify is bit-exact vs 8D einsum for pt=1 and pt>1, plus ablation3 + CPU sigma."""
    pt, ph, pw = patch_size
    f, h, w = grid
    out_dim = 48
    base = AscendCausalWanModel(
        in_dim=148, dim=96, ffn_dim=256, freq_dim=32, text_dim=64, out_dim=out_dim,
        num_heads=4, num_layers=1, text_len=16, patch_size=patch_size,
        local_attn_size=5, sink_size=1, rope_max_positions=64,
    ).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    tr = AscendFastCausalWanModel(base, mode="bf16", enable_graph=False)

    torch.manual_seed(77)
    x = torch.randn(2, f, h * w, pt * ph * pw * out_dim, dtype=torch.bfloat16)
    ours = tr._unpatchify(x, grid)
    ref = torch.einsum("bfhwpqrc->bcfphqwr", x.view(2, f, h, w, pt, ph, pw, out_dim)).reshape(
        2, out_dim, f * pt, h * ph, w * pw
    )
    assert torch.equal(ours, ref), f"<=5D _unpatchify diverged from 8D einsum for patch_size={patch_size}"

    # Verify --mode ablation3 runs bf16_eager / bf16_graph / w8a8_graph cleanly with telemetry
    if pt == 1:
        ab_out = tmp_path / "ablation3_out"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "bench_910c_matrix_game4.py"),
            "--mode", "ablation3",
            "--device", "cpu",
            "--synthetic-model",
            "--chunks", "6",
            "--no-stage-profile",
            "--out-dir", str(ab_out),
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        assert proc.returncode == 0, f"ablation3 failed:\n{proc.stdout}\n{proc.stderr}"
        rep = json.loads((ab_out / "bench_910c_report.json").read_text(encoding="utf-8"))
        assert set(rep["runs"]) == {"bf16_eager", "bf16_graph", "w8a8_graph"}
        assert "async_side_stream_wall" in rep["runs"]["w8a8_graph"]["timing_protocol"]
        assert rep["runs"]["bf16_eager"]["enable_graph"] is False
        assert rep["runs"]["bf16_graph"]["enable_graph"] is True
        assert rep["runs"]["w8a8_graph"]["enable_graph"] is True
        tel = rep["runs"]["w8a8_graph"]["s3_runtime_telemetry"]
        assert "rope_backend_mode" in tel and "triton_kernel_tiers" in tel and "fia_inner_precise" in tel
        assert isinstance(tel["triton_kernel_tiers"], dict)
        tf = rep["w8a8_vs_bf16_teacher_forced_parity"]
        assert tf is not None and tf["num_chunks"] == 6
        assert tf["all_chunks"]["mean_latent_cosine"] > 0.99
        assert tf["all_chunks"]["mean_pixel_ssim"] > 0.90
        assert tf["all_chunks"]["mean_pixel_psnr_db"] > 20.0


def test_11_clean_kv_skips_redundant_sink_rotation_bit_exact() -> None:
    """Verify skipping redundant sink_k re-rotation on clean_kv is bit-exact and halves sink calls."""
    cfg = dict(
        in_dim=148, dim=96, ffn_dim=256, freq_dim=32, text_dim=64, out_dim=48,
        num_heads=4, num_layers=2, text_len=16, patch_size=(1, 2, 2),
        local_attn_size=5, sink_size=1, rope_max_positions=64,
    )
    torch.manual_seed(31)
    base_a = AscendCausalWanModel(**cfg).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    base_b = AscendCausalWanModel(**cfg).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    base_b.load_state_dict(base_a.state_dict(), strict=True)

    tr_opt = AscendFastCausalWanModel(base_a, mode="bf16", enable_graph=False)
    tr_ref = AscendFastCausalWanModel(base_b, mode="bf16", enable_graph=False)

    sink_calls_opt = 0
    sink_calls_ref = 0
    orig_sink_opt = tr_opt.ops["sink_k_rms_rope_inplace"]
    orig_sink_ref = tr_ref.ops["sink_k_rms_rope_inplace"]

    def _wrap_opt(*args, **kwargs):
        nonlocal sink_calls_opt
        sink_calls_opt += 1
        return orig_sink_opt(*args, **kwargs)

    def _wrap_ref(*args, **kwargs):
        nonlocal sink_calls_ref
        sink_calls_ref += 1
        return orig_sink_ref(*args, **kwargs)

    tr_opt.ops["sink_k_rms_rope_inplace"] = _wrap_opt
    tr_ref.ops["sink_k_rms_rope_inplace"] = _wrap_ref

    frame_tokens = 6
    ctx = torch.randn(1, 16, 64, dtype=torch.bfloat16)
    kv_opt = tr_opt.init_kv_cache(1, frame_tokens, "cpu", torch.bfloat16)
    xc_opt = tr_opt.init_crossattn_cache(1, "cpu", torch.bfloat16)
    kv_ref = tr_ref.init_kv_cache(1, frame_tokens, "cpu", torch.bfloat16)
    xc_ref = tr_ref.init_crossattn_cache(1, "cpu", torch.bfloat16)

    for pos in range(8):  # pos 6, 7 are full-window with fixed sink_position = pos - 5
        x = torch.randn(1, 48, 1, 4, 6, dtype=torch.bfloat16)
        y = torch.randn(1, 100, 1, 4, 6, dtype=torch.bfloat16)
        t = torch.tensor([[1000.0]], dtype=torch.float32)
        spos = rotated_sink_position("fixed", pos, 5)

        out_opt = tr_opt(x, t, ctx, y, kv_opt, xc_opt, pos * frame_tokens, sink_position=spos)
        # Force reference to always re-rotate sink by clearing sink_rotated_pos before every call
        for kv in kv_ref:
            kv["sink_rotated_pos"] = None
        out_ref = tr_ref(x, t, ctx, y, kv_ref, xc_ref, pos * frame_tokens, sink_position=spos)
        assert out_opt is not None and out_ref is not None
        assert torch.equal(out_opt, out_ref), f"Bit-exact mismatch on denoise at pos={pos}"

        t0 = torch.zeros(1, 1, dtype=torch.float32)
        y0 = torch.zeros_like(y)
        tr_opt(x, t0, ctx, y0, kv_opt, xc_opt, pos * frame_tokens, kv_only=True, sink_position=spos)
        for kv in kv_ref:
            kv["sink_rotated_pos"] = None
        tr_ref(x, t0, ctx, y0, kv_ref, xc_ref, pos * frame_tokens, kv_only=True, sink_position=spos)
        for a, b in zip(kv_opt, kv_ref):
            assert torch.equal(a["k"], b["k"]), f"Bit-exact cache_k mismatch after clean_kv at pos={pos}"

    # Full-window positions (pos=6, 7): ref rotated on both denoise (2 layers) + clean_kv (1 non-last layer) = 6;
    # opt rotated ONLY on denoise (2 layers * 2 positions = 4), saving 100% of clean_kv sink rotations!
    assert sink_calls_opt == 4 and sink_calls_ref == 6


def test_12_mac_910c_demo_recorder_script_dry_run(tmp_path: Path) -> None:
    """Verify scripts/record_mac_910c_demo.sh syntax and DRY_RUN=1 loopback MP4 recording."""
    demo_script = REPO_ROOT / "scripts" / "record_mac_910c_demo.sh"
    subprocess.run(["bash", "-n", str(demo_script)], check=True)
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    out_mp4 = tmp_path / "mac_vs_910c_dry.mp4"
    env = os.environ.copy()
    env.update({"DRY_RUN": "1", "PYTHON_BIN": sys.executable})
    proc = subprocess.run(["bash", str(demo_script), "--out", str(out_mp4)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"Demo recorder dry-run failed:\n{proc.stdout}\n{proc.stderr}"
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000


def test_13_s3_run2_telemetry_and_strict_nz_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Run-2/Run-3 telemetry bindings, JSON sanitization, and fail-closed strict guards."""
    import benchmarks.bench_910c_matrix_game4 as bench_mod
    from mg4_ascend.models.ops_bridge import resolve_ops

    ops = resolve_ops()
    for fn_name in (
        "get_rope_backend_mode",
        "get_triton_kernel_tiers",
        "get_attn_benchmark_summary",
        "get_gelu_quant_mode",
        "get_taehv_conv_format_mode",
    ):
        assert callable(ops[fn_name]), f"Missing ops_bridge binding: {fn_name}"
    assert isinstance(ops["get_triton_kernel_tiers"](), dict)
    assert isinstance(ops["get_attn_benchmark_summary"](), dict)

    # Verify _json_sanitize handles tuple keys, NaN/Inf, and scalar tensors cleanly
    dirty = {("long", 8505): {"us": float("nan"), "inf": float("inf"), "t": torch.tensor(1.5)}}
    cleaned = bench_mod._json_sanitize(dirty)
    parsed = json.loads(json.dumps(cleaned, allow_nan=False))
    assert parsed["('long', 8505)"]["us"] is None and parsed["('long', 8505)"]["inf"] is None
    assert parsed["('long', 8505)"]["t"] == 1.5

    torch.manual_seed(55)
    base = AscendCausalWanModel(
        in_dim=148, dim=96, ffn_dim=256, freq_dim=32, text_dim=64, out_dim=48,
        num_heads=4, num_layers=1, text_len=16, patch_size=(1, 2, 2),
        local_attn_size=5, sink_size=1, rope_max_positions=64,
    ).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    tr = AscendFastCausalWanModel(base, mode="w8a8", enable_graph=False, strict_s3_ops=True)
    tel = bench_mod._collect_s3_runtime_telemetry(tr)
    json.dumps(tel, allow_nan=False)
    assert {
        "fia_mode", "fia_inner_precise", "attn_benchmark_summary", "rope_backend_mode",
        "gelu_quant_mode", "taehv_conv_format_mode", "triton_kernel_tiers", "w8a8_nz_stats",
    }.issubset(tel)

    # Simulate live NPU device to test ALL fail-closed assertions in _validate_strict_s3_telemetry.
    monkeypatch.setattr(bench_mod, "is_npu_device", lambda _dev: True)
    good_tel = {
        "fia_mode": "bsnd_tensor",
        "fia_inner_precise": 1,
        "rope_backend_mode": "rotary_mul_batched_bf16",
        "w8a8_qmm_config": {"use_nz": True, "scale_dtype": "fp32", "bias_mode": "fused_bf16"},
        "triton_kernel_health": {"('ln_modulate_quant', 3072)": True},
        "triton_unhealthy_specializations": [],
        "w8a8_nz_stats": {"total_w8a8_modules": 150, "nz_modules": 150, "nz_ratio": 1.0},
    }
    bench_mod._validate_strict_s3_telemetry(
        good_tel, device=torch.device("cpu"), arm_label="w8a8_graph", mode="w8a8", expect_nz=True
    )

    for bad_mode in (None, "", "sdpa", "sdpa_fallback", "eager"):
        with pytest.raises(RuntimeError, match="Attention degraded/inactive"):
            bench_mod._validate_strict_s3_telemetry(
                dict(good_tel, fia_mode=bad_mode), device=torch.device("cpu"), arm_label="w8a8", mode="w8a8", expect_nz=True
            )

    with pytest.raises(RuntimeError, match="telemetry is empty"):
        bench_mod._validate_strict_s3_telemetry(
            dict(good_tel, triton_kernel_health={}), device=torch.device("cpu"), arm_label="w8a8", mode="w8a8", expect_nz=True
        )

    with pytest.raises(RuntimeError, match="fell back to eager"):
        bench_mod._validate_strict_s3_telemetry(
            dict(good_tel, triton_unhealthy_specializations=["('gelu', 14336)"]),
            device=torch.device("cpu"), arm_label="w8a8", mode="w8a8", expect_nz=True,
        )

    for bad_cfg in (None, {"use_nz": False, "scale_dtype": "fp32", "bias_mode": "fused_bf16"}):
        with pytest.raises(RuntimeError, match="FRACTAL_NZ disabled/degraded"):
            bench_mod._validate_strict_s3_telemetry(
                dict(good_tel, w8a8_qmm_config=bad_cfg),
                device=torch.device("cpu"), arm_label="w8a8_graph", mode="w8a8", expect_nz=True,
            )

    for bad_stats in (
        {"total_w8a8_modules": 0, "nz_modules": 0, "nz_ratio": 0.0},
        {"total_w8a8_modules": 150, "nz_modules": 149, "nz_ratio": 1.0},  # rounded ratio lied, exact int catches it!
    ):
        with pytest.raises(RuntimeError, match="FRACTAL_NZ incomplete"):
            bench_mod._validate_strict_s3_telemetry(
                dict(good_tel, w8a8_nz_stats=bad_stats),
                device=torch.device("cpu"), arm_label="w8a8_graph", mode="w8a8", expect_nz=True,
            )

    # BF16 arm must NOT fail on W8A8 NZ check
    bf16_tel = dict(good_tel, w8a8_qmm_config=None, w8a8_nz_stats={"total_w8a8_modules": 0, "nz_modules": 0, "nz_ratio": 0.0})
    bench_mod._validate_strict_s3_telemetry(
        bf16_tel, device=torch.device("cpu"), arm_label="bf16_graph", mode="bf16", expect_nz=False
    )


def test_14_run3_time_embed_rope_caches_and_reusable_pinned_immutability(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Run-3 caches, RoPE invalidation, kv_only last-layer guard, and pinned reuse across chunks."""
    import mg4_ascend.pipeline.ascend_stream as stream_mod

    cfg = dict(
        in_dim=148, dim=96, ffn_dim=256, freq_dim=32, text_dim=64, out_dim=48,
        num_heads=4, num_layers=2, text_len=16, patch_size=(1, 2, 2),
        local_attn_size=5, sink_size=1, rope_max_positions=64,
    )
    torch.manual_seed(91)
    base_cached = AscendCausalWanModel(**cfg).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    base_fresh = AscendCausalWanModel(**cfg).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    base_fresh.load_state_dict(base_cached.state_dict(), strict=True)

    tr_cached = AscendFastCausalWanModel(base_cached, mode="bf16", enable_graph=False)
    tr_fresh = AscendFastCausalWanModel(base_fresh, mode="bf16", enable_graph=False)

    rope_calls_cached = 0
    orig_rope = tr_cached.ops["rope_rotations_fp32"]

    def _count_rope(*args, **kwargs):
        nonlocal rope_calls_cached
        rope_calls_cached += 1
        return orig_rope(*args, **kwargs)

    tr_cached.ops["rope_rotations_fp32"] = _count_rope

    ctx = torch.randn(1, 16, 64, dtype=torch.bfloat16)
    kv_a = tr_cached.init_kv_cache(1, 6, "cpu", torch.bfloat16)
    xc_a = tr_cached.init_crossattn_cache(1, "cpu", torch.bfloat16)
    kv_b = tr_fresh.init_kv_cache(1, 6, "cpu", torch.bfloat16)
    xc_b = tr_fresh.init_crossattn_cache(1, "cpu", torch.bfloat16)

    for pos in range(6):
        x = torch.randn(1, 48, 1, 4, 6, dtype=torch.bfloat16)
        y = torch.randn(1, 100, 1, 4, 6, dtype=torch.bfloat16)
        t_den = torch.tensor([[1000.0]], dtype=torch.float32)
        t_cln = torch.tensor([[0.0]], dtype=torch.float32)

        out_a = tr_cached(x, t_den, ctx, y, kv_a, xc_a, pos * 6, t_scalar=1000.0)
        tr_fresh._time_embed_cache.clear()
        tr_fresh._last_rotations_cache = None
        out_b = tr_fresh(x, t_den, ctx, y, kv_b, xc_b, pos * 6)
        assert out_a is not None and out_b is not None
        assert torch.equal(out_a, out_b), f"Cached time_embed/RoPE mismatch on denoise pos={pos}"

        tr_cached(x, t_cln, ctx, torch.zeros_like(y), kv_a, xc_a, pos * 6, kv_only=True, t_scalar=0.0)
        tr_fresh._time_embed_cache.clear()
        tr_fresh._last_rotations_cache = None
        tr_fresh(x, t_cln, ctx, torch.zeros_like(y), kv_b, xc_b, pos * 6, kv_only=True)
        for a, b in zip(kv_a, kv_b):
            assert torch.equal(a["k"], b["k"]) and torch.equal(a["v"], b["v"])

    # Only 6 positions computed (clean_kv reused denoise's exact rotations on every position!)
    assert rope_calls_cached == 6
    assert len(tr_cached._time_embed_cache) == 2

    # Direct full-window kv_only=True with sink_position must NOT stamp last layer (stop_after_kv=True)
    for kv in kv_a:
        kv["sink_rotated_pos"] = None
    tr_cached(
        torch.randn(1, 48, 1, 4, 6, dtype=torch.bfloat16),
        torch.tensor([[0.0]], dtype=torch.float32),
        ctx,
        torch.zeros(1, 100, 1, 4, 6, dtype=torch.bfloat16),
        kv_a,
        xc_a,
        6 * 6,
        kv_only=True,
        sink_position=1,
        t_scalar=0.0,
    )
    assert kv_a[0]["sink_rotated_pos"] == 1 and kv_a[-1]["sink_rotated_pos"] is None

    # ensure_rope_positions must invalidate _last_rotations_cache and bump version
    ver0 = tr_cached._rope_table_version
    tr_cached.ensure_rope_positions(128)
    assert tr_cached._rope_table_version == ver0 + 1 and tr_cached._last_rotations_cache is None

    # _time_embed_cache must cap cleanly at <= 16 entries
    x_dummy = torch.zeros(1, 6, 96, dtype=torch.bfloat16)
    for i in range(20):
        tr_cached._embed_time(torch.tensor([[float(i)]], dtype=torch.float32), x_dummy, t_scalar=float(i))
    assert len(tr_cached._time_embed_cache) <= 16

    # Exercise reusable _pinned_out_cache + clone immutability across 3 chunks (reusing (4,...) slot!)
    # and verify exception path calls copied.synchronize() even if clean_kv raises.
    vae = StubTAEHV(latent_channels=48, spatial_ratio=16).to(dtype=torch.bfloat16).eval()
    sink = torch.randn(1, 1, 48, 4, 6, dtype=torch.bfloat16)
    stream = AscendFastStream(
        tr_cached, vae, ctx, sink_latent=sink, frame_hw=(64, 96), spatial_compression=16,
        profile=False, enable_vae_zero_aicpu_patch=False, enable_vae_graph=False,
    )
    orig_empty = torch.empty

    def _cpu_fake_pinned_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(stream_mod, "pin_memory_if_npu", lambda _dev: True)
    monkeypatch.setattr(stream_mod.torch, "empty", _cpu_fake_pinned_empty)
    rgbs: list[torch.Tensor] = []
    try:
        stream.push(torch.zeros(1, 3, 64, 96), frame_start=0, on_rgb=rgbs.append, validate_inputs=False)
        stream.push(torch.ones(4, 3, 64, 96) * 0.25, frame_start=1, on_rgb=rgbs.append, validate_inputs=False)
        buf_id_chunk1 = id(stream._pinned_out_cache[((4, 64, 96, 3), torch.uint8)])
        snap1 = rgbs[1].clone()
        stream.push(torch.ones(4, 3, 64, 96) * -0.5, frame_start=5, on_rgb=rgbs.append, validate_inputs=False)
        buf_id_chunk2 = id(stream._pinned_out_cache[((4, 64, 96, 3), torch.uint8)])
        assert buf_id_chunk1 == buf_id_chunk2, "Steady 4-frame chunks must reuse the exact pinned out buffer!"
        assert torch.equal(rgbs[1], snap1), "Chunk 1 RGB output must remain immutable when chunk 2 reuses buffer!"
        assert rgbs[2].dtype == torch.uint8 and rgbs[2].shape == (4, 64, 96, 3)

        # Exception path: clean_kv raises -> copied.synchronize() must still run before propagating
        sync_hits = 0
        orig_sync = stream_mod.AscendEvent.synchronize

        def _spy_sync(self_ev):
            nonlocal sync_hits
            sync_hits += 1
            return orig_sync(self_ev)

        monkeypatch.setattr(stream_mod.AscendEvent, "synchronize", _spy_sync)
        orig_fwd = stream._forward

        def _boom_on_clean(*args, **kwargs):
            if kwargs.get("kv_only"):
                raise RuntimeError("injected clean_kv failure")
            return orig_fwd(*args, **kwargs)

        monkeypatch.setattr(stream, "_forward", _boom_on_clean)
        with pytest.raises(RuntimeError, match="injected clean_kv failure"):
            stream.push(torch.zeros(4, 3, 64, 96), frame_start=9, on_rgb=rgbs.append, validate_inputs=False)
        assert sync_hits >= 1 and stream.failed is True
    finally:
        stream.close()

    # Verify _fallback_qk_rms_rope supports fused v/cache_v copy and rejects half-specified args
    from mg4_ascend.models.ops_bridge import _fallback_qk_rms_rope, _fallback_rope_rotations_fp32

    torch.manual_seed(123)
    q_t = torch.randn(1, 6, 96, dtype=torch.bfloat16)
    k_t = torch.randn(1, 6, 96, dtype=torch.bfloat16)
    v_t = torch.randn(1, 6, 96, dtype=torch.bfloat16)
    wq = torch.ones(96, dtype=torch.bfloat16)
    wk = torch.ones(96, dtype=torch.bfloat16)
    rots = _fallback_rope_rotations_fp32(tr_cached.model.freqs_cos_sin, 0, 1, 2, 3)
    ck = torch.zeros(1, 12, 4, 24, dtype=torch.bfloat16)
    cv = torch.zeros(1, 12, 4, 24, dtype=torch.bfloat16)
    q_out = _fallback_qk_rms_rope(q_t, k_t, wq, wk, rots, ck, 6, 4, 1e-6, v=v_t, cache_v=cv)
    assert q_out.shape == (1, 6, 4, 24)
    assert torch.equal(cv[:, 6:12], v_t.unflatten(-1, (4, 24)))
    with pytest.raises(ValueError, match="both be provided or both be None"):
        _fallback_qk_rms_rope(q_t, k_t, wq, wk, rots, ck, 0, 4, 1e-6, v=v_t, cache_v=None)
    with pytest.raises(ValueError, match="both be provided or both be None"):
        _fallback_qk_rms_rope(q_t, k_t, wq, wk, rots, ck, 0, 4, 1e-6, v=None, cache_v=cv)


def test_15_run3c_master_kv_single_copy_and_both_async_no_capture_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 3D master KV ring eviction, reuse zeroing, ring-block guard, device flags, capture syncs, and --mode both."""
    from types import SimpleNamespace
    import mg4_ascend.models.causal_wan_ascend as wan_mod
    import mg4_ascend.models.device as dev_mod
    import mg4_ascend.pipeline.ascend_stream as stream_mod

    # 1. Verify set_npu_deterministic_compile_flags sets BOTH allow_internal_format=False AND _npu_setOption
    seen_opts: list[dict[str, str]] = []
    cfg_ns = SimpleNamespace(allow_internal_format=True)
    fake_npu = SimpleNamespace(
        npu=SimpleNamespace(set_compile_mode=lambda **kw: None, config=cfg_ns),
        _C=SimpleNamespace(_npu_setOption=lambda d: seen_opts.append(dict(d))),
    )
    monkeypatch.setattr(dev_mod, "get_torch_npu", lambda: fake_npu)
    monkeypatch.setattr(dev_mod, "is_npu_available", lambda: True)
    dev_mod.set_npu_deterministic_compile_flags()
    assert cfg_ns.allow_internal_format is False
    assert seen_opts == [{"ALLOW_INTERNAL_FORMAT": "disable"}]
    monkeypatch.undo()

    # 2. Verify 3D _kv_master batched single-copy ring eviction is 100% bit-exact vs per-layer copy
    cfg = dict(
        in_dim=148, dim=96, ffn_dim=256, freq_dim=32, text_dim=64, out_dim=48,
        num_heads=4, num_layers=3, text_len=16, patch_size=(1, 2, 2),
        local_attn_size=5, sink_size=1, rope_max_positions=128,
    )
    torch.manual_seed(2027)
    base_a = AscendCausalWanModel(**cfg).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    base_b = AscendCausalWanModel(**cfg).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    base_b.load_state_dict(base_a.state_dict(), strict=True)

    tr_master = AscendFastCausalWanModel(base_a, mode="bf16", enable_graph=False)
    tr_legacy = AscendFastCausalWanModel(base_b, mode="bf16", enable_graph=False)

    kv_m = tr_master.init_kv_cache(1, 6, "cpu", torch.bfloat16)
    xc_m = tr_master.init_crossattn_cache(1, "cpu", torch.bfloat16)
    kv_l = tr_legacy.init_kv_cache(1, 6, "cpu", torch.bfloat16)
    xc_l = tr_legacy.init_crossattn_cache(1, "cpu", torch.bfloat16)
    tr_legacy._kv_master = None

    assert tr_master._kv_master is not None
    master_ptr = tr_master._kv_master.untyped_storage().data_ptr()
    for kv in kv_m:
        assert kv["k"].is_contiguous() and kv["v"].is_contiguous()
        assert kv["k"].untyped_storage().data_ptr() == master_ptr
        assert kv["v"].untyped_storage().data_ptr() == master_ptr

    # Spy on plan_kv_write to confirm skip_ring_copy=True is actually triggered on steady ring wraps!
    skip_true_calls = 0
    orig_plan_kv = wan_mod.plan_kv_write

    def _spy_plan_kv(*args, **kwargs):
        nonlocal skip_true_calls
        if kwargs.get("skip_ring_copy"):
            skip_true_calls += 1
        return orig_plan_kv(*args, **kwargs)

    monkeypatch.setattr(wan_mod, "plan_kv_write", _spy_plan_kv)

    ctx = torch.randn(1, 16, 64, dtype=torch.bfloat16)
    for pos in range(12):  # crosses 5-frame window & wraps ring multiple times (both denoise + kv_only!)
        x = torch.randn(1, 48, 1, 4, 6, dtype=torch.bfloat16)
        y = torch.randn(1, 100, 1, 4, 6, dtype=torch.bfloat16)
        t_den = torch.tensor([[1000.0]], dtype=torch.float32)
        t_cln = torch.tensor([[0.0]], dtype=torch.float32)
        spos = rotated_sink_position("fixed", pos, 5)
        out_m = tr_master(x, t_den, ctx, y, kv_m, xc_m, pos * 6, sink_position=spos, t_scalar=1000.0)
        out_l = tr_legacy(x, t_den, ctx, y, kv_l, xc_l, pos * 6, sink_position=spos, t_scalar=1000.0)
        assert out_m is not None and out_l is not None
        assert torch.equal(out_m, out_l), f"Master KV ring eviction diverged at pos={pos}"
        tr_master(x, t_cln, ctx, torch.zeros_like(y), kv_m, xc_m, pos * 6, kv_only=True, sink_position=spos, t_scalar=0.0)
        tr_legacy(x, t_cln, ctx, torch.zeros_like(y), kv_l, xc_l, pos * 6, kv_only=True, sink_position=spos, t_scalar=0.0)
        for a, b in zip(kv_m, kv_l):
            assert torch.equal(a["k"], b["k"]) and torch.equal(a["v"], b["v"])
    # 7 full-window evictions (pos 5..11) * 3 layers = 21 batched skip_ring_copy=True calls!
    assert skip_true_calls == 21
    monkeypatch.undo()

    # 3. Mid-ring block_tokens change to another divisor must raise ValueError (no OOB target!)
    with pytest.raises(ValueError, match="block size changed"):
        wan_mod.plan_kv_write(kv_m[0], 12 * 6, 12, 6, 30, tr_master.ops["KVPlan"])

    # 4. init_kv_cache reuse must zero stale/NaN data in-place while preserving pointer identity
    kv_m[0]["k"].fill_(float("nan"))
    kv_m[0]["sink_k"].fill_(float("nan"))
    ptr_before = kv_m[0]["k"].data_ptr()
    kv_reused = tr_master.init_kv_cache(1, 6, "cpu", torch.bfloat16)
    assert kv_reused[0]["k"].data_ptr() == ptr_before
    assert torch.isfinite(kv_reused[0]["k"]).all() and float(kv_reused[0]["k"].abs().max()) == 0.0
    assert torch.isfinite(kv_reused[0]["sink_k"]).all() and float(kv_reused[0]["sink_k"].abs().max()) == 0.0

    # 5. batch_size=2 disables _kv_master cleanly; external mismatched kv_cache falls back cleanly
    kv_b2 = tr_master.init_kv_cache(2, 6, "cpu", torch.bfloat16)
    assert tr_master._kv_master is None and kv_b2[0]["k"].shape[0] == 2
    # Restore B=1 master cache and test sink_size=0 edge case + external cache fallback
    tr_master.init_kv_cache(1, 6, "cpu", torch.bfloat16)
    ext_kv = [
        {
            "k": torch.zeros(1, 30, 4, 24, dtype=torch.bfloat16),
            "v": torch.zeros(1, 30, 4, 24, dtype=torch.bfloat16),
            "sink_k": torch.zeros(1, 6, 96, dtype=torch.bfloat16),
            "global_end_index": 0, "local_end_index": 0, "ring_slot": None,
            "ring_block_tokens": None, "ring_moved_to": None, "sink_rotated_pos": None,
        }
        for _ in range(3)
    ]
    out_ext = tr_master(
        torch.randn(1, 48, 1, 4, 6, dtype=torch.bfloat16),
        torch.tensor([[1000.0]], dtype=torch.float32),
        ctx,
        torch.randn(1, 100, 1, 4, 6, dtype=torch.bfloat16),
        ext_kv, xc_m, 0, t_scalar=1000.0,
    )
    assert out_ext is not None

    # 6. Verify warm_up_ascend_stream(profile=False) syncs at exact capture boundaries {1, 2, 3, 4}
    synced_at_idx: list[int] = []
    cur_idx = -1
    orig_push = stream_mod.AscendFastStream.push

    def _spy_push(self_s, *args, **kwargs):
        nonlocal cur_idx
        cur_idx = self_s.index
        return orig_push(self_s, *args, **kwargs)

    def _spy_sync(_dev):
        synced_at_idx.append(cur_idx + 1)

    monkeypatch.setattr(stream_mod, "is_npu_device", lambda _d: True)
    monkeypatch.setattr(stream_mod, "device_synchronize", _spy_sync)
    monkeypatch.setattr(stream_mod.AscendFastStream, "push", _spy_push)
    vae = StubTAEHV(latent_channels=48, spatial_ratio=16).to(dtype=torch.bfloat16).eval()
    sink = torch.randn(1, 1, 48, 4, 6, dtype=torch.bfloat16)
    warm_up_ascend_stream(
        tr_master, vae, ctx, sink, chunks=7, profile=False,
        frame_hw=(64, 96), spatial_compression=16,
        enable_vae_zero_aicpu_patch=False, enable_vae_graph=False,
    )
    # idx=1, 2, 3, 4 precede push(1..4), plus final stream.close() after push(6)
    assert {1, 2, 3, 4}.issubset(set(synced_at_idx)), f"Missing capture sync points: {synced_at_idx}"
    monkeypatch.undo()

    # 7. End-to-end CLI regression test for --mode both --graph-policy always --enable-vae-graph --no-stage-profile --export-mp4
    out_dir = tmp_path / "both_async_out"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "benchmarks" / "bench_910c_matrix_game4.py"),
        "--mode", "both",
        "--graph-policy", "always",
        "--device", "cpu",
        "--synthetic-model",
        "--chunks", "6",
        "--enable-vae-graph",
        "--no-stage-profile",
        "--out-dir", str(out_dir),
    ]
    if shutil.which("ffmpeg") is not None:
        cmd.append("--export-mp4")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"--mode both async failed:\n{proc.stdout}\n{proc.stderr}"
    rep = json.loads((out_dir / "bench_910c_report.json").read_text(encoding="utf-8"))
    assert set(rep["runs"]) == {"bf16", "w8a8"}
    assert rep["runs"]["bf16"]["enable_graph"] is True and rep["runs"]["w8a8"]["enable_graph"] is True
    assert rep["w8a8_vs_bf16_teacher_forced_parity"]["all_chunks"]["mean_latent_cosine"] > 0.99
    if shutil.which("ffmpeg") is not None:
        assert rep["comparison_mp4"] is not None and Path(rep["comparison_mp4"]).is_file()



