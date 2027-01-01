# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend 910C Matrix-Game 4.0 A/B Benchmark: BF16 Baseline vs W8A8_DYNAMIC + NPUGraph.

Measures steady-state model throughput (FPS after the 21-frame KV window fills), per-stage latency
breakdown (encode / denoise / decode / pack_copy / clean_kv), peak NPU HBM, BF16 vs W8A8 visual
PSNR/cosine parity, fail-closed ``0 AI_CPU`` profiler gate, and optional side-by-side MP4 export.

Supports ``--synthetic-model`` for 0-GPU CPU end-to-end verification before hitting live 910C.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.compose_comparison_mp4 import compose_side_by_side_mp4
from mg4_ascend.ipc.software_render import SyntheticLowPolyGame
from mg4_ascend.models.causal_wan_ascend import (
    AscendCausalWanModel,
    AscendFastCausalWanModel,
    load_ascend_causal_wan,
)
from mg4_ascend.models.device import (
    device_synchronize,
    empty_cache,
    is_npu_device,
    max_memory_allocated_mb,
    pin_memory_if_npu,
    reset_peak_memory_stats,
    resolve_device,
    set_npu_deterministic_compile_flags,
)
from mg4_ascend.models.ops_bridge import get_ops_backend_status, resolve_ops
from mg4_ascend.pipeline.ascend_stream import (
    CASTLE_DEFAULT_PROMPT,
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    AscendFastStream,
    StubTAEHV,
    encode_sink_image_taehv,
    frames_to_tensor,
    load_or_encode_prompt_embeds,
    run_zero_aicpu_profiler_gate,
    tensor_to_uint8,
    warm_up_ascend_stream,
)


def _compute_ssim_frame(ref_hwc: np.ndarray, cand_hwc: np.ndarray) -> float:
    """Pure-NumPy luminance SSIM (8x8 block windowed, zero external skimage dependency)."""
    a = 0.299 * ref_hwc[..., 0].astype(np.float32) + 0.587 * ref_hwc[..., 1].astype(np.float32) + 0.114 * ref_hwc[..., 2].astype(np.float32)
    b = 0.299 * cand_hwc[..., 0].astype(np.float32) + 0.587 * cand_hwc[..., 1].astype(np.float32) + 0.114 * cand_hwc[..., 2].astype(np.float32)
    h, w = a.shape
    bh, bw = max(1, min(8, h)), max(1, min(8, w))
    hc, wc = (h // bh) * bh, (w // bw) * bw
    ab = a[:hc, :wc].reshape(hc // bh, bh, wc // bw, bw).transpose(0, 2, 1, 3).reshape(-1, bh * bw)
    bb = b[:hc, :wc].reshape(hc // bh, bh, wc // bw, bw).transpose(0, 2, 1, 3).reshape(-1, bh * bw)
    mu_a = ab.mean(axis=1)
    mu_b = bb.mean(axis=1)
    var_a = ((ab - mu_a[:, None]) ** 2).mean(axis=1)
    var_b = ((bb - mu_b[:, None]) ** 2).mean(axis=1)
    cov_ab = ((ab - mu_a[:, None]) * (bb - mu_b[:, None])).mean(axis=1)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssim_map = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)) / (
        (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    )
    return float(np.mean(ssim_map))


def _compute_parity(ref_frames: np.ndarray, cand_frames: np.ndarray) -> dict[str, float]:
    a = ref_frames.astype(np.float32)
    b = cand_frames.astype(np.float32)
    mse = float(np.mean((a - b) ** 2))
    psnr = 99.0 if mse < 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse))
    max_abs = float(np.max(np.abs(a - b)))
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    denom = float(np.linalg.norm(a_flat) * np.linalg.norm(b_flat))
    cos = 1.0 if denom < 1e-12 else float(np.dot(a_flat, b_flat) / denom)
    ssim_vals = [_compute_ssim_frame(ref_frames[i], cand_frames[i]) for i in range(len(ref_frames))]
    return {
        "psnr_db": round(psnr, 3),
        "ssim": round(float(np.mean(ssim_vals)), 5) if ssim_vals else 1.0,
        "cosine_sim": round(cos, 6),
        "max_abs_pixel_diff": max_abs,
        "mse": round(mse, 4),
    }


def _build_synthetic_bundle(device: torch.device, mode: str, *, enable_graph: bool, strict_s3: bool) -> dict[str, Any]:
    """Tiny Wan2.2-compatible model (64x96, 2 layers, dim=512, num_heads=4 -> head_dim=128 for 910C FIA)."""
    torch.manual_seed(42)
    frame_h, frame_w, spatial_comp = 64, 96, 16  # latent 4x6 -> patch(1,2,2) -> 2x3 = 6 tokens/frame
    base = AscendCausalWanModel(
        in_dim=148,
        dim=512,
        ffn_dim=1024,
        freq_dim=64,
        text_dim=64,
        out_dim=48,
        num_heads=4,
        num_layers=2,
        text_len=16,
        patch_size=(1, 2, 2),
        local_attn_size=5,
        sink_size=1,
        rope_max_positions=128,
    ).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    transformer = AscendFastCausalWanModel(
        base,
        mode=mode,
        enable_graph=enable_graph,
        fixed_prompt_release_weights=True,
        strict_s3_ops=strict_s3,
    )
    vae = StubTAEHV(latent_channels=48, spatial_ratio=spatial_comp).to(device=device, dtype=torch.bfloat16).eval()
    prompt_embeds = torch.randn(1, 16, 64, device=device, dtype=torch.bfloat16)
    sink_latent = torch.randn(1, 1, 48, frame_h // spatial_comp, frame_w // spatial_comp, device=device, dtype=torch.bfloat16)
    return {
        "transformer": transformer,
        "vae": vae,
        "prompt_embeds": prompt_embeds,
        "sink_latent": sink_latent,
        "frame_hw": (frame_h, frame_w),
        "spatial_compression": spatial_comp,
        "warmup_chunks": 7,
        "steady_start_chunk": 6,
    }


def _resolve_scene_prompt(args: argparse.Namespace) -> str:
    if getattr(args, "prompt", None):
        return str(args.prompt)
    if args.upstream_mg4_root is not None:
        cfg_file = Path(args.upstream_mg4_root).resolve() / "matrix_game" / "configs" / f"{args.scene}.json"
        if cfg_file.is_file():
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
            if "prompt" in data:
                return str(data["prompt"])
    if args.scene == "castle":
        return CASTLE_DEFAULT_PROMPT
    raise ValueError(
        f"No prompt found for scene {args.scene!r}; pass --prompt or --upstream-mg4-root."
    )


def _build_real_bundle(
    args: argparse.Namespace, device: torch.device, mode: str, *, enable_graph: bool
) -> dict[str, Any]:
    res = Path(args.resources).resolve()
    ckpt = res / "models" / args.scene / "model.safetensors"
    taehv_path = res / "base" / "taew2_2.pth"
    sink_png = res / "models" / args.scene / "sink.png"
    prompt_cache = res / f"prompt_embeds_{args.scene}.pt"
    scene_prompt = _resolve_scene_prompt(args)

    if args.upstream_mg4_root is not None:
        up = str(Path(args.upstream_mg4_root).resolve())
        if up not in sys.path:
            sys.path.insert(0, up)
    from matrix_game.inference.taehv import TAEHV

    prompt_embeds = load_or_encode_prompt_embeds(
        scene_prompt,
        cache_path=prompt_cache,
        model_dir=res / "base",
        upstream_mg4_root=args.upstream_mg4_root,
        device=device,
        dtype=torch.bfloat16,
    )
    vae = TAEHV(str(taehv_path)).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    sink_latent = encode_sink_image_taehv(vae, sink_png, device=device, dtype=torch.bfloat16)
    transformer = load_ascend_causal_wan(
        ckpt,
        mode=mode,
        device=device,
        dtype=torch.bfloat16,
        enable_graph=enable_graph,
        fixed_prompt_release_weights=True,
        fuse_qkv=True,
        use_nz=(mode == "w8a8"),
        strict_s3_ops=args.strict_s3_ops,
    )
    return {
        "transformer": transformer,
        "vae": vae,
        "prompt_embeds": prompt_embeds,
        "sink_latent": sink_latent,
        "frame_hw": (DEFAULT_HEIGHT, DEFAULT_WIDTH),
        "spatial_compression": 16,
        "warmup_chunks": 23,
        "steady_start_chunk": 22,
    }


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert telemetry objects into strictly JSON-safe primitives (no NaN/Inf/tuple keys)."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return _json_sanitize(obj.item())
        return _json_sanitize(obj.detach().cpu().tolist())
    if isinstance(obj, np.generic):
        return _json_sanitize(obj.item())
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return str(obj)


def _collect_s3_runtime_telemetry(transformer: AscendFastCausalWanModel) -> dict[str, Any]:
    """Collect live S3 runtime telemetry: attention/RoPE/GELU/TAEHV modes, W8A8 QMM config, Triton health/tiers, per-layer is_nz."""
    ops = resolve_ops()
    is_w8a8 = getattr(transformer, "mode", None) == "w8a8"
    fia_mode = ops["get_fia_mode"]()
    fia_inner_precise = ops["get_fia_inner_precise"]()
    attn_bench = _json_sanitize(ops["get_attn_benchmark_summary"]() or {})
    rope_backend_mode = ops["get_rope_backend_mode"]()
    gelu_quant_mode = ops["get_gelu_quant_mode"]() if is_w8a8 else None
    taehv_conv_format_mode = ops["get_taehv_conv_format_mode"]()
    qmm_cfg = _json_sanitize(ops["get_w8a8_qmm_config"]()) if is_w8a8 else None
    raw_health = ops["get_triton_kernel_health"]() or {}
    triton_health = {str(k): bool(v) for k, v in raw_health.items()}
    unhealthy_triton = [k for k, ok in triton_health.items() if not ok]
    raw_tiers = ops["get_triton_kernel_tiers"]() or {}
    triton_tiers = {str(k): str(v) for k, v in raw_tiers.items()}

    w8_modules = [
        (name, mod)
        for name, mod in transformer.model.named_modules()
        if hasattr(mod, "is_nz") and hasattr(mod, "weight_scale")
    ]
    nz_count = sum(1 for _, mod in w8_modules if bool(getattr(mod, "is_nz", False)))
    total_w8 = len(w8_modules)
    return {
        "fia_mode": fia_mode,
        "fia_inner_precise": fia_inner_precise,
        "attn_benchmark_summary": attn_bench,
        "rope_backend_mode": rope_backend_mode,
        "gelu_quant_mode": gelu_quant_mode,
        "taehv_conv_format_mode": taehv_conv_format_mode,
        "w8a8_qmm_config": qmm_cfg,
        "triton_kernel_health": triton_health,
        "triton_kernel_tiers": triton_tiers,
        "triton_unhealthy_specializations": unhealthy_triton,
        "w8a8_nz_stats": {
            "total_w8a8_modules": total_w8,
            "nz_modules": nz_count,
            "nz_ratio": round(nz_count / total_w8, 4) if total_w8 > 0 else 0.0,
        },
    }


def _validate_strict_s3_telemetry(
    telemetry: dict[str, Any],
    *,
    device: torch.device,
    arm_label: str,
    mode: str = "bf16",
    expect_nz: bool = False,
) -> None:
    """Fail closed on live Ascend NPU if attention degraded, Triton fell back/empty, or W8A8 FRACTAL_NZ degraded to ND."""
    if not is_npu_device(device):
        return
    fia_mode = telemetry.get("fia_mode")
    fia_str = "" if fia_mode is None else str(fia_mode).strip().lower()
    if (not fia_str) or any(bad in fia_str for bad in ("sdpa", "eager", "fallback", "ref")):
        raise RuntimeError(
            f"FAIL-CLOSED (--strict-s3-ops) on arm={arm_label}: Attention degraded/inactive (fia_mode={fia_mode!r})"
        )
    triton_health = telemetry.get("triton_kernel_health") or {}
    if not triton_health:
        raise RuntimeError(
            f"FAIL-CLOSED (--strict-s3-ops) on arm={arm_label}: Triton kernel health telemetry is empty"
        )
    unhealthy = telemetry.get("triton_unhealthy_specializations") or []
    if unhealthy:
        raise RuntimeError(
            f"FAIL-CLOSED (--strict-s3-ops) on arm={arm_label}: Triton kernels fell back to eager: {unhealthy}"
        )
    if mode == "w8a8" and expect_nz:
        qmm_cfg = telemetry.get("w8a8_qmm_config") or {}
        if qmm_cfg.get("use_nz") is not True:
            raise RuntimeError(
                f"FAIL-CLOSED (--strict-s3-ops) on arm={arm_label}: W8A8 FRACTAL_NZ disabled/degraded "
                f"(w8a8_qmm_config={qmm_cfg!r})"
            )
        nz_stats = telemetry.get("w8a8_nz_stats") or {}
        total_w8 = int(nz_stats.get("total_w8a8_modules", 0))
        nz_modules = int(nz_stats.get("nz_modules", 0))
        if total_w8 <= 0 or nz_modules != total_w8:
            raise RuntimeError(
                f"FAIL-CLOSED (--strict-s3-ops) on arm={arm_label}: W8A8 FRACTAL_NZ incomplete "
                f"(w8a8_nz_stats={nz_stats!r})"
            )


def run_single_mode(
    args: argparse.Namespace,
    mode: str,
    device: torch.device,
    lowpoly_chunks: list[np.ndarray],
    *,
    arm_label: str | None = None,
    enable_graph_override: bool | None = None,
    record_teacher_trace: bool = False,
    teacher_trace: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any] | None]:
    label = arm_label or mode
    if enable_graph_override is not None:
        enable_graph = bool(enable_graph_override)
    else:
        enable_graph = (mode == "w8a8") if args.graph_policy == "w8a8_only" else (args.graph_policy == "always")
    enable_vae_graph = bool(enable_graph and args.enable_vae_graph and is_npu_device(device))
    use_stage_profile = not bool(getattr(args, "no_stage_profile", False))

    reset_peak_memory_stats(device)
    t_load0 = time.perf_counter()
    bundle = (
        _build_synthetic_bundle(device, mode, enable_graph=enable_graph, strict_s3=args.strict_s3_ops)
        if args.synthetic_model
        else _build_real_bundle(args, device, mode, enable_graph=enable_graph)
    )
    load_s = time.perf_counter() - t_load0

    transformer = bundle["transformer"]
    vae = bundle["vae"]
    prompt_embeds = bundle["prompt_embeds"]
    sink_latent = bundle["sink_latent"]
    frame_hw = bundle["frame_hw"]
    spatial_comp = bundle["spatial_compression"]

    # Pre-convert & pre-pin lowpoly frames BEFORE timing loop so CPU work & aclrtMallocHost never stall NPU!
    lowpoly_tensors = [frames_to_tensor([f for f in lp]) for lp in lowpoly_chunks]
    if pin_memory_if_npu(device):
        lowpoly_tensors = [t.pin_memory() for t in lowpoly_tensors]

    # Match `profile=use_stage_profile` between warmup and bench so VAE encoder_graph uses identical stream!
    warmup_info = warm_up_ascend_stream(
        transformer,
        vae,
        prompt_embeds,
        sink_latent,
        sink_mode="kv_only",
        sink_rope_mode="fixed",
        chunks=bundle["warmup_chunks"],
        profile=use_stage_profile,
        frame_hw=frame_hw,
        spatial_compression=spatial_comp,
        enable_vae_zero_aicpu_patch=True,
        enable_vae_graph=enable_vae_graph,
    )
    warmed_vae = warmup_info.pop("vae")
    taehv_audit = warmup_info.pop("taehv_audit")

    # Reuse the already-patched & graph-warmed VAE (zero double-wrapping or graph loss!)
    stream = AscendFastStream(
        transformer,
        warmed_vae,
        prompt_embeds,
        seed=args.seed,
        profile=use_stage_profile,
        sink_latent=sink_latent,
        sink_mode="kv_only",
        sink_rope_mode="fixed",
        frame_hw=frame_hw,
        spatial_compression=spatial_comp,
        enable_vae_zero_aicpu_patch=False,
        enable_vae_graph=False,
    )

    rendered_all: list[np.ndarray] = []
    recorded_latents: list[torch.Tensor] = []
    stage_totals: dict[str, list[float]] = {k: [] for k in ("encode", "denoise", "decode", "pack_copy", "clean_kv")}
    steady_frames = 0
    steady_wall_s = 0.0
    steady_start = int(bundle["steady_start_chunk"])
    if len(lowpoly_chunks) <= steady_start:
        if args.synthetic_model:
            steady_start = max(1, len(lowpoly_chunks) // 2)
        else:
            raise ValueError(
                f"--chunks={len(lowpoly_chunks)} must exceed steady_start_chunk={steady_start} "
                "so steady_fps measures strictly full-21-frame-window chunks."
            )

    try:
        if use_stage_profile:
            # Conservative serial profiling mode: per-chunk sync & exact event stage breakdown
            for idx, pix in enumerate(lowpoly_tensors):
                device_synchronize(device)
                t0 = time.perf_counter()
                out = stream.push(pix, frame_start=stream.frame)
                device_synchronize(device)
                dt = time.perf_counter() - t0
                assert out.pixels is not None
                rgb = tensor_to_uint8(out.pixels)
                rendered_all.append(rgb)
                if record_teacher_trace:
                    recorded_latents.append(out.latent.detach().cpu())
                if idx >= steady_start:
                    steady_frames += int(rgb.shape[0])
                    steady_wall_s += dt
                    for k, v in out.timings_ms.items():
                        if k in stage_totals:
                            stage_totals[k].append(float(v))
        else:
            # True async overlap mode: NO artificial device_synchronize between steady chunks,
            # NPU-side uint8 D2H (4x smaller DMA via on_rgb), pre-validated pinned inputs, and
            # dual-stream decode+encode overlap with clean_kv!
            for pix in lowpoly_tensors:
                if not stream._valid_pixels(pix):
                    raise ValueError("Benchmark input pixels out of [-1, 1] range")
            recorded_latents_dev: list[torch.Tensor] = []
            for idx in range(steady_start):
                rgb_box: list[torch.Tensor] = []
                out = stream.push(
                    lowpoly_tensors[idx],
                    frame_start=stream.frame,
                    on_rgb=rgb_box.append,
                    validate_inputs=False,
                )
                assert rgb_box
                rendered_all.append(rgb_box[0].numpy())
                if record_teacher_trace:
                    recorded_latents_dev.append(out.latent.detach().clone())

            device_synchronize(device)
            t_steady0 = time.perf_counter()
            steady_rgbs: list[torch.Tensor] = []
            for idx in range(steady_start, len(lowpoly_tensors)):
                out = stream.push(
                    lowpoly_tensors[idx],
                    frame_start=stream.frame,
                    on_rgb=steady_rgbs.append,
                    validate_inputs=False,
                )
                steady_frames += int(steady_rgbs[-1].shape[0])
                if record_teacher_trace:
                    recorded_latents_dev.append(out.latent.detach().clone())
            device_synchronize(device)
            steady_wall_s = time.perf_counter() - t_steady0
            for rgb_t in steady_rgbs:
                rendered_all.append(rgb_t.numpy())
            if record_teacher_trace:
                recorded_latents = [lat.cpu() for lat in recorded_latents_dev]

        aicpu_verdict: dict[str, Any] | None = None
        if args.profile_aicpu and (mode == "w8a8" or args.mode == "bf16"):
            aicpu_verdict = run_zero_aicpu_profiler_gate(
                stream,
                trace_dir=Path(args.out_dir) / f"profiler_{label}",
                steady_chunks=2,
            )
    finally:
        stream.close()

    # Optional Teacher-Forced Single-Chunk Quality Gate (shares BF16's exact KV trajectory!)
    teacher_forced_report: dict[str, Any] | None = None
    if teacher_trace is not None and mode == "w8a8":
        tf_stream = AscendFastStream(
            transformer,
            warmed_vae,
            prompt_embeds,
            seed=args.seed,
            profile=False,
            sink_latent=sink_latent,
            sink_mode="kv_only",
            sink_rope_mode="fixed",
            frame_hw=frame_hw,
            spatial_compression=spatial_comp,
            enable_vae_zero_aicpu_patch=False,
            enable_vae_graph=False,
        )
        all_lat_cos: list[float] = []
        all_psnr: list[float] = []
        all_ssim: list[float] = []
        all_pix_cos: list[float] = []
        steady_lat_cos: list[float] = []
        steady_psnr: list[float] = []
        steady_ssim: list[float] = []
        try:
            ref_latents: list[torch.Tensor] = teacher_trace["latents"]
            ref_rgbs: list[np.ndarray] = teacher_trace["rgbs"]
            for idx, pix in enumerate(lowpoly_tensors):
                out_tf = tf_stream.push(
                    pix,
                    frame_start=tf_stream.frame,
                    teacher_clean_latent=ref_latents[idx],
                )
                assert out_tf.pixels is not None
                cand_rgb = tensor_to_uint8(out_tf.pixels)
                lat_cos = float(
                    torch.nn.functional.cosine_similarity(
                        ref_latents[idx].float().flatten(),
                        out_tf.latent.detach().cpu().float().flatten(),
                        dim=0,
                    ).item()
                )
                p_stats = _compute_parity(ref_rgbs[idx], cand_rgb)
                all_lat_cos.append(lat_cos)
                all_psnr.append(p_stats["psnr_db"])
                all_ssim.append(p_stats["ssim"])
                all_pix_cos.append(p_stats["cosine_sim"])
                if idx >= steady_start:
                    steady_lat_cos.append(lat_cos)
                    steady_psnr.append(p_stats["psnr_db"])
                    steady_ssim.append(p_stats["ssim"])
        finally:
            tf_stream.close()
        teacher_forced_report = {
            "protocol": "single_chunk_teacher_forced (identical input + BF16 clean KV history per chunk; zero autoregressive divergence)",
            "num_chunks": len(all_lat_cos),
            "first_chunk_psnr_db": round(all_psnr[0], 3) if all_psnr else 0.0,
            "first_chunk_ssim": round(all_ssim[0], 5) if all_ssim else 0.0,
            "all_chunks": {
                "mean_latent_cosine": round(float(np.mean(all_lat_cos)), 6),
                "min_latent_cosine": round(float(np.min(all_lat_cos)), 6),
                "mean_pixel_psnr_db": round(float(np.mean(all_psnr)), 3),
                "min_pixel_psnr_db": round(float(np.min(all_psnr)), 3),
                "mean_pixel_ssim": round(float(np.mean(all_ssim)), 5),
                "mean_pixel_cosine": round(float(np.mean(all_pix_cos)), 6),
            },
            "steady_chunks": {
                "mean_latent_cosine": round(float(np.mean(steady_lat_cos)), 6) if steady_lat_cos else 0.0,
                "min_latent_cosine": round(float(np.min(steady_lat_cos)), 6) if steady_lat_cos else 0.0,
                "mean_pixel_psnr_db": round(float(np.mean(steady_psnr)), 3) if steady_psnr else 0.0,
                "min_pixel_psnr_db": round(float(np.min(steady_psnr)), 3) if steady_psnr else 0.0,
                "mean_pixel_ssim": round(float(np.mean(steady_ssim)), 5) if steady_ssim else 0.0,
            },
        }

    telemetry = _collect_s3_runtime_telemetry(transformer)
    if args.strict_s3_ops:
        _validate_strict_s3_telemetry(
            telemetry,
            device=device,
            arm_label=label,
            mode=mode,
            expect_nz=(mode == "w8a8"),
        )

    peak_mb = max_memory_allocated_mb(device)
    rendered_vid = np.concatenate(rendered_all, axis=0)
    steady_fps = steady_frames / max(steady_wall_s, 1e-9)
    stage_means = {k: (float(np.mean(v)) if v else 0.0) for k, v in stage_totals.items()}
    result = {
        "arm": label,
        "mode": mode,
        "device": str(device),
        "enable_graph": enable_graph,
        "enable_vae_graph": enable_vae_graph,
        "timing_protocol": (
            "serial_stage_profile_conservative (profile=True; per-chunk sync for stage breakdown)"
            if use_stage_profile
            else "async_side_stream_wall (profile=False; zero inter-chunk sync; true side-stream overlap)"
        ),
        "load_seconds": round(load_s, 3),
        "warmup": warmup_info,
        "quant_summary": transformer.quant_summary,
        "s3_runtime_telemetry": telemetry,
        "conv3d_patched_count": transformer.conv3d_patched_count,
        "taehv_audit": taehv_audit,
        "total_chunks": len(lowpoly_chunks),
        "total_frames": int(rendered_vid.shape[0]),
        "steady_start_chunk": steady_start,
        "steady_frames": steady_frames,
        "steady_wall_seconds": round(steady_wall_s, 4),
        "steady_fps": round(steady_fps, 2),
        "steady_ms_per_chunk": round((steady_wall_s / max(1, len(lowpoly_chunks) - steady_start)) * 1000.0, 2),
        "stage_mean_ms": {k: round(v, 3) for k, v in stage_means.items()},
        "peak_hbm_mb": round(peak_mb, 1),
        "zero_aicpu_gate": aicpu_verdict,
        "teacher_forced_parity": teacher_forced_report,
    }

    saved_trace = {"latents": recorded_latents, "rgbs": rendered_all} if record_teacher_trace else None

    device_synchronize(device)
    if hasattr(transformer, "graphs"):
        transformer.graphs.clear()
    if hasattr(warmed_vae, "reset_graphs"):
        warmed_vae.reset_graphs()
    elif hasattr(warmed_vae, "clear_graphs"):
        warmed_vae.clear_graphs()
    del stream, transformer, warmed_vae, vae, bundle, prompt_embeds, sink_latent
    gc.collect()
    device_synchronize(device)
    empty_cache(device)
    return result, rendered_vid, saved_trace


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ascend 910C Matrix-Game 4.0 BF16 vs W8A8+NPUGraph Benchmark")
    parser.add_argument("--mode", choices=("bf16", "w8a8", "both", "ablation3"), default="both")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scene", default="castle")
    parser.add_argument("--prompt", default=None, help="Optional explicit prompt override")
    parser.add_argument("--resources", type=Path, default=Path("resources"))
    parser.add_argument("--upstream-mg4-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/mg4_910c_bench"))
    parser.add_argument("--chunks", type=int, default=35)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--graph-policy", choices=("w8a8_only", "always", "never"), default="w8a8_only")
    parser.add_argument("--enable-vae-graph", action="store_true")
    parser.add_argument("--no-stage-profile", action="store_true", help="Disable per-stage event profiling to measure full async side-stream wall FPS")
    parser.add_argument("--profile-aicpu", action="store_true")
    parser.add_argument("--export-mp4", action="store_true")
    parser.add_argument("--synthetic-model", action="store_true")
    parser.add_argument("--strict-s3-ops", action="store_true")
    args = parser.parse_args(argv)

    set_npu_deterministic_compile_flags()
    device = resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    frame_h, frame_w = (64, 96) if args.synthetic_model else (DEFAULT_HEIGHT, DEFAULT_WIDTH)
    src = SyntheticLowPolyGame(fps=40, scene=args.scene, total_chunks=args.chunks, width=frame_w, height=frame_h)
    cancel = threading.Event()
    lowpoly_chunks: list[np.ndarray] = []
    while True:
        item = src.next(cancel)
        if item is None:
            break
        lowpoly_chunks.append(item[0])
    src.close()
    lowpoly_vid = np.concatenate(lowpoly_chunks, axis=0)

    if args.mode == "ablation3":
        arm_specs: list[tuple[str, str, bool | None]] = [
            ("bf16_eager", "bf16", False),
            ("bf16_graph", "bf16", True),
            ("w8a8_graph", "w8a8", True),
        ]
    elif args.mode == "both":
        arm_specs = [("bf16", "bf16", None), ("w8a8", "w8a8", None)]
    else:
        arm_specs = [(args.mode, args.mode, None)]

    reports: dict[str, dict[str, Any]] = {}
    videos: dict[str, np.ndarray] = {}
    bf16_teacher_trace: dict[str, Any] | None = None
    has_w8a8_arm = any(m == "w8a8" for _, m, _ in arm_specs)
    for arm_label, mode_name, graph_ov in arm_specs:
        want_record_teacher = (
            has_w8a8_arm
            and mode_name == "bf16"
            and (arm_label in ("bf16_graph", "bf16") or bf16_teacher_trace is None)
        )
        rep, vid, saved_trace = run_single_mode(
            args,
            mode_name,
            device,
            lowpoly_chunks,
            arm_label=arm_label,
            enable_graph_override=graph_ov,
            record_teacher_trace=want_record_teacher,
            teacher_trace=(bf16_teacher_trace if mode_name == "w8a8" else None),
        )
        if saved_trace is not None:
            bf16_teacher_trace = saved_trace
        reports[arm_label] = rep
        videos[arm_label] = vid
        tf_note = ""
        if rep.get("teacher_forced_parity"):
            tf = rep["teacher_forced_parity"]["all_chunks"]
            tf_note = (
                f" tf_psnr={tf['mean_pixel_psnr_db']:.2f}dB"
                f" tf_ssim={tf['mean_pixel_ssim']:.4f}"
                f" tf_lat_cos={tf['mean_latent_cosine']:.5f}"
            )
        print(
            f"[BENCH:{arm_label.upper()}] steady_fps={rep['steady_fps']:.2f} "
            f"chunk_ms={rep['steady_ms_per_chunk']:.2f} peak_hbm={rep['peak_hbm_mb']:.1f}MB "
            f"attn={rep['s3_runtime_telemetry']['fia_mode']} "
            f"fia_ip={rep['s3_runtime_telemetry']['fia_inner_precise']} "
            f"rope={rep['s3_runtime_telemetry']['rope_backend_mode']} "
            f"gelu={rep['s3_runtime_telemetry']['gelu_quant_mode']}{tf_note}",
            flush=True,
        )

    parity = None
    teacher_forced_parity = None
    speedup = None
    bf_key = "bf16_graph" if "bf16_graph" in videos else ("bf16" if "bf16" in videos else ("bf16_eager" if "bf16_eager" in videos else None))
    w8_key = "w8a8_graph" if "w8a8_graph" in videos else ("w8a8" if "w8a8" in videos else None)
    if bf_key is not None and w8_key is not None:
        parity = _compute_parity(videos[bf_key], videos[w8_key])
        parity["protocol"] = "free_autoregressive_rollout (multi-chunk diffusion trajectories naturally diverge over 35 chunks)"
        teacher_forced_parity = reports[w8_key].get("teacher_forced_parity")
        bf_fps = reports[bf_key]["steady_fps"]
        w8_fps = reports[w8_key]["steady_fps"]
        speedup = round(w8_fps / max(bf_fps, 1e-6), 3)

    mp4_path_str = None
    mp4_sha256 = None
    if args.export_mp4:
        panels = [("Low-Poly Input (Game)", lowpoly_vid, (148, 163, 184))]
        if bf_key is not None:
            panels.append((f"910C {bf_key.upper()} ({reports[bf_key]['steady_fps']:.1f} FPS)", videos[bf_key], (59, 130, 246)))
        if w8_key is not None:
            panels.append((f"910C {w8_key.upper()} ({reports[w8_key]['steady_fps']:.1f} FPS)", videos[w8_key], (16, 185, 129)))
        out_mp4 = compose_side_by_side_mp4(panels, args.out_dir / "matrix_game4_910c_comparison.mp4", fps=40.0)
        mp4_path_str = str(out_mp4)
        mp4_sha256 = hashlib.sha256(out_mp4.read_bytes()).hexdigest()

    summary = {
        "schema_version": "mg4.ascend910c.bench.v1",
        "device": str(device),
        "synthetic_model": bool(args.synthetic_model),
        "s3_ops_bound": get_ops_backend_status(),
        "a100_reference_fps": 38.5,
        "target_910c_fps": 50.0,
        "runs": reports,
        "w8a8_vs_bf16_speedup": speedup,
        "w8a8_vs_bf16_parity": parity,
        "w8a8_vs_bf16_teacher_forced_parity": teacher_forced_parity,
        "comparison_mp4": mp4_path_str,
        "comparison_mp4_sha256": mp4_sha256,
    }
    report_path = args.out_dir / "bench_910c_report.json"
    report_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"REPORT_WRITTEN={report_path}", flush=True)

    # Fail closed if 0-AI_CPU profiling was requested and failed
    for m, rep in reports.items():
        gate = rep.get("zero_aicpu_gate")
        if gate is not None and not gate.get("passed", False):
            print(f"FAIL-CLOSED: 0-AI_CPU gate failed for mode={m}: {gate}", file=sys.stderr)
            sys.exit(2)


if __name__ == "__main__":
    main()
