#!/usr/bin/env python3
# Copyright 2026 KernelForge / Matrix-Game 4.0 Ascend Contributors
# SPDX-License-Identifier: Apache-2.0
"""Mode 2 Server CLI: Run Matrix-Game 4.0 neural renderer on Ascend 910C for remote Mac client."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmarks.bench_910c_matrix_game4 import _build_real_bundle, _build_synthetic_bundle
from mg4_ascend.ipc.remote_bridge import (
    RemoteGameBridge,
    make_ascend_stream_renderer,
    run_remote_neural_server,
)
from mg4_ascend.models.device import resolve_device, set_npu_deterministic_compile_flags
from mg4_ascend.pipeline.ascend_stream import AscendFastStream, warm_up_ascend_stream


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18800)
    parser.add_argument("--transport", choices=("tcp", "ws"), default="tcp")
    parser.add_argument("--allow-remote-bind", action="store_true")
    parser.add_argument("--return-codec", choices=("jpeg", "rgb24", "rgba"), default="jpeg")
    parser.add_argument("--return-jpeg-quality", type=int, default=85)
    parser.add_argument("--mode", choices=("bf16", "w8a8"), default="w8a8")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scene", default="castle")
    parser.add_argument("--resources", type=Path, default=Path("resources"))
    parser.add_argument("--upstream-mg4-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--synthetic-model", action="store_true")
    parser.add_argument("--strict-s3-ops", action="store_true")
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--stage-profile", action="store_true", help="Enable per-stage event timing (disables async side-stream overlap)")
    args = parser.parse_args(argv)

    set_npu_deterministic_compile_flags()
    device = resolve_device(args.device)
    enable_graph = not args.no_graph
    use_stage_profile = bool(args.stage_profile)
    bundle = (
        _build_synthetic_bundle(device, args.mode, enable_graph=enable_graph, strict_s3=args.strict_s3_ops)
        if args.synthetic_model
        else _build_real_bundle(args, device, args.mode, enable_graph=enable_graph)
    )
    warm_info = warm_up_ascend_stream(
        bundle["transformer"],
        bundle["vae"],
        bundle["prompt_embeds"],
        bundle["sink_latent"],
        chunks=bundle["warmup_chunks"],
        profile=use_stage_profile,
        frame_hw=bundle["frame_hw"],
        spatial_compression=bundle["spatial_compression"],
        enable_vae_zero_aicpu_patch=True,
        enable_vae_graph=enable_graph and device.type == "npu",
    )
    stream = AscendFastStream(
        bundle["transformer"],
        warm_info["vae"],
        bundle["prompt_embeds"],
        seed=args.seed,
        profile=use_stage_profile,
        sink_latent=bundle["sink_latent"],
        frame_hw=bundle["frame_hw"],
        spatial_compression=bundle["spatial_compression"],
        enable_vae_zero_aicpu_patch=False,
        enable_vae_graph=False,
    )
    bridge = RemoteGameBridge(
        host=args.host,
        port=args.port,
        transport=args.transport,
        allow_remote_bind=args.allow_remote_bind,
        return_codec=args.return_codec,
        return_jpeg_quality=args.return_jpeg_quality,
    )
    print(
        f"[MG4-910C-SERVER] Listening on {args.transport}://{args.host}:{bridge.bound_port} "
        f"(mode={args.mode}, device={device}, codec={args.return_codec}). Waiting for Mac client...",
        flush=True,
    )
    try:
        bridge.accept()
        summary = run_remote_neural_server(bridge, make_ascend_stream_renderer(stream))
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        bridge.close()
        stream.close()


if __name__ == "__main__":
    main()
