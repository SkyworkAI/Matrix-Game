"""Run on CUDA or with TRITON_INTERPRET=1 on CPU."""
import importlib.util
import os
import unittest
from pathlib import Path

import torch


class TestInt8Quantize(unittest.TestCase):
    def test_round_half_away_from_zero(self):
        device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
        if device == "cuda" and not torch.cuda.is_available():
            self.skipTest("requires CUDA or TRITON_INTERPRET=1")

        # Load just the kernels, without importing the video model.
        path = Path(__file__).resolve().parents[1] / "wan" / "triton_kernels.py"
        spec = importlib.util.spec_from_file_location("triton_kernels", path)
        kernels = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kernels)

        row = torch.tensor([-127, -1.6, -0.5, -0.4, 0, 0.4, 0.5, 1.6, 127], device=device)
        x = torch.stack([row, row * 2, torch.zeros_like(row)])
        quantized, scales = kernels.int8_quantize_triton(x)

        expected = torch.tensor([-127, -2, -1, 0, 0, 0, 1, 2, 127], dtype=torch.int8, device=device)
        torch.testing.assert_close(quantized[:2], expected.repeat(2, 1))
        torch.testing.assert_close(quantized[2], torch.zeros_like(expected))
        torch.testing.assert_close(scales, torch.tensor([1.0, 2.0, 0.0], device=device))
