"""CPU contract guard for BaseSymmBuffer.stage_inputs dispatch.

Verifies the single fused CUDA pre-dispatch path (`mega_moe_pre_dispatch`) is used
for SM10x BF16 activations (fp4xfp4 incl. float input_scale_quant, and fp8xfp4),
while pre-quantized inputs, tensor input_scale_quant, BF16 buffers, and non-SM100
backends stay on the elementwise path.
"""
import types
import unittest
from unittest import mock

import torch

from weave_moe import ops


def _buffer(precision_mode, backend="sm100", hidden=512, topk=2, cap=64):
    inner = types.SimpleNamespace(
        x=torch.zeros((cap, hidden // 2 if precision_mode == "fp4xfp4" else hidden), dtype=torch.uint8),
        x_sf=torch.zeros((cap, hidden // 64 if precision_mode == "fp4xfp4" else hidden // 128), dtype=torch.int32),
        topk_idx=torch.zeros((cap, topk), dtype=torch.int64),
        topk_weights=torch.zeros((cap, topk), dtype=torch.float32),
        num_max_tokens_per_rank=cap,
        mma_type=precision_mode,
    )
    return ops.BaseSymmBuffer(inner, backend, precision_mode)


class StageInputsDispatch(unittest.TestCase):
    def _run(self, buf, x, **kw):
        ti = torch.zeros((x.shape[0], 2), dtype=torch.int64)
        tw = torch.ones((x.shape[0], 2), dtype=torch.float32)
        with mock.patch.object(ops, "mega_moe_pre_dispatch", return_value=x.shape[0]) as fused:
            buf.stage_inputs(x, ti, tw, **kw)
        return fused

    def test_bf16_sm100_uses_fused(self):
        for prec in ("fp4xfp4", "fp8xfp4"):
            buf = _buffer(prec)
            fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16))
            self.assertEqual(fused.call_count, 1, prec)
            self.assertEqual(fused.call_args.kwargs["mma_type"], prec)
            self.assertEqual(fused.call_args.kwargs["inv_global_scale"], 1.0)

    def test_routed_scaling_only_folds_for_fp8(self):
        buf = _buffer("fp8xfp4")
        fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16), routed_scaling_factor=2.5)
        self.assertEqual(fused.call_args.kwargs["weight_scale"], 2.5)
        buf = _buffer("fp4xfp4")
        fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16), routed_scaling_factor=2.5)
        self.assertEqual(fused.call_args.kwargs["weight_scale"], 1.0)
        buf_v2 = _buffer("fp4xfp4")
        buf_v2.kernel_base = "v2"
        fused_v2 = self._run(buf_v2, torch.randn((8, 512), dtype=torch.bfloat16), routed_scaling_factor=2.5)
        self.assertEqual(fused_v2.call_args.kwargs["weight_scale"], 2.5)

    def test_nvfp4_scalar_input_scale_uses_fused_inv_global_scale(self):
        buf = _buffer("fp4xfp4")
        fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16), input_scale_quant=0.5)
        self.assertEqual(fused.call_count, 1)
        self.assertEqual(fused.call_args.kwargs["inv_global_scale"], 0.5)

    def test_nvfp4_tensor_input_scale_keeps_elementwise(self):
        buf = _buffer("fp4xfp4")
        fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16),
                          input_scale_quant=torch.tensor(0.5, dtype=torch.float32))
        self.assertEqual(fused.call_count, 0)

    def test_prequantized_input_keeps_elementwise(self):
        buf = _buffer("fp4xfp4")
        x = torch.zeros((8, 256), dtype=torch.uint8)
        fused = self._run(buf, x, x_scale=torch.ones((8, 8), dtype=torch.int32))
        self.assertEqual(fused.call_count, 0)

    def test_bf16_buffer_keeps_elementwise(self):
        buf = _buffer("bf16")
        fused = self._run(buf, torch.randn((8, 512), dtype=torch.bfloat16))
        self.assertEqual(fused.call_count, 0)

    def test_idle_rank_still_bumps_version(self):
        buf = _buffer("fp4xfp4")
        v0 = buf.topk_idx._version
        x = torch.randn((0, 512), dtype=torch.bfloat16)
        ti = torch.zeros((0, 2), dtype=torch.int64)
        tw = torch.ones((0, 2), dtype=torch.float32)
        with mock.patch.object(ops, "mega_moe_pre_dispatch") as fused:
            self.assertEqual(buf.stage_inputs(x, ti, tw), 0)
        self.assertEqual(fused.call_count, 0)
        self.assertGreater(buf.topk_idx._version, v0)


if __name__ == "__main__":
    unittest.main()
