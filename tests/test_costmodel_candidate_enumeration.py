"""Candidate enumeration, synthetic spread calibration points, L0 dispatch_cap, and H20 h16 tests."""
from __future__ import annotations

import collections
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from weave_test_doubles import load_mega  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
M = load_mega()
cm = M["costmodel"]
cfgmod = M["config"]
cc = M["costmodel_calibrate"]
fp = M["fingerprint"]
prec = M["precision"]

NVFP4_BLOCK_M = (16, 32, 64, 96, 128, 192)


class CandidateEnumerationTests(unittest.TestCase):
    def setUp(self):
        self.hwp = cm.load_hw_profile(REPO / "weave_moe" / "mega" / "profiles" / "hw__sm103_nvidia_b300_148sm_ep4.json")

    def test_nvfp4_ladder_and_static_legal(self):
        for name, g1, g2 in cc.BLACKWELL_NVFP4_TUPLES:
            self.assertIn(cm.tuple_block_m(g1), NVFP4_BLOCK_M, name)
            self.assertIn(cm.tuple_block_m(g2 or g1), NVFP4_BLOCK_M, name)
        for bm in (80, 240, 256):
            env = {"WEAVE_GEMM1_CONFIG": f"{bm}:32", "WEAVE_GEMM2_CONFIG": f"{bm}:32"}
            self.assertIsNotNone(cfgmod.static_legal(env, "blackwell", mma_type="fp4xfp4"), bm)
        env_dw8 = {"WEAVE_GEMM1_CONFIG": "128:32", "WEAVE_GEMM2_CONFIG": "128:32",
                   "WEAVE_DISPATCH_WARPS": "8"}
        self.assertIsNotNone(cfgmod.static_legal(env_dw8, "blackwell", mma_type="fp4xfp4"))

    def test_all_oss_models_enumerate_legal_candidates_for_supported_precisions(self):
        for name in fp.OSS_MODELS:
            E, K, H, I = fp.MODEL_PRESETS[name]
            for mma in prec.supported_precisions_for_shape(E, K, H, I, "blackwell", 4):
                row = cfgmod.act_row_bytes(H, mma)
                vs = cc.variants_roofline("blackwell", hwp=self.hwp, ep=4, row_bytes=row,
                                          mma_type=mma, model_dims=(E, K, H, I))
                legal = [v for v in vs if cfgmod.static_legal(v.env, "blackwell", ep=4,
                                                              row_bytes=row, mma_type=mma) is None]
                self.assertTrue(legal, f"{name} {mma}: zero legal candidates")

    def test_hardware_env_dispatch_cap_false_omits_dispatch_sms(self):
        env_on = self.hwp.hardware_env(ep=4, row_bytes=4096, mma_type="fp4xfp4", dispatch_cap=True)
        env_off = self.hwp.hardware_env(ep=4, row_bytes=4096, mma_type="fp4xfp4", dispatch_cap=False)
        self.assertNotIn("WEAVE_REG_PULL_BYTES", env_on)
        self.assertNotIn("WEAVE_REG_PULL_BYTES", env_off)
        self.assertNotIn("WEAVE_DISPATCH_ACTIVE_SMS", env_off)

    def test_hopper_candidates_include_bm16_h16(self):
        vs = cc.variants_roofline("hopper", ep=8, row_bytes=4096)
        h16 = [v for v in vs if v.name == "h16"]
        self.assertEqual(len(h16), 1)
        self.assertEqual(h16[0].block_m, 16)
        self.assertEqual(h16[0].bm2(), 16)
        self.assertIsNone(cfgmod.static_legal(h16[0].env, "hopper", ep=8, row_bytes=4096))


class SpreadCalibrationPointsTests(unittest.TestCase):
    E, K, WORLD, A, R = 128, 8, 4, 32, 128

    def test_spread_keeps_totals_and_adds_tail_blocks(self):
        base, s0 = cm.grid_topk(self.E, self.K, self.WORLD, self.A, self.R)
        spread, s1 = cm.grid_topk_spread(self.E, self.K, self.WORLD, self.A, self.R, 12)
        self.assertEqual(s0, s1)
        self.assertTrue(all(len(set(row)) == self.K for row in spread))
        counts = collections.Counter(e for row in spread for e in row)
        self.assertEqual(set(counts.values()), {116, 140})
        self.assertEqual(len(counts), self.A * self.WORLD)
        bms = (128, 192)
        kt_base = max(f["k_tiles"][128] for f in cm.features_from_topk(base, self.E, self.WORLD, bms))
        kt_spread = max(f["k_tiles"][128] for f in cm.features_from_topk(spread, self.E, self.WORLD, bms))
        self.assertEqual(kt_base, 32)
        self.assertEqual(kt_spread, 48)
        self.assertEqual(sum(counts.values()), self.A * self.WORLD * self.R)

    def test_roofline_design_includes_spread_points_and_builds_cleanly(self):
        pts = cc.design_roofline(self.E, self.K, self.WORLD, 16384)
        spread = [p for p in pts if p["kind"] == "spread"]
        self.assertEqual([p["r"] for p in spread], [64, 96, 128, 192])
        for p in spread:
            self.assertEqual(p["spread"], int(math.ceil(math.sqrt(p["r"]))))
            topk, s, tag, _ = cc.build_calibration_topk(p, self.E, self.K, self.WORLD)
            self.assertEqual(s % self.WORLD, 0)
            self.assertTrue(tag.startswith("spread_"), tag)
            self.assertTrue(all(len(set(row)) == self.K for row in topk))


if __name__ == "__main__":
    unittest.main()
