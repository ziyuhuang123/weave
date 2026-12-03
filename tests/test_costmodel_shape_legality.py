"""WEAVE_REG_PULL_BYTES must divide the dispatched token row (mega_moe.hpp:737).

Regression: the L0 rule picked 2048 B for every model on B300, so Qwen3.5-122B (H=3072, FP8 rows
of 3072 B) failed to compile in every variant."""
import pathlib
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

from weave_test_doubles import load_mega  # noqa: E402

_M = load_mega()
cm = _M["costmodel"]
cc = _M["costmodel_calibrate"]
at = _M["config"]
fp = _M["fingerprint"]
prec = _M["precision"]


class RegPullShapeLegality(unittest.TestCase):
    def setUp(self):
        self.hwp = cm.load_hw_profile(REPO / "tests" / "fixtures" / "hw_b300_ep4.json")

    def test_row_bytes(self):
        self.assertEqual(at.act_row_bytes(3072, "fp8xfp4"), 3072)
        self.assertEqual(at.act_row_bytes(3072, "bf16xbf16"), 6144)
        self.assertEqual(at.act_row_bytes(3072, "fp4xfp4"), 1536)

    def test_pull_chunk_divides_row_for_all_paper_models(self):
        for hidden in (2048, 3072, 4096, 6144, 8192):
            row = at.act_row_bytes(hidden, "fp8xfp4")
            q = self.hwp.reg_pull_bytes(4, row_bytes=row)
            self.assertTrue(q == 0 or row % q == 0, (hidden, q))
            env = self.hwp.hardware_env(dispatch_warps=4, ep=4, row_bytes=row)
            rp = int(env.get("WEAVE_REG_PULL_BYTES", "0"))
            self.assertTrue(rp == 0 or row % rp == 0, (hidden, env))
            self.assertIsNone(at.static_legal(env, "blackwell", ep=4, row_bytes=row), (hidden, env))

    def test_unrestricted_call_unchanged(self):
        # without a row size the rule is the measured one, as before
        self.assertEqual(self.hwp.reg_pull_bytes(4), self.hwp.reg_pull_bytes(4, row_bytes=0))

    def test_static_legal_rejects_non_dividing_chunk(self):
        env = {"WEAVE_REG_PULL_BYTES": "2048"}
        self.assertIsNotNone(at.static_legal(env, "blackwell", ep=4, row_bytes=3072))
        self.assertIsNone(at.static_legal(env, "blackwell", ep=4, row_bytes=4096))
        self.assertIsNone(at.static_legal(env, "blackwell", ep=4))


    def test_insufficient_bandwidth_chunk_falls_back_to_smem(self):
        # For H=3072 (fp8xfp4 row=3072B), 2048 does not divide 3072 and 1024 fails to meet B_in -> return 0
        self.assertEqual(self.hwp.reg_pull_bytes(4, row_bytes=3072), 0)
        env = self.hwp.hardware_env(dispatch_warps=4, ep=4, row_bytes=3072)
        self.assertNotIn("WEAVE_REG_PULL_BYTES", env)


class TwelveModelRegistryAndPrecisionGating(unittest.TestCase):
    def setUp(self):
        self.hwp_b300 = cm.load_hw_profile(REPO / "tests" / "fixtures" / "hw_b300_ep4.json")
        self.hw_b300 = fp.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2 ** 20, 4)
        self.hw_h20 = fp.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 232448, 52428800, 8)
        self.hw_mi308 = fp.HardwareFingerprint(9, 4, "AMD Instinct MI308X", 80, 65536, 4 * 2 ** 20, 8, "gfx942")

    def test_twelve_model_catalog_and_aliases(self):
        self.assertEqual(len(fp.PAPER_MODELS), 6)
        self.assertEqual(len(fp.OSS_MODELS), 6)
        self.assertEqual(len(fp.ALL_CALIBRATION_MODELS), 12)
        cat = fp.model_catalog()
        self.assertEqual(set(cat.keys()), set(fp.ALL_CALIBRATION_MODELS))
        expected_oss = {
            "qwen3-235b": (128, 8, 4096, 1536),
            "qwen3-30b-a3b": (128, 8, 2048, 768),
            "qwen2-57b": (64, 8, 3584, 2560),
            "deepseek-v3": (256, 8, 7168, 2048),
            "glm-4.5": (160, 8, 5120, 1536),
            "minimax-m2": (256, 8, 3072, 1536),
        }
        for name, dims in expected_oss.items():
            self.assertEqual(fp.resolve_model_preset(name), dims)
            self.assertEqual(cat[name]["group"], "oss")
        # Aliases and raw E_K_H_I tuple parsing
        self.assertEqual(fp.resolve_model_preset("qwen3-235b-a22b"), (128, 8, 4096, 1536))
        self.assertEqual(fp.resolve_model_preset("deepseek-v3-671b"), (256, 8, 7168, 2048))
        self.assertEqual(fp.resolve_model_preset("glm4.5"), (160, 8, 5120, 1536))
        self.assertEqual(fp.resolve_model_preset("E128_K8_H4096_I1536"), (128, 8, 4096, 1536))

    def test_exact_precision_gating_across_all_12_models_and_3_families(self):
        for name in fp.ALL_CALIBRATION_MODELS:
            E, K, H, I = fp.resolve_model_preset(name)
            # Blackwell EP4 & EP8
            for ep in (4, 8):
                sup_bw = prec.supported_precisions_for_shape(E, K, H, I, "blackwell", ep)
                if name == "qwen3-30b-a3b":
                    self.assertEqual(sup_bw, ("fp8xfp4", "bf16"), (name, ep, sup_bw))
                    why = prec.check_shape_precision_supported(E, K, H, I, "fp4xfp4", "blackwell", ep)
                    self.assertIsNotNone(why)
                    self.assertIn("512", why)
                else:
                    self.assertEqual(sup_bw, ("fp8xfp4", "fp4xfp4", "bf16"), (name, ep, sup_bw))
                self.assertIsNotNone(prec.check_shape_precision_supported(E, K, H, I, "fp8xfp8", "blackwell", ep))
            # Hopper EP8
            self.assertEqual(prec.supported_precisions_for_shape(E, K, H, I, "hopper", 8), ("fp8xfp8",), name)
            for bad in ("fp8xfp4", "fp4xfp4", "bf16"):
                self.assertIsNotNone(prec.check_shape_precision_supported(E, K, H, I, bad, "hopper", 8))
            # CDNA3 EP8
            self.assertEqual(prec.supported_precisions_for_shape(E, K, H, I, "cdna3", 8), ("fp8xfp8",), name)
            self.assertIsNotNone(prec.check_shape_precision_supported(E, K, H, I, "fp8xfp8", "cdna3", 4))
            self.assertEqual(prec.amd_ep8_prebuilt_supported(E, K, H, I), name in fp.PAPER_MODELS)

        # Edge rejections: H not divisible by 512 on fp8xfp4, E%ep!=0, K>12 on CDNA3, H>8192 on Hopper
        self.assertIsNotNone(prec.check_shape_precision_supported(128, 8, 256, 512, "fp8xfp4", "blackwell", 4))
        self.assertIsNone(prec.check_shape_precision_supported(128, 8, 256, 512, "bf16", "blackwell", 4))
        self.assertIsNotNone(prec.check_shape_precision_supported(100, 8, 4096, 1536, "fp8xfp4", "blackwell", 8))
        self.assertIsNotNone(prec.check_shape_precision_supported(128, 16, 4096, 1024, "fp8xfp8", "cdna3", 8))
        self.assertIsNotNone(prec.check_shape_precision_supported(128, 8, 8448, 1024, "fp8xfp8", "hopper", 8))

    def test_all_12_models_produce_legal_variants_and_synthetic_designs(self):
        targets = (
            ("blackwell", self.hw_b300, self.hwp_b300, 4),
            ("hopper", self.hw_h20, None, 8),
            ("cdna3", self.hw_mi308, None, 8),
        )
        for name in fp.ALL_CALIBRATION_MODELS:
            E, K, H, I = fp.resolve_model_preset(name)
            for fam, hw, hwp, ep in targets:
                for mma in prec.supported_precisions_for_shape(E, K, H, I, fam, ep):
                    row_b = at.act_row_bytes(H, mma)
                    vs = cc.variants_roofline(fam, hw=hw, hwp=hwp, ep=ep, row_bytes=row_b,
                                              mma_type=mma, model_dims=(E, K, H, I))
                    self.assertTrue(vs, (name, fam, mma))
                    for v in vs:
                        why = at.static_legal(v.env, fam, ep=ep, row_bytes=row_b, mma_type=mma)
                        self.assertIsNone(why, (name, fam, mma, v.name, why))
                    pts = cc.design_roofline(E, K, ep, 8192, mma_type=mma, family=fam)
                    self.assertTrue(any(p["kind"] == "k_hot" for p in pts), (name, fam, mma))
                    self.assertFalse(any(p["kind"] == "natural" for p in pts), (name, fam, mma))
                    # Smoke-check every k_hot point builds distinct-K routing cleanly
                    for p in pts:
                        if p["kind"] == "k_hot":
                            tk, s, _, _ = cc.build_calibration_topk(p, E, K, ep)
                            self.assertEqual(len(tk), s)
                            self.assertEqual(len(set(tk[0])), K)


if __name__ == "__main__":
    unittest.main()
