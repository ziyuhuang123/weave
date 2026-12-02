"""WEAVE_REG_PULL_BYTES must divide the dispatched token row (mega_moe.hpp:737).

Regression: the L0 rule picked 2048 B for every model on B300, so Qwen3.5-122B (H=3072, FP8 rows
of 3072 B) failed to compile in every variant."""
import importlib.util
import pathlib
import sys
import types
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
MEGA = REPO / "deep_gemm" / "mega"


def _load(name):
    # load by file path under a stub package, so the deep_gemm package __init__ (torch, _C) is not run
    pkg = "_weave_shape_legality_tests"
    if pkg not in sys.modules:
        p = types.ModuleType(pkg)
        p.__path__ = [str(MEGA)]
        p.__package__ = pkg
        sys.modules[pkg] = p
    full = f"{pkg}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, MEGA / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    setattr(sys.modules[pkg], name, mod)
    return mod


cm = _load("costmodel")
at = _load("autotune")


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


if __name__ == "__main__":
    unittest.main()
