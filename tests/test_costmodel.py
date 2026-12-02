import importlib.util
import os
import random
import sys
import tempfile
import types
import unittest
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
MEGA = REPO / "deep_gemm" / "mega"


def _load_modules():
    package_name = "_weave_costmodel_tests"
    package = types.ModuleType(package_name)
    package.__path__ = [str(MEGA)]
    package.__package__ = package_name
    sys.modules[package_name] = package
    modules = []
    for name in ("costmodel", "autotune", "hwprobe", "costmodel_calibrate"):
        fullname = f"{package_name}.{name}"
        spec = importlib.util.spec_from_file_location(fullname, MEGA / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[fullname] = module
        spec.loader.exec_module(module)
        setattr(package, name, module)
        modules.append(module)
    return modules


cm, at, hp, cc = _load_modules()
MK = (8, 2, 64, 32, 0, "fp8xfp4")
HW = at.HardwareFingerprint(10, 3, "NVIDIA SM103", 148, 233472, 126 * 2**20, 4)


@contextmanager
def clean_weave_env(**values):
    saved = {k: v for k, v in os.environ.items() if k.startswith("WEAVE_")}
    for key in saved:
        os.environ.pop(key, None)
    os.environ.update(values)
    try:
        yield
    finally:
        for key in [k for k in os.environ if k.startswith("WEAVE_")]:
            os.environ.pop(key, None)
        os.environ.update(saved)


def variants():
    return [
        cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128", "WEAVE_GEMM2_CONFIG": "64:16:128"},
                   64, t0_us=4.0, tau_us=10.0, gamma_us=0.05),
        cm.Variant("bm96", {"WEAVE_GEMM1_CONFIG": "96:16", "WEAVE_GEMM2_CONFIG": "96:8"},
                   96, t0_us=4.0, tau_us=12.0, gamma_us=0.05),
    ]


def op_profile():
    return cm.OpProfile(
        HW.hw_id,
        {"E": MK[0], "K": MK[1], "H": MK[2], "I": MK[3], "shared": MK[4], "mma_type": MK[5]},
        {"WEAVE_REG_PULL_BYTES": "2048"}, variants())


def select(selector, s_global, hist_fn=None, feat_fn=None, capturing=False, buffer_key=7, version=0,
           async_features=False):
    return selector.select(
        ep=4, device=0, num_experts=MK[0], num_topk=MK[1], hidden=MK[2],
        intermediate_hidden=MK[3], num_shared_experts=MK[4], mma_type=MK[5],
        s_global=s_global, hist_fn=hist_fn, feat_fn=feat_fn, buffer_key=buffer_key,
        capturing=capturing, version=version, async_features=async_features)


class CostModelTests(unittest.TestCase):
    def test_grid_topk(self):
        topk, s = cm.grid_topk(num_experts=16, num_topk=4, world=4, active_per_rank=3,
                               rows_per_expert=16)
        self.assertEqual(s % 4, 0)
        self.assertEqual(len(topk), s)
        counts = Counter(x for row in topk for x in row)
        active = {j * 4 + i for i in range(3) for j in range(4)}
        self.assertEqual(set(counts), active)
        self.assertTrue(all(counts[e] == 16 for e in active))
        for row in topk:
            self.assertEqual(len(row), 4)
            self.assertEqual(len(set(row)), 4)
            self.assertGreater(len({x // 4 for x in row}), 1)

    def test_fit_variant(self):
        truth = (3.2, 7.5, 0.08)
        design = [(1, 10), (2, 40), (3, 70), (4, 100), (5, 140),
                  (6, 180), (8, 220), (10, 320), (12, 400)]
        points = [dict(k_tiles=kt, rows=rows, us=truth[0] + truth[1] * kt + truth[2] * rows)
                  for kt, rows in design]
        fitted = cm.fit_variant(points)
        for got, want in zip(fitted[:3], truth):
            self.assertAlmostEqual(got, want, delta=1e-6)
        self.assertLess(fitted[3]["rms_rel"], 1e-6)

        noisy = [dict(p, us=p["us"] * (1.01 if i % 2 == 0 else 0.99))
                 for i, p in enumerate(points)]
        noisy_fit = cm.fit_variant(noisy)
        self.assertAlmostEqual(noisy_fit[3]["rms_rel"], 0.01, delta=0.002)

    def test_predict_and_select(self):
        prof = op_profile()
        env80, preds80 = cm.select(prof, [[80, 80], [80, 80]])
        self.assertEqual(preds80[0].variant, "bm96")
        self.assertEqual(env80["WEAVE_GEMM1_CONFIG"], "96:16")
        env40, preds40 = cm.select(prof, [[40, 40], [40, 40]])
        self.assertEqual(preds40[0].variant, "bm64")
        self.assertEqual(env40["WEAVE_GEMM1_CONFIG"], "64:16:128")
        self.assertEqual(env40["WEAVE_REG_PULL_BYTES"], "2048")

        pred = cm.predict(prof.variant("bm96"), [[40, 40], [80, 80]])
        self.assertEqual(pred.bottleneck_rank, 1)
        self.assertEqual(pred.per_rank_us[1], max(pred.per_rank_us))

    def test_feature_prediction_matches_expert_formula(self):
        rng = random.Random(20261126)
        for _ in range(200):
            world = rng.randint(1, 4)
            epr = rng.randint(1, 17)
            hists = [[rng.choice([0, 0, 1, 2, 7, 31, 64, 65, 127, 257])
                      for _ in range(epr)] for _ in range(world)]
            v = cm.Variant("random", {}, rng.choice([16, 32, 64, 96]),
                           t0_us=rng.uniform(0, 20), tau_us=rng.uniform(0.1, 15),
                           gamma_us=rng.uniform(-0.01, 0.2), tau_extra_us=rng.uniform(0.1, 15))
            feats = cm.features_from_hists(hists, [v.block_m])
            got = cm.predict_features(v, feats)
            per = [v.t0_us + sum(v.expert_cost_us(m) for m in h) for h in hists]
            j = max(range(world), key=lambda i: per[i])
            self.assertAlmostEqual(got.us, per[j], delta=1e-9)
            self.assertEqual(got.bottleneck_rank, j)
            self.assertEqual(got.k_tiles, sum((m + v.block_m - 1) // v.block_m for m in hists[j]))
            self.assertEqual(got.rows, sum(hists[j]))
            self.assertEqual(got.per_rank_us, [round(us, 3) for us in per])
            self.assertEqual(cm.predict(v, hists), got)

    def test_feature_and_hist_selection_are_identical(self):
        prof = op_profile()
        prof.variants.append(cm.Variant("bm64_copy", {"WEAVE_GEMM1_CONFIG": "64:16:128"}, 64,
                                        t0_us=5.0, tau_us=9.0, gamma_us=0.04))
        self.assertEqual(prof.block_ms(), [64, 96])
        for hists in ([[80, 80], [80, 80]], [[0, 40], [100, 1]], [[0, 0], [0, 0]]):
            feats = cm.features_from_hists(hists, prof.block_ms())
            self.assertEqual(cm.select_features(prof, feats), cm.select(prof, hists))
            self.assertEqual(cm.select_features(prof, feats, allowed=["bm64"]),
                             cm.select(prof, hists, allowed=["bm64"]))

    def test_hardware_fixture_env(self):
        prof = cm.load_hw_profile(REPO / "tests" / "fixtures" / "hw_b300_ep4.json")
        self.assertEqual(prof.hw_id, "sm103_nvidia_b300_148sm_ep4")
        self.assertEqual(prof.source.get("device"), "NVIDIA B300")
        env = prof.hardware_env(dispatch_warps=4, ep=4)
        self.assertEqual(env.get("WEAVE_REG_PULL_BYTES"), "2048")
        self.assertNotIn("WEAVE_DISPATCH_ACTIVE_SMS", env)
        self.assertEqual(prof.hardware_env(dispatch_warps=4, ep=1), {})

    def test_hwprobe_reduce_sanitizes_device_name(self):
        import json as _json
        rows = []
        for fn in ("b300_pass1.jsonl", "b300_sweep.jsonl"):
            for line in (REPO / "tests" / "fixtures" / fn).read_text(encoding="utf-8").splitlines():
                if line.startswith("{"):
                    rows.append(_json.loads(line))
        # Inject a raw non-public device name into info rows and verify reduce/_sanitize_rows strip it.
        dirty = [dict(r, name="NVIDIA Engineering Sample        ") if r.get("test") == "info" else r for r in rows]
        cleaned = hp._sanitize_rows(dirty)
        self.assertTrue(all(r["name"] == "NVIDIA B300" for r in cleaned if r.get("test") == "info"))
        prof = hp.reduce(dirty, "sm103_nvidia_b300_148sm_ep4", "blackwell")
        self.assertEqual(prof.source["device"], "NVIDIA B300")
        self.assertEqual(prof.hw_id, "sm103_nvidia_b300_148sm_ep4")
        self.assertGreater(prof.b_hbm_gbps, 6000.0)

    def test_runtime_selector_costmodel_and_sticky(self):
        with tempfile.TemporaryDirectory() as tmp:
            with clean_weave_env(WEAVE_COSTMODEL_DIR=tmp, WEAVE_AUTOTUNE_DIR=str(Path(tmp) / "legacy")):
                path = cm.op_profile_path(HW.hw_id, *MK)
                cm.save_json(op_profile().to_dict(), path)
                selector = at.RuntimeSelector()
                self.assertEqual(at.manual_env_keys(), [])
                with mock.patch.object(at.RuntimeSelector, "fingerprint", return_value=HW):
                    selected = select(selector, 320, hist_fn=lambda: [[120, 40]] * 4)
                    self.assertEqual(selected.source, "costmodel")
                    self.assertEqual(selected.variant, "bm64")
                    self.assertEqual(selected.env["WEAVE_GEMM1_CONFIG"], "64:16:128")
                    self.assertEqual(selected.env["WEAVE_REG_PULL_BYTES"], "2048")
                    self.assertEqual(selected.profile_path, str(path))
                    self.assertIsNotNone(selected.predicted_us)

                    def forbidden_hist():
                        raise AssertionError("capture must use the sticky selection")

                    captured = select(selector, 320, hist_fn=forbidden_hist, capturing=True)
                    self.assertEqual(captured.source, "costmodel")
                    self.assertEqual(captured.variant, "bm64")
                    self.assertEqual(captured.env, selected.env)
                    self.assertEqual(captured.predicted_us, selected.predicted_us)

                    uniform = select(selector, 320, capturing=True, buffer_key=999)
                    self.assertEqual(uniform.source, "costmodel")
                    self.assertEqual(uniform.variant, "bm96")

                    os.environ["WEAVE_COSTMODEL"] = "0"
                    disabled = select(selector, 320, hist_fn=forbidden_hist, buffer_key=1000)
                    self.assertEqual(disabled.source, "cold_start")
                    self.assertIsNone(disabled.variant)

    def test_runtime_selector_feature_selection_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            with clean_weave_env(WEAVE_COSTMODEL_DIR=tmp, WEAVE_AUTOTUNE_DIR=str(Path(tmp) / "legacy")):
                path = cm.op_profile_path(HW.hw_id, *MK)
                cm.save_json(op_profile().to_dict(), path)
                selector = at.RuntimeSelector()
                hists = [[120, 40]] * 4
                calls = dict(features=0, select=0)

                def feat_fn(bms):
                    calls["features"] += 1
                    return cm.features_from_hists(hists, bms)

                original_select_features = cm.select_features

                def counting_select_features(profile, feats, allowed=None):
                    calls["select"] += 1
                    return original_select_features(profile, feats, allowed)

                def forbidden_hist():
                    raise AssertionError("feat_fn must take priority over hist_fn")

                with mock.patch.object(at.RuntimeSelector, "fingerprint", return_value=HW), \
                        mock.patch.object(at.costmodel, "select_features", side_effect=counting_select_features):
                    first = select(selector, 320, hist_fn=forbidden_hist, feat_fn=feat_fn, version=3)
                    second = select(selector, 320, hist_fn=forbidden_hist, feat_fn=feat_fn, version=3)
                    self.assertIs(second, first)
                    self.assertEqual(calls, dict(features=1, select=1))
                    self.assertIn((7, 320, 3), selector._cm_selections)

                    captured = select(selector, 320, hist_fn=forbidden_hist,
                                      feat_fn=forbidden_hist, capturing=True, version=3)
                    self.assertEqual(captured.env, first.env)
                    self.assertEqual(calls, dict(features=1, select=1))

                    changed = select(selector, 320, hist_fn=forbidden_hist, feat_fn=feat_fn, version=4)
                    self.assertEqual(changed.env, first.env)
                    self.assertEqual(calls, dict(features=2, select=2))
                    self.assertEqual(changed.features_age, 0)

    def test_zero_sync_pending_ready_and_features_age(self):
        with tempfile.TemporaryDirectory() as tmp:
            with clean_weave_env(WEAVE_COSTMODEL_DIR=tmp, WEAVE_AUTOTUNE_DIR=str(Path(tmp) / "legacy")):
                cm.save_json(op_profile().to_dict(), cm.op_profile_path(HW.hw_id, *MK))
                selector = at.RuntimeSelector()
                events = []
                copies = []

                class FakeMat:
                    shape = (4, 4)
                    rows = [[2, 80, 1, 1]] * 4

                class FakePinned:
                    def __init__(self, shape):
                        self.shape = shape
                        self.rows = None

                    def copy_(self, mat, non_blocking):
                        copies.append(non_blocking)
                        self.rows = [list(row) for row in mat.rows]
                        return self

                    def numpy(self):
                        return self.rows

                class FakeEvent:
                    def __init__(self):
                        self.ready = False

                    def record(self):
                        self.ready = False

                    def query(self):
                        return self.ready

                fake_torch = types.ModuleType("torch")
                fake_torch.int32 = "int32"

                def empty(shape, dtype, device, pin_memory):
                    self.assertEqual((dtype, device, pin_memory), ("int32", "cpu", True))
                    return FakePinned(shape)

                def event():
                    ev = FakeEvent()
                    events.append(ev)
                    return ev

                fake_torch.empty = empty
                fake_torch.cuda = types.SimpleNamespace(Event=event)
                buffer = types.SimpleNamespace()

                def feat_fn(bms):
                    return at._gpu_routing_features_zero_sync(buffer, 2, tuple(bms))

                with mock.patch.dict(sys.modules, {"torch": fake_torch}), \
                        mock.patch.object(at.RuntimeSelector, "fingerprint", return_value=HW), \
                        mock.patch.object(at, "_gpu_routing_features_tensor", return_value=(FakeMat(), False)):
                    pending = select(selector, 320, feat_fn=feat_fn, version=9, async_features=True)
                    self.assertIsNone(pending.features_age)
                    self.assertEqual(pending.variant, "bm96")

                    events[0].ready = True
                    ready = select(selector, 320, feat_fn=feat_fn, version=9, async_features=True)
                    self.assertEqual(ready.features_age, 1)
                    self.assertEqual(ready.variant, "bm64")

                    sticky = select(selector, 320, feat_fn=feat_fn, version=9, async_features=True)
                    self.assertEqual(sticky.features_age, 2)
                    self.assertEqual(sticky.env, ready.env)

                self.assertEqual(copies, [True, True, True])
                self.assertEqual(len(events), 2)
                self.assertEqual(selector._cm_selections, {})

    def test_runtime_selector_rejects_bad_profiles(self):
        for case in ("wrong_hw", "wrong_model", "malformed"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                with clean_weave_env(WEAVE_COSTMODEL_DIR=tmp, WEAVE_AUTOTUNE_DIR=str(Path(tmp) / "legacy")):
                    path = cm.op_profile_path(HW.hw_id, *MK)
                    if case == "malformed":
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text("{not json", encoding="utf-8")
                    else:
                        prof = op_profile()
                        if case == "wrong_hw":
                            prof.hw_id = "other_hardware"
                        else:
                            prof.model["K"] += 1
                        cm.save_json(prof.to_dict(), path)
                    selector = at.RuntimeSelector()
                    with mock.patch.object(at.RuntimeSelector, "fingerprint", return_value=HW), \
                            self.assertWarns(RuntimeWarning):
                        selected = select(selector, 320, hist_fn=lambda: [[80, 80]] * 4)
                    self.assertEqual(selected.source, "cold_start")
                    self.assertIsNone(selected.variant)
                    self.assertEqual(list(selector._cm_profiles.values()), [None])
                    selector.clear()
                    self.assertEqual(selector._cm_profiles, {})

    def test_gpu_routing_features_with_fake_torch(self):
        tolist_calls = []

        class FakeTensor:
            def __init__(self, data, dtype="int64"):
                self.data = data
                self.dtype = dtype

            def to(self, dtype):
                return FakeTensor(self.data, dtype=dtype)

            def __getitem__(self, index):
                if isinstance(index, slice):
                    return FakeTensor(self.data[index], dtype=self.dtype)
                if isinstance(index, FakeTensor):
                    return FakeTensor([v for row, mask in zip(self.data, index.data)
                                       for v, keep in zip(row, mask) if keep], dtype=self.dtype)
                raise TypeError(index)

            @property
            def device(self):
                return "fake"

            def numel(self):
                return len(self.reshape(-1).data)

            def zero_(self):
                for i in range(len(self.data)):
                    self.data[i] = 0
                return self

            def scatter_add_(self, dim, index, src):
                if dim != 0:
                    raise AssertionError(dim)
                for idx, val in zip(index.data, src.data):
                    self.data[idx] += val
                return self

            @staticmethod
            def _broadcast(a, b, op):
                a_is_list, b_is_list = isinstance(a, list), isinstance(b, list)
                if a_is_list and b_is_list:
                    if len(a) == len(b):
                        return [FakeTensor._broadcast(x, y, op) for x, y in zip(a, b)]
                    if len(a) == 1:
                        return [FakeTensor._broadcast(a[0], y, op) for y in b]
                    if len(b) == 1:
                        return [FakeTensor._broadcast(x, b[0], op) for x in a]
                    raise AssertionError((len(a), len(b)))
                if a_is_list:
                    return [FakeTensor._broadcast(x, b, op) for x in a]
                if b_is_list:
                    return [FakeTensor._broadcast(a, y, op) for y in b]
                return op(a, b)

            def _binary(self, other, op, dtype=None):
                other_data = other.data if isinstance(other, FakeTensor) else other
                return FakeTensor(self._broadcast(self.data, other_data, op), dtype=dtype or self.dtype)

            def __ge__(self, other):
                return self._binary(other, lambda a, b: a >= b, dtype="bool")

            def __gt__(self, other):
                return self._binary(other, lambda a, b: a > b, dtype="bool")

            def __eq__(self, other):
                return self._binary(other, lambda a, b: a == b, dtype="bool")

            def __add__(self, other):
                return self._binary(other, lambda a, b: a + b)

            def __sub__(self, other):
                return self._binary(other, lambda a, b: a - b)

            def __mul__(self, other):
                return self._binary(other, lambda a, b: a * b)

            def __floordiv__(self, other):
                return self._binary(other, lambda a, b: a // b)

            def clamp_min(self, other):
                return self._binary(other, lambda a, b: max(a, b))

            def clamp_(self, lo, hi):
                self.data = self._broadcast(self.data, 0, lambda a, _: min(max(a, lo), hi))
                return self

            def flatten(self):
                def flat(values):
                    if isinstance(values, list):
                        return [x for value in values for x in flat(value)]
                    return [values]
                return FakeTensor(flat(self.data), dtype=self.dtype)

            def reshape(self, *shape):
                if shape == (-1,):
                    return self.flatten()
                raise AssertionError(shape)

            def view(self, *shape):
                if len(shape) == 2:
                    r, c = shape
                    return FakeTensor([self.data[j * c:(j + 1) * c] for j in range(r)], dtype=self.dtype)
                if len(shape) == 3 and shape[0] == 1 and shape[1] == 1:
                    return FakeTensor([[self.data]], dtype=self.dtype)
                raise AssertionError(shape)

            def t(self):
                return FakeTensor([list(col) for col in zip(*self.data)], dtype=self.dtype)

            def unsqueeze(self, dim):
                if dim != -1:
                    raise AssertionError(dim)
                return FakeTensor([[[v] for v in row] for row in self.data], dtype=self.dtype)

            def any(self, dim):
                if dim != 1:
                    raise AssertionError(dim)
                return FakeTensor([[any(row[c] for row in token_rows)
                                    for c in range(len(token_rows[0]))]
                                   for token_rows in self.data], dtype="bool")

            @staticmethod
            def _sum_row(row):
                if row and isinstance(row[0], list):
                    return [FakeTensor._sum_row(list(values)) for values in zip(*row)]
                return sum(int(x) for x in row)

            def sum(self, dim, dtype=None):
                if dim == 1:
                    return FakeTensor([self._sum_row(row) for row in self.data], dtype=dtype or self.dtype)
                if dim == 0:
                    return FakeTensor(self._sum_row(self.data), dtype=dtype or self.dtype)
                raise AssertionError(dim)

            def amax(self, dim, keepdim=False):
                if dim == 1:
                    vals = [max(row) if row else 0 for row in self.data]
                    return FakeTensor([[v] for v in vals] if keepdim else vals, dtype=self.dtype)
                raise AssertionError(dim)

            def tolist(self):
                tolist_calls.append(self.data)
                return self.data

        fake_torch = types.ModuleType("torch")
        fake_torch.__path__ = []
        fake_torch.int32 = "int32"
        fake_torch.int64 = "int64"

        def bincount(values, minlength):
            hist = [0] * minlength
            for value in values.data:
                hist[value] += 1
            return FakeTensor(hist)

        def zeros(n, dtype, device):
            return FakeTensor([0] * n, dtype=dtype)

        def ones(n, dtype, device):
            return FakeTensor([1] * n, dtype=dtype)

        def cat(tensors, dim=0):
            if dim == 0:
                out = []
                for t in tensors:
                    out.extend(t.data)
                return FakeTensor(out, dtype=tensors[0].dtype)
            if dim == -1:
                return FakeTensor([[x for part in parts for x in part]
                                   for parts in zip(*(t.data for t in tensors))],
                                  dtype=tensors[0].dtype)
            raise AssertionError(dim)

        def tensor(values, dtype, device):
            if device != "fake":
                raise AssertionError((dtype, device))
            return FakeTensor(list(values), dtype=dtype)

        fake_torch.bincount = bincount
        fake_torch.zeros = zeros
        fake_torch.ones = ones
        fake_torch.cat = cat
        fake_torch.tensor = tensor
        fake_dist = types.ModuleType("torch.distributed")
        fake_dist.ReduceOp = types.SimpleNamespace(SUM="sum")
        group0 = types.SimpleNamespace(size=lambda: 2, rank=lambda: 0)
        group1 = types.SimpleNamespace(size=lambda: 2, rank=lambda: 1)
        reduce_calls = []

        local_rows = [[0, 1, -1], [3, 2, 0]]
        topk_global = local_rows + local_rows
        fake_torch.distributed = fake_dist

        def run_rank1_vec():
            buf1 = types.SimpleNamespace(group=group1, num_experts=4, topk_idx=FakeTensor(local_rows))
            captured = {}
            fake_dist.all_reduce = lambda v, op, group: captured.setdefault("v", list(v.data))
            at._gpu_routing_features(buf1, 2, [64, 32])
            return captured["v"]

        with mock.patch.dict(sys.modules, {"torch": fake_torch, "torch.distributed": fake_dist}):
            vec1 = run_rank1_vec()
            tolist_calls.clear()

            def all_reduce(vec, op, group):
                reduce_calls.append((op, group))
                if len(vec.data) == len(vec1):
                    vec.data = [a + b for a, b in zip(vec.data, vec1)]
                else:
                    vec.data = [v * 2 for v in vec.data]

            fake_dist.all_reduce = all_reduce
            buffer = types.SimpleNamespace(
                group=group0, num_experts=4, topk_idx=FakeTensor(local_rows))
            hists = at._gpu_rank_histograms(buffer, 2)
            tolist_calls.clear()
            feats = at._gpu_routing_features(buffer, 2, [64, 32])
        self.assertEqual(hists, [[4, 2], [2, 2]])
        self.assertEqual(feats, cm.features_from_topk(topk_global, 4, 2, [64, 32]))
        self.assertEqual(len(tolist_calls), 1)
        self.assertEqual(reduce_calls, [("sum", group0), ("sum", group0)])

    def test_grid_topk_comm_and_features(self):
        for world, E, K, a, t_r, kr_list in (
            (1, 16, 4, 6, 8, (0,)),
            (2, 16, 4, 6, 10, (0, 1, 2, 4)),
            (4, 32, 6, 6, 12, (0, 2, 3, 6)),
        ):
            for kr in kr_list:
                topk, s = cm.grid_topk_comm(E, K, world, a, t_r, kr)
                self.assertEqual(s, world * t_r)
                self.assertEqual(len(topk), s)
                for row in topk:
                    self.assertEqual(len(row), K)
                    self.assertEqual(len(set(row)), K)
                feats = cm.features_from_topk(topk, E, world, [16, 32, 64])
                want_u = 0 if kr == 0 else t_r * min(kr, world - 1)
                for f in feats:
                    self.assertEqual(f["rows"], t_r * K)
                    self.assertEqual(f["r_in"], t_r * kr)
                    self.assertEqual(f["u_in"], want_u)
                    self.assertLessEqual(f["experts"], a)
        with self.assertRaises(AssertionError):
            cm.grid_topk_comm(16, 4, 1, 6, 8, 1)
        with self.assertRaises(AssertionError):
            cm.grid_topk_comm(16, 4, 2, 2, 8, 0)

    def test_fit_variant_features_and_apply_fit(self):
        bms = [32, 64, 128]
        planted = dict(t0=15.0, tau=3.2, tau_x1=1.4, tau_x2=0.8, gamma=0.005, pi=0.025, psi=0.012)
        pts_ep2 = []
        for a in (100, 128):
            for t_r in (256, 1024, 2048):
                for kr in (0, 2, 5, 8):
                    tk, _ = cm.grid_topk_comm(256, 8, 2, a, t_r, kr)
                    pts_ep2.append(cm.features_from_topk(tk, 256, 2, bms))

        def eval_true(f, bm1, bm2):
            e = f["experts"]
            return (planted["t0"] + planted["tau"] * e + planted["tau_x1"] * (f["k_tiles"][bm1] - e)
                    + (planted["tau_x2"] * (f["k_tiles"][bm2] - e) if bm2 != bm1 else 0.0)
                    + planted["gamma"] * f["rows"] + planted["pi"] * f["r_in"] + planted["psi"] * f["u_in"])

        fpts_asym = [dict(feat=feats[0], us=eval_true(feats[0], 32, 64)) for feats in pts_ep2]
        coef_asym = cm.fit_variant_features(fpts_asym, 32, 64)
        self.assertEqual(coef_asym["dropped"], [])
        self.assertLess(coef_asym["stats"]["rms_rel"], 1e-9)
        v_asym = cm.apply_fit(cm.Variant("h32x64", {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64"},
                                         32, block_m2=64), coef_asym)
        self.assertIsNotNone(v_asym.tau_extra2_us)
        for feats in pts_ep2:
            self.assertAlmostEqual(cm.predict_features(v_asym, feats).us, eval_true(feats[0], 32, 64), delta=1e-2)

        fpts_sym = [dict(feat=feats[0], us=eval_true(feats[0], 64, 64)) for feats in pts_ep2]
        coef_sym = cm.fit_variant_features(fpts_sym, 64, 64)
        self.assertEqual(coef_sym["dropped"], ["tau_x2"])
        v_sym = cm.apply_fit(cm.Variant("h64", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"},
                                        64, block_m2=64), coef_sym)
        self.assertIsNone(v_sym.tau_extra2_us)

        pts_ep1 = []
        for a in (100, 128):
            for t_r in (256, 1024, 2048):
                tk, _ = cm.grid_topk_comm(128, 8, 1, a, t_r, 0)
                f = cm.features_from_topk(tk, 128, 1, [64])[0]
                pts_ep1.append(dict(feat=f, us=eval_true(f, 64, 64)))
        coef_ep1 = cm.fit_variant_features(pts_ep1, 64, 64)
        self.assertIn("pi", coef_ep1["dropped"])
        self.assertIn("psi", coef_ep1["dropped"])
        self.assertEqual(coef_ep1["pi"], 0.0)
        self.assertEqual(coef_ep1["psi"], 0.0)

    def test_variants_v3_blackwell_and_hopper(self):
        b300 = at.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2**20, 2)
        h20 = at.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 233472, 60 * 2**20, 2)

        bw_hw = cc.variants_v3("blackwell", b300)
        bw_no_hw = cc.variants_v3("blackwell")
        self.assertEqual([v.name for v in bw_hw],
                         ["g64", "g96", "g128", "g128_s16e2", "g128_bk256", "g64x128",
                          "g192", "g240", "g64x192",
                          "g128+rp2048", "g128+rp1024", "g128+comm_smem", "g128+d50",
                          "g192+rp2048", "g192+rp1024", "g192+comm_smem", "g192+d50"])
        self.assertEqual(len(bw_no_hw), 15)
        for v in bw_hw:
            self.assertIsNone(at.static_legal(v.env, "blackwell", ep=2))
            at.normalize_env(v.env)
        self.assertEqual([v.name for v in cc.variants_v3("blackwell", b300, only="g64x128,g128+rp2048")],
                         ["g64x128", "g128+rp2048"])

        hp_hw = cc.variants_v3("hopper", h20)
        hp_no_hw = cc.variants_v3("hopper")
        self.assertEqual([v.name for v in hp_hw],
                         ["h16", "h32", "h32x64", "h64", "h128",
                          "h64+epi", "h64+comm", "h64+dw8", "h64+d85", "h64+vh10n"])
        self.assertEqual([v.name for v in hp_no_hw],
                         ["h16", "h32", "h32x64", "h64", "h128", "h64+epi", "h64+comm", "h64+dw8"])
        by_name = {v.name: v for v in hp_hw}
        self.assertEqual((by_name["h32x64"].block_m, by_name["h32x64"].bm2()), (32, 64))
        self.assertEqual(by_name["h64+d85"].env["WEAVE_DISPATCH_ACTIVE_SMS"], "66")
        self.assertEqual(by_name["h64+vh10n"].env["WEAVE_V_HEAD"], "780")
        for v in hp_hw:
            self.assertIsNone(at.static_legal(v.env, "hopper", ep=2))
            at.normalize_env(v.env)

        with self.assertRaises(NotImplementedError):
            cc.variants_v3("cdna3", h20)

    def test_design_comm_identifiability_q38_and_q35(self):
        planted = dict(t0=12.0, tau=3.5, tau_x1=1.25, tau_x2=0.9, gamma=0.004, pi=0.02, psi=0.01)
        b300 = at.HardwareFingerprint(10, 3, "NVIDIA B300", 148, 233472, 126 * 2**20, 2)
        h20 = at.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 233472, 60 * 2**20, 2)

        pts_q38 = cc.design_comm(512, 10, 2, 16384)
        self.assertEqual(len(pts_q38), 22)
        self.assertEqual({p["a"] for p in pts_q38}, {250, 125})
        self.assertEqual({p["kr"] for p in pts_q38 if p["a"] == 250}, {0, 2, 5, 8, 10})

        pts_q35 = cc.design_comm(256, 8, 2, 16384)
        self.assertEqual(len(pts_q35), 18)
        self.assertEqual(len({p["a"] for p in pts_q35}), 2)
        self.assertEqual({p["kr"] for p in pts_q35}, {0, 2, 5, 8})

        for (E, K, pts) in ((512, 10, pts_q38), (256, 8, pts_q35)):
            cand_vars = cc.variants_v3("blackwell", b300) + cc.variants_v3("hopper", h20)
            all_bms = sorted({int(v.block_m) for v in cand_vars} | {v.bm2() for v in cand_vars})
            feats_by_pt = []
            for p in pts:
                tk, s = cm.grid_topk_comm(E, K, 2, p["a"], p["t_r"], p["kr"])
                self.assertEqual(s, 2 * p["t_r"])
                feats_by_pt.append(cm.features_from_topk(tk, E, 2, all_bms)[0])
            for v in cand_vars:
                bm1, bm2 = int(v.block_m), v.bm2()
                fpts = []
                for f in feats_by_pt:
                    e = f["experts"]
                    us = (planted["t0"] + planted["tau"] * e + planted["tau_x1"] * (f["k_tiles"][bm1] - e)
                          + (planted["tau_x2"] * (f["k_tiles"][bm2] - e) if bm2 != bm1 else 0.0)
                          + planted["gamma"] * f["rows"] + planted["pi"] * f["r_in"]
                          + planted["psi"] * f["u_in"])
                    fpts.append(dict(feat=f, us=us))
                coef = cm.fit_variant_features(fpts, bm1, bm2)
                self.assertNotIn("tau", coef["dropped"], (E, K, v.name, coef["dropped"]))
                self.assertLess(coef["stats"]["rms_rel"], 1e-9)

        hwp = cm.load_hw_profile(REPO / "tests" / "fixtures" / "hw_b300_ep4.json")
        bounds = cc.l0_comm_bounds(hwp, 8192)
        self.assertEqual(bounds["row_in_bytes"], 8448)
        self.assertEqual(bounds["row_out_bytes"], 16384)
        self.assertGreater(bounds["pi_lb_in_us"], 0.0)
        self.assertGreater(bounds["pi_lb_out_us"], 0.0)
        self.assertIsNone(cc.l0_comm_bounds(None, 8192)["pi_lb_in_us"])

    def test_gpu_routing_features_matches_cpu_across_worlds(self):
        prev_kmp = os.environ.get("KMP_DUPLICATE_LIB_OK")
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        try:
            import torch
        except Exception as exc:
            self.skipTest(f"torch unavailable: {exc}")
        finally:
            if prev_kmp is None:
                os.environ.pop("KMP_DUPLICATE_LIB_OK", None)

        import torch.distributed as real_dist
        rng = random.Random(20261126)
        bms = [16, 32, 64, 96, 128]
        for world in (1, 2, 4):
            E, K, tokens = 8 * world, 4, 9
            s = tokens * world
            for dtype in (torch.int32, torch.int64):
                tk_list = [[rng.choice([-1, -3] + list(range(E))) for _ in range(K)] for _ in range(s)]
                tk_t = torch.tensor(tk_list, dtype=dtype)
                want = cm.features_from_topk(tk_list, E, world, bms)
                if world == 1:
                    grp = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0)
                    buf = types.SimpleNamespace(group=grp, num_experts=E, topk_idx=tk_t)
                    got = at._gpu_routing_features(buf, tokens, bms)
                    self.assertEqual(got, want)
                else:
                    rank_vecs = []
                    for r in range(world):
                        grp = types.SimpleNamespace(size=lambda w=world: w, rank=lambda r=r: r)
                        buf = types.SimpleNamespace(
                            group=grp, num_experts=E, topk_idx=tk_t[r * tokens:(r + 1) * tokens])
                        with mock.patch.object(real_dist, "all_reduce",
                                               side_effect=lambda v, op=None, group=None: rank_vecs.append(v.clone())):
                            at._gpu_routing_features(buf, tokens, bms)
                    summed = sum(rank_vecs[-world:])
                    for r in range(world):
                        grp = types.SimpleNamespace(size=lambda w=world: w, rank=lambda r=r: r)
                        buf = types.SimpleNamespace(
                            group=grp, num_experts=E, topk_idx=tk_t[r * tokens:(r + 1) * tokens])
                        with mock.patch.object(real_dist, "all_reduce",
                                               side_effect=lambda v, op=None, group=None, s_vec=summed: v.copy_(s_vec)):
                            got = at._gpu_routing_features(buf, tokens, bms)
                        self.assertEqual(got, want)

        with clean_weave_env(WEAVE_COSTMODEL_ASYNC_PREV="1"):
            self.assertEqual(at.manual_env_keys(), [])
        with clean_weave_env(WEAVE_COSTMODEL_SYNC="1"):
            self.assertEqual(at.manual_env_keys(), [])

    def test_cdna3_ep8_vs_ep16_reg_pull_legality(self):
        mi308_ep8 = at.HardwareFingerprint(9, 4, "AMD Instinct MI308X", 80, 65536, 4 * 2**20, 8, "gfx942")
        mi308_ep16 = at.HardwareFingerprint(9, 4, "AMD Instinct MI308X", 80, 65536, 4 * 2**20, 16, "gfx942")

        self.assertEqual(at.cold_start_env("cdna3", mi308_ep8, 1024)["WEAVE_REG_PULL_BYTES"], "4096")
        self.assertEqual(at.cold_start_env("cdna3", mi308_ep16, 1024)["WEAVE_REG_PULL_BYTES"], "8192")
        self.assertEqual(at.cold_start_env("cdna3", None, 1024)["WEAVE_REG_PULL_BYTES"], "4096")

        ep8_knobs = {name: d for _, name, d in at.coknob_variants("cdna3", mi308_ep8, 4096, {})}
        ep16_knobs = {name: d for _, name, d in at.coknob_variants("cdna3", mi308_ep16, 4096, {})}
        self.assertNotIn("reg_pull_8192", ep8_knobs)
        self.assertIn("reg_pull_4096", ep8_knobs)
        self.assertIn("reg_pull_8192", ep16_knobs)

        self.assertIsNotNone(at.static_legal({"WEAVE_REG_PULL_BYTES": "8192"}, "cdna3", ep=8))
        self.assertIsNone(at.static_legal({"WEAVE_REG_PULL_BYTES": "4096"}, "cdna3", ep=8))
        self.assertIsNone(at.static_legal({"WEAVE_REG_PULL_BYTES": "8192"}, "cdna3", ep=16))
        self.assertIsNone(at.static_legal({"WEAVE_REG_PULL_BYTES": "8192"}, "cdna3"))

        for cell in at.precompile_plan(mi308_ep8, 512, 10, [128, 1024]):
            self.assertNotEqual(cell["env"].get("WEAVE_REG_PULL_BYTES"), "8192")
            self.assertIsNone(at.static_legal(cell["env"], "cdna3", ep=8))

    def test_bench_costmodel_e2e_selftest(self):
        spec = importlib.util.spec_from_file_location(
            "_weave_bench_costmodel_e2e", REPO / "tests" / "bench_costmodel_e2e.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        self.assertEqual(mod.run_selftest(), 0)

    def test_launch_feature_cache_and_direct_stats(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(
            is_current_stream_capturing=lambda: False, current_device=lambda: 0)
        buffer = types.SimpleNamespace(
            group=types.SimpleNamespace(size=lambda: 4), topk_idx=types.SimpleNamespace(_version=3),
            num_experts=MK[0], num_topk=MK[1], hidden=MK[2], intermediate_hidden=MK[3],
            num_shared_experts=MK[4])
        y = types.SimpleNamespace(device=types.SimpleNamespace(index=0), size=lambda dim: 2)
        feats = cm.features_from_hists([[40, 40]] * 4, [64, 96])

        class FakeSelector:
            def __init__(self):
                self._stats_cache = {}
                self.calls = []

            def select(self, **kwargs):
                self.calls.append(kwargs)
                return at.Selection({}, "costmodel")

        fake_selector = FakeSelector()
        with clean_weave_env(WEAVE_COSTMODEL_SYNC="1"), \
                mock.patch.dict(sys.modules, {"torch": fake_torch}), \
                mock.patch.object(at, "_SELECTOR", fake_selector), \
                mock.patch.object(at, "_gpu_routing_features", return_value=feats) as gpu_features:
            at.select_launch_env(buffer, y, MK[5])
            feat_fn = fake_selector.calls[-1]["feat_fn"]
            self.assertIs(feat_fn([64, 96]), feats)
            self.assertIs(feat_fn([64, 96]), feats)
            gpu_features.assert_called_once_with(buffer, 2, (64, 96))
            self.assertIn((id(buffer), 2, 3, (64, 96)), fake_selector._stats_cache)
            self.assertEqual(fake_selector.calls[-1]["version"], 3)
            buffer.topk_idx._version += 1
            self.assertIs(feat_fn([64, 96]), feats)
            self.assertEqual(gpu_features.call_count, 2)

            direct = [[80, 80]] * 4
            at.select_launch_env(buffer, y, MK[5], routing_stats={"rank_hists": direct})
            self.assertIs(fake_selector.calls[-1]["hist_fn"](), direct)
            self.assertIsNone(fake_selector.calls[-1]["feat_fn"])
            self.assertEqual(gpu_features.call_count, 2)

    def test_launch_zero_sync_is_default(self):
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(
            is_current_stream_capturing=lambda: False, current_device=lambda: 0)
        buffer = types.SimpleNamespace(
            group=types.SimpleNamespace(size=lambda: 4), topk_idx=types.SimpleNamespace(_version=3),
            num_experts=MK[0], num_topk=MK[1], hidden=MK[2], intermediate_hidden=MK[3],
            num_shared_experts=MK[4])
        y = types.SimpleNamespace(device=types.SimpleNamespace(index=0), size=lambda dim: 2)
        result = at._FeatureResult(cm.features_from_hists([[40, 40]] * 4, [64, 96]), 1)

        class FakeSelector:
            def __init__(self):
                self._stats_cache = {}
                self.kwargs = None

            def select(self, **kwargs):
                self.kwargs = kwargs
                return at.Selection({}, "costmodel")

        fake_selector = FakeSelector()
        with clean_weave_env(), mock.patch.dict(sys.modules, {"torch": fake_torch}), \
                mock.patch.object(at, "_SELECTOR", fake_selector), \
                mock.patch.object(at, "_gpu_routing_features_zero_sync", return_value=result) as zero_sync, \
                mock.patch.object(at, "_gpu_routing_features",
                                  side_effect=AssertionError("synchronous feature path must be opt-in")):
            at.select_launch_env(buffer, y, MK[5])
            self.assertTrue(fake_selector.kwargs["async_features"])
            self.assertIs(fake_selector.kwargs["feat_fn"]([64, 96]), result)
            zero_sync.assert_called_once_with(buffer, 2, (64, 96))


    def test_grid_topk_concentrated_and_roofline_fit(self):
        tk, s = cm.grid_topk_concentrated(128, 4, 4, 16, 128)
        self.assertEqual(s, 512)
        feats = cm.features_from_topk(tk, 128, 4, [64, 128])
        for f in feats:
            self.assertEqual(f["rows"], 512)
            self.assertEqual(f["r_in"], 512)
            self.assertEqual(f["u_in"], 256)

        pts = cc.design_roofline(128, 4, 4, 8192)
        self.assertTrue(any(p["kind"] == "grid" for p in pts))
        self.assertTrue(any(p["kind"] == "comm" for p in pts))
        self.assertTrue(any(p["kind"] == "concentrated" for p in pts))

        planted = cm.Variant("p", {}, 128, t0_us=45.0, tau_us=2.0, tau_extra_us=1.2,
                             gamma_us=0.012, psi_us=0.004, dup_us=0.018, overlap_inv_p=0.35)
        fpts = []
        for p in pts:
            if p["kind"] == "grid":
                gtk, _ = cm.grid_topk(128, 4, 4, p["a"], p["r"])
            elif p["kind"] == "comm":
                gtk, _ = cm.grid_topk_comm(128, 4, 4, p["a"], p["t_r"], p["kr"])
            else:
                gtk, _ = cm.grid_topk_concentrated(128, 4, 4, p["a"], p["t_r"])
            f = cm.features_from_topk(gtk, 128, 4, [128])[0]
            fpts.append(dict(feat=f, us=cm.predict_features(planted, [f]).us))

        coef = cm.fit_variant_roofline(fpts, 128)
        self.assertLess(coef["stats"]["rms_rel"], 0.01)
        fitted = cm.apply_fit_roofline(cm.Variant("p", {}, 128), coef)
        for item in fpts:
            got = cm.predict_features(fitted, [item["feat"]]).us
            self.assertAlmostEqual(got, item["us"], delta=max(2.0, 0.02 * item["us"]))

        hwp = cm.load_hw_profile(REPO / "tests" / "fixtures" / "hw_b300_ep4.json")
        v_3072 = cc.variants_roofline("blackwell", hwp=hwp, ep=4, row_bytes=3072)
        self.assertFalse(any("+rp" in v.name for v in v_3072))
        v_4096 = cc.variants_roofline("blackwell", hwp=hwp, ep=4, row_bytes=4096)
        self.assertTrue(any(v.name == "bm192+rp2048" for v in v_4096))
        self.assertFalse(any(v.name == "bm192+l0" for v in v_4096))
        self.assertFalse(any(v.name == "bm32+rp2048" for v in v_4096))
        # test fit_roofline_group pools comm params across bm>=128 within same comm env
        grp = [
            cm.Variant("bm128", {"WEAVE_GEMM1_CONFIG": "128:32:128:0:1"}, 128),
            cm.Variant("bm192", {"WEAVE_GEMM1_CONFIG": "192:32"}, 192),
        ]
        mpts = []
        for p in pts:
            gtk, _ = (cm.grid_topk(128, 4, 4, p["a"], p["r"]) if p["kind"] == "grid"
                      else cm.grid_topk_comm(128, 4, 4, p["a"], p["t_r"], p["kr"]) if p["kind"] == "comm"
                      else cm.grid_topk_concentrated(128, 4, 4, p["a"], p["t_r"]))
            f = cm.features_from_topk(gtk, 128, 4, [128, 192])[0]
            mpts.append(dict(feat=f, us={
                "bm128": cm.predict_features(cm.Variant("a", {}, 128, t0_us=45, tau_us=2.0, tau_extra_us=1.2,
                                                       gamma_us=0.012, psi_us=0.004, dup_us=0.018, overlap_inv_p=0.35), [f]).us,
                "bm192": cm.predict_features(cm.Variant("b", {}, 192, t0_us=45, tau_us=2.1, tau_extra_us=1.3,
                                                       gamma_us=0.012, psi_us=0.004, dup_us=0.018, overlap_inv_p=0.35), [f]).us,
            }))
        cm.fit_roofline_group(grp, mpts)
        self.assertAlmostEqual(grp[0].gamma_us, grp[1].gamma_us, delta=1e-6)
        self.assertLess(grp[0].fit["rms_rel"], 0.01)

    def test_cta0_measured_jit_injection_and_clean_headers(self):
        hwp = cm.load_hw_profile(REPO / "tests" / "fixtures" / "hw_b300_ep4.json")
        v = cm.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64:16:128"}, 64,
                       t0_us=35.0, tau_us=4.2, tau_extra_us=3.1, gamma_us=0.012)
        cta_env = cm.cta0_jit_env(hwp, v, dispatch_warps=4, active_sms=0)
        self.assertEqual(cta_env["WEAVE_CTA0_MID_WARPS"], "2")
        self.assertAlmostEqual(float(cta_env["WEAVE_CTA0_B_HBM_GBPS"]), hwp.b_hbm_gbps, places=2)
        self.assertAlmostEqual(float(cta_env["WEAVE_CTA0_B_IN_FULL_GBPS"]), hwp.b_in(hwp.num_sms, 4), places=2)
        self.assertAlmostEqual(float(cta_env["WEAVE_CTA0_B_IN_MID_GBPS"]), hwp.b_in(hwp.num_sms, 2), places=2)
        self.assertAlmostEqual(float(cta_env["WEAVE_CTA0_TAU_US"]), 4.2, places=4)
        self.assertAlmostEqual(float(cta_env["WEAVE_CTA0_TAU_EXTRA_US"]), 3.1, places=4)

        with clean_weave_env(**cta_env, WEAVE_CTA0_ENABLE="1"):
            self.assertEqual(at.manual_env_keys(), [])

        prof = cm.OpProfile(
            hwp.hw_id,
            {"E": 8, "K": 2, "H": 64, "I": 32, "shared": 0, "mma_type": "fp8xfp4"},
            {}, [v],
        )
        with tempfile.TemporaryDirectory() as tmp:
            with clean_weave_env(WEAVE_COSTMODEL_DIR=tmp):
                cm.save_json(hwp.to_dict(), cm.hw_profile_path(hwp.hw_id))
                env, _ = cm.select(prof, [[40, 40], [40, 40]])
                self.assertIn("WEAVE_CTA0_B_HBM_GBPS", env)
                self.assertIn("WEAVE_CTA0_TAU_US", env)

        cm_hdr = (REPO / "deep_gemm" / "include" / "deep_gemm" / "scheduler" / "weave_cost_model.cuh").read_text(encoding="utf-8")
        for forbidden in (
            "get_hardware_spec", "get_candidate_set", "evaluate_spatial_candidate",
            "t_handoff_us", "48.0f", "4200.0f", "3100.0f", "255.0f", "210.0f",
            "360.0f", "205.0f", "OnlineRoutingPolicy", "selected_scatter_mode",
            "selected_block_m", "kReduceGbpsPerWarp",
        ):
            self.assertNotIn(forbidden, cm_hdr)

        for rel in (
            "deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh",
            "deep_gemm/include/deep_gemm/impls/sm100_fp4_fp4_mega_moe.cuh",
            "deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_moe.cuh",
            "deep_gemm/include/deep_gemm/impls/sm90_fp8_mega_moe.cuh",
        ):
            txt = (REPO / rel).read_text(encoding="utf-8")
            self.assertNotIn("selected_scatter_mode", txt)
            self.assertNotIn("AGY_DEDUP_STATS", txt)


    def test_fit_roofline_group_skips_singleton_comm_pool(self):
        # Hopper has only one bm>=128 variant (h128, non-swap) per comm key; pooling its small
        # gamma onto bm=64 (4-WG Swap-AB) or onto env={} h_split must NOT happen.
        pts_d = cc.design_roofline(256, 8, 8, 8192)
        h_split = cm.Variant("h_split", {}, 64)
        h64 = cm.Variant("h64", {"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64"}, 64)
        h128 = cm.Variant("h128", {"WEAVE_GEMM1_CONFIG": "128", "WEAVE_GEMM2_CONFIG": "128"}, 128)
        true_split = cm.Variant("ts", {}, 64, t0_us=90.0, tau_us=3.5, tau_extra_us=3.4,
                                gamma_us=0.020, psi_us=0.002, dup_us=0.001, overlap_inv_p=0.5)
        true_64 = cm.Variant("t64", {}, 64, t0_us=60.0, tau_us=3.0, tau_extra_us=2.0,
                             gamma_us=0.080, psi_us=0.002, dup_us=0.001, overlap_inv_p=0.5)
        true_128 = cm.Variant("t128", {}, 128, t0_us=70.0, tau_us=6.0, tau_extra_us=5.8,
                              gamma_us=0.010, psi_us=0.002, dup_us=0.001, overlap_inv_p=0.5)
        mpts = []
        for p in pts_d:
            gtk, _ = (cm.grid_topk(256, 8, 8, p["a"], p["r"]) if p["kind"] == "grid"
                      else cm.grid_topk_comm(256, 8, 8, p["a"], p["t_r"], p["kr"]) if p["kind"] == "comm"
                      else cm.grid_topk_concentrated(256, 8, 8, p["a"], p["t_r"]))
            f = cm.features_from_topk(gtk, 256, 8, [64, 128])[0]
            mpts.append(dict(feat=f, us={
                "h_split": cm.predict_features(true_split, [f]).us,
                "h64": cm.predict_features(true_64, [f]).us,
                "h128": cm.predict_features(true_128, [f]).us,
            }))
        cm.fit_roofline_group([h_split, h64, h128], mpts)
        self.assertGreater(h64.gamma_us, 0.05)
        self.assertLess(h64.fit["rms_rel"], 0.01)
        self.assertLess(h_split.fit["rms_rel"], 0.01)

    def test_variants_roofline_hopper_and_boundary_points(self):
        h20 = at.HardwareFingerprint(9, 0, "NVIDIA H20", 78, 232448, 52428800, 8)
        vs = cc.variants_roofline("hopper", hw=h20, ep=8)
        names = [v.name for v in vs]
        self.assertIn("h_split", names)
        self.assertEqual(vs[0].env, {})
        for v in vs:
            self.assertIsNone(at.static_legal(v.env, "hopper", ep=8))
            at.normalize_env(v.env)
        spec = importlib.util.spec_from_file_location("bench_costmodel_e2e", REPO / "tests" / "bench_costmodel_e2e.py")
        e2e = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(e2e)
        _, _, _, alias_of = e2e.plan_arms({}, [(v.name, v.env) for v in vs])
        self.assertEqual(alias_of["compiled_default"], "h_split")
        pts = cc.design_roofline(256, 8, 8, 16384)
        rs_hi = {p["r"] for p in pts if p["kind"] == "grid" and p["a"] == 32}
        self.assertTrue({36, 68, 132}.issubset(rs_hi))
        hot_pts = [(p["a"], p["r"]) for p in pts if p["kind"] == "grid" and p["r"] >= 2048]
        self.assertIn((1, 8192), hot_pts)
        self.assertIn((1, 16384), hot_pts)

    def test_fit_roofline_hot_expert_penalty_and_b300_compat(self):
        for E, K, world in [(256, 8, 8), (256, 6, 8), (128, 4, 8), (512, 10, 8), (512, 10, 4)]:
            pts = cc.design_roofline(E, K, world, 16384)
            hot_pts = [p for p in pts if p["kind"] == "grid" and p["r"] >= 2048]
            self.assertEqual(len(hot_pts), 2, (E, K, world, hot_pts))
            for p in hot_pts:
                gtk, s = cm.grid_topk(E, K, world, p["a"], p["r"])
                self.assertLessEqual(s, 16384)
                f0 = cm.features_from_topk(gtk, E, world, [32, 64, 128])[0]
                self.assertEqual(f0["hot_rows"], p["r"])

        pts_d = cc.design_roofline(256, 8, 8, 16384)
        v_hot = cm.Variant("h32x64", {"WEAVE_GEMM1_CONFIG": "32", "WEAVE_GEMM2_CONFIG": "64"}, 32, block_m2=64)
        v_clean = cm.Variant("h_split", {}, 64)
        true_hot = cm.Variant("th", {}, 32, block_m2=64, t0_us=56.0, tau_us=1.0, tau_extra_us=0.1,
                              tau_extra2_us=0.05, gamma_us=0.032, psi_us=0.003, dup_us=0.0,
                              overlap_inv_p=0.9, hot_us=0.012)
        true_clean = cm.Variant("tc", {}, 64, t0_us=76.0, tau_us=1.0, tau_extra_us=0.65,
                                gamma_us=0.020, psi_us=0.009, dup_us=0.009,
                                overlap_inv_p=0.95, hot_us=0.0)
        mpts = []
        for p in pts_d:
            gtk, _ = (cm.grid_topk(256, 8, 8, p["a"], p["r"]) if p["kind"] == "grid"
                      else cm.grid_topk_comm(256, 8, 8, p["a"], p["t_r"], p["kr"]) if p["kind"] == "comm"
                      else cm.grid_topk_concentrated(256, 8, 8, p["a"], p["t_r"]))
            f = cm.features_from_topk(gtk, 256, 8, [32, 64, 128])[0]
            mpts.append(dict(feat=f, us={
                "h32x64": cm.predict_features(true_hot, [f]).us,
                "h_split": cm.predict_features(true_clean, [f]).us,
            }))
        cm.fit_roofline_group([v_clean, v_hot], mpts)
        self.assertAlmostEqual(v_hot.hot_us, 0.012, delta=0.0015)
        self.assertLess(v_clean.hot_us, 0.001)
        self.assertLess(v_hot.fit["rms_rel"], 0.01)
        self.assertLess(v_clean.fit["rms_rel"], 0.01)

        legacy_pts = [dict(feat={k: v for k, v in m["feat"].items() if k != "hot_rows"},
                           us=m["us"]["h_split"]) for m in mpts]
        coef_leg = cm.fit_variant_roofline(legacy_pts, 64)
        self.assertEqual(coef_leg["hot"], 0.0)
        self.assertIn("hot", coef_leg["dropped"])

        old_rows = [[32, 1024, 32, 32, 896, 512]]
        new_rows = [[32, 1024, 32, 32, 896, 512, 777]]
        self.assertEqual(at._unpack_feature_rows(old_rows, (32, 64), True)[0]["hot_rows"], 0)
        self.assertEqual(at._unpack_feature_rows(new_rows, (32, 64), True)[0]["hot_rows"], 777)
        self.assertEqual(at._unpack_feature_rows([[32, 1024, 32, 555]], (32,), False)[0]["hot_rows"], 555)

if __name__ == "__main__":
    unittest.main()
