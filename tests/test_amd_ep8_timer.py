from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEGA = ROOT / "weave_moe" / "mega"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_timer_resolves_each_arm_once(monkeypatch) -> None:
    package = types.ModuleType("amd_timer_test")
    package.__path__ = [str(MEGA)]
    monkeypatch.setitem(sys.modules, "amd_timer_test", package)
    _load("amd_timer_test.amd_co", MEGA / "amd_co.py")
    _load("amd_timer_test.config", MEGA / "config.py")

    class Selection:
        def __init__(self, config, source):
            self.config = config
            self.source = source

    selector = types.ModuleType("amd_timer_test.selector")
    selector.Selection = Selection
    monkeypatch.setitem(sys.modules, "amd_timer_test.selector", selector)
    module = _load("amd_timer_test.amd_ep8", MEGA / "amd_ep8.py")

    class Event:
        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return 1.0

    torch = types.ModuleType("torch")
    torch.__path__ = []
    torch.cuda = types.SimpleNamespace(Event=lambda enable_timing: Event())
    distributed = types.ModuleType("torch.distributed")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", distributed)

    class Registry:
        def __init__(self):
            self.calls = 0

        def resolve_manual(self, model, env):
            self.calls += 1
            return {"model": model, "env": dict(env)}

    class Runtime:
        def __init__(self):
            self.registry = Registry()
            self.prepares = 0

        def prepare(self, y, l1, l2, selection, artifact):
            self.prepares += 1

        def launch_prepared(self):
            pass

    runtime = Runtime()
    workload = types.SimpleNamespace(
        runtime=runtime,
        buffer=types.SimpleNamespace(model_name="model"),
        y=object(), l1=object(), l2=object(), device_error=lambda: 0,
    )
    timer = module.AMDEP8Timer(workload, iters=2)
    timer._slot({"WEAVE_ADAPT_BM": "0"}, 2)
    timer._slot({"WEAVE_ADAPT_BM": "0"}, 2)
    assert runtime.registry.calls == 1
    assert runtime.prepares == 4
    timer._slot({"WEAVE_ADAPT_BM": "0", "WEAVE_GEMM1_CONFIG": "32"}, 2)
    assert runtime.registry.calls == 2
    prebuilt_env = {"WEAVE_GEMM1_CONFIG": "64"}
    prebuilt_key = tuple(sorted(prebuilt_env.items()))
    workload.buffer.prebuilt = {prebuilt_key: {"co": "prebuilt.co"}}
    timer._slot(prebuilt_env, 2)
    assert runtime.registry.calls == 2
