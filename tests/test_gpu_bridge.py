"""Bridge and gate contract tests: fake mailbox semantics, red line, result JSON.

No network, no GPU and no sleeps: the mailbox CLI is exercised through the bridge's pure
helpers, and ``gpu_gate.sh`` is driven through its refusal paths only.
"""
import base64
import importlib.util
import json
import os
import subprocess
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "tools" / "ci" / "gpu_gate.sh"


def _load_bridge():
    spec = importlib.util.spec_from_file_location(
        "weave_agentmail_bridge", ROOT / "tools" / "ci" / "agentmail_gpu_bridge.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bridge = _load_bridge()


def test_pack_command_round_trips_under_the_windows_limit():
    script = "print('hello')\n" * 1000
    packed = bridge.pack_command(script)
    assert len(packed) < bridge.MAX_COMMAND
    blob = packed.split('base64.b64decode("', 1)[1].split('"', 1)[0]
    assert zlib.decompress(base64.b64decode(blob)).decode() == script


def test_parse_result_skips_noise_and_keeps_the_last_block():
    good = {"status": "pass", "real_test": {"status": "pass"}, "pass": True}
    text = ("noise\nGPU_CI_RESULT_BEGIN\n" + json.dumps({"status": "fail"}) +
            "\nGPU_CI_RESULT_END\nmore\nGPU_CI_RESULT_BEGIN\n" + json.dumps(good) +
            "\nGPU_CI_RESULT_END\n")
    assert bridge.parse_result(text) == good
    assert bridge.parse_result("no result here") is None
    assert bridge.parse_result("GPU_CI_RESULT_BEGIN\n{not json}\nGPU_CI_RESULT_END") is None


def test_normalize_result_fails_closed_on_the_red_line_and_fake_passes():
    banned = bridge.normalize_result({"status": "pass", "pass": True,
                                      "real_test": {"status": "pass"}, "gpu_ids": [0, 1]})
    assert banned["status"] == "error"
    fake = bridge.normalize_result({"status": "pass", "pass": True, "gpu_ids": [1],
                                    "real_test": {"status": "no_real_test"}})
    assert fake["status"] == "no_real_test"
    claimed = bridge.normalize_result({"status": "pass", "gpu_ids": [1]})
    assert claimed["status"] == "no_real_test"
    real = bridge.normalize_result({"status": "pass", "pass": True, "gpu_ids": [1, 2],
                                    "real_test": {"status": "pass"}})
    assert real["status"] == "pass"


def test_sanitize_redacts_credentials_and_tokens():
    text = "https://user:secret@github.com/x token=abcdef password=hunter2"
    clean = bridge.sanitize(text)
    assert "secret" not in clean and "abcdef" not in clean and "hunter2" not in clean
    assert "***" in clean


def test_remote_script_uses_only_the_allowlisted_cards_and_gpulock():
    ns = SimpleNamespace(repo=str(ROOT), state=None, log=None, mailbox="mb.py",
                         config="cfg", device="b300-mail-2", remote="origin",
                         ref="refs/heads/refactor/v1", layers="l2,l3", max_attempts=1,
                         push=False, no_push=True, retry_delay=0.0)
    box = bridge.Bridge(ns)
    script = box.remote_script("a" * 40, "l2", 1)
    assert "gpulock" in script and "-t 1100" in script
    allow = [line for line in script.splitlines() if line.startswith("ALLOW=")][0]
    cards = set(allow.split("'")[1].split())
    assert cards == {"1", "2", "4", "6", "7"}
    assert not cards & {"0", "3", "5"}
    assert "gpu_gate.sh" in script and "--" in script


def test_bridge_state_round_trips(tmp_path):
    ns = SimpleNamespace(repo=str(tmp_path), state=None, log=None, mailbox="mb.py",
                         config="cfg", device="d", remote="origin", ref="refs/heads/x",
                         layers="l2", max_attempts=1, push=False, no_push=True,
                         retry_delay=0.0)
    box = bridge.Bridge(ns)
    assert box.load_state() == {"seen": {}, "done": {}, "attempts": {}}
    state = box.load_state()
    state["seen"]["abc"] = True
    box.save_state(state)
    assert box.load_state()["seen"]["abc"] is True


def run_gate(args, env=None, tmp_path=None):
    merged = dict(os.environ)
    merged.update(env or {})
    merged["BASH_ENV"] = ""          # /etc/bash.bashrc probes nvidia-smi on every shell
    merged["ENV"] = ""
    if tmp_path is not None:
        bin_dir = Path(tmp_path) / "bin"
        bin_dir.mkdir(exist_ok=True)
        fake = bin_dir / "nvidia-smi"
        fake.write_text("#!/bin/sh\necho 'NVIDIA L20D'\n", encoding="utf-8")
        fake.chmod(0o755)
        merged["PATH"] = str(bin_dir) + os.pathsep + merged.get("PATH", "")
    return subprocess.run(["bash", str(GATE), *args], cwd=ROOT, text=True,
                          capture_output=True, env=merged, timeout=60)


def result_status(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))["status"]


def test_gate_refuses_to_run_outside_a_lease(tmp_path):
    out = tmp_path / "r.json"
    proc = run_gate(["l2", "sm103", str(out)], {"GPULOCK_GPUS": ""}, tmp_path)
    assert proc.returncode == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["status"] == "no_gpu_available"
    assert result["pass"] is False
    for key in ("cos", "max_abs_err", "v1_us", "v0_us", "ratio", "gpu_ids",
                "smoke", "real_test"):
        assert key in result
    assert "gpulock" in result["note"]


def test_gate_refuses_banned_cards(tmp_path):
    out = tmp_path / "r.json"
    proc = run_gate(["l2", "sm103", str(out)], {"GPULOCK_GPUS": "0"}, tmp_path)
    assert proc.returncode == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["status"] == "error"
    assert "banned" in result["note"]
    out2 = tmp_path / "r2.json"
    run_gate(["l2", "sm103", str(out2)], {"GPULOCK_GPUS": "5"}, tmp_path)
    assert json.loads(out2.read_text(encoding="utf-8"))["status"] == "error"


def test_gate_requires_two_cards_for_l3(tmp_path):
    out = tmp_path / "r.json"
    proc = run_gate(["l3", "sm103", str(out)], {"GPULOCK_GPUS": "1"}, tmp_path)
    assert proc.returncode == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["status"] == "no_gpu_available"
    assert "needs 2" in result["note"]


def test_gate_rejects_unknown_arguments(tmp_path):
    out = tmp_path / "r.json"
    proc = run_gate(["l9", "sm103", str(out)], {"GPULOCK_GPUS": "1"}, tmp_path)
    assert proc.returncode == 2
    assert result_status(out) == "error"