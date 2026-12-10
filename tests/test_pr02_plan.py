import os
import subprocess
import sys
from pathlib import Path

import pytest

from weave.plan import PUBLIC_KNOBS, WeavePlan, parse_plan_from_env

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "tools" / "ci" / "guard.py"


def test_defaults_are_zero_env_and_hwmodel():
    plan = parse_plan_from_env({})
    assert plan == WeavePlan()
    assert plan.source == "hwmodel"
    assert (plan.dedup_mode, plan.reg_pull_bytes, plan.warp_split) == (0, 2048, "auto")
    assert (plan.comm_sms, plan.v_head, plan.scatter_owner) == (0, 0, "auto")
    assert plan.debug_override == ""


def test_all_seven_public_knobs_override():
    plan = parse_plan_from_env({
        "WEAVE_DEDUP_MODE": "1",
        "WEAVE_REG_PULL_BYTES": "4096",
        "WEAVE_WARP_SPLIT": "4-4",
        "WEAVE_COMM_SMS": "148",
        "WEAVE_V_HEAD": "64",
        "WEAVE_SCATTER_OWNER": "comm_only",
        "WEAVE_DEBUG_OVERRIDE": '{"z": 0, "a": [1, 2]}',
    })
    assert plan.dedup_mode == 1
    assert plan.reg_pull_bytes == 4096
    assert plan.warp_split == "4-4"
    assert plan.comm_sms == 148
    assert plan.v_head == 64
    assert plan.scatter_owner == "comm_only"
    assert plan.debug_override == '{"a":[1,2],"z":0}'
    assert plan.source == "env"
    assert len(PUBLIC_KNOBS) == 7


def test_partial_env_marks_source_env():
    assert parse_plan_from_env({"WEAVE_V_HEAD": "8"}).source == "env"
    assert parse_plan_from_env({"WEAVE_V_HEAD": "8"}).v_head == 8


@pytest.mark.parametrize("key,value", [
    ("WEAVE_DEDUP_MODE", "2"),
    ("WEAVE_REG_PULL_BYTES", "1000"),
    ("WEAVE_WARP_SPLIT", "4d4n8"),
    ("WEAVE_COMM_SMS", "149"),
    ("WEAVE_V_HEAD", "65"),
    ("WEAVE_SCATTER_OWNER", "epilogue"),
    ("WEAVE_DEBUG_OVERRIDE", "[1, 2]"),
    ("WEAVE_DEBUG_OVERRIDE", "{broken"),
])
def test_invalid_knob_values_raise_value_error(key, value):
    with pytest.raises(ValueError, match=key):
        parse_plan_from_env({key: value})


def test_eighth_weave_knob_is_rejected():
    with pytest.raises(ValueError, match="unregistered WEAVE_"):
        parse_plan_from_env({"WEAVE_TURBO": "1"})


def test_frozen_plan_evolve_keeps_type():
    plan = WeavePlan().evolve(comm_sms=32)
    assert isinstance(plan, WeavePlan) and plan.comm_sms == 32
    with pytest.raises(Exception):
        plan.comm_sms = 1


def _compile_cpp(tmp_path: Path) -> Path:
    source = tmp_path / "check.cpp"
    source.write_text(
        '#include <weave/plan.hpp>\n#include <iostream>\n'
        'int main() { auto p = weave::parse_plan_from_env();\n'
        '  std::cout << p.dedup_mode << " " << p.reg_pull_bytes << " " << int(p.warp_split)\n'
        '            << " " << p.comm_sms << " " << p.v_head << " " << int(p.scatter_owner)\n'
        '            << " " << p.source << "\\n"; }\n', encoding="utf-8")
    binary = tmp_path / "check"
    subprocess.run(["g++", "-std=c++17", "-I", str(ROOT / "csrc"), str(source),
                    "-o", str(binary)], check=True, capture_output=True, text=True)
    return binary


def _clean_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("WEAVE_")}
    env.update(extra)
    return env


def test_cpp_plan_header_compiles_and_parses(tmp_path):
    binary = _compile_cpp(tmp_path)
    default = subprocess.run([str(binary)], env=_clean_env(), text=True,
                             capture_output=True, check=True)
    assert default.stdout.strip() == "0 2048 0 0 0 0 hwmodel"
    override = subprocess.run([str(binary)], env=_clean_env(
        WEAVE_DEDUP_MODE="1", WEAVE_REG_PULL_BYTES="4096",
        WEAVE_WARP_SPLIT="4-4", WEAVE_SCATTER_OWNER="comm_only"), text=True,
        capture_output=True, check=True)
    assert override.stdout.strip() == "1 4096 4 0 0 2 env"


def test_cpp_plan_header_rejects_invalid_value(tmp_path):
    binary = _compile_cpp(tmp_path)
    proc = subprocess.run([str(binary)], env=_clean_env(WEAVE_DEDUP_MODE="2"),
                          text=True, capture_output=True)
    assert proc.returncode != 0
    assert "invalid WEAVE_DEDUP_MODE" in proc.stderr


def test_guard_blocks_getenv_outside_plan(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
    (repo / "weave").mkdir(parents=True)
    (repo / "weave" / "plan.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "weave" / "leak.py").write_text("import os\nX = os.getenv('WEAVE_V_HEAD')\n",
                                            encoding="utf-8")
    proc = subprocess.run([sys.executable, str(GUARD), "--root", str(repo),
                           "--mode", "pre-commit"], text=True, capture_output=True)
    assert proc.returncode == 1
    assert "weave/leak.py" in proc.stdout and "gate3" in proc.stdout