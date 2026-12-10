"""PR-18 aggregate entry: the mandated `tests/test_pr18_*.py` glob lands here."""
import subprocess
from pathlib import Path

import pytest

from backends.gfx942.launcher import cost_model, formula_task_count, plan_header, wave_split
from weave.jit.include_parser import parse_closure
from weave.plan import WeavePlan

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ROOT / "backends" / "gfx942" / "include"
STAGES = INCLUDE / "weave" / "gfx942" / "fp8_stages.hpp"


def test_gfx942_stage_headers_are_angle_bracket_only():
    closure = parse_closure(STAGES, [INCLUDE])
    assert set(closure.digests) == {"weave/gfx942/fp8_stages.hpp",
                                    "weave/gfx942/hip_types.hpp"}
    for path in INCLUDE.rglob("*.hpp"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("#include"):
                assert line.startswith("#include <weave/")


def test_gfx942_stage_header_builds_as_plain_cxx(tmp_path):
    source = tmp_path / "gfx942_plain.cpp"
    source.write_text("#include <weave/gfx942/fp8_stages.hpp>\n"
                      "int main() { return weave::gfx942::compute_cus(1); }\n",
                      encoding="utf-8")
    subprocess.run(["g++", "-std=c++17", "-fsyntax-only", "-I", str(INCLUDE),
                    str(source)], check=True)


def test_gfx942_launcher_is_anchored_and_covers_ep8_ep16():
    model = cost_model()
    assert model.profile.arch == "gfx942" and model.profile.ep == 8
    assert model.profile.b_mem_gbps == pytest.approx(4392.34)
    assert model.profile.b_combine_gbps == pytest.approx(289.2099573821204)
    assert [wave_split(WeavePlan(warp_split=name))["compute_cus"]
            for name in ("0-8", "4-4", "8-0")] == [80, 40, 0]
    for ep in (8, 16):
        header = plan_header(WeavePlan(warp_split="0-8"), ep=ep, n_experts=ep,
                             n_tokens=32, hidden=16, inter=24, ring_slots=4)
        assert header["ep"] == ep and header["scatter_owner_code"] == 1
    assert formula_task_count([0, 17]) == 1