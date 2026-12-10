"""PR-18 aggregate entry: the mandated `tests/test_pr18_*.py` glob lands here."""
import subprocess
from pathlib import Path

from weave.jit.include_parser import parse_closure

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