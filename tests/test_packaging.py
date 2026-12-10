"""Real distribution archives and an isolated, source-tree-free install smoke."""
from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import venv
import zipfile
from pathlib import Path

import pytest

from runtime import api

ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = (("B300", "sm103"), ("H20", "sm90"), ("MI308X", "gfx942"))
REQUIRED = {
    "planner/csrc/costmodel.hpp",
    "kernels/sm103/include/weave/sm103/ported/impls/mega_moe_kernel_body.cuh",
    "kernels/gfx942/include/weave/gfx942/ported/ep8/megamoe_amd_ep8_kernel_body.cuh",
}


def _expected_assets() -> set[str]:
    assets = {path.relative_to(ROOT).as_posix()
              for path in (ROOT / "probe" / "profiles").glob("*.json")}
    assets.update(path.relative_to(ROOT).as_posix()
                  for path in (ROOT / "planner" / "csrc").glob("*")
                  if path.suffix in {".hpp", ".cpp"})
    assets.update(path.relative_to(ROOT).as_posix()
                  for path in (ROOT / "kernels").rglob("*")
                  if path.is_file() and "include" in path.parts
                  and path.suffix in {".cuh", ".hpp", ".h", ".hip"})
    assert REQUIRED <= assets
    return assets


@pytest.fixture(scope="session")
def archives(tmp_path_factory) -> tuple[Path, Path]:
    work = tmp_path_factory.mktemp("real_distributions")
    out = work / "dist"
    subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(out), str(ROOT)],
        cwd=work, check=True,
    )
    wheels, sdists = list(out.glob("*.whl")), list(out.glob("*.tar.gz"))
    assert len(wheels) == len(sdists) == 1
    return wheels[0], sdists[0]


def test_sdist_and_wheel_bundle_every_profile_cpp_source_and_kernel_header(archives):
    wheel, sdist = archives
    with zipfile.ZipFile(wheel) as archive:
        wheel_names = set(archive.namelist())
    with tarfile.open(sdist, "r:gz") as archive:
        sdist_names = {name.split("/", 1)[1] for name in archive.getnames() if "/" in name}
    expected = _expected_assets()
    assert not sorted(expected - wheel_names), sorted(expected - wheel_names)
    assert not sorted(expected - sdist_names), sorted(expected - sdist_names)


def test_wheel_installs_and_runs_in_an_isolated_venv(archives, tmp_path):
    wheel, _sdist = archives
    target = tmp_path / "verify"
    assert ROOT not in target.parents
    venv.EnvBuilder(with_pip=True).create(target)
    python = target / "bin" / "python"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    subprocess.run(
        [str(python), "-m", "pip", "install", "--no-deps", "--no-index", str(wheel)],
        cwd=tmp_path, env=env, check=True,
    )
    info = subprocess.run(
        [str(target / "bin" / "weave-info")], cwd=tmp_path, env=env,
        check=True, text=True, capture_output=True,
    ).stdout
    assert "version: 1.0.0" in info
    assert "probe, planner, kernels, runtime" in info
    assert "dynamic knobs (5)" in info
    plan = subprocess.run(
        [str(target / "bin" / "weave-plan"), "--platform", "B300",
         "--model", "default", "--S", "2048", "--zipf", "1.1"],
        cwd=tmp_path, env=env, check=True, text=True, capture_output=True,
    ).stdout
    for text in ("WEAVE_BM=", "WEAVE_DISPATCH_ACTIVE_SMS=", "WEAVE_V_HEAD=",
                 "WEAVE_SCATTER_OWNER=", "bn=", "bk=", "main_stages=",
                 "epi_stages=", "epi_m=", "epi_n=", "epi_k=", "predicted_us="):
        assert text in plan
    code = """
import sys
from pathlib import Path
import kernels, planner, probe, runtime
from runtime.api import kernel_include_dir, select_plan
root = Path(sys.argv[1]).resolve()
for module in (planner, probe, runtime):
    assert root in Path(module.__file__).resolve().parents
assert kernel_include_dir('MI308X').is_dir()
plan, terms = select_plan('H20', S=512, zipf=0.0)
assert len(plan.knobs()) == 5 and terms['predicted_us'] > 0
print('isolated imports and planner: OK')
"""
    result = subprocess.run(
        [str(python), "-c", code, str(target)], cwd=tmp_path, env=env,
        check=True, text=True, capture_output=True,
    )
    assert "OK" in result.stdout


@pytest.mark.parametrize(("platform", "arch"), PLATFORMS)
def test_select_plan_supports_all_shipped_platforms(platform, arch):
    plan, terms = api.select_plan(platform, model="6144x3072", S=4096, zipf=1.1)
    assert plan.platform == arch
    assert len(plan.knobs()) == 5
    assert len(plan.gemm.as_dict()) == 7
    assert terms["predicted_us"] > 0.0
    assert api.kernel_include_dir(platform).is_dir()


def test_public_version_profiles_and_cpp_builder(tmp_path):
    assert api.__version__ == "1.0.0"
    assert set(api.available_profiles()) == {"sm103", "sm90", "gfx942"}
    engine = api.build_cpp_engine(tmp_path)
    assert Path(engine.library).is_file()
