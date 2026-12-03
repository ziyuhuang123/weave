"""Pure-Python unit tests for scripts/release.py and setup.py packaging guards."""
from __future__ import annotations

import importlib.util
import io
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_release():
    spec = importlib.util.spec_from_file_location("weave_release_tested", ROOT / "scripts" / "release.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_fake_sdist(path: Path, extra_files: dict[str, bytes] | None = None) -> None:
    files: dict[str, bytes] = {
        "weave_moe-0.1.0/LICENSE": b"MIT\n",
        "weave_moe-0.1.0/NOTICE": b"Third-party notices\n",
        "weave_moe-0.1.0/README.md": b"# Weave\n",
        "weave_moe-0.1.0/pyproject.toml": b"[project]\nname='weave-moe'\n",
        "weave_moe-0.1.0/setup.py": b"# setup\n",
        "weave_moe-0.1.0/MANIFEST.in": b"include LICENSE\n",
        "weave_moe-0.1.0/scripts/generate_pyi.py": b"# pyi\n",
        "weave_moe-0.1.0/third-party/cutlass/LICENSE.txt": b"BSD-3\n",
        "weave_moe-0.1.0/weave_moe/mega/hwprobe/mb.cu": b"// cu\n",
        "weave_moe-0.1.0/weave_moe/mega/hwprobe/mb.hip": b"// hip\n",
        "weave_moe-0.1.0/csrc/python_api.cpp": b"// cpp\n",
    }
    for i in range(100):
        files[f"weave_moe-0.1.0/third-party/cutlass/include/cute/h{i}.hpp"] = b"// h\n"
    for i in range(600):
        files[f"weave_moe-0.1.0/third-party/cutlass/include/cutlass/h{i}.h"] = b"// h\n"
    for i in range(20):
        files[f"weave_moe-0.1.0/third-party/deep_jit/include/h{i}.hpp"] = b"// h\n"
    for i in range(28):
        files[f"weave_moe-0.1.0/weave_moe/mega/profiles/p{i}.json"] = b"{}\n"
    for i in range(15):
        files[f"weave_moe-0.1.0/weave_moe/include/deep_gemm/impls/amd/ep8/f{i}.hpp"] = b"// a\n"
    files["weave_moe-0.1.0/weave_moe/include/deep_gemm/impls/amd/ep8/build_one.sh"] = b"#!/bin/bash\n"
    if extra_files:
        files.update(extra_files)
    with tarfile.open(path, "w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def _make_fake_wheel(path: Path, extra_files: dict[str, bytes] | None = None) -> None:
    files: dict[str, bytes] = {
        "weave_moe/__init__.py": b"__version__ = '0.1.0'\n",
        "weave_moe/_C.pyi": b"# stub\n",
        "weave_moe/THIRD_PARTY_LICENSES": b"NOTICE\n",
        "weave_moe-0.1.0.dist-info/licenses/LICENSE": b"MIT\n",
        "weave_moe/mega/hwprobe/mb.cu": b"// cu\n",
        "weave_moe/mega/hwprobe/mb.hip": b"// hip\n",
    }
    for i in range(28):
        files[f"weave_moe/mega/profiles/p{i}.json"] = b"{}\n"
    for i in range(15):
        files[f"weave_moe/include/deep_gemm/impls/amd/ep8/f{i}.hpp"] = b"// a\n"
    if extra_files:
        files.update(extra_files)
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)


def test_release_check_sdist_accepts_clean_and_rejects_leaks(tmp_path: Path) -> None:
    rel = _load_release()
    clean = tmp_path / "weave_moe-0.1.0.tar.gz"
    _make_fake_sdist(clean)
    res = rel.check_sdist(clean)
    assert res["ok"] is True, res

    bad_dir = tmp_path / "bad_dir.tar.gz"
    _make_fake_sdist(bad_dir, {"weave_moe-0.1.0/results/secret.json": b"{}"})
    assert rel.check_sdist(bad_dir)["ok"] is False

    bad_crlf = tmp_path / "bad_crlf.tar.gz"
    _make_fake_sdist(
        bad_crlf,
        {"weave_moe-0.1.0/weave_moe/include/deep_gemm/impls/amd/ep8/build_one.sh": b"#!/bin/bash\r\necho hi\r\n"},
    )
    res_crlf = rel.check_sdist(bad_crlf)
    assert res_crlf["ok"] is False and res_crlf["crlf_sh"]

    bad_san = tmp_path / "bad_san.tar.gz"
    _make_fake_sdist(bad_san, {"weave_moe-0.1.0/weave_moe/leak.py": ("PATH = '" + "/" + "opt/conda/envs/x'\n").encode()})
    res_san = rel.check_sdist(bad_san)
    assert res_san["ok"] is False and res_san["sanitize_hits"]


def test_release_check_wheel_accepts_clean_rocm_and_rejects_leaks(tmp_path: Path) -> None:
    rel = _load_release()
    clean = tmp_path / "weave_moe-0.1.0-py3-none-any.whl"
    _make_fake_wheel(clean)
    res = rel.check_wheel(clean)
    assert res["ok"] is True and res["is_cuda_wheel"] is False

    bad = tmp_path / "bad.whl"
    _make_fake_wheel(bad, {"weave_moe/leak.py": ("SKU = '" + "L" + "20X_SAMPLE'\n").encode()})
    assert rel.check_wheel(bad)["ok"] is False


def test_setup_submodule_guard_fails_loudly_on_empty_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location("weave_setup_tested", ROOT / "setup.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setattr(mod, "current_dir", str(tmp_path))
    with pytest.raises(RuntimeError, match="git submodule update --init --recursive"):
        mod._require_submodules_for_cuda("sdist", allow_vendored=False)
