"""Guard self-tests: every gate must reject the failure it exists to catch."""
import contextlib
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard_module = _load("weave_guard", "tools/ci/guard.py")
ncmg_module = _load("weave_ncmg", "tools/ci/ncmg.py")


class SimpleResult:
    def __init__(self, code, output=""):
        self.returncode = code
        self.stdout = output
        self.stderr = ""


class Repo:
    def __init__(self, path: Path):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)
        self.git("init", "-q")
        self.git("config", "user.email", "guard@example.com")
        self.git("config", "user.name", "guard")
        self.git("config", "commit.gpgsign", "false")

    def git(self, *args):
        proc = subprocess.run(["git", *args], cwd=self.path, text=True, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(f"git {args} rc={proc.returncode}: {proc.stderr[-800:]}")
        return proc

    def write(self, rel: str, text: str) -> None:
        target = self.path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def head(self) -> str:
        return self.git("rev-parse", "HEAD").stdout.strip()

    def commit(self, message: str = "c") -> str:
        self.git("add", "-A")
        proc = subprocess.run(["git", "commit", "-q", "-m", message], cwd=self.path,
                              text=True, capture_output=True)
        if proc.returncode != 0:
            if "nothing to commit" not in (proc.stdout + proc.stderr):
                raise RuntimeError(f"git commit failed: {proc.stdout[-300:]}{proc.stderr[-300:]}")
            return self.head()
        return self.head()


def guard(repo: Repo, base: str, head: str):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = guard_module.main(["--mode", "ci-ratchet", "--base", base, "--head", head,
                                  "--root", str(repo.path)])
    return SimpleResult(code, buffer.getvalue())


def clean_repo(tmp_path: Path) -> Repo:
    repo = Repo(tmp_path / "repo")
    repo.write("probe/__init__.py", "")
    repo.write("runtime/__init__.py", "")
    repo.write("tests/test_x.py", "def test_x():\n    assert 1 + 1 == 2\n")
    repo.commit("base")
    return repo


def test_clean_tree_passes(tmp_path):
    repo = clean_repo(tmp_path)
    base = repo.commit()
    repo.write("runtime/extra.py", "VALUE = 1\n")
    head = repo.commit()
    proc = guard(repo, base, head)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_unregistered_knob_is_rejected(tmp_path):
    repo = clean_repo(tmp_path)
    base = repo.commit()
    repo.write("runtime/turbo.py", "FLAG = 'WEAVE_TURBO'\n")
    head = repo.commit()
    proc = guard(repo, base, head)
    assert proc.returncode == 1 and "WEAVE_TURBO" in proc.stdout


def test_environment_read_outside_the_plan_is_rejected(tmp_path):
    repo = clean_repo(tmp_path)
    base = repo.commit()
    repo.write("runtime/env.py", "import os\nX = os.environ.get('WEAVE_BM')\n")
    head = repo.commit()
    proc = guard(repo, base, head)
    assert proc.returncode == 1 and "getenv" in proc.stdout


def test_the_plan_may_read_the_environment(tmp_path):
    repo = clean_repo(tmp_path)
    repo.write("planner/plan.py", "import os\nX = os.environ.get('WEAVE_BM')\n")
    repo.write("planner/csrc/plan.hpp", "// plan\n")
    repo.write("kernels/sm103/include/weave/sm103/ported/a.cuh", "// ported\n")
    repo.write(".ci/ported_manifest.json", json.dumps({"files": {
        "kernels/sm103/include/weave/sm103/ported/a.cuh": {
            "lines": 1, "limit": 600,
            "sha256": hashlib.sha256(b"// ported\n").hexdigest()}}}, indent=2) + "\n")
    base = repo.commit()
    repo.write("runtime/extra.py", "VALUE = 2\n")
    head = repo.commit()
    proc = guard(repo, base, head)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_line_limit_is_enforced(tmp_path):
    repo = clean_repo(tmp_path)
    base = repo.commit()
    repo.write("runtime/long.py", "\n".join(f"V{i} = {i}" for i in range(501)) + "\n")
    head = repo.commit()
    proc = guard(repo, base, head)
    assert proc.returncode == 1 and ">500" in proc.stdout


def test_ported_ratchet_allows_oversize_but_not_tampering(tmp_path):
    repo = clean_repo(tmp_path)
    body = "\n".join(f"// line {i}" for i in range(620)) + "\n"
    rel = "kernels/sm103/include/weave/sm103/ported/big.cuh"
    repo.write(rel, body)
    manifest = {"files": {rel: {"lines": 620, "limit": 620,
                                "sha256": hashlib.sha256(body.encode()).hexdigest()}}}
    repo.write(".ci/ported_manifest.json", json.dumps(manifest, indent=2) + "\n")
    base = repo.commit()
    repo.write("runtime/extra.py", "VALUE = 3\n")
    head = repo.commit()
    assert guard(repo, base, head).returncode == 0

    base = head
    repo.write(rel, body + "// tampered\n")
    head = repo.commit()
    proc = guard(repo, base, head)
    assert proc.returncode == 1 and "stale_ported" in proc.stdout

    base = head
    manifest["files"][rel]["sha256"] = hashlib.sha256((body + "// tampered\n").encode()).hexdigest()
    manifest["files"][rel]["limit"] = 700
    repo.write(".ci/ported_manifest.json", json.dumps(manifest, indent=2) + "\n")
    head = repo.commit()
    proc = guard(repo, base, head)
    assert proc.returncode == 1 and "ratchet widened" in proc.stdout


def test_in_body_include_is_rejected(tmp_path):
    repo = clean_repo(tmp_path)
    base = repo.commit()
    repo.write("runtime/bad.cuh",
               "void f() {\n#include <weave/x/y.cuh>\n}\n")
    head = repo.commit()
    proc = guard(repo, base, head)
    assert proc.returncode == 1 and "in_body_includes=1" in proc.stdout


def test_namespace_scope_include_is_allowed(tmp_path):
    repo = clean_repo(tmp_path)
    base = repo.commit()
    repo.write("runtime/ok.cuh",
               "namespace weave {\n#include <weave/x/y.cuh>\n}\n")
    head = repo.commit()
    proc = guard(repo, base, head)
    assert proc.returncode == 0, proc.stdout


def test_fake_green_tests_are_rejected(tmp_path):
    repo = clean_repo(tmp_path)
    base = repo.commit()
    repo.write("tests/test_fake.py",
               "import pytest\n\ndef test_a():\n    pytest.skip('later')\n")
    head = repo.commit()
    proc = guard(repo, base, head)
    assert proc.returncode == 1 and "skip call" in proc.stdout


def test_sealed_contract_tamper_and_removal_are_rejected(tmp_path):
    repo = clean_repo(tmp_path)
    sealed = "tests/test_cpp_parity.py"
    body = "def test_contract():\n    assert 1 == 1\n"
    repo.write(sealed, body)
    repo.write("planner/cpp_bridge.py", "VALUE = 1\n")
    seal = hashlib.sha256(body.encode()).hexdigest()
    repo.write(".ci/sealed_contracts.json", json.dumps({sealed: seal}) + "\n")
    base = repo.commit()

    repo.write(sealed, body + "\n# drift\n")
    head = repo.commit()
    proc = guard(repo, base, head)
    assert proc.returncode == 1 and "tampered" in proc.stdout

    base = head
    repo.write(".ci/sealed_contracts.json", "{}\n")
    head = repo.commit()
    proc = guard(repo, base, head)
    assert proc.returncode == 1 and ("removed or resealed" in proc.stdout
                                     or "unsealed contract" in proc.stdout)


def test_layout_gate_rejects_a_legacy_production_root(tmp_path):
    repo = clean_repo(tmp_path)
    repo.write("planner/plan.py", "VALUE = 1\n")
    repo.write("planner/csrc/plan.hpp", "// plan\n")
    repo.write("kernels/sm103/include/weave/sm103/ported/a.cuh", "// ported\n")
    repo.write(".ci/ported_manifest.json", json.dumps({"files": {
        "kernels/sm103/include/weave/sm103/ported/a.cuh": {
            "lines": 1, "limit": 600,
            "sha256": hashlib.sha256(b"// ported\n").hexdigest()}}}) + "\n")
    base = repo.commit()
    repo.write("weave/legacy.py", "VALUE = 2\n")
    head = repo.commit()
    proc = guard(repo, base, head)
    assert proc.returncode == 1 and "legacy production root" in proc.stdout


def test_ncmg_skips_a_commit_without_production_changes(tmp_path):
    repo = clean_repo(tmp_path)
    base = repo.commit()
    repo.write("docs/readme.md", "hello\n")
    head = repo.commit()
    code = ncmg_module.main(["--base", base, "--head", head, "--test-cmd",
                             "python3 -m pytest -q", "--root", str(repo.path)])
    assert code == 0