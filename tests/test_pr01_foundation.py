import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "tools" / "ci" / "guard.py"
NCMG = ROOT / "tools" / "ci" / "ncmg.py"
PTXAS = ROOT / "tools" / "ci" / "check_ptxas.py"


def repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "ci@weave.local"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "weave-ci"], cwd=tmp_path, check=True)
    return tmp_path


def write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def commit(root: Path, message: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", message], cwd=root, check=True)
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                         capture_output=True, check=True)
    return out.stdout.strip()


def guard(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(GUARD), "--root", str(root), *args],
                          text=True, capture_output=True)


def ncmg(root: Path, base: str, head: str, test_cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(NCMG), "--root", str(root),
                           "--base", base, "--head", head, "--test-cmd", test_cmd],
                          text=True, capture_output=True)


def test_guard_rejects_unregistered_env(tmp_path):
    root = repo(tmp_path)
    write(root, "weave/bad.py", 'X = "WEAVE_BOGUS_MODE"\n')
    proc = guard(root, "--mode", "pre-commit")
    assert proc.returncode == 1
    assert "gate3" in proc.stdout and "WEAVE_BOGUS_MODE" in proc.stdout


def test_guard_rejects_over_300_lines(tmp_path):
    root = repo(tmp_path)
    write(root, "weave/big.py", "".join(f"x{i} = {i}\n" for i in range(301)))
    proc = guard(root, "--mode", "pre-commit")
    assert proc.returncode == 1
    assert "gate1" in proc.stdout
    assert "production_added_lines=301" in proc.stdout


def test_guard_rejects_file_over_500_lines(tmp_path):
    root = repo(tmp_path)
    write(root, "weave/long.py", "x = 1\n" * 501)
    proc = guard(root, "--mode", "pre-commit")
    assert proc.returncode == 1
    assert "gate2" in proc.stdout and "weave/long.py:501>500" in proc.stdout


def test_guard_rejects_fake_green_assert_true(tmp_path):
    root = repo(tmp_path)
    write(root, "tests/test_fake.py", "def test_fake():\n    assert True\n")
    proc = guard(root, "--mode", "pre-commit")
    assert proc.returncode == 1
    assert "gate4" in proc.stdout and "assert True" in proc.stdout


def test_guard_rejects_sealed_contract_tamper(tmp_path):
    root = repo(tmp_path)
    body = "def test_contract():\n    assert 1 + 1 == 2\n"
    write(root, "tests/test_contract.py", body)
    digest = hashlib.sha256(body.encode()).hexdigest()
    write(root, ".ci/sealed_contracts.json", json.dumps({"tests/test_contract.py": digest}))
    assert guard(root, "--mode", "pre-commit").returncode == 0
    write(root, "tests/test_contract.py", body + "# tampered\n")
    proc = guard(root, "--mode", "pre-commit")
    assert proc.returncode == 1
    assert "sealed contract tampered" in proc.stdout


def test_guard_rejects_getenv_outside_plan(tmp_path):
    root = repo(tmp_path)
    write(root, "weave/plan.py", "PUBLIC = 7\n")
    write(root, "weave/leak.py", 'import os\nX = os.getenv("WEAVE_V_HEAD")\n')
    proc = guard(root, "--mode", "pre-commit")
    assert proc.returncode == 1
    assert "getenv" in proc.stdout and "weave/leak.py" in proc.stdout


def test_guard_rejects_fragmented_header(tmp_path):
    root = repo(tmp_path)
    write(root, "csrc/weave/frag.hpp", "".join(f"#include <weave/h{i}.hpp>\n" for i in range(8)))
    proc = guard(root, "--mode", "pre-commit")
    assert proc.returncode == 1
    assert "gate5" in proc.stdout


def test_guard_invalid_ref_exits_2(tmp_path):
    root = repo(tmp_path)
    write(root, "weave/ok.py", "X = 1\n")
    commit(root, "base")
    proc = guard(root, "--mode", "ci-ratchet", "--base", "deadbeef", "--head", "HEAD")
    assert proc.returncode == 2
    assert "invalid ref" in proc.stdout


def test_guard_ratchet_accepts_small_clean_change(tmp_path):
    root = repo(tmp_path)
    write(root, "weave/ok.py", "X = 1\n")
    base = commit(root, "base")
    write(root, "weave/ok.py", "X = 1\nY = 2\n")
    head = commit(root, "head")
    proc = guard(root, "--mode", "ci-ratchet", "--base", base, "--head", head)
    assert proc.returncode == 0, proc.stdout
    assert "production_added_lines=1" in proc.stdout


def test_ncmg_rejects_fake_green(tmp_path):
    root = repo(tmp_path)
    write(root, "weave/core.py", "def f():\n    return 1\n")
    base = commit(root, "base")
    write(root, "tests/test_core.py", "from weave.core import f\n\ndef test_f():\n    assert f() == 1\n")
    head = commit(root, "head")
    cmd = f"{sys.executable} -m pytest -q tests/test_core.py"
    proc = ncmg(root, base, head, cmd)
    assert proc.returncode == 1
    assert "fake green" in proc.stdout


def test_ncmg_accepts_real_behavior_change(tmp_path):
    root = repo(tmp_path)
    write(root, "weave/core.py", "def f():\n    return 1\n")
    base = commit(root, "base")
    write(root, "weave/core.py", "def f():\n    return 2\n")
    write(root, "tests/test_core.py", "from weave.core import f\n\ndef test_f():\n    assert f() == 2\n")
    head = commit(root, "head")
    cmd = f"{sys.executable} -m pytest -q tests/test_core.py"
    proc = ncmg(root, base, head, cmd)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "base fails, head passes" in proc.stdout


def test_check_ptxas_self_test_on_real_nvcc():
    proc = subprocess.run([sys.executable, str(PTXAS), "--self-test"],
                          text=True, capture_output=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "clean spills=0" in proc.stdout
    assert "negative spills=" in proc.stdout
    assert "spill negative detected" in proc.stdout