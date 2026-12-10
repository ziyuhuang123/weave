#!/usr/bin/env python3
"""NCMG negative control: a NEW test file must fail on base and pass on head.

Runs only when this commit changes production code under one of the four production
directories and adds a test file, so a docs, CI or test-maintenance commit never pays
for a worktree pair.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
PROD_ROOTS = ("probe/", "planner/", "kernels/", "runtime/")


def git(root, *args, check=True):
    return subprocess.run(["git", *args], cwd=root, text=True, encoding="utf-8",
                          errors="replace", capture_output=True, check=check)


def run(cmd, cwd):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(cwd)
    return subprocess.run(cmd, cwd=cwd, shell=True, text=True, encoding="utf-8",
                          errors="replace", capture_output=True, env=env)


def resolve(root, ref, label):
    if ref == "EMPTY":
        return EMPTY_TREE
    proc = git(root, "rev-parse", "--verify", f"{ref}^{{commit}}", check=False)
    if proc.returncode != 0:
        if ref == EMPTY_TREE:
            return EMPTY_TREE
        print(f"[ERROR] invalid {label} {ref!r}")
        return None
    return proc.stdout.strip()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--test-cmd", required=True)
    ap.add_argument("--root", default=".")
    ns = ap.parse_args(argv)
    root = Path(ns.root).resolve()
    head, base = resolve(root, ns.head, "head"), resolve(root, ns.base, "base")
    if head is None or base is None:
        return 2
    changed = git(root, "diff", "--name-only", "--no-renames", base, head).stdout.splitlines()
    if not any(rel.startswith(PROD_ROOTS) for rel in changed):
        print("[SKIP] no production change: negative control not applicable")
        return 0
    added = git(root, "diff", "--name-only", "--no-renames", "--diff-filter=A",
                base, head).stdout.splitlines()
    tests = [rel for rel in added if rel.startswith("tests/") and rel.endswith(".py")]
    if not tests:
        print("[SKIP] production changed but no NEW test file was added")
        return 0
    work = Path(tempfile.mkdtemp(prefix="weave_ncmg_"))
    base_dir, head_dir, registered = work / "base", work / "head", []
    try:
        if base == EMPTY_TREE:
            base_dir.mkdir()
        else:
            git(root, "worktree", "add", "--detach", base_dir.as_posix(), base)
            registered.append(base_dir)
        git(root, "worktree", "add", "--detach", head_dir.as_posix(), head)
        registered.append(head_dir)
        for rel in tests:
            blob = git(root, "show", f"{head}:{rel}", check=False)
            if blob.returncode != 0:
                continue
            dest = base_dir / Path(rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(blob.stdout, encoding="utf-8", errors="replace")
        command = f"{ns.test_cmd} {' '.join(tests)}"
        fail_arm = run(command, base_dir)
        print(f"[base] exit={fail_arm.returncode} (must be non-zero)")
        if fail_arm.returncode == 0:
            print("[FAIL] fake green: touched tests already pass on base")
            return 1
        pass_arm = run(command, head_dir)
        print(f"[head] exit={pass_arm.returncode} (must be zero)")
        if pass_arm.returncode != 0:
            print("[FAIL] touched tests do not pass on head")
            print(pass_arm.stdout[-4000:])
            print(pass_arm.stderr[-2000:])
            return 1
        print("[PASS] negative control satisfied: base fails, head passes")
        return 0
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"[ERROR] {exc}")
        return 2
    finally:
        for path in reversed(registered):
            git(root, "worktree", "remove", "--force", path.as_posix(), check=False)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())