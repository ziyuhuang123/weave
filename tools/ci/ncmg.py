#!/usr/bin/env python3
"""NCMG: new tests must fail on base and pass on head (anti-fake-green)."""
import argparse, os, shutil, subprocess, sys, tempfile
from pathlib import Path
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
def git(root, *args, check=True):
    return subprocess.run(["git", *args], cwd=root, text=True, capture_output=True, check=check)
def run(cmd, cwd):
    env = dict(os.environ); env["PYTHONPATH"] = str(cwd)  # isolate from parent worktrees
    return subprocess.run(cmd, cwd=cwd, shell=True, text=True, capture_output=True, env=env)
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--test-cmd", required=True)
    ap.add_argument("--root", default=".")
    ns = ap.parse_args(argv)
    root = Path(ns.root).resolve()
    head = git(root, "rev-parse", "--verify", f"{ns.head}^{{commit}}", check=False)
    if head.returncode != 0: print(f"[ERROR] invalid head {ns.head!r}"); return 2
    head = head.stdout.strip()
    empty = ns.base == "EMPTY"
    base = None
    if not empty:
        raw = git(root, "rev-parse", "--verify", f"{ns.base}^{{commit}}", check=False)
        if raw.returncode != 0: print(f"[ERROR] invalid base {ns.base!r}"); return 2
        base = raw.stdout.strip()
    work = Path(tempfile.mkdtemp(prefix="weave_ncmg_"))
    base_dir, head_dir, registered = work / "base", work / "head", False  # temp roots
    try:
        if empty:
            base_dir.mkdir()
        else:
            git(root, "worktree", "add", "--detach", str(base_dir), base)
            registered = True
        for rel in [p for p in git(root, "diff", "--name-only", base or EMPTY_TREE, head).stdout.splitlines()
                    if p.startswith("tests/") and p.endswith(".py")]:
            dest = base_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(git(root, "show", f"{head}:{rel}").stdout, encoding="utf-8")
        fail_arm = run(ns.test_cmd, base_dir)
        print(f"[base] exit={fail_arm.returncode} (must be non-zero)")
        if fail_arm.returncode == 0:
            print("[FAIL] fake green: new tests already pass on base")
            return 1
        target = base_dir
        if empty:
            head_dir.mkdir()
            archive = subprocess.run(f"git archive {head} | tar -x -C {head_dir}", cwd=root,
                                     shell=True, text=True, capture_output=True)
            if archive.returncode != 0: print(f"[ERROR] archive failed: {archive.stderr}"); return 2
            target = head_dir
        else:
            git(base_dir, "checkout", "--detach", "-f", head)
        pass_arm = run(ns.test_cmd, target)
        print(f"[head] exit={pass_arm.returncode} (must be zero)")
        if pass_arm.returncode != 0:
            print("[FAIL] new tests do not pass on head")
            print(pass_arm.stdout[-4000:])
            print(pass_arm.stderr[-2000:])
            return 1
        print("[PASS] negative control satisfied: base fails, head passes")
        return 0
    finally:
        if registered:
            git(root, "worktree", "remove", "--force", str(base_dir), check=False)
        shutil.rmtree(work, ignore_errors=True)
if __name__ == "__main__":
    sys.exit(main())