#!/usr/bin/env python3
"""NCMG: new tests must fail on base and pass on head (anti-fake-green)."""
import argparse, os, shutil, subprocess, sys, tempfile
from pathlib import Path
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
def git(root, *args, check=True):
    return subprocess.run(["git", *args], cwd=root, text=True, encoding="utf-8",
                          errors="replace", capture_output=True, check=check)
def run(cmd, cwd):
    env = dict(os.environ); env["PYTHONPATH"] = str(cwd)
    return subprocess.run(cmd, cwd=cwd, shell=True, text=True, encoding="utf-8",
                          errors="replace", capture_output=True, env=env)
def resolve(root, ref, label):
    if ref == "EMPTY": return EMPTY_TREE
    p = git(root, "rev-parse", "--verify", f"{ref}^{{commit}}", check=False)
    if p.returncode != 0 and ref != EMPTY_TREE:
        print(f"[ERROR] invalid {label} {ref!r}")
        return None
    return p.stdout.strip() if p.returncode == 0 else ref
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--test-cmd", required=True)
    ap.add_argument("--root", default=".")
    ns = ap.parse_args(argv)
    root = Path(ns.root).resolve()
    head, base = resolve(root, ns.head, "head"), resolve(root, ns.base, "base")
    if head is None or base is None: return 2
    work = Path(tempfile.mkdtemp(prefix="weave_ncmg_"))
    base_dir, head_dir, registered = work / "base", work / "head", []
    try:
        if base == EMPTY_TREE: base_dir.mkdir()
        else:
            git(root, "worktree", "add", "--detach", base_dir.as_posix(), base)
            registered.append(base_dir)
        git(root, "worktree", "add", "--detach", head_dir.as_posix(), head)
        registered.append(head_dir)
        tests = []
        for rel in git(root, "diff", "--name-only", "--no-renames", base, head).stdout.splitlines():
            if not (rel.startswith("tests/") and rel.endswith(".py")): continue
            blob = git(root, "show", f"{head}:{rel}", check=False)
            if blob.returncode != 0: continue
            dest = base_dir / Path(rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(blob.stdout, encoding="utf-8", errors="replace")
            tests.append(rel)
        if not tests:
            print("[ERROR] no changed tests present at head")
            return 2
        fail_arm = run(ns.test_cmd, base_dir)
        print(f"[base] exit={fail_arm.returncode} (must be non-zero)")
        if fail_arm.returncode == 0:
            print("[FAIL] fake green: new tests already pass on base")
            return 1
        pass_arm = run(ns.test_cmd, head_dir)
        print(f"[head] exit={pass_arm.returncode} (must be zero)")
        if pass_arm.returncode != 0:
            print("[FAIL] new tests do not pass on head")
            print(pass_arm.stdout[-4000:]); print(pass_arm.stderr[-2000:])
            return 1
        print("[PASS] negative control satisfied: base fails, head passes")
        return 0
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"[ERROR] {exc}")
        return 2
    finally:
        for path in reversed(registered): git(root, "worktree", "remove", "--force", path.as_posix(), check=False)
        shutil.rmtree(work, ignore_errors=True)
if __name__ == "__main__": sys.exit(main())
