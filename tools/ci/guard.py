#!/usr/bin/env python3
"""L0 mechanical guard: fail-closed ratchet for Weave V1 (stdlib only)."""
import argparse, ast, hashlib, json, re, subprocess, sys
from pathlib import Path
PUBLIC_KNOBS = {"WEAVE_DEDUP_MODE", "WEAVE_REG_PULL_BYTES", "WEAVE_WARP_SPLIT",
                "WEAVE_COMM_SMS", "WEAVE_V_HEAD", "WEAVE_SCATTER_OWNER",
                "WEAVE_DEBUG_OVERRIDE"}
PROD_EXT = {".py", ".hpp", ".cpp", ".cu", ".cuh"}
LINE_LIMIT = {".py": 500, ".hpp": 500, ".cpp": 500, ".cu": 600, ".cuh": 600}
ENV_IN_USE = re.compile(r"\bWEAVE_[A-Z0-9_]+\b")
GETENV = re.compile(r"os\.environ|os\.getenv|\bgetenv\s*\(|std::getenv")
SKIP_DECORATOR = re.compile(r"(^|\.)(skip|skipif|xfail)$")
def git(root, *args, check=True):
    return subprocess.run(["git", *args], cwd=root, text=True, capture_output=True, check=check)
def resolve(root, ref):
    if not ref or ref == "EMPTY": raise ValueError("empty ref is not a commit")
    p = git(root, "rev-parse", "--verify", f"{ref}^{{commit}}", check=False)
    if p.returncode != 0:
        raise ValueError(f"invalid ref {ref!r}: {p.stderr.strip()}")
    return p.stdout.strip()
def is_test(path):
    return path.startswith("tests/") or "/tests/" in path
def is_prod(path):
    return Path(path).suffix in PROD_EXT and not is_test(path) and not path.startswith(".ci/")
def text_at(root, ref, path):
    if ref is None:
        f = root / path
        return f.read_text(encoding="utf-8") if f.is_file() else ""
    p = git(root, "show", f"{ref}:{path}", check=False)
    return p.stdout if p.returncode == 0 else ""
def paths_at(root, ref):
    if ref is None:
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
                      and "__pycache__" not in p.as_posix() and not p.relative_to(root).as_posix().startswith(".git/"))
    return [x for x in git(root, "ls-tree", "-r", "--name-only", ref).stdout.splitlines() if x]
def py_stmts(text):
    try:
        return sum(isinstance(n, ast.stmt) for n in ast.walk(ast.parse(text)))
    except SyntaxError:
        return 0
def added_lines(root, base, head):
    out = {}
    if base and head:
        for line in git(root, "diff", "--numstat", base, head).stdout.splitlines():
            parts = line.split("\t")
            if len(parts) == 3 and parts[0] != "-" and is_prod(parts[2]): out[parts[2]] = int(parts[0])
        return out
    if base:
        p = git(root, "diff", "--numstat", "HEAD", check=False)
        if p.returncode == 0:
            for line in p.stdout.splitlines():
                parts = line.split("\t")
                if len(parts) == 3 and parts[0] != "-" and is_prod(parts[2]): out[parts[2]] = int(parts[0])
    for rel in git(root, "ls-files", "--others", "--exclude-standard").stdout.splitlines():
        if is_prod(rel):
            out[rel] = len((root / rel).read_text(encoding="utf-8").splitlines())
    return out
def changed_paths(root, base, head):
    if base and head:
        return [x for x in git(root, "diff", "--name-only", base, head).stdout.splitlines() if x]
    paths = set(git(root, "diff", "--name-only", "HEAD", check=False).stdout.splitlines())
    paths.update(git(root, "ls-files", "--others", "--exclude-standard").stdout.splitlines())
    return sorted(paths)
def fake_green(text):
    out = []
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return [f"unparsable test: {exc}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Constant) and node.test.value is True:
            out.append(f"line {node.lineno}: assert True")
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
            if name in {"skip", "skipif", "xfail"}:
                out.append(f"line {node.lineno}: {name} call")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if isinstance(target, ast.Attribute) and SKIP_DECORATOR.search(target.attr):
                    out.append(f"line {dec.lineno}: {target.attr} decorator")
    return out
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pre-commit", "ci-ratchet"], required=True)
    ap.add_argument("--base")
    ap.add_argument("--head")
    ap.add_argument("--root", default=".")
    ns = ap.parse_args(argv)
    root = Path(ns.root).resolve()
    try:
        if ns.mode == "ci-ratchet":
            if not ns.base or not ns.head:
                raise ValueError("ci-ratchet requires --base and --head")
            base, head = resolve(root, ns.base), resolve(root, ns.head)
        else:
            has_head = git(root, "rev-parse", "--verify", "HEAD", check=False).returncode == 0
            base, head = (resolve(root, "HEAD") if has_head else None), None
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 2
    files = paths_at(root, head)
    prod = [p for p in files if is_prod(p)]
    failures = []
    added = added_lines(root, base, head)
    net = sum(added.values())
    stmt_net = sum(max(0, py_stmts(text_at(root, head, r)) - (py_stmts(text_at(root, base, r)) if base else 0))
                   for r in added if r.endswith(".py"))
    print(f"[gate1] production_added_lines={net} ast_stmt_added={stmt_net} limit=300")
    if net > 300: failures.append(f"gate1: production lines {net} > 300")
    if stmt_net > 300: failures.append(f"gate1: AST statements {stmt_net} > 300")
    over = [f"{r}:{len(text_at(root, head, r).splitlines())}>{LINE_LIMIT[Path(r).suffix]}" for r in prod
            if len(text_at(root, head, r).splitlines()) > LINE_LIMIT[Path(r).suffix]]
    print(f"[gate2] files_over_limit={len(over)}")
    if over:
        failures.append("gate2: " + ", ".join(over))
    bad_env, leaks = [], []
    has_plan = "weave/plan.py" in files
    allowed_getenv = {"weave/plan.py", "csrc/weave/plan.hpp", "csrc/weave/plan.cpp"}
    for rel in prod:
        body = text_at(root, head, rel)
        bad_env.extend(f"{rel}:{n}" for n in sorted(set(ENV_IN_USE.findall(body)) - PUBLIC_KNOBS))
        in_plan_scope = has_plan and (rel.startswith("weave/") or rel.startswith("csrc/"))
        if in_plan_scope and rel not in allowed_getenv and GETENV.search(body):
            leaks.append(rel)
    print(f"[gate3] unregistered_env={len(bad_env)} getenv_leaks={len(leaks)}")
    if bad_env: failures.append("gate3 env: " + ", ".join(bad_env))
    if leaks: failures.append("gate3 getenv: " + ", ".join(leaks))
    bad_tests, seals = [], {}
    for rel in changed_paths(root, base, head):
        if is_test(rel) and rel.endswith(".py"):
            bad_tests.extend(f"{rel}:{r}" for r in fake_green(text_at(root, head, rel)))
    raw = text_at(root, head, ".ci/sealed_contracts.json")
    if raw:
        try:
            seals = json.loads(raw)
        except json.JSONDecodeError as exc:
            bad_tests.append(f".ci/sealed_contracts.json: invalid JSON ({exc})")
    for rel, expected in sorted(seals.items()):
        body = text_at(root, head, rel)
        if hashlib.sha256(body.encode("utf-8")).hexdigest() != expected:
            bad_tests.append(f"sealed contract tampered: {rel}")
    print(f"[gate4] fake_green={len(bad_tests)} sealed={len(seals)}")
    if bad_tests: failures.append("gate4: " + "; ".join(bad_tests))
    fragmented = []
    for rel in prod:
        if Path(rel).suffix in {".hpp", ".cuh"}:
            run = 0
            for line in text_at(root, head, rel).splitlines():
                run = run + 1 if line.strip().startswith("#include") else 0
                if run >= 8:
                    fragmented.append(rel)
                    break
    print(f"[gate5] fragmented_headers={len(fragmented)} (plan={'yes' if has_plan else 'no'})")
    if fragmented: failures.append("gate5: " + ", ".join(fragmented))
    if failures:
        for item in failures:
            print(f"[FAIL] {item}")
        return 1
    print("[PASS] all 5 gates")
    return 0
if __name__ == "__main__":
    sys.exit(main())