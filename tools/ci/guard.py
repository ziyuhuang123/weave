#!/usr/bin/env python3
"""L0 mechanical guard: fail-closed ratchet for Weave V1 (stdlib only)."""
import argparse, ast, hashlib, json, re, subprocess, sys
from pathlib import Path
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
PUBLIC_KNOBS = {"WEAVE_DEDUP_MODE", "WEAVE_REG_PULL_BYTES", "WEAVE_WARP_SPLIT",
                "WEAVE_COMM_SMS", "WEAVE_V_HEAD", "WEAVE_SCATTER_OWNER",
                "WEAVE_DEBUG_OVERRIDE", "WEAVE_CI_STATUS_TOKEN"}
PROD_EXT = {".py", ".hpp", ".cpp", ".cu", ".cuh"}
LINE_LIMIT = {".py": 500, ".hpp": 500, ".cpp": 500, ".cu": 600, ".cuh": 600}
ENV_IN_USE = re.compile(r"\bWEAVE_[A-Z0-9_]+\b")
GETENV = re.compile(r"os\.environ|os\.getenv|\bgetenv\s*\(|std::getenv")
SKIP_DECORATOR = re.compile(r"(^|\.)(skip|skipif|xfail)$")
FRAGMENT_NAME = re.compile(r"(part|frag|chunk|piece|seg)[-_]?\d+\.(hpp|cuh)$")
class UsageError(Exception): pass
def git(root, *args, check=True):
    return subprocess.run(["git", *args], cwd=root, text=True, encoding="utf-8",
                          errors="replace", capture_output=True, check=check)
def resolve(root, ref):
    if not ref: raise UsageError("empty ref is not a commit")
    if ref in {"EMPTY", EMPTY_TREE}: return EMPTY_TREE
    p = git(root, "rev-parse", "--verify", f"{ref}^{{commit}}", check=False)
    if p.returncode != 0: raise UsageError(f"invalid ref {ref!r}: {p.stderr.strip()}")
    return p.stdout.strip()
def is_test(path): return path.startswith("tests/") or "/tests/" in path
def is_prod(path):
    return Path(path).suffix in PROD_EXT and not is_test(path) and not path.startswith(".ci/")
def bytes_at(root, ref, path):
    if ref == EMPTY_TREE: return b""
    if ref is None:
        f = root / path
        return f.read_bytes() if f.is_file() else b""
    return subprocess.run(["git", "show", f"{ref}:{path}"], cwd=root,
                          capture_output=True, check=False).stdout
def text_at(root, ref, path): return bytes_at(root, ref, path).decode("utf-8", "replace")
def paths_at(root, ref):
    if ref == EMPTY_TREE: return []
    if ref is None:
        return sorted(git(root, "ls-files", "--cached", "--others", "--exclude-standard").stdout.splitlines())
    return [x for x in git(root, "ls-tree", "-r", "--name-only", ref).stdout.splitlines() if x]
def py_stmts(text):
    try: return sum(isinstance(n, ast.stmt) for n in ast.walk(ast.parse(text)))
    except SyntaxError as exc: raise UsageError(f"unparsable Python: {exc}") from exc
def numstat(root, base, head):
    rows = {}
    if head is not None or base != EMPTY_TREE:
        args = ["diff", "--numstat", "--no-renames"]
        args += [base, head] if head is not None else ["HEAD"]
        rows = {p: (int(a) if a != "-" else 0, int(d) if d != "-" else 0)
                for a, d, p in (line.split("\t", 2) for line in git(root, *args).stdout.splitlines())}
    if head is None:
        for rel in git(root, "ls-files", "--others", "--exclude-standard").stdout.splitlines():
            rows[rel] = (len(text_at(root, None, rel).splitlines()), 0)
    return rows
def changed_paths(root, base, head):
    if head is not None:
        return git(root, "diff", "--name-only", "--no-renames", base, head).stdout.splitlines()
    paths = set(git(root, "diff", "--name-only", "--no-renames", "HEAD", check=False).stdout.splitlines())
    paths.update(git(root, "ls-files", "--others", "--exclude-standard").stdout.splitlines())
    return sorted(paths)
def fake_green(text):
    out = []
    try: tree = ast.parse(text)
    except SyntaxError as exc: return [f"unparsable test: {exc}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Constant) and node.test.value is True:
            out.append(f"line {node.lineno}: assert True")
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
            if name in {"skip", "skipif", "xfail"}: out.append(f"line {node.lineno}: {name} call")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                name = target.attr if isinstance(target, ast.Attribute) else target.id if isinstance(target, ast.Name) else ""
                if SKIP_DECORATOR.search(name): out.append(f"line {dec.lineno}: {name} decorator")
    return out
def load_seals(root, ref):
    raw = text_at(root, ref, ".ci/sealed_contracts.json")
    if not raw: return {}
    try: seals = json.loads(raw)
    except json.JSONDecodeError as exc: raise UsageError(f"invalid sealed contracts: {exc}") from exc
    if not isinstance(seals, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                         for k, v in seals.items()):
        raise UsageError("sealed contracts must map paths to SHA-256 strings")
    return seals
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pre-commit", "ci-ratchet"], required=True)
    ap.add_argument("--base"); ap.add_argument("--head"); ap.add_argument("--root", default=".")
    ns = ap.parse_args(argv)
    root = Path(ns.root).resolve()
    try:
        if ns.mode == "ci-ratchet":
            if not ns.base or not ns.head: raise UsageError("ci-ratchet requires --base and --head")
            base, head = resolve(root, ns.base), resolve(root, ns.head)
            if base == head: raise UsageError("empty diff between base and head")
        else:
            has_head = git(root, "rev-parse", "--verify", "HEAD", check=False).returncode == 0
            base, head = (resolve(root, "HEAD") if has_head else EMPTY_TREE), None
        files = paths_at(root, head)
        prod = [p for p in files if is_prod(p)]
        failures = []
        rows = numstat(root, base, head)
        if head is not None and not rows: raise UsageError("empty diff between base and head")
        gross = sum(a for p, (a, _d) in rows.items() if is_prod(p))
        net = sum(a - d for p, (a, d) in rows.items() if is_prod(p))
        stmt_net = sum(py_stmts(text_at(root, head, p)) - py_stmts(text_at(root, base, p))
                       for p, (a, d) in rows.items() if is_prod(p) and p.endswith(".py"))
        print(f"[gate1] production_added_lines={gross} production_net_lines={net} ast_stmt_added={stmt_net} limit=300")
        if net > 300: failures.append(f"gate1: production net lines {net} > 300")
        if stmt_net > 300: failures.append(f"gate1: AST statements {stmt_net} > 300")
        over = [f"{r}:{len(text_at(root, head, r).splitlines())}>{LINE_LIMIT[Path(r).suffix]}" for r in prod
                if len(text_at(root, head, r).splitlines()) > LINE_LIMIT[Path(r).suffix]]
        print(f"[gate2] files_over_limit={len(over)}")
        if over: failures.append("gate2: " + ", ".join(over))
        bad_env, leaks = [], []
        has_plan = "weave/plan.py" in files
        allowed_getenv = {"weave/plan.py", "csrc/weave/plan.hpp", "csrc/weave/plan.cpp"}
        for rel in prod:
            body = text_at(root, head, rel)
            bad_env.extend(f"{rel}:{n}" for n in sorted(set(ENV_IN_USE.findall(body)) - PUBLIC_KNOBS))
            if has_plan and rel.startswith(("weave/", "csrc/")) and rel not in allowed_getenv and GETENV.search(body):
                leaks.append(rel)
        print(f"[gate3] unregistered_env={len(bad_env)} getenv_leaks={len(leaks)}")
        if bad_env: failures.append("gate3 env: " + ", ".join(bad_env))
        if leaks: failures.append("gate3 getenv: " + ", ".join(leaks))
        bad_tests = []
        for rel in changed_paths(root, base, head):
            if is_test(rel) and rel.endswith(".py"):
                bad_tests.extend(f"{rel}:{r}" for r in fake_green(text_at(root, head, rel)))
        seals, old_seals = load_seals(root, head), load_seals(root, base)
        for rel, expected in sorted(old_seals.items()):
            if seals.get(rel) != expected: bad_tests.append(f"sealed contract removed or resealed: {rel}")
        for rel, expected in sorted(seals.items()):
            if hashlib.sha256(bytes_at(root, head, rel)).hexdigest() != expected:
                bad_tests.append(f"sealed contract tampered: {rel}")
        print(f"[gate4] fake_green={len(bad_tests)} sealed={len(seals)}")
        if bad_tests: failures.append("gate4: " + "; ".join(bad_tests))
        fragmented = []
        for rel in prod:
            if Path(rel).suffix in {".hpp", ".cuh"}:
                run = best = body_lines = 0
                for line in text_at(root, head, rel).splitlines():
                    run = run + 1 if re.match(r"^\s*#\s*include\b", line) else 0
                    best = max(best, run)
                    stripped = line.strip()
                    if stripped and not stripped.startswith(("#", "//", "/*", "*")): body_lines += 1
                if FRAGMENT_NAME.search(rel) or (best >= 4 and body_lines < 20): fragmented.append(rel)
        print(f"[gate5] fragmented_headers={len(fragmented)} (plan={'yes' if has_plan else 'no'})")
        if fragmented: failures.append("gate5: " + ", ".join(dict.fromkeys(fragmented)))
    except (UsageError, subprocess.CalledProcessError, OSError) as exc:
        print(f"[ERROR] {exc}")
        return 2
    if failures:
        for item in failures: print(f"[FAIL] {item}")
        return 1
    print("[PASS] all 5 gates")
    return 0
if __name__ == "__main__": sys.exit(main())
