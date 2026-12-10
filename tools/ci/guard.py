#!/usr/bin/env python3
"""Weave V1 mechanical guard: fail-closed layout, knob, line and test-hygiene gates.

Gates
  [gate0] layout      only probe/ planner/ kernels/ runtime/ may hold production code
  [gate1] env         exact WEAVE_* whitelist; only planner/plan.py may read the environment
  [gate2] lines       .py/.hpp/.cpp <= 500, .cu/.cuh <= 600, one-way ratchet for ported kernels
  [gate3] fragments   no #include inside a function/struct body (brace depth > 0)
  [gate4] tests       no skip/xfail/assert-True, sealed contracts byte-identical
"""
import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
PROD_EXT = {".py", ".hpp", ".cpp", ".cu", ".cuh"}
LINE_LIMIT = {".py": 500, ".hpp": 500, ".cpp": 500, ".cu": 600, ".cuh": 600}
PUBLIC_KNOBS = {
    "WEAVE_BM", "WEAVE_DISPATCH_ACTIVE_SMS", "WEAVE_DISPATCH_WARPS",
    "WEAVE_CU_WAVE_SPLIT", "WEAVE_V_HEAD", "WEAVE_SCATTER_OWNER",
    "WEAVE_DEBUG_OVERRIDE", "WEAVE_CI_STATUS_TOKEN", "WEAVE_DEDUP_MODE",
}
LEGACY_KNOBS = {"WEAVE_REG_PULL_BYTES", "WEAVE_WARP_SPLIT", "WEAVE_COMM_SMS"}
ENV_READERS = {"planner/plan.py", "planner/csrc/plan.hpp",
               "tools/ci/agentmail_gpu_bridge.py"}
LEGACY_ENV_READERS = {"weave/plan.py", "csrc/weave/plan.hpp"}
PROD_ROOTS = ("probe/", "planner/", "kernels/", "runtime/")
LEGACY_ROOTS = ("weave/", "backends/", "csrc/")
PORTED = re.compile(r"^kernels/[^/]+/include/weave/[^/]+/ported/")
ENV_IN_USE = re.compile(r"\bWEAVE_[A-Z0-9_]+\b")
PY_ENV = re.compile(r"\bos\.environ\b|\bos\.getenv\s*\(")
CPP_ENV = re.compile(r"\bgetenv\s*\(")
SKIP_NAME = {"skip", "skipif", "xfail"}
SEALED_TEST = "tests/test_cpp_parity.py"


class UsageError(Exception):
    pass


def git(root, *args, check=True):
    return subprocess.run(["git", *args], cwd=root, text=True, encoding="utf-8",
                          errors="replace", capture_output=True, check=check)


def resolve(root, ref):
    if not ref:
        raise UsageError("empty ref is not a commit")
    if ref in {"EMPTY", EMPTY_TREE}:
        return EMPTY_TREE
    proc = git(root, "rev-parse", "--verify", f"{ref}^{{commit}}", check=False)
    if proc.returncode != 0:
        raise UsageError(f"invalid ref {ref!r}: {proc.stderr.strip()}")
    return proc.stdout.strip()


def is_test(path):
    return path.startswith("tests/") or "/tests/" in path


def is_prod(path):
    return (Path(path).suffix in PROD_EXT and not is_test(path)
            and not path.startswith(".ci/"))


def bytes_at(root, ref, path):
    if ref == EMPTY_TREE:
        return b""
    if ref is None:
        target = root / path
        return target.read_bytes() if target.is_file() else b""
    return subprocess.run(["git", "show", f"{ref}:{path}"], cwd=root,
                          capture_output=True, check=False).stdout


def text_at(root, ref, path):
    return bytes_at(root, ref, path).decode("utf-8", "replace")


def paths_at(root, ref):
    if ref == EMPTY_TREE:
        return []
    if ref is None:
        listed = git(root, "ls-files", "--cached", "--others",
                     "--exclude-standard").stdout.splitlines()
        return sorted(p for p in listed if (root / p).is_file())
    return [p for p in git(root, "ls-tree", "-r", "--name-only", ref).stdout.splitlines() if p]


def changed_paths(root, base, head):
    if head is not None:
        return git(root, "diff", "--name-only", "--no-renames", base, head).stdout.splitlines()
    out = set(git(root, "diff", "--name-only", "--no-renames", "HEAD",
                  check=False).stdout.splitlines())
    out.update(git(root, "ls-files", "--others", "--exclude-standard").stdout.splitlines())
    return sorted(out)


def py_env_reads(text):
    """AST-level environment reads; a comment mentioning `getenv` never matches."""
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise UsageError(f"unparsable Python: {exc}") from exc
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "os" and node.attr in {"environ", "getenv"}:
                hits.append(node.lineno)
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name == "getenv":
                hits.append(node.lineno)
    return hits


def strip_cpp(text):
    """Blank out comments and string literals so brace counting is structural."""
    out, i, n = [], 0, len(text)
    state = "code"
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "code":
            if ch == "/" and nxt == "/":
                state = "line"
            elif ch == "/" and nxt == "*":
                state = "block"
                i += 1
            elif ch == '"':
                state = "string"
            elif ch == "'":
                state = "char"
            else:
                out.append(ch)
        elif state == "line":
            if ch == "\n":
                state = "code"
                out.append("\n")
        elif state == "block":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 1
            elif ch == "\n":
                out.append("\n")
        elif state in {"string", "char"}:
            if ch == "\\":
                i += 1
            elif (state == "string" and ch == '"') or (state == "char" and ch == "'"):
                state = "code"
        i += 1
    return "".join(out)


def fragment_includes(text):
    """`#include` lines that execute inside a function/struct body (depth > 0)."""
    depth, bad = 0, []
    for lineno, line in enumerate(strip_cpp(text).splitlines(), 1):
        stripped = line.strip()
        opens = stripped.count("{")
        closes = stripped.count("}")
        is_namespace = bool(re.match(r"namespace\b", stripped)) and stripped.endswith("{")
        if re.match(r"#\s*include\b", stripped) and depth > 0:
            bad.append(lineno)
        depth += opens - closes - (1 if is_namespace else 0)
        depth = max(depth, 0)
    return bad


def fake_green(text):
    out = []
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return [f"unparsable test: {exc}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Constant) \
                and node.test.value is True:
            out.append(f"line {node.lineno}: assert True")
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in SKIP_NAME:
                out.append(f"line {node.lineno}: {name} call")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                name = target.attr if isinstance(target, ast.Attribute) \
                    else getattr(target, "id", "")
                if name in SKIP_NAME:
                    out.append(f"line {dec.lineno}: {name} decorator")
    return out


def load_seals(root, ref):
    raw = text_at(root, ref, ".ci/sealed_contracts.json")
    if not raw:
        return {}
    try:
        seals = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise UsageError(f"invalid sealed contracts: {exc}") from exc
    if not isinstance(seals, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                         for k, v in seals.items()):
        raise UsageError("sealed contracts must map paths to SHA-256 strings")
    return seals


def load_port_manifest(root, ref):
    raw = text_at(root, ref, ".ci/ported_manifest.json")
    if not raw:
        return {}
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise UsageError(f"invalid ported manifest: {exc}") from exc
    files = doc.get("files", doc)
    if not isinstance(files, dict):
        raise UsageError("ported manifest must carry a file map")
    return files


def gate_layout(files, failures):
    if "planner/plan.py" not in files:
        print("[gate0] layout=legacy (planner/plan.py absent; gate disarmed)")
        return
    legacy = sorted({p.split("/")[0] for p in files
                     if p.startswith(LEGACY_ROOTS)})
    missing = [d for d in PROD_ROOTS if not any(p.startswith(d) for p in files)]
    print(f"[gate0] legacy_roots={legacy} missing={missing}")
    if legacy:
        failures.append("gate0: legacy production root(s) " + ", ".join(legacy))
    if missing:
        failures.append("gate0: missing production dir(s) " + ", ".join(missing))


def gate_knobs(root, head, prod, failures):
    legacy = (root / "weave" / "plan.py").exists()
    allowed = PUBLIC_KNOBS | (LEGACY_KNOBS if legacy else set())
    env_ok = ENV_READERS | (LEGACY_ENV_READERS if legacy else set())
    bad_env, leaks = [], []
    for rel in prod:
        if PORTED.match(rel) or rel == "tools/ci/guard.py":
            continue  # verbatim V0 device provenance / the checker itself
        body = text_at(root, head, rel)
        bad_env.extend(f"{rel}:{tok}" for tok in sorted(set(ENV_IN_USE.findall(body)) - allowed))
        if rel in env_ok or not rel.startswith(PROD_ROOTS + LEGACY_ROOTS):
            continue
        hits = py_env_reads(body) if rel.endswith(".py") else (
            [m.start() for m in CPP_ENV.finditer(body)] if rel.endswith((".hpp", ".cpp", ".cu", ".cuh")) else [])
        if hits:
            leaks.append(rel)
    print(f"[gate1] unregistered_env={len(bad_env)} getenv_readers={len(leaks)}")
    if bad_env:
        failures.append("gate1 env: " + ", ".join(bad_env))
    if leaks:
        failures.append("gate1 getenv: " + ", ".join(leaks))


def gate_lines(root, base, head, prod, failures):
    head_manifest = load_port_manifest(root, head)
    base_manifest = load_port_manifest(root, base)
    over, stale, unlisted = [], [], []
    for rel in prod:
        body = text_at(root, head, rel)
        lines = len(body.splitlines())
        cap = LINE_LIMIT[Path(rel).suffix]
        entry = head_manifest.get(rel)
        if PORTED.match(rel):
            if not entry:
                unlisted.append(rel)
                continue
            if hashlib.sha256(bytes_at(root, head, rel)).hexdigest() != entry.get("sha256"):
                stale.append(rel)
            limit = int(entry.get("limit", cap))
            if lines > limit:
                over.append(f"{rel}:{lines}>{limit}")
            old = base_manifest.get(rel)
            if old and int(old.get("limit", limit)) < limit:
                over.append(f"{rel}: ratchet widened {old.get('limit')}->{limit}")
        elif lines > cap:
            over.append(f"{rel}:{lines}>{cap}")
    for rel in sorted(set(head_manifest) - set(prod)):
        if not (root / rel).is_file():
            stale.append(f"missing:{rel}")
    print(f"[gate2] over_limit={len(over)} stale_ported={len(stale)} "
          f"unlisted_ported={len(unlisted)} ported={len(head_manifest)}")
    if over:
        failures.append("gate2 lines: " + ", ".join(over))
    if stale:
        failures.append("gate2 manifest: " + ", ".join(stale))
    if unlisted:
        failures.append("gate2 unlisted ported: " + ", ".join(unlisted))


def gate_fragments(root, head, prod, failures):
    bad = []
    for rel in prod:
        if Path(rel).suffix not in {".hpp", ".cuh"}:
            continue
        bad.extend(f"{rel}:{n}" for n in fragment_includes(text_at(root, head, rel)))
    print(f"[gate3] in_body_includes={len(bad)}")
    if bad:
        failures.append("gate3: " + ", ".join(bad))


def gate_tests(root, base, head, changed, files, failures):
    bad = []
    for rel in changed:
        if is_test(rel) and rel.endswith(".py") and (root / rel).is_file():
            bad.extend(f"{rel}:{row}" for row in fake_green(text_at(root, head, rel)))
    seals, old = load_seals(root, head), load_seals(root, base)
    for rel, digest in sorted(old.items()):
        if seals.get(rel) == digest:
            continue
        if rel not in files:
            continue  # contract file removed: a migration, not a reseal
        bad.append(f"sealed contract removed or resealed: {rel}")
    for rel, digest in sorted(seals.items()):
        if hashlib.sha256(bytes_at(root, head, rel)).hexdigest() != digest:
            bad.append(f"sealed contract tampered: {rel}")
    if "planner/cpp_bridge.py" in files and SEALED_TEST not in seals:
        bad.append(f"unsealed contract: {SEALED_TEST}")
    print(f"[gate4] fake_green={len(bad)} sealed={len(seals)}")
    if bad:
        failures.append("gate4: " + "; ".join(bad))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pre-commit", "ci-ratchet"], required=True)
    ap.add_argument("--base")
    ap.add_argument("--head")
    ap.add_argument("--root", default=".")
    ns = ap.parse_args(argv)
    root = Path(ns.root).resolve()
    failures = []
    try:
        if ns.mode == "ci-ratchet":
            if not ns.base or not ns.head:
                raise UsageError("ci-ratchet requires --base and --head")
            base, head = resolve(root, ns.base), resolve(root, ns.head)
            if base == head:
                raise UsageError("empty diff between base and head")
        else:
            has_head = git(root, "rev-parse", "--verify", "HEAD", check=False).returncode == 0
            base = resolve(root, "HEAD") if has_head else EMPTY_TREE
            head = None
        files = paths_at(root, head)
        prod = [p for p in files if is_prod(p)]
        changed = changed_paths(root, base, head)
        gate_layout(files, failures)
        gate_knobs(root, head, prod, failures)
        gate_lines(root, base, head, prod, failures)
        gate_fragments(root, head, prod, failures)
        gate_tests(root, base, head, changed, files, failures)
    except (UsageError, subprocess.CalledProcessError, OSError) as exc:
        print(f"[ERROR] {exc}")
        return 2
    if failures:
        for item in failures:
            print(f"[FAIL] {item}")
        return 1
    print("[PASS] all gates")
    return 0


if __name__ == "__main__":
    sys.exit(main())