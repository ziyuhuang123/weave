"""Import the upstream NVFP4-capable MegaMoE kernel into weave as a self-contained v2 snapshot.

Source: SGLang's bundled DeepGEMM (sgl_deep_gemm 0.2.9), whose unified
``impls/sm100_fp8_fp4_mega_moe.cuh`` handles fp8xfp4 / mxf4xmxf4 / nvfp4xnvfp4.
Weave's own unified kernel has no NVFP4 mode at all, and weave's dedicated
``sm100_fp4_fp4_mega_moe.cuh`` is a different architecture, so the v2 base for
fp4xfp4 has to come from upstream.

Only the transitive include closure of that kernel is copied (the full upstream
include tree is ~450k lines).  Includes are rewritten to the snapshot root so the
v2 kernel compiles against verbatim upstream infrastructure and never against
weave's modified headers.  Nothing else is edited: the body stays byte-identical.

    python tools/import_upstream_v2.py --src <upstream include/deep_gemm> [--dry-run]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROFILES = {
    "nvfp4": {
        "dest": REPO / "weave_moe" / "include" / "deep_gemm" / "v2",
        "inc_prefix": "deep_gemm/v2/",
        "roots": ["impls/sm100_fp8_fp4_mega_moe.cuh"],
        "banner": """// ---------------------------------------------------------------------------
// Verbatim upstream snapshot -- DO NOT EDIT THE BODY.
// Source: SGLang bundled DeepGEMM (sgl_deep_gemm {version}), include/deep_gemm/{rel}
// Upstream DeepGEMM public release 26/11/26 (09e7d8e), MIT License.
// Copied by tools/import_upstream_v2.py; the only change is the include root
// (<deep_gemm/...> -> <deep_gemm/v2/...>) so this kernel compiles against its own
// verbatim infrastructure instead of weave's modified headers.
// ---------------------------------------------------------------------------
""",
    },
    "fp8": {
        "dest": REPO / "weave_moe" / "include" / "deep_gemm" / "v2_inference",
        "inc_prefix": "deep_gemm/v2_inference/",
        "roots": ["impls/sm100_fp8_fp4_mega_moe_inference.cuh"],
        "banner": """// ---------------------------------------------------------------------------
// Verbatim upstream snapshot -- DO NOT EDIT THE BODY.
// Source: deepseek-ai/DeepGEMM commit 09e7d8e (Public release 26/11/26, #525),
//         deep_gemm/include/deep_gemm/{rel}, MIT License.
// Copied by tools/import_upstream_v2.py --profile fp8; the only change is the
// include root (<deep_gemm/...> -> <deep_gemm/v2_inference/...>) so this kernel
// compiles against verbatim upstream 09e7d8e infrastructure without colliding
// with weave v1 or sgl_deep_gemm v2 headers.
// ---------------------------------------------------------------------------
""",
    },
}
DEST = PROFILES["nvfp4"]["dest"]
ROOTS = PROFILES["nvfp4"]["roots"]
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"](deep_gemm/[^>"]+)[>"]', re.M)
BANNER = PROFILES["nvfp4"]["banner"]


def closure(src: Path, roots=None):
    seen, order, missing = set(), [], []
    stack = list(ROOTS if roots is None else roots)
    while stack:
        rel = stack.pop()
        if rel in seen:
            continue
        seen.add(rel)
        p = src / rel
        if not p.is_file():
            missing.append(rel)
            continue
        order.append(rel)
        for m in INCLUDE_RE.finditer(p.read_text(encoding="utf-8", errors="replace")):
            stack.append(m.group(1)[len("deep_gemm/"):])
    return sorted(order), sorted(missing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="upstream include/deep_gemm directory")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="nvfp4")
    ap.add_argument("--version", default="0.2.9")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    prof = PROFILES[args.profile]
    src = Path(args.src)
    files, missing = closure(src, prof["roots"])
    total = 0
    for rel in files:
        text = (src / rel).read_text(encoding="utf-8")
        total += text.count("\n")
        print(f"{rel:60s} {text.count(chr(10)):6d} lines")
    print(f"\n{len(files)} files, {total} lines")
    if missing:
        print("MISSING (not in upstream tree):")
        for m in missing:
            print("  ", m)
    if args.dry_run:
        return
    dest = prof["dest"]
    inc_prefix = prof["inc_prefix"]
    banner = prof["banner"]
    for rel in files:
        text = (src / rel).read_text(encoding="utf-8")
        text = text.replace("<deep_gemm/", f"<{inc_prefix}").replace('"deep_gemm/', f'"{inc_prefix}')
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(banner.format(version=args.version, rel=rel) + text, encoding="utf-8", newline="\n")
    print(f"\nwrote {len(files)} files to {dest}")


if __name__ == "__main__":
    main()
