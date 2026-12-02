#!/usr/bin/env python3
"""Static gate for the AMD in-kernel CTA-0 policy integration.

Primary check (lead review 2026-12-02, item 4): every ``weave_decision.*`` /
``weave_policy.*`` field referenced by the AMD sources MUST be defined in
``weave::PolicyDecision``.  main's CTA-0 refactor (23c20f6) removed
``selected_scatter_mode`` from the struct while ``megamoe_amd.hip`` still read
it, which broke the MI308X EP16 compile.  This gate parses the live struct and
the live AMD sources so that any future field removal/rename fails here on the
host before it reaches the GPU toolchain.

It also keeps the cross-CTA race guards from the EP16 policy-race fix:
  * no unsynchronized ``g_weave_policy_control.decision`` read,
  * no discarded ``(void) weave::load_published_policy`` load,
  * the publication rail and the MI308X scatter-mode republication are present.

This is a source-level audit, not a compiler or GPU result.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AMD = ROOT / "deep_gemm/include/deep_gemm/impls/amd"
COST_MODEL = ROOT / "deep_gemm/include/deep_gemm/scheduler/weave_cost_model.cuh"

BODY = AMD / "megamoe_amd.hip"
ROUTE = AMD / "include/direct_gather_and_greedy_tiles.hpp"
COMM = AMD / "include/weave_comm_4wave_turbo.hpp"


def policy_decision_fields() -> set:
    """Field names declared in struct PolicyDecision { ... };."""
    text = COST_MODEL.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"struct\s+PolicyDecision\s*\{(.*?)\}\s*;", text, re.S)
    if not m:
        raise SystemExit("FAIL: could not locate struct PolicyDecision in "
                         f"{COST_MODEL.relative_to(ROOT)}")
    body = m.group(1)
    # strip comments so commented-out fields do not count as declared
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.S)
    body = re.sub(r"//[^\n]*", "", body)
    fields = set()
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        # e.g. "uint32_t selected_r_mask;" / "float predicted_total_us;"
        fm = re.match(r"^[A-Za-z_][A-Za-z0-9_:<>\s]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*(\[[^\]]*\])?\s*;$", line)
        if fm:
            fields.add(fm.group(1))
    return fields


def amd_sources() -> list:
    return sorted(p for p in AMD.rglob("*")
                  if p.suffix in {".hip", ".hpp", ".cuh"} and p.is_file())


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def audit() -> dict:
    fields = policy_decision_fields()
    report = {
        "schema": "weave-kernel-policy-wiring/v5",
        "pass": True,
        "policy_decision_fields": sorted(fields),
        "field_refs": {},
        "checks": {},
    }

    def check(label: str, ok: bool, detail=None) -> None:
        report["checks"][label] = {"ok": bool(ok), "detail": detail}
        if not ok:
            report["pass"] = False

    # 1. Every policy field referenced by AMD source is declared in the struct.
    ref_re = re.compile(r"\b(?:weave_decision|weave_policy)\.([A-Za-z_][A-Za-z0-9_]*)")
    all_refs = {}
    for p in amd_sources():
        code = strip_comments(p.read_text(encoding="utf-8", errors="replace"))
        for fld in ref_re.findall(code):
            all_refs.setdefault(fld, []).append(str(p.relative_to(ROOT)))
    undefined = {f: locs for f, locs in all_refs.items() if f not in fields}
    report["field_refs"] = {f: sorted(set(locs)) for f, locs in sorted(all_refs.items())}
    check("all_referenced_fields_defined", not undefined,
          {"undefined": undefined, "referenced": sorted(all_refs)})

    # 2. The removed field must not be read anywhere in AMD code (comments OK).
    removed_re = re.compile(r"\b(?:weave_decision|weave_policy)\.selected_scatter_mode\b")
    removed_hits = []
    for p in amd_sources():
        code = strip_comments(p.read_text(encoding="utf-8", errors="replace"))
        if removed_re.search(code):
            removed_hits.append(str(p.relative_to(ROOT)))
    check("no_removed_scatter_field_read", not removed_hits, removed_hits)

    body = strip_comments(BODY.read_text(encoding="utf-8", errors="replace"))
    route = strip_comments(ROUTE.read_text(encoding="utf-8", errors="replace"))
    comm = strip_comments(COMM.read_text(encoding="utf-8", errors="replace"))

    # 3. Cross-CTA race guards (EP16 policy-race fix).
    check("no_racy_local_plan_read",
          "g_weave_policy_control.decision" not in body + route + comm)
    check("no_discarded_load",
          "(void) weave::load_published_policy" not in body)
    check("body_acquire_loads_policy", "load_published_policy" in body)
    check("route_publishes_policy", "cta0_select_and_publish" in route)
    check("route_publish_guard", "if (cta == 0u)" in route or "tid == 0u" in route)

    # 4. MI308X scatter-mode republication replaces the removed struct field.
    check("scatter_global_declared", "g_weave_amd_scatter_mode" in route)
    check("scatter_mode_republished",
          "weave_amd_select_scatter_mode" in route
          and "__hip_atomic_store(&g_weave_amd_scatter_mode" in route)
    check("scatter_mode_acquire_consumed",
          "policy_load_acquire(&g_weave_amd_scatter_mode)" in body)

    return report


def main() -> None:
    report = audit()
    out = ROOT / "results" / "kernel_policy_wiring.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    for label, row in report["checks"].items():
        print(f"{'PASS' if row['ok'] else 'FAIL'} {label}")
    print(f"PolicyDecision fields: {', '.join(report['policy_decision_fields'])}")
    print(f"WROTE {out}")
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
