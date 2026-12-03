#!/usr/bin/env python3
"""Recompute every performance number quoted in README.md / README_zh.md / docs/ from
the receipts checked into results/ and data/.

Run from the repository root:

    python scripts/verify_docs_numbers.py

Exits nonzero if any quoted number disagrees with the receipt it cites. No GPU, no
network and no third-party dependency: this only reads JSON and does arithmetic, so it
runs on any CPU-only host and in CI.

Each check names the document that quotes the value and the receipt it comes from.
Numbers that cannot be traced to a shipped receipt are not quoted in the documentation.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parent.parent

# Tolerance: documents round to the printed precision, so compare at that precision.
CHECKS: List[Dict[str, Any]] = []


def geomean(values: Sequence[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def load(rel: str) -> Any:
    with open(ROOT / rel, encoding="utf-8") as fh:
        return json.load(fh)


def check(doc: str, label: str, computed: float, quoted: float, source: str, nd: int = 3) -> None:
    # A document quotes a value rounded to nd decimals, so accept anything within half a
    # unit of the last printed place (plus a float epsilon).
    tol = 0.5 * 10.0 ** (-nd) + 1e-9
    CHECKS.append(dict(doc=doc, label=label, computed=computed, quoted=quoted,
                       source=source, nd=nd, ok=abs(computed - quoted) <= tol))


# ---------------------------------------------------------------------------
# 1. End-to-end 90-cell table (README "Performance", docs/benchmarks.md)
# ---------------------------------------------------------------------------
def verify_90cells() -> None:
    rel = "results/bound_utilization_90cells_3hw.json"
    d = load(rel)
    # Quoted in README.md / README_zh.md performance table, per platform.
    quoted = {
        "SM103": dict(cells=30, sp_geo=1.219, sp_max=1.97, util_geo=32.5, util_max=64.4),
        "H20": dict(cells=30, sp_geo=1.212, sp_max=1.61, util_geo=53.6, util_max=85.5),
        "MI308X": dict(cells=30, sp_geo=1.875, sp_max=2.87, util_geo=16.1, util_max=81.5),
    }
    for hw, q in quoted.items():
        cells = [c for c in d["cells"] if c["hardware"] == hw]
        sp = [c["speedup_vs_fastest"] for c in cells]
        util = [c["util_pct"]["Weave"] for c in cells]
        fastest = sum(1 for c in cells
                      if c["latency_us"]["Weave"] <= min(c["latency_us"].values()) + 1e-9)
        check("README", f"{hw} cells", len(cells), q["cells"], rel, 0)
        check("README", f"{hw} speedup geomean", geomean(sp), q["sp_geo"], rel)
        check("README", f"{hw} speedup peak", max(sp), q["sp_max"], rel, 2)
        check("README", f"{hw} Weave util geomean %", geomean(util), q["util_geo"], rel, 1)
        check("README", f"{hw} Weave util peak %", max(util), q["util_max"], rel, 1)
        check("README", f"{hw} cells where Weave is fastest", fastest, q["cells"], rel, 0)


# ---------------------------------------------------------------------------
# 2. Four-arm progressive ablation (docs/benchmarks.md, ablation/README.md)
# ---------------------------------------------------------------------------
ARMS = ("Weave", "-S", "-S-T", "-S-T-C")


def verify_ablation() -> None:
    specs = [
        ("results/ablation/h20_ep8_48cells_progressive_ablation.json", "H20 EP8",
         {"all": (1.091, 1.036, 1.022, 1.059), "small": (1.194, 1.111, 1.102, 1.105)}),
        ("results/ablation/mi308x_ep8_48cells_progressive_ablation.json", "MI308X EP8",
         {"all": (0.977, 0.930, 0.877, 0.828), "small": (1.768, 1.501, 1.387, 1.348)}),
    ]
    for rel, name, q in specs:
        rows = load(rel)["rows"]
        for key, sel in (("all", rows), ("small", [r for r in rows if r["S"] <= 128])):
            for arm, want in zip(ARMS, q[key]):
                got = geomean([r["speedup_vs_official"][arm] for r in sel])
                check("benchmarks.md", f"{name} {key} {arm}", got, want, rel)


# ---------------------------------------------------------------------------
# 3. Cost model accuracy on the 24-cell reference validation grid (docs/cost-model.md)
# ---------------------------------------------------------------------------
def verify_costmodel() -> None:
    quoted = {
        "qwen3.8-2.4t": (1.0036, 0.0394, 0.8503),
        "qwen3.5-35b": (1.0080, 0.0412, 0.9773),
        "qwen3.5-122b": (1.0038, 0.0265, 0.9615),
        "qwen3.5-397b": (1.0053, 0.0409, 0.9001),
        "minimax-m3": (1.0088, 0.0445, 0.9398),
        "dskv4-flash": (1.0048, 0.0461, 0.9459),
    }
    for model, (q_oracle, q_regret, q_default) in quoted.items():
        rel = f"results/costmodel/h20_ep8/val_{model}_ep8.json"
        cells = load(rel)["cells"]
        check("cost-model.md", f"{model} cells", len(cells), 24, rel, 0)
        check("cost-model.md", f"{model} geomean model/oracle",
              geomean([c["model_over_oracle"] for c in cells]), q_oracle, rel, 4)
        check("cost-model.md", f"{model} max regret",
              max(c["regret"] for c in cells), q_regret, rel, 4)
        check("cost-model.md", f"{model} geomean model/compiled_default",
              geomean([c["model_over_compiled_default"] for c in cells]), q_default, rel, 4)


# ---------------------------------------------------------------------------
# 4. The worked example in docs/cost-model.md, recomputed with the shipping selector
# ---------------------------------------------------------------------------
def _load_costmodel_module():
    path = ROOT / "weave_moe" / "mega" / "costmodel.py"
    spec = importlib.util.spec_from_file_location("_weave_docs_costmodel", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod          # dataclasses needs the module registered
    spec.loader.exec_module(mod)
    return mod


def verify_worked_example() -> None:
    cm = _load_costmodel_module()
    op_rel = "results/costmodel/h20_ep8/op_qwen3.8-2.4t_ep8.json"
    val_rel = "results/costmodel/h20_ep8/val_qwen3.8-2.4t_ep8.json"
    op = cm.load_op_profile(ROOT / op_rel)
    cell = next(c for c in load(val_rel)["cells"] if c["S"] == 1024 and c["routing"] == "zipf:1.5")
    rs = cell["routing_stats"]

    # The receipt stores aggregate per-rank routing statistics. The bottleneck rank is 5;
    # its active-expert count is recovered from h_split, the one purely additive variant
    # (overlap_inv_p == 1, no separate GEMM2 envelope, hot_us == 0).
    j = 5
    hs = op.variant("h_split")
    k1 = rs["k_tiles_by_bm"][str(hs.block_m)][j]
    comm = (hs.gamma_us * rs["rank_rows"][j]
            + hs.psi_us * rs["u_in"][j]
            + hs.dup_us * max(0, rs["r_in"][j] - rs["u_in"][j]))
    n_act = round((cell["predicted_us"]["h_split"] - hs.t0_us - comm - hs.tau2() * k1)
                  / (hs.tau_us - hs.tau2()))
    check("cost-model.md", "worked example bottleneck rank", j, 5, val_rel, 0)
    check("cost-model.md", "worked example active experts on rank 5", n_act, 57, val_rel, 0)

    feats = [dict(experts=n_act, rows=rs["rank_rows"][j],
                  k_tiles={int(b): rs["k_tiles_by_bm"][b][j] for b in rs["k_tiles_by_bm"]},
                  hot_rows=rs["hot_expert_rows"][j], r_in=rs["r_in"][j], u_in=rs["u_in"][j])]
    for v in op.variants:
        pred = cm.predict_features(v, feats).us
        check("cost-model.md", f"worked example predicted {v.name}",
              pred, cell["predicted_us"][v.name], op_rel)

    env, preds = cm.select_features(op, feats)
    launch_env = {k: v for k, v in env.items() if not k.startswith("WEAVE_CTA0_")}
    check("cost-model.md", "worked example selected variant is h32x64+comm",
          1.0 if preds[0].variant == "h32x64+comm" else 0.0, 1.0, val_rel, 0)
    check("cost-model.md", "worked example selection matches receipt",
          1.0 if launch_env == cell["model"]["env"] else 0.0, 1.0, val_rel, 0)
    check("cost-model.md", "worked example measured selected latency us",
          cell["arms"]["h32x64+comm"]["median_us"], 1545.888, val_rel)
    check("cost-model.md", "worked example measured compiled_default us",
          cell["arms"]["compiled_default"]["median_us"], 2066.576, val_rel)
    check("cost-model.md", "worked example regret", cell["regret"], 0.0, val_rel, 4)


# ---------------------------------------------------------------------------
# 5. EPLB routing balance (docs/benchmarks.md): routing statistics, not latency
# ---------------------------------------------------------------------------
def verify_eplb() -> None:
    rel = "data/routing/ep8_eplb/eplb/summary.json"
    d = load(rel)
    base = [v["baseline_rank_balance_ratio"] for v in d.values()]
    eplb = [v["rank_balance_ratio"] for v in d.values()]
    check("benchmarks.md", "EPLB workloads", len(d), 22, rel, 0)
    check("benchmarks.md", "EPLB mean rank imbalance before", sum(base) / len(base), 1.361, rel)
    check("benchmarks.md", "EPLB mean rank imbalance after", sum(eplb) / len(eplb), 1.001, rel)


# ---------------------------------------------------------------------------
# 6. Matched-precision GC-MoE comparison (docs/benchmarks.md)
# ---------------------------------------------------------------------------
def verify_gcmoe() -> None:
    rel = "results/gcmoe_same_precision_ep4.json"
    d = load(rel)
    h20 = {r["tokens_per_rank"]: r for r in d["h20_ep4_weave_v2_vs_gcmoe_fp8"]}
    for s_rank, want in ((32, 1.059), (128, 1.102), (256, 1.679), (1024, 2.276)):
        check("benchmarks.md", f"GC-MoE H20 FP8 S_rank={s_rank}",
              h20[s_rank]["paired_abba"]["weave_best_vs_gc_speedup"], want, rel)
    sm103 = {(r["model"], r["tokens_per_rank"]): r
             for r in d["sm103_ep4_weave_v2_vs_gcmoe_fp8_mxfp4"]}
    for model, s_rank, want in (("Qwen3.8-Max", 1024, 1.055), ("416E", 1024, 1.042),
                                ("Qwen3.8-Max", 128, 0.947), ("416E", 128, 0.927),
                                ("Qwen3.8-Max", 256, 0.957), ("416E", 256, 0.934)):
        row = sm103[(model, s_rank)]
        check("benchmarks.md", f"GC-MoE SM103 MXFP4 {model} S_rank={s_rank}",
              row["paired_abba_best"]["weave_v2_vs_gc_speedup"], want, rel)


# ---------------------------------------------------------------------------
# 7. Claims in docs/AUTOTUNE_AND_TUNING_GUIDE.md
# ---------------------------------------------------------------------------
def verify_tuning_guide() -> None:
    import glob
    rel = "results/costmodel/h20_ep8/op_qwen3.8-2.4t_ep8.json"
    rms, worst = [], (0.0, "")
    for path in sorted(glob.glob(str(ROOT / "results/costmodel/h20_ep8/op_*.json"))):
        for v in json.load(open(path, encoding="utf-8"))["variants"]:
            r = v["fit"]["rms_rel"]
            rms.append(r)
            if r > worst[0]:
                worst = (r, v["name"])
    check("tuning guide", "fit rms_rel min %", min(rms) * 100, 0.68, rel, 2)
    check("tuning guide", "fit rms_rel max %", max(rms) * 100, 6.86, rel, 2)
    check("tuning guide", "worst fit variant is h_split",
          1.0 if worst[1] == "h_split" else 0.0, 1.0, rel, 0)
    hs = next(v for v in load(rel)["variants"] if v["name"] == "h_split")
    check("tuning guide", "h_split max_abs_rel %", hs["fit"]["max_abs_rel"] * 100, 18.31, rel, 2)

    # Same S, different routing -> different selected variant.
    vrel = "results/costmodel/h20_ep8/val_qwen3.8-2.4t_ep8.json"
    cells = load(vrel)["cells"]
    for s in (8192, 16384):
        pick = {c["routing"]: c["model"]["pick"] for c in cells if c["S"] == s}
        ok = (pick["uniform"] == "h32x64+comm" and pick["concentrated"] == "h32x64+comm"
              and pick["spread"] == "h32x64+comm" and pick["skew"] == "h32x64+comm"
              and pick["zipf:1.0"] == "h_split" and pick["zipf:1.5"] == "h_split")
        check("tuning guide", f"qwen3.8-2.4t S={s} routing flip", 1.0 if ok else 0.0, 1.0, vrel, 0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verbose", action="store_true", help="print passing checks too")
    args = ap.parse_args()

    verify_90cells()
    verify_ablation()
    verify_costmodel()
    verify_worked_example()
    verify_eplb()
    verify_gcmoe()
    verify_tuning_guide()

    failed = [c for c in CHECKS if not c["ok"]]
    for c in CHECKS:
        if args.verbose or not c["ok"]:
            mark = "ok  " if c["ok"] else "FAIL"
            print(f"[{mark}] {c['doc']:14s} {c['label']:46s} "
                  f"computed={c['computed']:.6g} quoted={c['quoted']:.6g}  <- {c['source']}")
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} documented numbers reproduce from shipped receipts.")
    if failed:
        print("Mismatching numbers must be corrected in the document or removed from it.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
