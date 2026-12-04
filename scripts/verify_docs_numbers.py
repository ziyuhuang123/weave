#!/usr/bin/env python3
"""Recompute the published performance numbers quoted in README.md / README_zh.md / docs/
from the receipts checked into results/, data/ and tests/fixtures/.

Not covered, because no receipt is shipped for them: the WEAVE_COMBINE_MERGE prototype
section of docs/benchmarks.md, and columns 2-4 plus footnotes 5/7/8/9 of the L0 comparison
table in docs/AUTOTUNE_AND_TUNING_GUIDE.md. Both places say so explicitly.

Also not covered: the `best` / `x best` / `best arm` / `% of bound` columns of H20_RESULT.md.
They are a hand-assembled best-of across the shipped measurement rounds, so no single rule
reproduces the per-cell selection; H20_RESULT.md's provenance section says so. The default
and costmodel columns of the same table, both their summary lines and the minimum cosine
are covered.

Also not covered here: the current check count of tests/test_amd_build_knob_dry_run.py quoted
in the EP8 merge provenance note. Counting it means executing that script (~1 min of HIP
dry-run builds); the cpu-tests CI lane already runs it as a gate, so the number is enforced
there rather than duplicated here.

Run from the repository root:

    python scripts/verify_docs_numbers.py

Exits nonzero if any quoted number disagrees with the receipt it cites. No GPU, no
network and no third-party dependency: this only reads the shipped JSON/CSV receipts and
does arithmetic, so it runs on any CPU-only host and in CI.

Each check names the document that quotes the value and the receipt it comes from.
The only documented numbers this script does not cover are the `WEAVE_COMBINE_MERGE`
prototype measurements in docs/benchmarks.md, whose receipt is not shipped; that section
says so explicitly.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import re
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
        "qwen3.8-2.4t": (1.0046, 0.0569, 0.8279),
        "qwen3.5-35b": (1.0052, 0.0343, 0.8825),
        "qwen3.5-122b": (1.0008, 0.0133, 0.8804),
        "qwen3.5-397b": (1.0119, 0.1937, 0.8416),
        "minimax-m3": (1.0029, 0.0272, 0.8936),
        "dskv4-flash": (1.0040, 0.0354, 0.9078),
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
# 3b. H20 EP8 held-out gate grid (docs/cost-model.md, docs/AUTOTUNE_AND_TUNING_GUIDE.md)
# ---------------------------------------------------------------------------
def verify_h20_holdout() -> None:
    quoted = {
        "qwen3.8-2.4t": (1.00525, 0.02222, 0.89480),
        "qwen3.5-35b": (1.00768, 0.04897, 0.90358),
        "qwen3.5-122b": (1.00734, 0.04413, 0.94676),
        "qwen3.5-397b": (1.00597, 0.02762, 0.91743),
        "minimax-m3": (1.00017, 0.00151, 0.94892),
        "dskv4-flash": (1.00080, 0.00724, 0.91274),
    }
    for model, (q_oracle, q_regret, q_default) in quoted.items():
        rel = f"results/costmodel/h20_ep8/val_holdout_{model}_ep8.json"
        cells = load(rel)["cells"]
        check("cost-model.md", f"{model} holdout cells", len(cells), 9, rel, 0)
        check("cost-model.md", f"{model} holdout geomean model/oracle",
              geomean([c["model_over_oracle"] for c in cells]), q_oracle, rel, 5)
        check("cost-model.md", f"{model} holdout max regret",
              max(c["regret"] for c in cells), q_regret, rel, 5)
        check("cost-model.md", f"{model} holdout geomean model/compiled_default",
              geomean([c["model_over_compiled_default"] for c in cells]), q_default, rel, 5)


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
    quoted_measured = {"h_split": 2050.464, "h32": 1685.6, "h32x64": 1518.96,
                       "h64": 1558.608, "h128": 3339.104, "h32x64+comm": 1515.952,
                       "h64+comm": 1490.72}
    for v in op.variants:
        pred = cm.predict_features(v, feats).us
        check("cost-model.md", f"worked example predicted {v.name}",
              pred, cell["predicted_us"][v.name], op_rel)
        check("cost-model.md", f"worked example receipt {v.name}",
              cell["predicted_us"][v.name], pred, val_rel)
        check("cost-model.md", f"worked example measured {v.name}",
              cell["arms"][v.name]["median_us"], quoted_measured[v.name], val_rel)

    env, preds = cm.select_features(op, feats)
    launch_env = {k: v for k, v in env.items() if not k.startswith("WEAVE_CTA0_")}
    check("cost-model.md", "worked example selected variant is h32x64",
          1.0 if preds[0].variant == "h32x64" else 0.0, 1.0, val_rel, 0)
    check("cost-model.md", "worked example selection matches receipt",
          1.0 if launch_env == cell["model"]["env"] else 0.0, 1.0, val_rel, 0)
    check("cost-model.md", "worked example measured selected latency us",
          cell["arms"]["h32x64"]["median_us"], 1518.96, val_rel)
    check("cost-model.md", "worked example measured compiled_default us",
          cell["arms"]["compiled_default"]["median_us"], 2050.464, val_rel)
    check("cost-model.md", "worked example regret", cell["regret"], 0.0189, val_rel, 4)

    # Step 1 routing features, Step 2 coefficients and arithmetic, Step 4 derived ratios.
    for label, got, want, nd in (
        ("rank 5 rows", rs["rank_rows"][j], 2029, 0),
        ("rank 5 r_in", rs["r_in"][j], 1786, 0),
        ("rank 5 u_in", rs["u_in"][j], 888, 0),
        ("rank 5 duplicate slots", rs["r_in"][j] - rs["u_in"][j], 898, 0),
        ("rank 5 hot expert rows", rs["hot_expert_rows"][j], 972, 0),
        ("mean rank rows", sum(rs["rank_rows"]) / len(rs["rank_rows"]), 1280, 0),
        ("rank 5 k_tiles at BM=32", rs["k_tiles_by_bm"]["32"][j], 110, 0),
        ("rank 5 k_tiles at BM=64", rs["k_tiles_by_bm"]["64"][j], 82, 0),
    ):
        check("cost-model.md", f"worked example {label}", got, want, val_rel, nd)

    sel = op.variant("h32x64")
    for attr, want, nd in (
        ("t0_us", 93.268, 3), ("tau_us", 13.52459, 5), ("tau_extra_us", 5.8979, 5),
        ("block_m", 32, 0), ("block_m2", 64, 0), ("tau_extra2_us", 4.06821, 5),
        ("gamma_us", 0.365608, 6), ("psi_us", 0.0005001, 5), ("dup_us", 0.007852, 5),
        ("overlap_inv_p", 0.3465, 3), ("hot_us", 0.046792, 7),
    ):
        check("cost-model.md", f"worked example coefficient {attr}",
              getattr(sel, attr), want, op_rel, nd)

    rows, r_in, u_in = rs["rank_rows"][j], rs["r_in"][j], rs["u_in"][j]
    kt1, kt2 = rs["k_tiles_by_bm"]["32"][j], rs["k_tiles_by_bm"]["64"][j]
    comp = (sel.tau_us * n_act + sel.tau_extra_us * (kt1 - n_act)
            + sel.tau_extra2_us * (kt2 - n_act))
    comm = (sel.gamma_us * rows + sel.psi_us * u_in
            + sel.dup_us * max(0, r_in - u_in))
    p = 1.0 / sel.overlap_inv_p
    mx = max(comp, comm)
    overlap = mx * ((comp / mx) ** p + (comm / mx) ** p) ** sel.overlap_inv_p
    hot = sel.hot_us * rs["hot_expert_rows"][j]
    for label, got, want in (
        ("comp term tau*experts", sel.tau_us * n_act, 770.902),
        ("comp term tau_extra", sel.tau_extra_us * (kt1 - n_act), 312.589),
        ("comp term tau_extra2", sel.tau_extra2_us * (kt2 - n_act), 101.705),
        ("comp total", comp, 1185.196),
        ("comm term gamma*rows", sel.gamma_us * rows, 741.819),
        ("comm term psi*u_in", sel.psi_us * u_in, 0.444),
        ("comm term dup*slots", sel.dup_us * (r_in - u_in), 7.051),
        ("comm total", comm, 749.314),
        ("overlap exponent p", p, 2.8860),
        ("p-norm overlap cost", overlap, 1286.220),
        ("hot cost", hot, 45.482),
        ("T total", sel.t0_us + overlap + hot, 1424.970),
        ("additive alternative", sel.t0_us + comp + comm + hot, 2073.259),
        ("max alternative", sel.t0_us + mx + hot, 1323.945),
    ):
        check("cost-model.md", f"worked example {label}", got, want, op_rel, 3)

    measured = cell["arms"]["h32x64"]["median_us"]
    default = cell["arms"]["compiled_default"]["median_us"]
    check("cost-model.md", "worked example selected/compiled_default ratio",
          measured / default, 0.741, val_rel, 3)
    check("cost-model.md", "worked example prediction error %",
          (cell["predicted_us"]["h32x64"] / measured - 1) * 100, -6.2, val_rel, 1)


def verify_tuning_guide_l0_sm103() -> None:
    """docs/AUTOTUNE_AND_TUNING_GUIDE.md L0 table, column 1 (SM103 EP4) and footnote 6.

    Columns 2-4 and footnotes 5/7/8/9 have no shipped receipt; the guide says so and they
    are deliberately not checked here.
    """
    rel = "tests/fixtures/hw_b300_ep4.json"
    hw = load(rel)
    for key, want, nd in (("num_sms", 148, 0), ("b_hbm_gbps", 6602.99, 2),
                          ("b_copy_gbps", 6121.38, 2), ("l_peer_us", 1.5322, 4),
                          ("l_flag_us", 2.5434, 4)):
        check("AUTOTUNE_GUIDE", f"SM103 EP4 L0 {key}", hw[key], want, rel, nd)
    for q, want in (("512", 0.5291), ("1024", 0.5528), ("2048", 1.0950),
                    ("4096", 1.1075), ("8192", 1.1138)):
        check("AUTOTUNE_GUIDE", f"SM103 EP4 b_w @{q}B", hw["b_w_gbps"][q], want, rel, 4)
    for curve, quoted in (("b_in_gbps", {2: 298.67, 4: 554.76, 8: 639.79}),
                          ("b_out_gbps", {2: 690.95, 4: 696.73, 8: 698.07})):
        for w, want in quoted.items():
            at_full = dict((int(a), b) for a, b in hw[curve][str(w)])[hw["num_sms"]]
            check("AUTOTUNE_GUIDE", f"SM103 EP4 {curve} w={w} at all SMs", at_full, want, rel, 2)
    at_128 = dict((int(a), b) for a, b in hw["b_in_gbps"]["8"])[128]
    check("AUTOTUNE_GUIDE", "SM103 EP4 B_in w=8 at 128 SMs (footnote 6)", at_128, 915.09, rel, 2)


def verify_tuning_guide_fit_residuals() -> None:
    """docs/AUTOTUNE_AND_TUNING_GUIDE.md section 7.1: published fit residual range."""
    pattern = "results/costmodel/h20_ep8/op_*_ep8.json"
    fits = []
    for path in sorted(glob.glob(str(ROOT / pattern))):
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
        variants = doc["variants"]
        if isinstance(variants, dict):
            variants = list(variants.values())
        for v in variants:
            fit = v.get("fit") or {}
            if "rms_rel" in fit:
                fits.append((fit["rms_rel"], fit.get("max_abs_rel"), v["name"], path))
    check("AUTOTUNE_GUIDE", "H20 EP8 variants with a fit", len(fits), 42, pattern, 0)
    check("AUTOTUNE_GUIDE", "min fit rms_rel %", min(f[0] for f in fits) * 100, 0.67, pattern, 2)
    check("AUTOTUNE_GUIDE", "max fit rms_rel %", max(f[0] for f in fits) * 100, 6.92, pattern, 2)
    worst = next(f for f in fits if f[2] == "h_split" and f[3].endswith("op_qwen3.8-2.4t_ep8.json"))
    check("AUTOTUNE_GUIDE", "worst variant is qwen3.8-2.4t h_split rms_rel %",
          worst[0] * 100, 6.92, pattern, 2)
    check("AUTOTUNE_GUIDE", "worst variant max_abs_rel %", worst[1] * 100, 19.56, pattern, 2)


def verify_tuning_guide_picks() -> None:
    """docs/AUTOTUNE_AND_TUNING_GUIDE.md section 3: same S, different routing, different pick.

    The guide says these cells can be recomputed with this script, so check every cell of
    the table rather than only the ones whose variant flips.
    """
    group_a = ("uniform", "concentrated", "spread")
    group_b = ("skew", "zipf:1.0", "zipf:1.5")
    table = [
        ("minimax-m3", 256, {r: "h32x64+comm" for r in group_a} | {r: "h32x64" for r in group_b}),
        ("qwen3.8-2.4t", 256, {"uniform": "h32x64+comm", "concentrated": "h32x64+comm",
                                "spread": "h32x64+comm", "skew": "h32x64",
                                "zipf:1.0": "h32x64+comm", "zipf:1.5": "h32x64"}),
        ("qwen3.5-122b", 256, {"uniform": "h32x64", "concentrated": "h32x64",
                                "spread": "h32x64", "skew": "h32x64+comm",
                                "zipf:1.0": "h32x64", "zipf:1.5": "h32x64"}),
        ("qwen3.5-35b", 16384, {"uniform": "h64", "concentrated": "h64+comm", "spread": "h64",
                                "skew": "h64+comm", "zipf:1.0": "h64+comm", "zipf:1.5": "h64+comm"}),
        ("dskv4-flash", 16384, {"uniform": "h64+comm", "concentrated": "h64+comm",
                                 "spread": "h64+comm", "skew": "h64+comm",
                                 "zipf:1.0": "h64+comm", "zipf:1.5": "h_split"}),
    ]
    for model, s, want in table:
        rel = f"results/costmodel/h20_ep8/val_{model}_ep8.json"
        cells = {(c["S"], c["routing"]): c for c in load(rel)["cells"]}
        for routing, expected in want.items():
            got = cells[(s, routing)]["model"]["pick"]
            check("AUTOTUNE_GUIDE", f"{model} S={s} {routing} pick is {expected}",
                  1.0 if got == expected else 0.0, 1.0, rel, 0)

    # The guide also states that at S=1024 and S=4096 all six routings pick the same variant.
    rel = "results/costmodel/h20_ep8/val_qwen3.8-2.4t_ep8.json"
    cells = load(rel)["cells"]
    for s, want in ((1024, "h32x64"), (4096, "h32x64+comm")):
        picks = {c["model"]["pick"] for c in cells if c["S"] == s}
        check("AUTOTUNE_GUIDE", f"qwen3.8-2.4t S={s} all six routings pick {want}",
              1.0 if picks == {want} else 0.0, 1.0, rel, 0)


def verify_costmodel_l0_and_fit() -> None:
    hw_rel = "results/costmodel/h20_ep8/hw_h20_ep8.json"
    hw = load(hw_rel)
    for key, want, nd in (("num_sms", 78, 0), ("b_hbm_gbps", 2665.64, 2),
                          ("b_copy_gbps", 3066.47, 2), ("l_peer_us", 0.8566, 4),
                          ("l_flag_us", 1.2565, 4)):
        check("cost-model.md", f"H20 EP8 L0 {key}", hw[key], want, hw_rel, nd)

    op_rel = "results/costmodel/h20_ep8/op_qwen3.8-2.4t_ep8.json"
    doc = load(op_rel)
    variants = doc["variants"]
    if isinstance(variants, dict):
        variants = list(variants.values())
    fit = next(v for v in variants if v["name"] == "h32x64+comm")["fit"]
    check("cost-model.md", "h32x64+comm fit form is roofline_pnorm",
          1.0 if fit["form"] == "roofline_pnorm" else 0.0, 1.0, op_rel, 0)
    check("cost-model.md", "h32x64+comm fit points", fit["n"], 41, op_rel, 0)
    check("cost-model.md", "h32x64+comm fit rms_rel", fit["rms_rel"], 0.0136, op_rel, 4)
    check("cost-model.md", "h32x64+comm fit max_abs_rel", fit["max_abs_rel"], 0.0302, op_rel, 4)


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
    rel = "results/costmodel/h20_ep8/op_qwen3.8-2.4t_ep8.json"
    rms, worst = [], (0.0, "")
    for path in sorted(glob.glob(str(ROOT / "results/costmodel/h20_ep8/op_*.json"))):
        for v in json.load(open(path, encoding="utf-8"))["variants"]:
            r = v["fit"]["rms_rel"]
            rms.append(r)
            if r > worst[0]:
                worst = (r, v["name"])
    check("tuning guide", "fit rms_rel min %", min(rms) * 100, 0.67, rel, 2)
    check("tuning guide", "fit rms_rel max %", max(rms) * 100, 6.92, rel, 2)
    check("tuning guide", "worst fit variant is h_split",
          1.0 if worst[1] == "h_split" else 0.0, 1.0, rel, 0)
    hs = next(v for v in load(rel)["variants"] if v["name"] == "h_split")
    check("tuning guide", "h_split max_abs_rel %", hs["fit"]["max_abs_rel"] * 100, 19.56, rel, 2)

    # Same S, different routing -> different selected variant.
    vrel = "results/costmodel/h20_ep8/val_qwen3.8-2.4t_ep8.json"
    cells = load(vrel)["cells"]
    for s in (256,):
        pick = {c["routing"]: c["model"]["pick"] for c in cells if c["S"] == s}
        ok = (pick["uniform"] == "h32x64+comm" and pick["concentrated"] == "h32x64+comm"
              and pick["spread"] == "h32x64+comm" and pick["skew"] == "h32x64"
              and pick["zipf:1.0"] == "h32x64+comm" and pick["zipf:1.5"] == "h32x64")
        check("tuning guide", f"qwen3.8-2.4t S={s} routing flip", 1.0 if ok else 0.0, 1.0, vrel, 0)


# ---------------------------------------------------------------------------
# 8. SM103 EP4 holdout grids (README "Using the cost model", docs/TUNABLE_PARAMETERS.md)
# ---------------------------------------------------------------------------
HOLDOUT_S = (2048, 6144, 12288)
HOLDOUT_ROUTING = ("zipf:0.7", "zipf:1.2", "zipf:2.0")


def verify_sm103_fp8_holdout() -> None:
    rel = "results/costmodel/knobs_b300/validation_summary.json"
    overall = load(rel)["grids"]["hold9"]["overall"]
    check("README", "SM103 fp8xfp4 holdout cells", overall["n"], 54, rel, 0)
    check("README", "SM103 fp8xfp4 holdout geomean",
          overall["geomean_model_over_oracle"], 1.01159, rel, 5)
    check("README", "SM103 fp8xfp4 holdout max regret %", overall["max_regret_pct"], 4.94, rel, 2)
    check("TUNABLE_PARAMS", "SM103 fp8xfp4 holdout geomean vs compiled default",
          overall["geomean_model_over_cd"], 0.97178, rel, 5)
    check("TUNABLE_PARAMS", "SM103 fp8xfp4 holdout cells slower than default",
          overall["n_slower_than_cd"], 8, rel, 0)

    # Recompute the same aggregates from the shipped per-cell summary table rather than
    # trusting the aggregate summary, and confirm the grid really is the disjoint holdout
    # the docs claim. The raw per-model val2_*_hold9.json receipts are not shipped.
    raw = "results/costmodel/knobs_b300/val2_hold9_summary.json"
    cells = load(raw)["cells"]
    check("README", "SM103 fp8xfp4 holdout cells (per-cell)", len(cells), 54, raw, 0)
    check("README", "SM103 fp8xfp4 holdout geomean (per-cell)",
          geomean([c["model_over_oracle"] for c in cells]), 1.01159, raw, 5)
    check("README", "SM103 fp8xfp4 holdout max regret % (per-cell)",
          max(c["regret"] for c in cells) * 100, 4.94, raw, 2)
    grid = {(c["S"], c["routing"]) for c in cells}
    want = {(s, r) for s in HOLDOUT_S for r in HOLDOUT_ROUTING}
    check("TUNABLE_PARAMS", "holdout grid is S{2048,6144,12288} x zipf{0.7,1.2,2.0}",
          1.0 if grid == want else 0.0, 1.0, raw, 0)


def verify_sm103_knob_validation_table() -> None:
    """docs/TUNABLE_PARAMETERS.md section 9: per-model hold9 / ref24 rows and both overall rows."""
    rel = "results/costmodel/knobs_b300/validation_summary.json"
    grids = load(rel)["grids"]
    quoted = {
        "hold9": {
            "qwen3.8-2.4t": (1.01807, 3.64, 0.94317, 1.0046),
            "qwen3.5-397b": (1.01009, 2.43, 0.99991, 0.9991),
            "qwen3.5-122b": (1.00049, 0.44, 0.97441, 1.0000),
            "qwen3.5-35b": (1.00702, 2.63, 0.96914, 1.0000),
            "minimax-m3": (1.02231, 4.94, 0.97033, 0.9935),
            "dskv4-flash": (1.01174, 2.99, 0.97453, 1.0028),
        },
        "ref24": {
            "qwen3.8-2.4t": (1.00918, 5.55, 0.93014, 0.9979),
            "qwen3.5-397b": (1.00245, 1.80, 0.98364, 1.0000),
            "qwen3.5-122b": (1.00288, 1.72, 0.98886, 1.0000),
            "qwen3.5-35b": (1.01145, 2.58, 0.98733, 1.0016),
            "minimax-m3": (1.00752, 2.65, 0.97538, 1.0011),
            "dskv4-flash": (1.01681, 5.58, 0.99349, 1.0031),
        },
    }
    for grid, models in quoted.items():
        for model, (geo, regret, cd, w3) in models.items():
            s = grids[grid]["per_model"][model]["summary"]
            for label, got, want, nd in (
                ("geomean/oracle", s["geomean_model_over_oracle"], geo, 5),
                ("max regret %", s["max_regret_pct"], regret, 2),
                ("geomean/compiled_default", s["geomean_model_over_cd"], cd, 5),
                ("speedup vs W3", s["w3_speedup"], w3, 4),
            ):
                check("TUNABLE_PARAMS", f"{grid} {model} {label}", got, want, rel, nd)

    overall = {
        "hold9": (54, 1.01159, 4.94, 0.97178, 8, 1.0000, 0.315, 0.994439),
        "ref24": (144, 1.00837, 5.58, 0.97623, 26, 1.0006, 0.396, 0.994374),
    }
    for grid, (n, geo, regret, cd, slower, w3, frac, cos) in overall.items():
        o = grids[grid]["overall"]
        for label, got, want, nd in (
            ("cells", o["n"], n, 0),
            ("geomean/oracle", o["geomean_model_over_oracle"], geo, 5),
            ("max regret %", o["max_regret_pct"], regret, 2),
            ("geomean/compiled_default", o["geomean_model_over_cd"], cd, 5),
            ("cells slower than default", o["n_slower_than_cd"], slower, 0),
            ("speedup vs W3", o["w3_speedup"], w3, 4),
            ("oracle-pick fraction", o["oracle_pick_frac"], frac, 3),
            ("min cos", o["min_cos"], cos, 6),
        ):
            check("TUNABLE_PARAMS", f"{grid} overall {label}", got, want, rel, nd)


def verify_sm103_fp4_bf16_holdout() -> None:
    rel = "results/costmodel/b300_ep4_fp4/metrics_final.json"
    d = load(rel)
    check("README", "SM103 fp4xfp4/bf16 holdout sets", len(d), 8, rel, 0)
    passed = 0
    for name, entry in d.items():
        h = entry["holdout"]
        ok = (h["n_cells"] == 9 and h["geomean_oracle"] <= 1.02
              and h["max_regret"] <= 0.05 and h["geomean_cd"] <= 1.0)
        passed += ok
        check("README", f"{name} holdout passes geomean<=1.02 / regret<=5% / not slower than default",
              1.0 if ok else 0.0, 1.0, rel, 0)
    check("README", "SM103 fp4xfp4/bf16 holdout sets passing", passed, 8, rel, 0)


def _runtime_counts(cells) -> Dict[str, int]:
    n = flagged = config_differ = inv_match = source_ok = slower = 0
    for c in cells:
        r = c["runtime"]
        n += 1
        flagged += not r["ok"]
        config_differ += not (r["variant_matches"] and r["env_matches"])
        inv_match += r["invalidated_variant"] == r["expected_variant"]
        source_ok += bool(r["source_ok"])
        arms, got, want = c["arms"], r["variant"], r["expected_variant"]
        if got in arms and want in arms and arms[got]["median_us"] > arms[want]["median_us"]:
            slower += 1
    return dict(n=n, flagged=flagged, config_differ=config_differ, inv_match=inv_match,
                source_ok=source_ok, slower=slower)


def _hold9_summary_cells():
    """Expand the shipped hold9 per-cell summary into the raw arm/runtime shape."""
    d = load("results/costmodel/knobs_b300/val2_hold9_summary.json")
    return [{"runtime": c["runtime"],
             "arms": {n: {"median_us": v} for n, v in c["arms_us"].items()}}
            for c in d["cells"]]


def verify_runtime_vs_offline() -> None:
    fp8 = "results/costmodel/knobs_b300/val2_hold9_summary.json"
    fp4 = "results/costmodel/b300_ep4_fp4/ho_*.json"
    fp4_cells = []
    for path in sorted(glob.glob(str(ROOT / fp4))):
        with open(path, encoding="utf-8") as fh:
            fp4_cells.extend(json.load(fh)["cells"])
    for rel, cells, want in (
        (fp8, _hold9_summary_cells(),
         dict(n=54, flagged=0, config_differ=0, inv_match=54, source_ok=54, slower=0)),
        (fp4, fp4_cells,
         dict(n=72, flagged=46, config_differ=13, inv_match=72, source_ok=72, slower=11)),
    ):
        got = _runtime_counts(cells)
        for key, value in want.items():
            check("benchmarks.md", f"runtime vs offline {rel.split('/')[-2]} {key}",
                  got[key], value, rel, 0)
    rel = "results/costmodel/b300_ep4_fp4/metrics_final.json"
    d = load(rel)
    check("benchmarks.md", "fp4/bf16 sets with runtime_wiring_ok false",
          sum(1 for v in d.values() if not v["holdout"]["runtime_wiring_ok"]), 8, rel, 0)
    check("benchmarks.md", "fp4/bf16 runtime_check_failures total",
          sum(v["holdout"]["runtime_check_failures"] for v in d.values()), 46, rel, 0)


# ---------------------------------------------------------------------------
# 9. Provenance claims in README "Limitations" / docs/benchmarks.md
# ---------------------------------------------------------------------------
def verify_sm103_fp4_reference_grid() -> None:
    """docs/benchmarks.md: holdout vs reference outcomes for the fp4xfp4/bf16 sets."""
    rel = "results/costmodel/b300_ep4_fp4/metrics_final.json"
    d = load(rel)
    want = {"holdout": dict(cells=72, pass3=8, spearman_fail=3, rt=46),
            "reference": dict(cells=192, pass3=6, spearman_fail=6, rt=145)}
    for group, w in want.items():
        sections = [v[group] for v in d.values()]
        check("benchmarks.md", f"fp4/bf16 {group} cells",
              sum(s["n_cells"] for s in sections), w["cells"], rel, 0)
        check("benchmarks.md", f"fp4/bf16 {group} sets passing all three gates",
              sum(1 for s in sections if s["geomean_oracle"] <= 1.02
                  and s["max_regret"] <= 0.05 and s["geomean_cd"] <= 1.0), w["pass3"], rel, 0)
        check("benchmarks.md", f"fp4/bf16 {group} sets with spearman_min < 0.8",
              sum(1 for s in sections if s["spearman_min"] < 0.8), w["spearman_fail"], rel, 0)
        check("benchmarks.md", f"fp4/bf16 {group} runtime_check_failures",
              sum(s["runtime_check_failures"] for s in sections), w["rt"], rel, 0)
        for field in ("bad_accuracy", "skipped_arms", "exact_feat_leakage"):
            check("benchmarks.md", f"fp4/bf16 {group} total {field}",
                  sum(s[field] for s in sections), 0, rel, 0)
        check("benchmarks.md", f"fp4/bf16 {group} total mismatches",
              sum(len(s["mismatches"]) for s in sections), 0, rel, 0)
    for name, geo, regret, cd in (("minimax-m3_fp4", 1.00928, 7.117, 1.00066),
                                  ("dskv4-flash_fp4", 1.00614, 4.815, 1.00169)):
        s = d[name]["reference"]
        check("benchmarks.md", f"{name} reference geomean/oracle", s["geomean_oracle"], geo, rel, 5)
        check("benchmarks.md", f"{name} reference max regret %", s["max_regret"] * 100, regret, rel, 3)
        check("benchmarks.md", f"{name} reference geomean vs compiled_default", s["geomean_cd"], cd, rel, 5)
    check("benchmarks.md", "lowest reference spearman_min is dskv4-flash_fp4",
          1.0 if min(d, key=lambda k: d[k]["reference"]["spearman_min"]) == "dskv4-flash_fp4" else 0.0,
          1.0, rel, 0)
    check("benchmarks.md", "lowest reference spearman_min value",
          d["dskv4-flash_fp4"]["reference"]["spearman_min"], 0.1636, rel, 4)


def verify_mi308x_knob_surface() -> None:
    """docs/TUNABLE_PARAMETERS.md section 11: per-knob max|delta| and the descent geomeans.

    The full-domain figures 1.07559 / 1.02428 / 0.99804 / 0.63% have no shipped receipt; the
    document says so and they are deliberately not checked here.

    The raw sweeps are not shipped (raw-data rule); knob_surface_summary.json is their
    verbatim projection with sha256 provenance, so these checks still recompute every
    published figure from a shipped receipt.
    """
    rel = "results/costmodel/knobs_amd/knob_surface_summary.json"
    doc = load(rel)
    quoted_single = {
        "WEAVE_ADAPT_BM": 11.52, "WEAVE_GEMM1_CONFIG": 98.04, "WEAVE_GEMM2_CONFIG": 72.23,
        "WEAVE_BN2_MODE": 154.53, "WEAVE_S2_NGROUP_MODE": 28.67, "WEAVE_CU_WAVE_SPLIT": 36.29,
        "WEAVE_SM0_STREAM_SCHED": 13.14, "WEAVE_SCATTER_OWNER": 8.42, "WEAVE_DEDUP_MODE": 22.78,
    }
    got = doc["sweep_single"]["knob_max_abs_delta_pct"]
    for knob, want in quoted_single.items():
        check("TUNABLE_PARAMS", f"MI308X EP8 max|delta| {knob}", got[knob], want, rel, 2)
    got_full = doc["sweep_full"]["knob_max_abs_delta_pct"]
    for knob, want in (("WEAVE_DISPATCH_ACTIVE_SMS", 205.22),
                       ("WEAVE_SCATTER_ACTIVE_SMS", 635.76), ("WEAVE_V_HEAD", 29.88)):
        check("TUNABLE_PARAMS", f"MI308X EP8 full-domain max|delta| {knob}",
              got_full[knob], want, rel, 2)

    cells = doc["coord_descent"]["cells"]
    check("TUNABLE_PARAMS", "MI308X EP8 coordinate-descent cells", len(cells), 18, rel, 0)
    for key, want in (("speedup_vs_w3_oracle", 1.06671),
                      ("speedup_vs_compiled_default", 1.01131)):
        check("TUNABLE_PARAMS", f"MI308X EP8 descent geomean {key}",
              geomean([c[key] for c in cells]), want, rel, 5)


def verify_mi308x_ep8_validation() -> None:
    """docs/benchmarks.md: the MI308X EP8 validation failure, recomputed from the reports."""
    quoted = {
        "step9_hold_report.json": dict(
            cells=54, geo_min=1.00661, geo_max=1.01732, regret=9.35, spearman=0.2727,
            slower=0, fails={"geomean_le_1_02": 0, "max_regret_le_5pct": 3,
                             "not_slower_than_compiled_default": 0,
                             "spearman_min_ge_0_8": 6, "variant_metrics": 3}),
        "step9_val_report.json": dict(
            cells=144, geo_min=1.01021, geo_max=1.03284, regret=17.69, spearman=-0.3455,
            slower=2, fails={"geomean_le_1_02": 3, "max_regret_le_5pct": 6,
                             "not_slower_than_compiled_default": 0,
                             "spearman_min_ge_0_8": 6, "variant_metrics": 5}),
    }
    for name, want in quoted.items():
        rel = f"results/costmodel/knobs_amd/{name}"
        doc = load(rel)
        reports = doc["reports"]
        check("benchmarks.md", f"{name} all_pass is false",
              0.0 if doc["all_pass"] else 1.0, 1.0, rel, 0)
        check("benchmarks.md", f"{name} models", len(reports), 6, rel, 0)
        check("benchmarks.md", f"{name} cells", sum(r["n_cells"] for r in reports),
              want["cells"], rel, 0)
        geos = [r["geomean_model_over_oracle"] for r in reports]
        check("benchmarks.md", f"{name} min per-model geomean/oracle", min(geos),
              want["geo_min"], rel, 5)
        check("benchmarks.md", f"{name} max per-model geomean/oracle", max(geos),
              want["geo_max"], rel, 5)
        check("benchmarks.md", f"{name} max single-cell regret %",
              max(r["max_regret"] for r in reports) * 100, want["regret"], rel, 2)
        check("benchmarks.md", f"{name} min per-cell spearman",
              min(r["spearman_min"] for r in reports), want["spearman"], rel, 4)
        check("benchmarks.md", f"{name} cells slower than compiled_default",
              sum(r["n_cells_slower_than_compiled_default"] for r in reports),
              want["slower"], rel, 0)
        for gate, n_fail in want["fails"].items():
            check("benchmarks.md", f"{name} models failing {gate}",
                  sum(1 for r in reports if not r["gates"][gate]), n_fail, rel, 0)
        check("benchmarks.md", f"{name} integrity_pass on every model",
              sum(1 for r in reports if r["integrity_pass"]), 6, rel, 0)
        # The raw per-model receipts are not shipped (raw-data rule); each report carries a
        # per-cell projection. Recompute the per-model aggregates from it so the published
        # figures are backed by shipped per-cell data, not just the aggregate summary.
        check("benchmarks.md", f"{name} per-cell projection present for every model",
              sum(1 for r in reports if len(r.get("cells", [])) == r["n_cells"]), 6, rel, 0)
        recompute_ok = 0
        for r in reports:
            proj = r.get("cells", [])
            if len(proj) != r["n_cells"]:
                continue
            mo = [p["model_over_oracle"] for p in proj if p["model_over_oracle"] is not None]
            mc = [p["model_over_compiled_default"] for p in proj
                  if p["model_over_compiled_default"] is not None]
            recompute_ok += (
                abs(geomean(mo) - r["geomean_model_over_oracle"]) < 1e-4
                and abs(max(p["regret"] for p in proj) - r["max_regret"]) < 1e-4
                and abs(min(p["spearman"] for p in proj) - r["spearman_min"]) < 1e-4
                and abs(geomean(mc) - r["geomean_model_over_compiled_default"]) < 1e-4
                and sum(1 for x in mc if x > 1.0) == r["n_cells_slower_than_compiled_default"]
                and sum(1 for p in proj if p["pick"] == p["oracle"]) == r["oracle_hits"])
        check("benchmarks.md", f"{name} per-model aggregates recompute from projection",
              recompute_ok, 6, rel, 0)


def verify_ep16_provenance() -> None:
    """docs/benchmarks.md + both READMEs: the MI308X EP16 row is a per-cell best-of across builds."""
    import csv
    import hashlib

    led_rel = "results/bound_utilization_90cells_3hw.json"
    csv_rel = "results/mi308x_ep16_weave_best_30cells.csv"
    ch_rel = "results/ep16_mi308x_v70_16gpu_champion.json"
    led = load(led_rel)
    with open(ROOT / csv_rel, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    sweep = load(ch_rel)["sweep_30cells_ep16"]
    by_model_s = {(r["model"], int(r["S"])): r for r in rows}
    mi = [c for c in led["cells"] if c["hardware"] == "MI308X"]

    check("benchmarks.md", "EP16 CSV rows", len(rows), 30, csv_rel, 0)
    check("benchmarks.md", "ledger MI308X cells", len(mi), 30, led_rel, 0)
    check("benchmarks.md", "ledger MI308X Weave latency == CSV weave_us",
          sum(1 for c in mi
              if abs(c["latency_us"]["Weave"] - float(by_model_s[(c["model"], c["S"])]["weave_us"])) <= 1e-6),
          30, csv_rel, 0)
    entry = next(s for s in led["sources"] if s["path"] == csv_rel)
    digest = hashlib.sha256((ROOT / csv_rel).read_bytes()).hexdigest()
    check("benchmarks.md", "ledger records the shipped CSV sha256",
          1.0 if digest == entry["sha256"] else 0.0, 1.0, led_rel, 0)

    for ver, want in (("v70", 18), ("v30", 11), ("v31", 1)):
        check("README", f"EP16 CSV cells labelled source_ver={ver}",
              sum(1 for r in rows if r["source_ver"] == ver), want, csv_rel, 0)
    old = [r for r in rows if r["source_ver"] != "v70"]
    check("README", "EP16 published cells measured on an older build", len(old), 12, csv_rel, 0)
    check("benchmarks.md", "those cells equal the champion receipt's weave_v33_old_us",
          sum(1 for r in old
              if abs(float(r["weave_us"]) - sweep[f'{r["model_raw"]}:{r["S"]}']["weave_v33_old_us"]) <= 1e-6),
          12, ch_rel, 0)
    gains = [sweep[f'{r["model_raw"]}:{r["S"]}']["gain_v70_vs_v33_pct"] for r in old]
    check("README", "of those cells, ones where the champion v70 is slower",
          sum(1 for r in old
              if sweep[f'{r["model_raw"]}:{r["S"]}']["weave_v70_us"]
              > sweep[f'{r["model_raw"]}:{r["S"]}']["weave_v33_old_us"]), 12, ch_rel, 0)
    check("README", "worst gain_v70_vs_v33_pct over those cells %", min(gains), -40.31, ch_rel, 2)
    check("README", "best gain_v70_vs_v33_pct over those cells %", max(gains), -4.15, ch_rel, 2)

    odd = by_model_s[("Qwen3.5-35B", 8192)]
    cell = sweep[f'{odd["model_raw"]}:{odd["S"]}']
    check("benchmarks.md", "qwen35_35b_S8192 CSV weave_us matches no champion value",
          1.0 if all(abs(float(odd["weave_us"]) - v) > 1e-6
                     for v in [cell["weave_v70_us"], cell["weave_v33_old_us"], *cell["arms_us"].values()])
          else 0.0, 1.0, csv_rel, 0)
    for label, got, want, nd in (
        ("qwen35_35b_S8192 CSV weave_us", float(odd["weave_us"]), 871.88, 2),
        ("qwen35_35b_S8192 champion weave_v70_us", cell["weave_v70_us"], 1004.32, 2),
    ):
        check("benchmarks.md", label, got, want, csv_rel, nd)
    for arm, want in (("v70_champ_4_4", 1004.32), ("v70_bm64_fixed", 1019.64),
                      ("v70_cu_0_8", 2169.521), ("v70_cu_8_0", 1157.52), ("k16_dedup_0", 1061.48)):
        check("benchmarks.md", f"qwen35_35b:8192 arm {arm} us", cell["arms_us"][arm], want, ch_rel, 3)
    check("benchmarks.md", "distinct EP16 arm labels in the champion receipt",
          len({a for c in sweep.values() for a in c["arms_us"]}), 6, ch_rel, 0)

    def official_fastest(c: Dict[str, Any]) -> float:
        return min(v for v in (c["aiter_1stage_us"], c["vllm_2stage_us"]) if v is not None)

    check("benchmarks.md", "speedup_vs_fastest_baseline == min(official arms)/weave_v70_us",
          sum(1 for c in sweep.values()
              if abs(official_fastest(c) / c["weave_v70_us"] - c["speedup_vs_fastest_baseline"]) <= 0.0011),
          30, ch_rel, 0)
    check("benchmarks.md", "cells where rccl_aiter_same_run_us beats both official arms",
          sum(1 for c in sweep.values()
              if c["rccl_aiter_same_run_us"] is not None
              and c["rccl_aiter_same_run_us"] < official_fastest(c)), 10, ch_rel, 0)
    check("benchmarks.md", "cells with aiter_1stage_us null",
          sum(1 for c in sweep.values() if c["aiter_1stage_us"] is None), 5, ch_rel, 0)
    q16 = sweep["qwen38max:16"]
    check("benchmarks.md", "qwen38max:16 recorded speedup_vs_fastest_baseline",
          q16["speedup_vs_fastest_baseline"], 1.245, ch_rel, 3)
    check("benchmarks.md", "qwen38max:16 speedup against rccl_aiter_same_run_us",
          q16["rccl_aiter_same_run_us"] / q16["weave_v70_us"], 1.092, ch_rel, 3)


def verify_ep8_merge_provenance() -> None:
    """docs/benchmarks.md: which parts of the EP8 merge receipt a clean clone can resolve."""
    rel = "results/mi308x_ep8_amd_merge_36cells.json"
    d = load(rel)
    audit = d["build_and_isa_audit"]["host_regression_tests"]
    sc = d["source_commits"]

    named_files = [name for name in audit if name.endswith(".py")]
    check("benchmarks.md", "EP8 merge receipt cited host-regression files", len(named_files), 5, rel, 0)
    shipped = [name for name in named_files if (ROOT / "tests" / name).is_file()]
    check("benchmarks.md", "of those, files present in tests/", len(shipped), 3, rel, 0)
    unshipped = sorted(set(named_files) - set(shipped))
    check("benchmarks.md", "unshipped cited test files",
          1.0 if unshipped == ["test_ep16_v62_champion.py", "test_ep16_v70_champion.py"] else 0.0,
          1.0, rel, 0)
    for name, want in (("test_ep16_v62_champion.py", 53), ("test_ep16_v70_champion.py", 23)):
        got = int(audit[name].split("/")[0])
        check("benchmarks.md", f"{name} recorded passing checks", got, want, rel, 0)
    check("benchmarks.md", "passing checks claimed by unshipped test files",
          sum(int(audit[n].split("/")[0]) for n in unshipped), 76, rel, 0)
    for name, want in (("check_kernel_policy_wiring.py", 9), ("test_cleanup_contracts.py", 5),
                       ("test_amd_build_knob_dry_run.py", 61)):
        check("benchmarks.md", f"{name} recorded count", int(audit[name].split("/")[0]), want, rel, 0)
    check("benchmarks.md", "pytest_ep16_and_costmodel recorded count",
          int(audit["pytest_ep16_and_costmodel"].split("/")[0]), 57, rel, 0)

    commits = [k for k in ("base_old", "main_with_amd_clean", "amd_comm_branch", "merged_code_commit")]
    check("benchmarks.md", "EP8 merge receipt named commits", len(commits), 4, rel, 0)
    check("benchmarks.md", "modified_files entries", len(sc["modified_files"]), 2, rel, 0)
    check("benchmarks.md", "modified_files paths that exist as written",
          sum(1 for p in sc["modified_files"] if (ROOT / p).is_file()), 0, rel, 0)
    shipped_equivalents = [
        "weave_moe/include/deep_gemm/impls/amd/ep8/megamoe_amd_ep8.hip",
        "weave_moe/include/deep_gemm/impls/amd/ep8/include/weave_comm_4wave.hpp",
    ]
    check("benchmarks.md", "shipped equivalents of modified_files that exist",
          sum(1 for p in shipped_equivalents if (ROOT / p).is_file()), 2, rel, 0)

    # One pass over the shipped sources for the removal claims.
    blob = []
    for root in ("weave_moe", "csrc"):
        for p in sorted((ROOT / root).rglob("*")):
            if p.is_file():
                blob.append(p.read_text(encoding="utf-8", errors="ignore"))
    text = "\n".join(blob)
    switches = sc["removed_switches"]
    check("benchmarks.md", "removed_switches entries", len(switches), 5, rel, 0)
    check("benchmarks.md", "removed_switches absent from weave_moe/ and csrc/",
          sum(1 for s in switches if not re.search(r"\b" + re.escape(s) + r"\b", text)), 5, rel, 0)
    fns = sc["deleted_unused_functions"]
    present = [f for f in fns if re.search(r"\b" + re.escape(f) + r"\b", text)]
    check("benchmarks.md", "deleted_unused_functions entries", len(fns), 17, rel, 0)
    check("benchmarks.md", "of those, names still occurring in the shipped tree", len(present), 16, rel, 0)
    check("benchmarks.md", "the one name gone from the whole tree is v1988_copy_bucket_only_turbo",
          1.0 if sorted(set(fns) - set(present)) == ["v1988_copy_bucket_only_turbo"] else 0.0, 1.0, rel, 0)
    check("benchmarks.md", "weave_comm_wait_ge_lane0 still occurs under impls/amd/ep8/",
          1.0 if re.search(r"\bweave_comm_wait_ge_lane0\b",
                           (ROOT / "weave_moe/include/deep_gemm/impls/amd/ep8/include/"
                                   "direct_gather_and_greedy_tiles.hpp").read_text(encoding="utf-8"))
          else 0.0, 1.0, rel, 0)


def verify_bound_peaks() -> None:
    """docs/benchmarks.md theoretical-peak table, against scripts/weave_bound.py HW_PEAK."""
    rel = "scripts/weave_bound.py"
    spec = importlib.util.spec_from_file_location("_weave_docs_bound", ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    peaks = mod.HW_PEAK
    sm103, h20, mi308x = peaks["SM103"], peaks["H20"], peaks["MI308X"]
    for label, got, want, nd in (
        ("SM103 SM count", sm103["sms"], 148, 0),
        ("SM103 SM clock GHz", sm103["sm_clock_ghz"], 2.032, 3),
        ("SM103 HBM GB/s", sm103["hbm_gbps"], 8000.0, 1),
        ("SM103 NVLink GB/s per direction", sm103["nvlink_gbps_per_dir"], 900.0, 1),
        ("H20 compute TFLOPS FP8 dense", mod.peak_flops("H20") / 1e12, 296.0, 1),
        ("H20 HBM GB/s", h20["hbm_gbps"], 4000.0, 1),
        ("H20 NVLink4 GB/s per direction", h20["nvlink_gbps_per_dir"], 450.0, 1),
        ("MI308X CU count", mi308x["cus"], 80, 0),
        ("MI308X clock GHz", mi308x["sm_clock_ghz"], 1.85, 2),
        ("MI308X HBM GB/s", mi308x["hbm_gbps"], 5300.0, 1),
    ):
        check("benchmarks.md", label, got, want, rel, nd)


def verify_ledger_provenance() -> None:
    rel = "results/bound_utilization_90cells_3hw.json"
    sources = load(rel)["sources"]
    check("README", "ledger sources entries", len(sources), 12, rel, 0)
    check("README", "ledger sources pointing at unshipped paper_data/",
          sum(1 for s in sources if s["path"].startswith("paper_data/")), 11, rel, 0)


# ---------------------------------------------------------------------------
# 24. H20 EP8 30-cell ShareGPT report (H20_RESULT.md)
# ---------------------------------------------------------------------------
H20_SGPT = "results/h20_ep8_sharegpt"
H20_SGPT_MODELS = ["qwen3.5-35b", "qwen3.5-122b", "qwen3.5-397b",
                   "dskv4-flash", "minimax-m3", "qwen3.8-2.4t"]
H20_SGPT_S = (16, 128, 1024, 8192, 16384)


def _h20_sgpt_rounds() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for path in sorted((ROOT / H20_SGPT).glob("*.json")):
        d = load(f"{H20_SGPT}/{path.name}")
        if isinstance(d, dict) and isinstance(d.get("cells"), dict):
            out[path.name] = d["cells"]
    return out


def _h20_sgpt_timing(rounds: Dict[str, Any], model: str, S: int) -> Dict[str, Any]:
    """The round whose baseline / default / costmodel arms the report quotes.

    S=16 was re-measured for every model (``s16_*``); 397b and 2.4t were re-measured
    with the lag rungs (``sgptlag_*``); the rest come from the first full 30-cell
    pass (``sgpt_*``).
    """
    for name in (f"s16_{model}.json", f"sgptlag_{model}.json", f"sgpt_{model}.json"):
        cells = rounds.get(name)
        if cells and f"{model}__S{S}" in cells:
            return cells[f"{model}__S{S}"]
    raise SystemExit(f"no shipped H20 ShareGPT round for {model}__S{S}")


def verify_h20_sharegpt_report() -> None:
    """Recompute the default / costmodel columns of H20_RESULT.md.

    The `best` and `% of bound` columns are a hand-assembled best-of across the
    shipped rounds and are deliberately not recomputed here; H20_RESULT.md says so.
    """
    rel = "H20_RESULT.md"
    rounds = _h20_sgpt_rounds()
    text = (ROOT / rel).read_text(encoding="utf-8")
    quoted: Dict[Any, Dict[str, float]] = {}
    weak: Dict[str, List[float]] = {}
    for line in text.splitlines():
        if not line.startswith("| "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 11:
            try:
                S = int(cells[1])
            except ValueError:
                continue
            quoted[(cells[0], S)] = dict(
                dg=float(cells[2]), du=float(cells[3]), cu=float(cells[4]),
                bu=float(cells[5]), xd=float(cells[6]), xc=float(cells[7]),
                xb=float(cells[8].replace("*", "")), pb=float(cells[9].rstrip("%")))
        elif len(cells) == 5 and " S=" in cells[0]:
            mo, s = cells[0].split(" S=")
            weak[mo + "__S" + s] = [float(cells[1]), float(cells[2]),
                                    float(cells[3]), float(cells[4].split()[0])]
    if len(quoted) != 30:
        raise SystemExit(f"{rel}: expected 30 table rows, parsed {len(quoted)}")

    for mo in H20_SGPT_MODELS:
        for S in H20_SGPT_S:
            c = _h20_sgpt_timing(rounds, mo, S)
            q = quoted[(mo, S)]
            tag = f"{mo} S={S}"
            src = f"{H20_SGPT}/ (latest round for the cell)"
            check(rel, f"{tag} reference us", c["official_dg_us"], q["dg"], src, 1)
            check(rel, f"{tag} default us", c["weave_default_us"], q["du"], src, 1)
            check(rel, f"{tag} costmodel us", c["weave_costmodel_us"], q["cu"], src, 1)
            check(rel, f"{tag} x default", c["speedup_default"], q["xd"], src)
            check(rel, f"{tag} x costmodel", c["speedup_costmodel"], q["xc"], src)

    for arm, us_key, sp_key in (("default", "weave_default_us", "speedup_default"),
                                ("costmodel", "weave_costmodel_us", "speedup_costmodel")):
        xs = [_h20_sgpt_timing(rounds, mo, S)[sp_key]
              for mo in H20_SGPT_MODELS for S in H20_SGPT_S]
        m = re.search(rf"- \*\*{arm}\*\*: n=(\d+) geomean \*\*([\d.]+)\*\*, min ([\d.]+), "
                      rf"max ([\d.]+), cells <1\.05x: (\d+), cells slower than reference: (\d+)",
                      text)
        if not m:
            raise SystemExit(f"{rel}: summary line for {arm} not found")
        check(rel, f"{arm} n", len(xs), float(m.group(1)), H20_SGPT, 0)
        check(rel, f"{arm} geomean", geomean(xs), float(m.group(2)), H20_SGPT, 4)
        check(rel, f"{arm} min", min(xs), float(m.group(3)), H20_SGPT, 4)
        check(rel, f"{arm} max", max(xs), float(m.group(4)), H20_SGPT, 4)
        check(rel, f"{arm} cells <1.05x", sum(1 for x in xs if x < 1.05),
              float(m.group(5)), H20_SGPT, 0)
        check(rel, f"{arm} cells slower than reference", sum(1 for x in xs if x < 1.0),
              float(m.group(6)), H20_SGPT, 0)
        del us_key

    cos = [v for cells in rounds.values() for c in cells.values()
           for v in c.get("all_cos", {}).values() if v > 0]
    m = re.search(r"Minimum cosine across every measured arm and cell: \*\*([\d.]+)\*\*", text)
    if not m:
        raise SystemExit(f"{rel}: minimum-cosine line not found")
    check(rel, "min cosine over every measured arm", min(cos), float(m.group(1)), H20_SGPT, 6)

    # The one cell where an arm loses to DeepGEMM is quoted to 4 decimals.
    m = re.search(r"- (\S+) S=(\d+): default ([\d.]+)x, costmodel ([\d.]+)x \(picked (\S+)\)", text)
    if not m:
        raise SystemExit(f"{rel}: slower-than-DeepGEMM line not found")
    mo, S = m.group(1), int(m.group(2))
    c = _h20_sgpt_timing(rounds, mo, S)
    check(rel, f"{mo} S={S} losing default ratio", c["speedup_default"], float(m.group(3)),
          H20_SGPT, 4)
    check(rel, f"{mo} S={S} losing costmodel ratio", c["speedup_costmodel"], float(m.group(4)),
          H20_SGPT, 4)
    check(rel, f"{mo} S={S} costmodel pick named",
          1.0 if c["weave_costmodel_variant"] == m.group(5) else 0.0, 1.0, H20_SGPT, 0)
    losers = [(mo2, S2) for mo2 in H20_SGPT_MODELS for S2 in H20_SGPT_S
              if _h20_sgpt_timing(rounds, mo2, S2)["speedup_default"] < 1.0
              or _h20_sgpt_timing(rounds, mo2, S2)["speedup_costmodel"] < 1.0]
    check(rel, "cells with a losing default/costmodel arm", len(losers), 1, H20_SGPT, 0)

    # The below-goal table is arithmetic on the report's own best column: check the
    # arithmetic and that it agrees with the main table, not the best-of selection.
    for key, (xb, dg, need, short) in weak.items():
        mo, s = key.split("__S")
        S = int(s)
        q = quoted[(mo, S)]
        # The main table prints 3 decimals, this one 4: compare at the coarser precision.
        check(rel, f"{key} below-goal x best matches table", xb, q["xb"], rel)
        check(rel, f"{key} below-goal DeepGEMM us matches table", dg, q["dg"], rel, 1)
        check(rel, f"{key} needed <= baseline/1.05",
              _h20_sgpt_timing(rounds, mo, S)["official_dg_us"] / 1.05, need, H20_SGPT, 1)
        # Both inputs are printed to 0.1 us and the report subtracted the unrounded
        # pair, so this is a consistency bound on the table's own arithmetic.
        check(rel, f"{key} short by ~= best - needed (printed inputs)",
              q["bu"] - need, short, rel, 0)
    check(rel, "below-goal rows == best cells under 1.05x", len(weak),
          sum(1 for q in quoted.values() if q["xb"] < 1.05), rel, 0)


# ---------------------------------------------------------------------------
# 25. B200 NVFP4 defaults: SIMT no-regression proof + three-column comparison
#     (docs/v2_advantages.md, results/fp4_opt_b200/README.md)
# ---------------------------------------------------------------------------
FP4_OPT = "results/fp4_opt_b200/summary.json"


def verify_fp4_opt_b200() -> None:
    """Recompute the B200 NVFP4 default figures from the shipped per-cell summary.

    The raw per-window jsonl receipts are not shipped (raw-data rule); summary.json keeps
    each cell's arm medians, ratio_of_medians / paired_median / paired_min / paired_max and
    correctness flags. The published geomeans use ratio_of_medians.
    """
    d = load(FP4_OPT)
    simt, fw = d["simt_proof"], d["fourway"]
    for ep, geo_q in ((4, 1.0284), (2, 1.0373)):
        cells = [c for c in simt if c["ep"] == ep]
        on = [c for c in cells if c["gate_on"]]
        off = [c for c in cells if not c["gate_on"]]
        check("v2_advantages", f"SIMT EP{ep} gate-on cells", len(on), 12, FP4_OPT, 0)
        check("v2_advantages", f"SIMT EP{ep} gate-off cells", len(off), 18, FP4_OPT, 0)
        check("v2_advantages", f"SIMT EP{ep} gate-on geomean",
              geomean([c["ratio_of_medians"] for c in on]), geo_q, FP4_OPT, 4)
        check("v2_advantages", f"SIMT EP{ep} gate-on >1% regressions",
              sum(1 for c in on if c["ratio_of_medians"] < 0.99), 0, FP4_OPT, 0)
        check("v2_advantages", f"SIMT EP{ep} gate-off min cos_dg",
              min(c["cos_dg_min"] for c in off), 1.0, FP4_OPT, 6)
    check("v2_advantages", "SIMT lowest gate-on paired_median",
          min(c["paired_median"] for c in simt if c["gate_on"]), 0.9991, FP4_OPT, 4)

    # Three-column per-cell table (model ids are the display names used in the receipt).
    quoted = {}
    text = (ROOT / "docs/v2_advantages.md").read_text(encoding="utf-8")
    models = {c["model"] for c in fw}
    for line in text.splitlines():
        if not line.startswith("| "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[0] in models:
            try:
                S = int(cells[1])
            except ValueError:
                continue
            quoted[(cells[0], S)] = (float(cells[2]), float(cells[3]), float(cells[4]))
    check("v2_advantages", "three-column table rows", len(quoted), 18, FP4_OPT, 0)
    by_pair = {p: {(c["model"], c["S"]): c for c in fw if c["pair"] == p}
               for p in ("ca", "db", "ba")}
    for (mo, S), (ca, db, ba) in quoted.items():
        for pair, q in (("ca", ca), ("db", db), ("ba", ba)):
            check("v2_advantages", f"fourway {pair} {mo} S={S}",
                  by_pair[pair][(mo, S)]["ratio_of_medians"], q, FP4_OPT, 4)
    for pair, geo_q in (("ca", 1.0202), ("db", 0.9990), ("ba", 1.0367)):
        check("v2_advantages", f"fourway {pair} geomean",
              geomean([c["ratio_of_medians"] for c in fw if c["pair"] == pair]),
              geo_q, FP4_OPT, 4)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verbose", action="store_true", help="print passing checks too")
    args = ap.parse_args()

    verify_90cells()
    verify_ablation()
    verify_costmodel()
    verify_h20_holdout()
    verify_costmodel_l0_and_fit()
    verify_worked_example()
    verify_eplb()
    verify_gcmoe()
    verify_tuning_guide()
    verify_tuning_guide_picks()
    verify_tuning_guide_fit_residuals()
    verify_tuning_guide_l0_sm103()
    verify_sm103_fp8_holdout()
    verify_sm103_knob_validation_table()
    verify_sm103_fp4_bf16_holdout()
    verify_runtime_vs_offline()
    verify_sm103_fp4_reference_grid()
    verify_mi308x_knob_surface()
    verify_mi308x_ep8_validation()
    verify_ep16_provenance()
    verify_ep8_merge_provenance()
    verify_bound_peaks()
    verify_ledger_provenance()
    verify_h20_sharegpt_report()
    verify_fp4_opt_b200()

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
