#!/usr/bin/env python3
"""End-to-end validation of the measured Weave cost model (deep_gemm/mega/costmodel.py).

For every (S_global, routing) cell, inside ONE process group and one palindromic timing
window, measure:
  * every GEMM-tuple variant of an L1 operator profile (`--op-profile`), with env
    base_env + variant.env;
  * `hw_default`   = the L0 hardware env alone (base_env);
  * `compiled_default` = the compiled defaults ({}), nothing injected;
  * `legacy_autotune` (optional, `--legacy-envs`) = the old autotune bucket env for the
    bucket whose S is nearest in log2(S).
Then predict every variant from the routing of THIS step
(`costmodel.rank_histograms_from_topk(wl.topk_global, E, world)`), take the predicted
argmin as the model's choice, and report
  * the regret against the measured oracle (fastest of all arms) and the ratios against
    the compiled defaults / hw defaults / legacy autotune;
  * the prediction error of every variant and the Spearman rank correlation between
    predictions and measurements;
  * whether the model picked the measured-best variant.
With `--check-runtime 1` it also drives `autotune.select_launch_env()` in eager mode with
WEAVE_COSTMODEL_FILE set and checks that the runtime selector reports
source == "costmodel" and the same variant as the offline cost model, and times the
selector (cached and with the routing cache invalidated on every call).

The routings come from `autotune.make_routing` (uniform / skew / zipf:a / spread /
concentrated) -- NOT the synthetic grid routings the L1 calibration used (every active
expert gets exactly r rows) -- so this is an out-of-sample check by construction.

Usage (EP1, single B300):
  python tests/bench_costmodel_e2e.py --model qwen3.8-2.4t --num-processes 1 \
      --op-profile op_q38_ep1.json --s-list 256,1024,2048,4096,8192 \
      --routings uniform,skew,zipf:1.0,zipf:1.5,concentrated,spread \
      --buffer-s 8192 --rounds 3 --out val.json

Self-test of the torch-free half (summary statistics, Spearman, legacy env pick, arm plan):
  python tests/bench_costmodel_e2e.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("WEAVE_REPO_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))


# =============================================================================
# Pure helpers: no torch, no deep_gemm import (unit-tested by --selftest)
# =============================================================================

def env_key(env) -> str:
    """Canonical identity of an env dict (same convention as autotune.env_key)."""
    env = env or {}
    return ";".join(f"{k}={env[k]}" for k in sorted(env))


def _round(x, nd: int = 5):
    return None if x is None else round(float(x), nd)


def geomean(xs):
    vals = [float(x) for x in xs if x is not None and float(x) > 0.0]
    if not vals:
        return None
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def percentile(xs, q: float):
    """Linear-interpolated percentile (q in [0, 100]); None for an empty sample."""
    vals = sorted(float(x) for x in xs if x is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * float(q) / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def average_ranks(xs):
    """1-based ranks, ties receive the average of the ranks they span."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    return ranks


def spearman(xs, ys):
    """Spearman rank correlation with tie-averaged ranks; None if undefined."""
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    rx, ry = average_ranks(list(xs)), average_ranks(list(ys))
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx <= 0.0 or vy <= 0.0:
        return None
    return cov / math.sqrt(vx * vy)


def ratio(num, den):
    return None if (num is None or not den) else round(float(num) / float(den), 5)


def select_legacy_env(table, s_global: int):
    """`--legacy-envs` = {"<S>": {WEAVE_*: ...}}: nearest calibrated bucket in log2(S).

    Ties go to the larger bucket (the rule autotune.select_bucket uses).  Returns
    (bucket_S, env) or (None, None) when the table is empty / unparsable.
    """
    if not table:
        return None, None
    s = max(1, int(s_global))
    best = None  # (distance, bucket_S, env)
    for k, env in table.items():
        try:
            ks = int(k)
        except (TypeError, ValueError):
            continue
        if ks <= 0:
            continue
        d = abs(math.log2(s) - math.log2(ks))
        if best is None or d < best[0] - 1e-12 or (abs(d - best[0]) <= 1e-12 and ks > best[1]):
            best = (d, ks, dict(env or {}))
    return (best[1], best[2]) if best else (None, None)


def plan_arms(base_env, variant_deltas, legacy_env=None):
    """Ordered arm plan for one cell, de-duplicated by env.

    variant_deltas: [(name, delta)] exactly as stored in the L1 op profile; every variant
    arm runs with base_env + delta.  `hw_default` is base_env, `compiled_default` is {},
    `legacy_autotune` (when legacy_env is not None) is the legacy env verbatim (the old
    autotune bucket env is a complete env for the old selector).

    Returns (names, envs, index_of, alias_of):
      names     every requested arm, in order (variants first)
      envs      unique envs, first-seen order (what Timer.measure_set takes)
      index_of  arm name -> index into envs (aliases share the canonical index)
      alias_of  arm name -> canonical arm name, only for arms whose env is a duplicate
    """
    base = dict(base_env or {})
    wanted = [(str(n), {**base, **dict(d)}) for n, d in variant_deltas]
    wanted.append(("hw_default", dict(base)))
    wanted.append(("compiled_default", {}))
    if legacy_env is not None:
        wanted.append(("legacy_autotune", dict(legacy_env)))
    names, envs, index_of, canon, alias_of = [], [], {}, {}, {}
    for n, e in wanted:
        k = env_key(e)
        if k in canon:
            names.append(n)
            index_of[n] = index_of[canon[k]]
            alias_of[n] = canon[k]
            continue
        canon[k] = n
        index_of[n] = len(envs)
        envs.append(dict(e))
        names.append(n)
    return names, envs, index_of, alias_of


def summarize(cells):
    """Summary statistics over all measured cells (pure function, see the module docstring)."""
    def col(key):
        return [c[key] for c in cells if c.get(key) is not None]

    errs, signed = [], []
    for c in cells:
        for v in (c.get("predicted_rel_err") or {}).values():
            if v is not None:
                errs.append(abs(float(v)))
                signed.append(float(v))
    picks = [bool(c["model_picked_best_variant"]) for c in cells
             if c.get("model_picked_best_variant") is not None]
    oracle_picks = [bool(c["model_picked_oracle"]) for c in cells
                    if c.get("model_picked_oracle") is not None]
    rt = [c["runtime"] for c in cells if isinstance(c.get("runtime"), dict)]
    rt_fail = sum(1 for r in rt if not r.get("ok"))
    return dict(
        n_cells=len(cells),
        n_cells_with_model=len(col("model_over_oracle")),
        geomean_model_over_oracle=_round(geomean(col("model_over_oracle"))),
        max_regret=_round(max(col("regret")), 5) if col("regret") else None,
        model_best_variant_frac=_round(sum(picks) / len(picks), 5) if picks else None,
        model_oracle_frac=_round(sum(oracle_picks) / len(oracle_picks), 5) if oracle_picks else None,
        geomean_model_over_compiled_default=_round(geomean(col("model_over_compiled_default"))),
        geomean_model_over_hw_default=_round(geomean(col("model_over_hw_default"))),
        geomean_model_over_legacy=_round(geomean(col("model_over_legacy"))),
        n_cells_with_legacy=len(col("model_over_legacy")),
        n_variant_predictions=len(errs),
        pred_abs_rel_err_median=_round(percentile(errs, 50)),
        pred_abs_rel_err_p90=_round(percentile(errs, 90)),
        pred_signed_rel_err_median=_round(percentile(signed, 50)),
        spearman_median=_round(percentile(col("spearman"), 50), 4),
        spearman_min=_round(min(col("spearman")), 4) if col("spearman") else None,
        runtime_check_failures=rt_fail,
        selector_overhead_us_median=_round(percentile([r.get("overhead_us") for r in rt], 50), 3),
        selector_overhead_invalidated_us_median=_round(
            percentile([r.get("overhead_invalidated_us") for r in rt], 50), 3),
    )


# =============================================================================
# Runtime selector check (torch is imported by the caller)
# =============================================================================

def selector_wiring(at):
    """Static picture of the runtime cost-model wiring (diagnostic, recorded once per run).

    A `False` in `select_launch_env_builds_hist_fn` means the runtime selector never sees the
    real per-step routing and falls back to its expected-uniform histogram, so every cell's
    `runtime.variant` will differ from the offline prediction.
    """
    import dataclasses
    import inspect
    try:
        fields = {f.name for f in dataclasses.fields(at.Selection)}
    except Exception:                           # noqa: BLE001 - diagnostic only
        fields = set()
    try:
        parameters = inspect.signature(at.RuntimeSelector.select).parameters
        has_hist_arg = "hist_fn" in parameters
        has_feat_arg = "feat_fn" in parameters
    except Exception:                           # noqa: BLE001
        has_hist_arg = None
        has_feat_arg = None
    try:
        src = inspect.getsource(at.select_launch_env)
    except Exception:                           # noqa: BLE001
        src = ""
    return dict(
        selection_has_variant="variant" in fields,
        selection_has_predicted_us="predicted_us" in fields,
        select_accepts_hist_fn=has_hist_arg,
        select_accepts_feat_fn=has_feat_arg,
        select_launch_env_builds_hist_fn=("hist_fn=" in src),
        select_launch_env_builds_feat_fn=("feat_fn=" in src),
        non_tuning_env_has_costmodel_file="WEAVE_COSTMODEL_FILE" in getattr(at, "_NON_TUNING_ENV", frozenset()),
    )


def runtime_path_check(at, wl, mma, op_path, expected_variant, expected_pred_us, n_calls: int = 20,
                       expected_env=None):
    """Drive autotune.select_launch_env() in eager mode and verify the cost-model wiring.

    Sets WEAVE_COSTMODEL_FILE for the duration of the check, times the selector with warm
    statistics and again with the routing cache invalidated before every call (in-place
    `topk_idx.add_(0)` bumps `_version`), then restores the environment and clears the
    process-wide selector cache.  `ok` requires source == "costmodel", the same variant as
    the offline cost model, the same predicted us and (when given) the same injected env.
    """
    res = dict(expected_variant=expected_variant,
               expected_predicted_us=_round(expected_pred_us, 3))
    saved = {k: os.environ.get(k) for k in ("WEAVE_COSTMODEL_FILE", "WEAVE_AUTOTUNE")}
    sel_obj = at.get_runtime_selector()
    try:
        os.environ["WEAVE_COSTMODEL_FILE"] = str(op_path)
        os.environ.pop("WEAVE_AUTOTUNE", None)
        sel_obj.clear()
        res["manual_keys"] = list(at.manual_env_keys())
        s0 = at.select_launch_env(wl.buffer, wl.y, mma)
        res["source"] = getattr(s0, "source", None)
        res["variant"] = getattr(s0, "variant", None)
        res["predicted_us"] = _round(getattr(s0, "predicted_us", None), 3)
        res["env"] = dict(getattr(s0, "env", {}) or {})
        res["source_ok"] = res["source"] == "costmodel"
        res["variant_matches"] = res["variant"] == expected_variant
        res["predicted_us_abs_delta"] = (
            None if (res["predicted_us"] is None or res["expected_predicted_us"] is None)
            else round(abs(res["predicted_us"] - res["expected_predicted_us"]), 3))
        # selector overhead with warm (sticky) statistics
        t = []
        for _ in range(int(n_calls)):
            t0 = time.perf_counter()
            at.select_launch_env(wl.buffer, wl.y, mma)
            t.append((time.perf_counter() - t0) * 1e6)
        res["overhead_us"] = round(statistics.median(t), 3)
        # ... and with the routing cache invalidated before every call
        bump_ok = True
        try:
            wl.buffer.topk_idx.add_(0)
        except Exception:                       # noqa: BLE001 - a read-only view is not fatal
            bump_ok = False
        t, last = [], s0
        for _ in range(int(n_calls)):
            if bump_ok:
                wl.buffer.topk_idx.add_(0)
            t0 = time.perf_counter()
            last = at.select_launch_env(wl.buffer, wl.y, mma)
            t.append((time.perf_counter() - t0) * 1e6)
        res["version_bump_ok"] = bump_ok
        res["overhead_invalidated_us"] = round(statistics.median(t), 3)
        res["invalidated_variant"] = getattr(last, "variant", None)
        res["invalidated_predicted_us"] = _round(getattr(last, "predicted_us", None), 3)
        res["env_matches"] = (None if expected_env is None
                              else env_key(res["env"]) == env_key(expected_env))
        res["ok"] = bool(res["source_ok"] and res["variant_matches"]
                         and res["env_matches"] is not False
                         and (res["predicted_us_abs_delta"] is None
                              or res["predicted_us_abs_delta"] <= 0.01))
        if not res["ok"]:
            res["error"] = (f"runtime selector disagrees with the offline cost model: "
                            f"source={res['source']!r} (want 'costmodel'), "
                            f"variant={res['variant']!r} (want {expected_variant!r}), "
                            f"predicted_us={res['predicted_us']} (want {res['expected_predicted_us']}), "
                            f"env_matches={res['env_matches']}")
    except Exception as exc:                    # noqa: BLE001 - recorded, never fatal per cell
        res["ok"] = False
        res["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
        sel_obj.clear()
    return res


# =============================================================================
# Worker: one rank of the benchmark
# =============================================================================

def worker(local_rank, args):
    import torch
    import torch.distributed as dist
    from deep_gemm.utils.dist import init_dist
    rank, world, group = init_dist(local_rank, args.num_processes)
    from deep_gemm.mega import autotune as at
    from deep_gemm.mega import costmodel as cm
    log = print if rank == 0 else (lambda *a, **k: None)

    # Every arm below is expressed as an explicit env; never let a caller's WEAVE_* leak in.
    for k in at.manual_env_keys():
        os.environ.pop(k, None)

    hw = at.query_fingerprint(world)
    fam = hw.family
    if fam not in ("blackwell", "hopper"):
        raise SystemExit(f"[cm-e2e] unsupported family {fam!r} (this bench supports SM10x / SM90)")
    E, K, H, I = at.resolve_model_preset(args.model)
    mma = at.default_mma_type(fam)

    op_path = Path(args.op_profile).expanduser()
    if not op_path.is_file():
        raise SystemExit(f"[cm-e2e] op profile not found: {op_path}")
    prof = cm.load_op_profile(op_path)
    pm = dict(prof.model)
    dims_ok = all(int(pm.get(k, -1)) == v for k, v in (("E", E), ("K", K), ("H", H), ("I", I)))
    dims_ok = dims_ok and str(pm.get("mma_type", "")) == mma and int(pm.get("shared", 0)) == 0
    if not dims_ok:
        log(f"[cm-e2e] WARNING op profile model {pm} does not match runtime "
            f"(E={E} K={K} H={H} I={I} mma={mma} shared=0)")
    if prof.hw_id != hw.hw_id:
        log(f"[cm-e2e] WARNING op profile hw_id={prof.hw_id} != runtime {hw.hw_id}")
    if int(pm.get("ep", world)) != world:
        log(f"[cm-e2e] WARNING op profile ep={pm.get('ep')} != runtime EP{world}: base_env "
            f"(L0-determined) was measured at another EP")

    base_env = {str(k): str(v) for k, v in prof.base_env.items()}
    variants = list(prof.variants)
    if not variants:
        raise SystemExit("[cm-e2e] op profile has no variants")
    var_deltas = [(v.name, dict(v.env)) for v in variants]
    bms = prof.block_ms()

    s_list = [int(x) for x in str(args.s_list).split(",") if x.strip()]
    routings = [x.strip() for x in str(args.routings).split(",") if x.strip()]
    buf_s = max([args.buffer_s] + s_list)
    wl = at.MoEWorkload(group, hw, E, K, H, I, mma, (buf_s + world - 1) // world, seed=args.seed)
    timer = at.Timer(wl, "graph" if fam == "blackwell" else "eager", rounds=args.rounds)

    legacy_table = None
    if args.legacy_envs:
        legacy_table = json.loads(Path(args.legacy_envs).expanduser().read_text(encoding="utf-8"))
        if not isinstance(legacy_table, dict):
            raise SystemExit("[cm-e2e] --legacy-envs must be a JSON object {S: {WEAVE_*: ...}}")

    out = dict(
        schema="weave_costmodel_bench/v1",
        hw=hw.to_dict(), model=args.model, dims=dict(E=E, K=K, H=H, I=I), mma_type=mma, world=world,
        op_profile=str(op_path), op_profile_hw_id=prof.hw_id, op_profile_model=pm,
        op_profile_ep_matches=bool(int(pm.get("ep", world)) == world),
        op_profile_matches_runtime=bool(dims_ok and prof.hw_id == hw.hw_id),
        base_env=base_env,
        variants=[dict(name=v.name, block_m=int(v.block_m), block_m2=v.bm2(), env=dict(v.env),
                       t0_us=v.t0_us, tau_us=v.tau_us, tau_extra_us=v.tau_extra_us,
                       tau_extra2_us=v.tau_extra2_us, gamma_us=v.gamma_us,
                       pi_us=v.pi_us, psi_us=v.psi_us, dup_us=v.dup_us, overlap_inv_p=v.overlap_inv_p, fit=v.fit) for v in variants],
        op_profile_method={k: prof.method[k] for k in
                           ("design", "base_env_policy", "timing", "rounds", "wall_s", "created_utc",
                            "weight_pass_lower_bound_us", "pi_lb_in_us", "pi_lb_out_us")
                           if k in prof.method},
        timing=("cuda_graph_replay_l2_flush" if fam == "blackwell" else "aligned_eager_launch")
               + f", palindromic multi-arm windows x{args.rounds}, slowest rank per window",
        rounds=args.rounds, seed=args.seed, check_runtime=bool(args.check_runtime),
        legacy_envs_file=str(args.legacy_envs or ""),
        selector_wiring=selector_wiring(at),
        cells=[], summary={},
    )
    log(f"[cm-e2e] {hw.hw_id} {args.model} EP{world} variants={[v.name for v in variants]} "
        f"base_env={base_env} bms={bms} cells={len(s_list) * len(routings)}")
    if not out["selector_wiring"]["select_launch_env_builds_feat_fn"]:
        log("[cm-e2e] WARNING select_launch_env does not build a feat_fn: the runtime selector "
            "cannot use the fast routing-feature path")

    for s in s_list:
        for routing in routings:
            t_cell = time.time()
            cell = dict(S=s, routing=routing)
            err = ""
            try:
                wl.set_inputs(s, routing)
                timer.drop()
                tokens = int(wl.tokens)
                n_ref = min(64, tokens)
                rows_ref = torch.arange(n_ref, device="cuda")
                ref = wl.reference_rows(rows_ref)          # collective (all_gather), all ranks
                legacy_s, legacy_env = select_legacy_env(legacy_table, s)
                names, envs, index_of, alias_of = plan_arms(base_env, var_deltas, legacy_env)
                cell.update(tokens_per_rank=tokens, ref_rows=n_ref, legacy_bucket_S=legacy_s, arms={})

                # -- accuracy + compile guard of every arm (mirrors bench_autotune_e2e) --------
                for n in names:
                    if n in alias_of:
                        src = cell["arms"].get(alias_of[n], {})
                        ent = dict(env=envs[index_of[n]], status=src.get("status", "skipped"),
                                   alias_of=alias_of[n])
                        for k in ("cos_vs_ref", "finite", "error"):
                            if k in src:
                                ent[k] = src[k]
                        cell["arms"][n] = ent
                        continue
                    env = envs[index_of[n]]
                    ok, msg, fin, cos = 1.0, "", True, 0.0
                    try:
                        with at.scoped_env(env):
                            wl.y.zero_()
                            wl.launch()
                        torch.cuda.synchronize()
                        y = wl.y.clone()
                        fin = bool(torch.isfinite(y).all())
                        cos = at._cos(y[rows_ref], ref)
                    except Exception as exc:            # noqa: BLE001 - recorded per arm
                        ok, fin, cos = 0.0, False, 0.0
                        msg = f"{type(exc).__name__}: {str(exc)[:300]}"
                    if at._all_reduce_scalar(ok, "min", group) < 1.0:
                        cell["arms"][n] = dict(env=env, status="skipped",
                                               error=msg or "failed on another rank")
                        continue
                    fin = at._all_reduce_scalar(1.0 if fin else 0.0, "min", group) >= 1.0
                    cos = at._all_reduce_scalar(cos, "min", group)
                    status = "ok" if (fin and cos > args.cos_gate) else "accuracy_failed"
                    cell["arms"][n] = dict(env=env, cos_vs_ref=round(cos, 6), finite=fin, status=status)
                    if status != "ok":
                        cell["arms"][n]["error"] = f"cos={cos:.5f} finite={fin}"

                arm_names = [n for n in names
                             if n not in alias_of and cell["arms"][n]["status"] == "ok"]
                if not arm_names:
                    raise RuntimeError("no arm compiled and ran accuracy-clean")

                # -- one palindromic window for every arm, same inputs -----------------------
                times = timer.measure_set([envs[index_of[n]] for n in arm_names])
                med = dict(zip(arm_names, times))
                for n in names:
                    src = med.get(alias_of[n]) if n in alias_of else med.get(n)
                    if src is not None:
                        cell["arms"][n]["median_us"] = round(float(src), 3)

                # -- routing statistics of this very step ------------------------------------
                topk_list = wl.topk_global.tolist()
                hists = cm.rank_histograms_from_topk(topk_list, E, world)
                feats = cm.features_from_topk(topk_list, E, world, bms)
                rows_per_rank = [int(f["rows"]) for f in feats]

                cell["routing_stats"] = dict(
                    rank_rows=rows_per_rank,
                    total_slots=int(sum(rows_per_rank)),
                    hot_expert_rows=[int(max(h)) if h else 0 for h in hists],
                    r_in=[int(f.get("r_in", 0)) for f in feats],
                    u_in=[int(f.get("u_in", 0)) for f in feats],
                    k_tiles_by_bm={str(bm): [int(f["k_tiles"][bm]) for f in feats] for bm in bms},
                    pad_by_bm={str(bm): [int(f["k_tiles"][bm]) * bm for f in feats] for bm in bms},
                )

                # -- prediction and model choice ---------------------------------------------
                preds = [cm.predict_features(v, feats) for v in variants]
                pred_us = {p.variant: float(p.us) for p in preds}
                cell["predicted_us"] = {n: round(v, 3) for n, v in pred_us.items()}
                cell["predicted_rel_err"] = {
                    n: round((pred_us[n] - cell["arms"][n]["median_us"]) / cell["arms"][n]["median_us"], 5)
                    for n in pred_us if cell["arms"].get(n, {}).get("median_us")}
                order = sorted(preds, key=lambda p: p.us)
                pick_any = order[0].variant
                viable = [p.variant for p in order
                          if cell["arms"].get(p.variant, {}).get("median_us") is not None]
                pick = viable[0] if viable else None
                sel_env, sel_preds = cm.select_features(prof, feats)
                expect_env = {**base_env, **dict(prof.variant(pick_any).env)}
                cell["model"] = dict(
                    pick=pick, pick_any=pick_any, pick_overrode_skipped=bool(pick and pick != pick_any),
                    predicted_us=round(pred_us[pick_any], 3),
                    predicted_us_pick=None if pick is None else round(pred_us[pick], 3),
                    us=None if pick is None else cell["arms"][pick]["median_us"],
                    accuracy_cos=None if pick is None else cell["arms"][pick].get("cos_vs_ref"),
                    select_argmin=sel_preds[0].variant if sel_preds else None,
                    select_env_matches_prediction=env_key(sel_env) == env_key(expect_env),
                    env=sel_env,
                )

                # -- oracle and ratios --------------------------------------------------------
                measured = {n: cell["arms"][n]["median_us"] for n in names
                            if cell["arms"][n].get("median_us") is not None}
                best_arm = min(measured, key=measured.get)
                mu = cell["model"]["us"]
                cell["oracle"] = dict(arm=best_arm, us=measured[best_arm])
                cell["model_over_oracle"] = ratio(mu, measured[best_arm])
                cell["regret"] = (None if cell["model_over_oracle"] is None
                                  else round(cell["model_over_oracle"] - 1.0, 5))
                cell["model_over_compiled_default"] = ratio(mu, measured.get("compiled_default"))
                cell["model_over_hw_default"] = ratio(mu, measured.get("hw_default"))
                cell["model_over_legacy"] = ratio(mu, measured.get("legacy_autotune"))
                var_meas = {n: measured[n] for n in measured if n in pred_us}
                cell["model_picked_best_variant"] = bool(
                    pick and var_meas and pick == min(var_meas, key=var_meas.get))
                cell["model_picked_oracle"] = bool(pick and pick == best_arm)
                cell["spearman"] = (
                    round(spearman([pred_us[n] for n in var_meas],
                                   [var_meas[n] for n in var_meas]), 4)
                    if len(var_meas) >= 2 else None)

                # -- runtime selector path ----------------------------------------------------
                if args.check_runtime:
                    if pick is None:
                        cell["runtime"] = dict(ok=False,
                                               error="no variant survived the accuracy/compile guard")
                    else:
                        cell["runtime"] = runtime_path_check(
                            at, wl, mma, op_path, pick, cell["model"]["predicted_us_pick"],
                            n_calls=args.selector_calls,
                            expected_env={**base_env, **dict(prof.variant(pick).env)})

                cell["wall_s"] = round(time.time() - t_cell, 2)
                if rank == 0:
                    pairs = " ".join(f"{n}={pred_us[n]:.0f}/{measured[n]:.0f}"
                                     for n in pred_us if n in measured)
                    rt = cell.get("runtime") or {}
                    log(f"[cm-e2e] S={s} {routing}: model={pick} pred={cell['model']['predicted_us_pick']}us "
                        f"meas={mu}us oracle={best_arm}:{measured[best_arm]}us regret={cell['regret']} "
                        f"m/cd={cell['model_over_compiled_default']} m/hw={cell['model_over_hw_default']} "
                        f"m/lg={cell['model_over_legacy']} rho={cell['spearman']} "
                        f"best={cell['model_picked_best_variant']} rt={rt.get('source')}/{rt.get('variant')} "
                        f"rt_ok={rt.get('ok')} ovh={rt.get('overhead_us')}/{rt.get('overhead_invalidated_us')}us "
                        f"({cell['wall_s']}s)")
                    log(f"[cm-e2e]   S={s} {routing} pred/meas us: {pairs}")
            except Exception as exc:                    # noqa: BLE001 - one bad cell must not kill the run
                err = f"{type(exc).__name__}: {str(exc)[:300]}"
            if at._all_reduce_scalar(1.0 if err else 0.0, "max", group) >= 1.0:
                cell["error"] = err or "failed on another rank"
                if rank == 0:
                    log(f"[cm-e2e] S={s} {routing}: CELL FAILED: {cell['error']}")
            out["cells"].append(cell)
            out["summary"] = summarize(out["cells"])
            if rank == 0:
                Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")

    out["summary"] = summarize(out["cells"])
    if rank == 0:
        Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
        log("[cm-e2e] SUMMARY " + json.dumps(out["summary"], sort_keys=True))
        print("WROTE", args.out, flush=True)
    dist.barrier(group=group)
    # Release the symmetric buffer and cached CUDA tensors while the process group is alive.
    del wl
    dist.destroy_process_group()


# =============================================================================
# CLI
# =============================================================================

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="", help="shape preset from autotune.MODEL_PRESETS")
    ap.add_argument("--num-processes", type=int, default=1)
    ap.add_argument("--op-profile", default="", help="L1 operator profile JSON (costmodel_calibrate)")
    ap.add_argument("--s-list", default="256,1024,2048,4096,8192")
    ap.add_argument("--routings", default="uniform,skew,zipf:1.0,zipf:1.5,concentrated,spread")
    ap.add_argument("--buffer-s", type=int, default=8192)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cos-gate", type=float, default=0.99)
    ap.add_argument("--legacy-envs", default="",
                    help='JSON {"<S>": {WEAVE_*: ...}} of the legacy autotune bucket envs')
    ap.add_argument("--check-runtime", type=int, default=1)
    ap.add_argument("--selector-calls", type=int, default=20, help="timed select_launch_env calls")
    ap.add_argument("--strict-runtime", type=int, default=1,
                    help="exit non-zero (after writing --out) when the runtime selector disagrees")
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true", help="run the torch-free self-test and exit")
    args = ap.parse_args(argv)

    if not args.model or not args.op_profile or not args.out:
        ap.error("--model, --op-profile and --out are required (unless --selftest)")
    s_list = [int(x) for x in args.s_list.split(",") if x.strip()]
    bad = [s for s in s_list if s % max(1, args.num_processes)]
    if bad:
        ap.error(f"--s-list entries must be multiples of --num-processes {args.num_processes}: {bad}")
    if args.num_processes > 8:
        ap.error("--num-processes > 8 is not supported by the MoE workload")

    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)

    if args.check_runtime and args.strict_runtime:
        try:
            doc = json.loads(Path(args.out).read_text(encoding="utf-8"))
            bad_cells = doc.get("summary", {}).get("runtime_check_failures", 0)
        except Exception:                       # noqa: BLE001 - nothing to check if no output
            return 0
        if bad_cells:
            print(f"[cm-e2e] FAILED: runtime selector disagreed with the offline cost model in "
                  f"{bad_cells} cell(s); see {args.out} (summary.runtime_check_failures / cells[].runtime)",
                  file=sys.stderr)
            return 1
    return 0


# =============================================================================
# Self-test of the torch-free half (fake data; runs on a machine without a GPU)
# =============================================================================

def run_selftest() -> int:
    failures = []

    def check(name, got, want, tol=1e-9):
        if isinstance(want, float) and isinstance(got, (int, float)):
            ok = abs(float(got) - want) <= tol
        else:
            ok = got == want
        if not ok:
            failures.append(f"{name}: got {got!r} want {want!r}")
        print(f"  [{'ok' if ok else 'FAIL'}] {name}: {got!r}")

    print("[selftest] geomean / percentile")
    check("geomean([2,8])", geomean([2, 8]), 4.0)
    check("geomean([])", geomean([]), None)
    check("geomean skips None/0", geomean([4, None, 0]), 4.0)
    check("percentile([0..4],50)", percentile([0, 1, 2, 3, 4], 50), 2.0)
    check("percentile([0..4],90)", percentile([0, 1, 2, 3, 4], 90), 3.6)
    check("percentile([],90)", percentile([], 90), None)

    print("[selftest] spearman")
    check("monotone", spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
    check("reversed", spearman([1, 2, 3, 4], [40, 30, 20, 10]), -1.0)
    check("ties", spearman([1, 2, 2, 3], [1, 2, 3, 4]), 0.9486832980505138)
    check("constant -> None", spearman([1, 1, 1], [1, 2, 3]), None)
    check("short -> None", spearman([1], [2]), None)

    print("[selftest] select_legacy_env")
    table = {"256": {"WEAVE_GEMM1_CONFIG": "16"}, "1024": {"WEAVE_GEMM1_CONFIG": "64"}}
    check("S=2048 -> 1024", select_legacy_env(table, 2048), (1024, {"WEAVE_GEMM1_CONFIG": "64"}))
    check("S=512 tie -> larger", select_legacy_env(table, 512), (1024, {"WEAVE_GEMM1_CONFIG": "64"}))
    check("S=256 -> 256", select_legacy_env(table, 256), (256, {"WEAVE_GEMM1_CONFIG": "16"}))
    check("S=8192 -> 1024", select_legacy_env(table, 8192), (1024, {"WEAVE_GEMM1_CONFIG": "64"}))
    check("empty table", select_legacy_env({}, 1024), (None, None))
    check("none table", select_legacy_env(None, 1024), (None, None))
    check("bad keys ignored", select_legacy_env({"x": {}, "512": {"a": "1"}}, 512), (512, {"a": "1"}))

    print("[selftest] plan_arms")
    names, envs, index_of, alias_of = plan_arms(
        {"WEAVE_DISPATCH_ACTIVE_SMS": "148"},
        [("bm64", {"WEAVE_GEMM1_CONFIG": "64"}), ("bm96", {"WEAVE_GEMM1_CONFIG": "96"})],
        {"WEAVE_GEMM1_CONFIG": "32"})
    check("names order", names, ["bm64", "bm96", "hw_default", "compiled_default", "legacy_autotune"])
    check("unique envs", [env_key(e) for e in envs],
          [env_key({"WEAVE_DISPATCH_ACTIVE_SMS": "148", "WEAVE_GEMM1_CONFIG": "64"}),
           env_key({"WEAVE_DISPATCH_ACTIVE_SMS": "148", "WEAVE_GEMM1_CONFIG": "96"}),
           env_key({"WEAVE_DISPATCH_ACTIVE_SMS": "148"}),
           env_key({}),
           env_key({"WEAVE_GEMM1_CONFIG": "32"})])
    check("variant overrides base", envs[0]["WEAVE_GEMM1_CONFIG"], "64")
    check("variant keeps base", envs[0]["WEAVE_DISPATCH_ACTIVE_SMS"], "148")
    check("hw_default == base", envs[index_of["hw_default"]], {"WEAVE_DISPATCH_ACTIVE_SMS": "148"})
    check("compiled_default == {}", envs[index_of["compiled_default"]], {})
    check("legacy not merged with base", envs[index_of["legacy_autotune"]], {"WEAVE_GEMM1_CONFIG": "32"})
    check("no aliases here", alias_of, {})
    names2, envs2, index_of2, alias_of2 = plan_arms(
        {}, [("bm64", {"WEAVE_GEMM1_CONFIG": "64"}), ("bm96", {})])
    check("empty base: names", names2, ["bm64", "bm96", "hw_default", "compiled_default"])
    check("empty base: envs", [env_key(e) for e in envs2], ["WEAVE_GEMM1_CONFIG=64", ""])
    check("bm96 aliases hw_default", alias_of2.get("bm96"), None)
    check("hw_default aliases a variant", alias_of2.get("hw_default"), "bm96")
    check("compiled_default aliased too", alias_of2.get("compiled_default"), "bm96")
    check("alias index shared", index_of2["hw_default"], index_of2["bm96"])

    print("[selftest] ratio / summarize")
    check("ratio", ratio(9.0, 10.0), 0.9)
    check("ratio den 0", ratio(9.0, 0.0), None)
    fake = [
        dict(model_over_oracle=1.0, regret=0.0, model_over_compiled_default=0.9,
             model_over_hw_default=0.95, model_over_legacy=0.92,
             model_picked_best_variant=True, model_picked_oracle=True, spearman=1.0,
             predicted_rel_err={"a": -0.1, "b": 0.2},
             runtime=dict(ok=True, overhead_us=40.0, overhead_invalidated_us=300.0)),
        dict(model_over_oracle=1.05, regret=0.05, model_over_compiled_default=1.0,
             model_over_hw_default=1.0, model_over_legacy=None,
             model_picked_best_variant=False, model_picked_oracle=False, spearman=0.5,
             predicted_rel_err={"a": -0.05},
             runtime=dict(ok=True, overhead_us=44.0, overhead_invalidated_us=320.0)),
        dict(model_over_oracle=1.02, regret=0.02, model_over_compiled_default=None,
             model_over_hw_default=None, model_over_legacy=None,
             model_picked_best_variant=True, model_picked_oracle=False, spearman=None,
             predicted_rel_err={}, runtime=dict(ok=False, error="source='profile'")),
    ]
    s = summarize(fake)
    check("n_cells", s["n_cells"], 3)
    check("n_cells_with_model", s["n_cells_with_model"], 3)
    check("geomean model/oracle", s["geomean_model_over_oracle"], 1.02313, 2e-5)
    check("max_regret", s["max_regret"], 0.05)
    check("best variant frac", s["model_best_variant_frac"], 0.66667, 2e-5)
    check("oracle frac", s["model_oracle_frac"], 0.33333, 2e-5)
    check("geomean model/cd", s["geomean_model_over_compiled_default"], 0.94868, 2e-5)
    check("geomean model/hw", s["geomean_model_over_hw_default"], 0.97468, 2e-5)
    check("geomean model/legacy", s["geomean_model_over_legacy"], 0.92, 1e-9)
    check("n legacy cells", s["n_cells_with_legacy"], 1)
    check("n predictions", s["n_variant_predictions"], 3)
    check("median abs err", s["pred_abs_rel_err_median"], 0.1)
    check("p90 abs err", s["pred_abs_rel_err_p90"], 0.18)
    check("median signed err", s["pred_signed_rel_err_median"], -0.05)
    check("spearman median", s["spearman_median"], 0.75)
    check("spearman min", s["spearman_min"], 0.5)
    check("runtime failures", s["runtime_check_failures"], 1)
    check("overhead median", s["selector_overhead_us_median"], 42.0)
    check("overhead invalidated median", s["selector_overhead_invalidated_us_median"], 310.0)

    print("[selftest] features_from_topk + predict_features (v2 compat & v3 comm)")
    import importlib.util
    cm_spec = importlib.util.spec_from_file_location("_selftest_cm", REPO / "deep_gemm" / "mega" / "costmodel.py")
    cm_mod = importlib.util.module_from_spec(cm_spec)
    sys.modules[cm_spec.name] = cm_mod
    cm_spec.loader.exec_module(cm_mod)
    tk_lo, _ = cm_mod.grid_topk_comm(16, 4, 2, 6, 32, 0)
    tk_hi, _ = cm_mod.grid_topk_comm(16, 4, 2, 6, 32, 4)
    v2_var = cm_mod.Variant("bm64", {"WEAVE_GEMM1_CONFIG": "64"}, 64,
                            t0_us=10.0, tau_us=2.5, tau_extra_us=1.2, gamma_us=0.01)
    h_hi = cm_mod.rank_histograms_from_topk(tk_hi, 16, 2)
    f_hi = cm_mod.features_from_topk(tk_hi, 16, 2, [64, 128])
    check("v2 pi=psi=0 matches hist predict", cm_mod.predict_features(v2_var, f_hi).us,
          cm_mod.predict(v2_var, h_hi).us)
    v_def = cm_mod.Variant("g128", {"WEAVE_GEMM1_CONFIG": "128:32:128:0:1"}, 128,
                           t0_us=20.0, tau_us=1.0, tau_extra_us=0.5, gamma_us=0.005, pi_us=0.08, psi_us=0.02)
    v_comm = cm_mod.Variant("g128+comm_smem", {"WEAVE_GEMM1_CONFIG": "128:32:128:0:1",
                                               "WEAVE_SCATTER_OWNER": "comm_only",
                                               "WEAVE_SCATTER_STAGING": "smem"}, 128,
                            t0_us=24.0, tau_us=1.0, tau_extra_us=0.5, gamma_us=0.005, pi_us=0.02, psi_us=0.01)
    prof_v3 = cm_mod.OpProfile("hw", {"E": 16, "K": 4, "H": 64, "I": 32, "shared": 0, "mma_type": "fp8xfp4"},
                               {}, [v_def, v_comm])
    f_lo = cm_mod.features_from_topk(tk_lo, 16, 2, prof_v3.block_ms())
    check("v3 kr=0 picks default comm", cm_mod.select_features(prof_v3, f_lo)[1][0].variant, "g128")
    check("v3 kr=4 picks comm_smem", cm_mod.select_features(prof_v3, f_hi)[1][0].variant, "g128+comm_smem")

    if failures:
        print(f"[selftest] FAILED ({len(failures)}):")
        for f in failures:
            print("   -", f)
        return 1
    print("[selftest] OK")
    return 0


if __name__ == "__main__" and "--selftest" in sys.argv:
    sys.exit(run_selftest())

if __name__ == "__main__":
    sys.exit(main())