"""L1 operator calibration for the Weave cost model (see costmodel.py).

For every candidate GEMM-tuple variant (on top of the L0 hardware env) measure the real MegaMoE
kernel on synthetic routings where `a` experts per rank each receive exactly `r` rows, then fit
    T = T0 + tau * k_tiles + gamma * rows        (k_tiles, rows of the bottleneck rank)
per variant.  No production routing is used here; validation lives in tests/bench_costmodel_e2e.py.

    python -m deep_gemm.mega.costmodel_calibrate --model qwen3.8-2.4t --num-processes 4 \
        --hw-profile ~/.deep_gemm/weave_costmodel/hw__<hw_id>.json [--out op.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

from . import costmodel as cm

# GEMM tuples per family: the same ladder the shape-adaptive host heuristic draws from.
BLACKWELL_TUPLES = [
    ("bm16", "16:8:256", None), ("bm32", "32:16:128", None), ("bm64", "64:16:128", None),
    ("bm80", "80:8:128:0:2", None), ("bm96", "96:16", "96:8"), ("bm128", "128:32:128:0:1", None),
    ("bm192", "192:32", None), ("bm240", "240:24", "240:8"),
]
HOPPER_TUPLES = [("bm16", "16", "16"), ("bm32", "32", "64"), ("bm64", "64", "64"), ("bm128", "128", "128")]
HOPPER_V3_TUPLES = [
    ("h16", "16", "16"), ("h32", "32", "32"), ("h32x64", "32", "64"),
    ("h64", "64", "64"), ("h128", "128", "128"),
]


def variants_for(family: str, only: str = "") -> List[cm.Variant]:
    rows = BLACKWELL_TUPLES if family == "blackwell" else HOPPER_TUPLES
    keep = {x for x in only.split(",") if x}
    out = []
    for name, g1, g2 in rows:
        if keep and name not in keep:
            continue
        out.append(cm.Variant(name=name, env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2 or g1},
                              block_m=cm.tuple_block_m(g1)))
    return out


def variants_v3(family: str, hw=None, only: str = "") -> List[cm.Variant]:
    """v3 candidate set: complete GEMM1/GEMM2 tuples (incl. STORE/BK/EPI variations and asymmetric
    GEMM1 != GEMM2) with the default communication path, plus communication configurations on the
    anchor GEMM tuple (`g128` on Blackwell, `h64` on Hopper).  Every entry is compile- and
    accuracy-guarded by the calibrator."""
    from .autotune import sm_fraction, SCATTER_EPI, SCATTER_COMM
    keep = {x.strip() for x in only.split(",") if x.strip()}
    out: List[cm.Variant] = []
    if family == "blackwell":
        g = [  # name, GEMM1 tuple, GEMM2 tuple
            ("g64", "64:16:128", "64:16:128"),
            ("g96", "96:16", "96:8"),
            ("g128", "128:32:128:0:1", "128:32:128:0:1"),
            ("g128_s16e2", "128:16:128:0:2", "128:16:128:0:2"),
            ("g128_bk256", "128:32:256:0:1", "128:32:256:0:1"),
            ("g64x128", "64:16:128", "128:32:128"),
            ("g192", "192:32", "192:32"),            # large-M tiles: needed once m_e > ~128 (EP2 S>=8192)
            ("g240", "240:24", "240:8"),
            ("g64x192", "64:16:128", "192:32"),      # asymmetric; smaller tile must divide the larger one
        ]
        comm = [("rp2048", {"WEAVE_REG_PULL_BYTES": "2048"}),
                ("rp1024", {"WEAVE_REG_PULL_BYTES": "1024"}),
                ("comm_smem", {"WEAVE_SCATTER_OWNER": "comm_only", "WEAVE_SCATTER_STAGING": "smem"})]
        if hw is not None:
            comm.append(("d50", {"WEAVE_DISPATCH_ACTIVE_SMS": str(sm_fraction(0.5, hw))}))
        for name, g1, g2 in g:
            out.append(cm.Variant(name=name, env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2},
                                  block_m=cm.tuple_block_m(g1), block_m2=cm.tuple_block_m(g2)))
        # communication configs on a mid tile and on a large tile, so comm choice is not tied to one GEMM size
        for gname, gt in (("g128", "128:32:128:0:1"), ("g192", "192:32")):
            for cname, cenv in comm:
                out.append(cm.Variant(name=f"{gname}+{cname}",
                                      env={"WEAVE_GEMM1_CONFIG": gt, "WEAVE_GEMM2_CONFIG": gt, **cenv},
                                      block_m=cm.tuple_block_m(gt), block_m2=cm.tuple_block_m(gt)))
    elif family == "hopper":
        for name, g1, g2 in HOPPER_V3_TUPLES:
            out.append(cm.Variant(name=name, env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2},
                                  block_m=cm.tuple_block_m(g1), block_m2=cm.tuple_block_m(g2)))
        comm = [("epi", dict(SCATTER_EPI)),
                ("comm", dict(SCATTER_COMM)),
                ("dw8", {"WEAVE_DISPATCH_WARPS": "8"})]
        if hw is not None:
            comm.append(("d85", {"WEAVE_DISPATCH_ACTIVE_SMS": str(sm_fraction(0.85, hw))}))
            comm.append(("vh10n", {"WEAVE_V_HEAD": str(10 * hw.num_sms)}))
        for cname, cenv in comm:
            out.append(cm.Variant(name=f"h64+{cname}",
                                  env={"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64", **cenv},
                                  block_m=64, block_m2=64))
    else:
        raise NotImplementedError(f"v3 candidate set is not defined for family {family!r} (supports blackwell, hopper)")
    if keep:
        out = [v for v in out if v.name in keep]
    return out


def variants_roofline(family: str, hw=None, hwp=None, ep: int = 1, row_bytes: int = 0,
                      only: str = "") -> List[cm.Variant]:
    """Roofline candidate set with empty base_env: full GEMM ladder under default comm {} plus
    L0-derived comm options (+rp, +l0 on Blackwell; +comm, +epi, +dw8, +d on Hopper)."""
    from .autotune import SCATTER_EPI, SCATTER_COMM
    keep = {x.strip() for x in only.split(",") if x.strip()}
    out: List[cm.Variant] = []
    if family == "blackwell":
        for name, g1, g2 in BLACKWELL_TUPLES:
            g2 = g2 or g1
            out.append(cm.Variant(name=name, env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2},
                                  block_m=cm.tuple_block_m(g1), block_m2=cm.tuple_block_m(g2)))
        if ep > 1 and hwp is not None:
            q = hwp.reg_pull_bytes(4, row_bytes=row_bytes)
            if q > 0:
                for name, g1, g2 in BLACKWELL_TUPLES:
                    bm = cm.tuple_block_m(g1)
                    if bm < 64:
                        continue
                    g2 = g2 or g1
                    out.append(cm.Variant(
                        name=f"{name}+rp{q}",
                        env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2,
                             "WEAVE_REG_PULL_BYTES": str(q)},
                        block_m=bm, block_m2=cm.tuple_block_m(g2)))
    elif family == "hopper":
        out.append(cm.Variant(name="h_split", env={}, block_m=64, block_m2=64))
        for name, g1, g2 in (("h32", "32", "32"), ("h32x64", "32", "64"),
                             ("h64", "64", "64"), ("h128", "128", "128")):
            out.append(cm.Variant(name=name, env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2},
                                  block_m=cm.tuple_block_m(g1), block_m2=cm.tuple_block_m(g2)))
        if ep > 1:
            for name, g1, g2 in (("h32x64", "32", "64"), ("h64", "64", "64")):
                out.append(cm.Variant(
                    name=f"{name}+comm",
                    env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2, **SCATTER_COMM},
                    block_m=cm.tuple_block_m(g1), block_m2=cm.tuple_block_m(g2)))
            if hwp is not None:
                d = hwp.dispatch_active_sms(4)
                if d > 0:
                    out.append(cm.Variant(
                        name=f"h64+d{d}",
                        env={"WEAVE_GEMM1_CONFIG": "64", "WEAVE_GEMM2_CONFIG": "64",
                             "WEAVE_DISPATCH_ACTIVE_SMS": str(d)},
                        block_m=64, block_m2=64))
    else:
        for name, g1, g2 in HOPPER_TUPLES:
            out.append(cm.Variant(name=name, env={"WEAVE_GEMM1_CONFIG": g1, "WEAVE_GEMM2_CONFIG": g2},
                                  block_m=cm.tuple_block_m(g1), block_m2=cm.tuple_block_m(g2)))
    if keep:
        out = [v for v in out if v.name in keep]
    return out


def design(num_experts: int, num_topk: int, world: int, s_max: int) -> List[Dict[str, int]]:
    """(active experts per rank, rows per expert) grid: dense r sweep at a=largest legal active
    count, plus two lower active counts to separate T0 from the per-expert terms."""
    epr = num_experts // world

    def legal(a, r):
        return (a * world * r) % (num_topk * world) == 0 and a * world >= num_topk

    a_hi = max(a for a in range(1, epr + 1) if all(legal(a, r) for r in (1, 2, 3)))
    pts = []
    for r in (1, 2, 4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 240, 256, 320, 384, 512):
        if legal(a_hi, r) and a_hi * world * r // num_topk <= s_max:
            pts.append(dict(a=a_hi, r=r))
    for frac, rs in ((0.5, (4, 32, 96, 192, 320)), (0.25, (8, 64, 256))):
        a = max(1, int(a_hi * frac))
        while a > 1 and not all(legal(a, r) for r in rs):
            a -= 1
        for r in rs:
            if legal(a, r) and a * world * r // num_topk <= s_max:
                pts.append(dict(a=a, r=r))
    return pts


def design_comm(num_experts: int, num_topk: int, world: int, s_max: int) -> List[Dict[str, int]]:
    """v3 communication calibration grid `(a, t_r, kr)` for `costmodel.grid_topk_comm`.

    Sweeps `(tokens_per_rank, k_remote)` at `a_hi = min(250, epr)`, plus a second distinct
    non-power-of-two `a_lo < a_hi` (125 when `a_hi == 250`, ~0.78*a_hi such as 100 when `epr == 128`)
    so `tau` and `gamma` remain identifiable even when `epr` is a power of two."""
    epr = num_experts // world
    a_hi = min(250, epr)
    if a_hi >= 250:
        a_lo = 125
    else:
        a_lo = max(num_topk, min(a_hi - 1, int(round(a_hi * 100 / 128))))

    def check_preconditions(a: int, t_r: int, kr: int) -> None:
        assert 0 < a <= epr and 0 <= kr <= num_topk and (world > 1 or kr == 0), (a, epr, kr, num_topk, world)
        assert num_topk - kr <= a and (kr == 0 or -(-kr // max(1, world - 1)) <= a), (a, kr, num_topk, world)
        assert t_r > 0 and world * t_r <= s_max, (t_r, world, s_max)

    trs = [t_r for t_r in (256, 1024, 2048, 4096) if world * t_r <= s_max]
    krs = [kr for kr in (0, 2, 5, 8, 10) if kr <= num_topk and (world > 1 or kr == 0)]
    if world > 1 and num_topk not in krs:
        krs.append(num_topk)

    pts: List[Dict[str, int]] = []
    for t_r in trs:
        for kr in krs:
            check_preconditions(a_hi, t_r, kr)
            pts.append(dict(a=a_hi, t_r=t_r, kr=kr))

    if a_lo < a_hi and trs and krs:
        kr_lo = 5 if 5 in krs else krs[len(krs) // 2]
        lo_trs = [t_r for t_r in (1024, 4096) if world * t_r <= s_max]
        if len(lo_trs) < 2:
            for t_r in reversed(trs):
                if t_r not in lo_trs:
                    lo_trs.append(t_r)
                if len(lo_trs) >= 2:
                    break
            lo_trs.sort()
        for t_r in lo_trs:
            check_preconditions(a_lo, t_r, kr_lo)
            pts.append(dict(a=a_lo, t_r=t_r, kr=kr_lo))
    return pts


def design_roofline(num_experts: int, num_topk: int, world: int, s_max: int) -> List[Dict[str, Any]]:
    """Combined grid + communication-diversity calibration design for roofline fitting."""
    pts: List[Dict[str, Any]] = [dict(kind="grid", **p) for p in design(num_experts, num_topk, world, s_max)]
    epr = num_experts // world
    def _legal(a: int, r: int) -> bool:
        return (a * world * r) % (num_topk * world) == 0 and a * world >= num_topk
    a_hi = max(a for a in range(1, epr + 1) if all(_legal(a, r) for r in (1, 2, 3)))
    seen_grid = {(p["a"], p["r"]) for p in pts if p["kind"] == "grid"}
    for r in (36, 68, 132):
        if (a_hi, r) not in seen_grid and _legal(a_hi, r) and a_hi * world * r // num_topk <= s_max:
            pts.append(dict(kind="grid", a=a_hi, r=r))
            seen_grid.add((a_hi, r))
    a_hot = max(1, -(-num_topk // world))
    if a_hot < a_hi and epr >= 4 * a_hot:
        step_r = num_topk // math.gcd(a_hot, num_topk)
        r_max = ((s_max * num_topk) // (a_hot * world) // step_r) * step_r
        for frac in (0.5, 1.0):
            r_h = (int(r_max * frac) // step_r) * step_r
            if (r_h >= 2048 and (a_hot, r_h) not in seen_grid
                    and _legal(a_hot, r_h) and a_hot * world * r_h // num_topk <= s_max):
                pts.append(dict(kind="grid", a=a_hot, r=r_h))
                seen_grid.add((a_hot, r_h))
    if world > 1:
        epr = num_experts // world
        a_c = min(250, epr)
        trs = []
        for t in (min(1024, s_max // world), s_max // world):
            if t > 0 and t not in trs and world * t <= s_max:
                trs.append(t)
        for t_r in trs:
            pts.append(dict(kind="comm", a=a_c, t_r=t_r, kr=0))
            pts.append(dict(kind="comm", a=a_c, t_r=t_r, kr=num_topk))
            if a_c >= (num_topk + 1) // 2:
                pts.append(dict(kind="concentrated", a=a_c, t_r=t_r))
    return pts


def l0_comm_bounds(hwp, hidden: int, dispatch_warps: int = 4) -> Dict[str, object]:
    """L0 reference lower bounds for exposed per-row ingress (`row_in / B_in`) and egress (`row_out / B_out`)."""
    row_in_bytes = float(hidden) * (1.0 + 1.0 / 32.0)   # FP8 row + 4B scale per 128 elements (or UE8M0 per 32)
    row_out_bytes = 2.0 * float(hidden)                 # BF16 FC2 scatter row
    w_key = str(dispatch_warps)
    pi_in = (round(row_in_bytes / (hwp.b_in(hwp.num_sms, dispatch_warps) * 1e3), 6)
             if (hwp is not None and hwp.b_in_gbps.get(w_key)) else None)
    pi_out = (round(row_out_bytes / (hwp.b_out(hwp.num_sms, dispatch_warps) * 1e3), 6)
              if (hwp is not None and hwp.b_out_gbps.get(w_key)) else None)
    return dict(row_in_bytes=int(round(row_in_bytes)), row_out_bytes=int(round(row_out_bytes)),
                pi_lb_in_us=pi_in, pi_lb_out_us=pi_out)


def worker(local_rank: int, args):
    import torch
    import torch.distributed as dist
    from deep_gemm.utils.dist import init_dist
    rank, world, group = init_dist(local_rank, args.num_processes)
    from deep_gemm.mega import autotune as at
    for k in at.manual_env_keys():
        os.environ.pop(k)
    hw = at.query_fingerprint(world)
    fam = hw.family
    E, K, H, I = at.resolve_model_preset(args.model)
    mma = at.default_mma_type(fam)
    hwp = cm.load_hw_profile(args.hw_profile) if args.hw_profile else None
    is_comm = args.design == "comm"
    is_roof = args.design == "roofline"
    row_bytes = at.act_row_bytes(H, mma)
    base = {} if (is_comm or is_roof) else (hwp.hardware_env(dispatch_warps=4, ep=world, row_bytes=row_bytes) if hwp else {})
    if is_roof:
        variants = variants_roofline(fam, hw=hw, hwp=hwp, ep=world, row_bytes=row_bytes, only=args.only)
    elif is_comm:
        variants = variants_v3(fam, hw, args.only)
    else:
        variants = variants_for(fam, args.only)
    legal = []
    for v in variants:
        why = at.static_legal({**base, **v.env}, fam, ep=world, row_bytes=row_bytes)
        if why:
            print(f"[cm-calib] drop {v.name}: {why}") if rank == 0 else None
        else:
            legal.append(v)
    variants = legal
    log = print if rank == 0 else (lambda *a, **k: None)
    s_max = args.buffer_s
    wl = at.MoEWorkload(group, hw, E, K, H, I, mma, (s_max + world - 1) // world, seed=args.seed)
    timer = at.Timer(wl, "graph" if fam == "blackwell" else "eager", rounds=args.rounds)
    if is_roof:
        pts = design_roofline(E, K, world, s_max)
    elif is_comm:
        pts = design_comm(E, K, world, s_max)
    else:
        pts = design(E, K, world, s_max)
    log(f"[cm-calib] {hw.hw_id} {args.model} design={args.design} base_env={base} "
        f"variants={[v.name for v in variants]} points={len(pts)}")

    def set_grid(a, r):
        topk, s = cm.grid_topk(E, K, world, a, r)
        ti = torch.tensor(topk, dtype=torch.int64)
        g = torch.Generator().manual_seed(args.seed + 17 * r + a)
        w = torch.softmax(torch.randn((s, K), generator=g, device="cpu"), dim=-1).float()
        timer.drop()
        wl.set_inputs(s, f"grid_a{a}_r{r}", topk=ti, weights=w)
        return s

    def set_comm(a, t_r, kr):
        topk, s = cm.grid_topk_comm(E, K, world, a, t_r, kr)
        ti = torch.tensor(topk, dtype=torch.int64)
        g = torch.Generator().manual_seed(args.seed + 31 * t_r + 7 * kr + a)
        w = torch.softmax(torch.randn((s, K), generator=g, device="cpu"), dim=-1).float()
        timer.drop()
        wl.set_inputs(s, f"comm_a{a}_t{t_r}_kr{kr}", topk=ti, weights=w)
        return topk, s

    def set_point(p):
        kind = p.get("kind", "comm" if is_comm else "grid")
        if kind == "grid":
            topk, s = cm.grid_topk(E, K, world, p["a"], p["r"])
            tag = f"grid_a{p['a']}_r{p['r']}"
            seed = args.seed + 17 * p["r"] + p["a"]
        elif kind == "comm":
            topk, s = cm.grid_topk_comm(E, K, world, p["a"], p["t_r"], p["kr"])
            tag = f"comm_a{p['a']}_t{p['t_r']}_kr{p['kr']}"
            seed = args.seed + 31 * p["t_r"] + 7 * p["kr"] + p["a"]
        elif kind == "concentrated":
            topk, s = cm.grid_topk_concentrated(E, K, world, p["a"], p["t_r"])
            tag = f"conc_a{p['a']}_t{p['t_r']}"
            seed = args.seed + 43 * p["t_r"] + p["a"]
        else:
            raise ValueError(kind)
        ti = torch.tensor(topk, dtype=torch.int64)
        g = torch.Generator().manual_seed(seed)
        w = torch.softmax(torch.randn((s, K), generator=g, device="cpu"), dim=-1).float()
        timer.drop()
        wl.set_inputs(s, tag, topk=ti, weights=w)
        return topk, s

    # -- guard: compile + accuracy of every variant on a mid-size point -----------------
    mid = pts[len(pts) // 2]
    if is_roof:
        set_point(mid)
    elif is_comm:
        set_comm(mid["a"], mid["t_r"], mid["kr"])
    else:
        set_grid(mid["a"], mid["r"])
    ref = None
    rows_ref = torch.arange(min(64, wl.tokens), device="cuda")
    ref = wl.reference_rows(rows_ref)
    ok_vars, skipped = [], []
    for v in variants:
        env = {**base, **v.env}
        ok, why = 1.0, ""
        try:
            with at.scoped_env(env):
                wl.y.zero_()
                wl.launch()
            torch.cuda.synchronize()
            cos = at._cos(wl.y[:rows_ref.numel()], ref)
            fin = bool(torch.isfinite(wl.y).all())
            if not (fin and cos > args.cos_gate):
                ok, why = 0.0, f"accuracy cos={cos:.5f} finite={fin}"
        except Exception as exc:  # host assert / JIT failure
            ok, why = 0.0, f"{type(exc).__name__}: {str(exc)[:200]}"
        if at._all_reduce_scalar(ok, "min", group) >= 1.0:
            ok_vars.append(v)
        else:
            skipped.append(dict(variant=v.name, reason=why or "failed on another rank"))
            log(f"[cm-calib]   skip {v.name}: {why}")
    variants = ok_vars
    all_bms = sorted({int(v.block_m) for v in variants} | {v.bm2() for v in variants})
    arms = [{**base, **v.env} for v in variants] + [dict(base), {}]
    arm_names = [v.name for v in variants] + ["hw_default", "compiled_default"]

    # -- measurements -------------------------------------------------------------------
    meas = []
    t_start = time.time()
    if is_roof:
        for p in pts:
            topk, s = set_point(p)
            times = timer.measure_set(arms)
            feats = cm.features_from_topk(topk, E, world, all_bms)
            feat = max(feats, key=lambda f: (f["rows"], f.get("r_in", 0), f.get("hot_rows", 0),
                                             sum(f["k_tiles"].values())))
            row = dict(p, S=s, feat=feat, us={n: round(t, 3) for n, t in zip(arm_names, times)})
            meas.append(row)
            log(f"[cm-calib] {p['kind']:12s} a={p['a']:4d} S={s:6d} " +
                " ".join(f"{n}={t:8.1f}" for n, t in zip(arm_names, times)))
    elif is_comm:
        for p in pts:
            topk, s = set_comm(p["a"], p["t_r"], p["kr"])
            times = timer.measure_set(arms)
            feats = cm.features_from_topk(topk, E, world, all_bms)
            feat = max(feats, key=lambda f: (f["rows"], f.get("r_in", 0), f.get("hot_rows", 0),
                                             sum(f["k_tiles"].values())))
            row = dict(a=p["a"], t_r=p["t_r"], kr=p["kr"], S=s, feat=feat,
                       us={n: round(t, 3) for n, t in zip(arm_names, times)})
            meas.append(row)
            log(f"[cm-calib] a={p['a']:4d} t_r={p['t_r']:4d} kr={p['kr']:2d} S={s:6d} " +
                " ".join(f"{n}={t:8.1f}" for n, t in zip(arm_names, times)))
    else:
        for p in pts:
            s = set_grid(p["a"], p["r"])
            times = timer.measure_set(arms)
            row = dict(a=p["a"], r=p["r"], S=s, us={n: round(t, 3) for n, t in zip(arm_names, times)})
            meas.append(row)
            log(f"[cm-calib] a={p['a']:4d} r={p['r']:4d} S={s:6d} " +
                " ".join(f"{n}={t:8.1f}" for n, t in zip(arm_names, times)))

    # -- fit ----------------------------------------------------------------------------
    if is_roof:
        cm.fit_roofline_group(variants, meas)
        for v in variants:
            log(f"[cm-calib] fit {v.name:14s} BM={v.block_m:3d}/{v.bm2():3d} "
                f"T0={v.t0_us:6.2f} tau={v.tau_us:6.3f} tx1={v.tau_extra_us:6.3f} "
                f"gam={v.gamma_us*1e3:5.2f}ns psi={v.psi_us*1e3:5.2f}ns dup={v.dup_us*1e3:5.2f}ns "
                f"hot={v.hot_us*1e3:5.2f}ns inv_p={v.overlap_inv_p:.2f} rms={v.fit['rms_rel']*100:4.2f}%")
    elif is_comm:
        for v in variants:
            fpts = [dict(feat=m["feat"], us=m["us"][v.name]) for m in meas]
            coef = cm.fit_variant_features(fpts, v.block_m, v.bm2())
            cm.apply_fit(v, coef)
            tx2 = "None" if v.tau_extra2_us is None else f"{v.tau_extra2_us:8.4f}"
            log(f"[cm-calib] fit {v.name:12s} BM={v.block_m:3d}/{v.bm2():3d} "
                f"T0={v.t0_us:8.2f}us tau={v.tau_us:8.4f} tau_x1={v.tau_extra_us:8.4f} "
                f"tau_x2={tx2} gamma={v.gamma_us*1e3:7.3f}ns/row "
                f"pi={v.pi_us*1e3:7.3f}ns/slot psi={v.psi_us*1e3:7.3f}ns/tok "
                f"rms={v.fit['rms_rel']*100:5.2f}% dropped={v.fit['dropped']}")
    else:
        for v in variants:
            fpts = []
            for m in meas:
                kt = m["a"] * -(-m["r"] // v.block_m)
                fpts.append(dict(k_tiles=kt, experts=m["a"], rows=m["a"] * m["r"], us=m["us"][v.name]))
            t0, tau, gamma, stats, tau_x = cm.fit_variant(fpts)
            v.t0_us, v.tau_us, v.gamma_us, v.fit = round(t0, 3), round(tau, 5), round(gamma, 6), stats
            v.tau_extra_us = round(tau_x, 5)
            log(f"[cm-calib] fit {v.name:6s} BM={v.block_m:3d} T0={v.t0_us:8.2f}us tau1={v.tau_us:8.4f} "
                f"tau2={v.tau_extra_us:8.4f}us/tile gamma={v.gamma_us*1e3:7.3f}ns/row "
                f"rms={v.fit['rms_rel']*100:5.2f}% max={v.fit['max_abs_rel']*100:5.2f}%")
    if rank == 0:
        we = 3 * H * I * (0.5 + 1 / 32) if fam == "blackwell" else 3 * H * I * (1 + 4 / 128 / 128)
        method = dict(
            design=args.design, points=meas, skipped=skipped, timing=timer.mode, rounds=args.rounds,
            weight_pass_lower_bound_us=(round(we / (hwp.b_hbm_gbps * 1e3), 4) if hwp else None),
            hw_profile=str(args.hw_profile or ""), wall_s=round(time.time() - t_start, 1),
            created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        if is_comm or is_roof:
            method["base_env_policy"] = "empty (comm knobs are per-step variants)"
            method.update(l0_comm_bounds(hwp, H))
        prof = cm.OpProfile(
            hw_id=hw.hw_id, model=dict(E=E, K=K, H=H, I=I, shared=0, mma_type=mma, ep=world),
            base_env=base, variants=variants, method=method)
        out = Path(args.out) if args.out else cm.op_profile_path(hw.hw_id, E, K, H, I, 0, mma)
        cm.save_json(prof.to_dict(), out)
        log(f"[cm-calib] wrote {out}")
    dist.barrier(group=group)
    # Release the symmetric buffer and cached CUDA tensors while the process group is alive.
    del wl
    dist.destroy_process_group()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--design", choices=("roofline", "grid", "comm"), default="roofline",
                    help="calibration design: 'roofline' (default, p-norm + comm variants), 'grid', or 'comm'")
    ap.add_argument("--num-processes", type=int, default=4)
    ap.add_argument("--hw-profile", default="", help="L0 profile (gives the hardware-determined base env "
                                                     "and the weight-pass lower bound); optional at EP1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default="", help="comma list of variant names")
    ap.add_argument("--buffer-s", type=int, default=8192)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cos-gate", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args(argv)
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
