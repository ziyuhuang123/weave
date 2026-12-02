#!/usr/bin/env python3
"""Measure eager runtime-selector overhead on one or two GPUs (uniform routing)."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("WEAVE_REPO_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))


def _median_us(buffer, y, mma, at, calls: int, invalidate: bool) -> float:
    samples = []
    for _ in range(calls):
        if invalidate:
            buffer.topk_idx.add_(0)
        t0 = time.perf_counter()
        at.select_launch_env(buffer, y, mma)
        samples.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(samples)


def _median_fn_us(buffer, fn, calls: int, invalidate: bool) -> float:
    samples = []
    for _ in range(calls):
        if invalidate:
            buffer.topk_idx.add_(0)
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(samples)


def _zero_sync_samples(buffer, y, mma, at, calls: int, tokens: int, num_experts: int):
    samples = []
    ages = []
    selected = None
    for _ in range(calls):
        buffer.topk_idx[:tokens].add_(1).remainder_(num_experts)
        t0 = time.perf_counter()
        selected = at.select_launch_env(buffer, y, mma)
        samples.append((time.perf_counter() - t0) * 1e6)
        ages.append(selected.features_age)
    return samples, ages, selected


def worker(local_rank: int, args) -> None:
    import torch
    import torch.distributed as dist
    import deep_gemm
    from deep_gemm.utils.dist import init_dist
    rank, world, group = init_dist(local_rank, args.num_processes)
    from deep_gemm.mega import autotune as at
    from deep_gemm.mega import costmodel as cm

    for key in at.manual_env_keys():
        os.environ.pop(key, None)
    hw = at.query_fingerprint(world)
    e, k, h, i = at.resolve_model_preset(args.model)
    mma = at.default_mma_type(hw.family)
    tokens = args.s // world
    topk, weights = at.make_routing("uniform", args.s, e, k, world, args.seed)
    buffer = deep_gemm.get_symm_buffer_for_mega_moe(
        group, e, tokens, k, h, i, num_shared_experts=0, mma_type=mma)
    lo, hi = rank * tokens, (rank + 1) * tokens
    buffer.topk_idx[:tokens].copy_(topk[lo:hi].to(buffer.topk_idx.dtype))
    buffer.topk_weights[:tokens].copy_(weights[lo:hi].to(buffer.topk_weights.dtype))
    y = torch.empty((tokens, h), dtype=torch.bfloat16, device="cuda")
    torch.cuda.synchronize()
    dist.barrier(group=group)

    selector = at.get_runtime_selector()
    os.environ["WEAVE_COSTMODEL_FILE"] = str(Path(args.op_profile).expanduser())
    os.environ["WEAVE_COSTMODEL"] = "1"
    os.environ["WEAVE_COSTMODEL_SYNC"] = "1"
    os.environ.pop("WEAVE_AUTOTUNE", None)
    selector.clear()
    selected = None
    for _ in range(args.warmup):
        buffer.topk_idx.add_(0)
        selected = at.select_launch_env(buffer, y, mma)
    cached_us = _median_us(buffer, y, mma, at, args.calls, False)
    inner_feature_times = []
    original_feature_fn = at._gpu_routing_features

    def timed_feature_fn(*fn_args):
        t0 = time.perf_counter()
        result = original_feature_fn(*fn_args)
        inner_feature_times.append((time.perf_counter() - t0) * 1e6)
        return result

    at._gpu_routing_features = timed_feature_fn
    try:
        invalidated_us = _median_us(buffer, y, mma, at, args.calls, True)
    finally:
        at._gpu_routing_features = original_feature_fn
    inner_feature_us = statistics.median(inner_feature_times)

    os.environ["WEAVE_COSTMODEL"] = "0"
    selector.clear()
    legacy = None
    for _ in range(args.warmup):
        legacy = at.select_launch_env(buffer, y, mma)
    legacy_us = _median_us(buffer, y, mma, at, args.calls, False)

    prof = cm.load_op_profile(args.op_profile)
    bms = prof.block_ms()
    feature_us = _median_fn_us(buffer, lambda: at._gpu_routing_features(buffer, tokens, bms),
                               args.calls, True)
    histogram_us = _median_fn_us(buffer, lambda: at._gpu_rank_histograms(buffer, tokens),
                                 args.calls, True)
    feats = at._gpu_routing_features(buffer, tokens, bms)
    select_features_us = _median_fn_us(buffer, lambda: cm.select_features(prof, feats),
                                       args.calls, False)

    torch.cuda.synchronize()
    dist.barrier(group=group)
    os.environ["WEAVE_COSTMODEL"] = "1"
    os.environ.pop("WEAVE_COSTMODEL_SYNC", None)
    selector.clear()
    if args.warmup:
        _zero_sync_samples(buffer, y, mma, at, args.warmup, tokens, e)
    zero_samples, zero_ages, zero_selected = _zero_sync_samples(
        buffer, y, mma, at, args.calls, tokens, e)
    zero_us = statistics.median(zero_samples)
    zero_rank_us = torch.tensor([zero_us], dtype=torch.float64, device="cuda")
    dist.all_reduce(zero_rank_us, op=dist.ReduceOp.MAX, group=group)
    zero_max_rank_us = float(zero_rank_us.item())
    age_counts = {}
    for age in zero_ages:
        key = "none" if age is None else str(age)
        age_counts[key] = age_counts.get(key, 0) + 1

    result = dict(
        schema="weave_selector_overhead/v2", model=args.model, ep=world, s_global=args.s,
        tokens_per_rank=tokens, routing="uniform", calls=args.calls, warmup=args.warmup,
        op_profile=args.op_profile, hw_id=hw.hw_id,
        new_source=getattr(selected, "source", None), new_variant=getattr(selected, "variant", None),
        legacy_source=getattr(legacy, "source", None), legacy_us=round(legacy_us, 3),
        new_cached_us=round(cached_us, 3), new_invalidated_us=round(invalidated_us, 3),
        sync_cached_us=round(cached_us, 3), sync_invalidated_us=round(invalidated_us, 3),
        feature_invalidated_us=round(feature_us, 3),
        inner_feature_invalidated_us=round(inner_feature_us, 3),
        histogram_invalidated_us=round(histogram_us, 3),
        select_features_us=round(select_features_us, 3), bms=bms,
        zero_sync_us=round(zero_us, 3), zero_sync_max_rank_us=round(zero_max_rank_us, 3),
        zero_sync_source=getattr(zero_selected, "source", None),
        zero_sync_variant=getattr(zero_selected, "variant", None),
        zero_sync_age_counts_rank0=age_counts if rank == 0 else {},
        zero_sync_topk_mutation="topk_idx[:tokens].add_(1).remainder_(num_experts) before each timed call",
        cached_target_ok=bool(cached_us < 50.0), invalidated_target_ok=bool(invalidated_us < 200.0),
        zero_sync_target_ok=bool(zero_max_rank_us < 60.0),
    )
    if rank == 0:
        line = json.dumps(result, sort_keys=True)
        print("[selector-overhead] SUMMARY " + line, flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
            print("WROTE", args.out, flush=True)
    dist.barrier(group=group)
    del buffer, y, zero_rank_us
    dist.destroy_process_group()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen3.8-2.4t")
    ap.add_argument("--num-processes", type=int, default=1)
    ap.add_argument("--op-profile", required=True)
    ap.add_argument("--s", type=int, default=4096)
    ap.add_argument("--calls", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.s <= 0 or args.calls <= 0 or args.warmup < 0 or args.num_processes <= 0:
        ap.error("--s, --calls and --num-processes must be positive; --warmup must be non-negative")
    if args.s % args.num_processes:
        ap.error("--s must be divisible by --num-processes")
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(args,), nprocs=args.num_processes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
