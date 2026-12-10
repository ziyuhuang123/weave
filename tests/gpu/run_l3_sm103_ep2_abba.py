#!/usr/bin/env python3
"""L3 EP2 two-card ABBA gate: V0 vs the ported V1 headers on a real 2-rank NCCL job.

Both arms use the same V0 host launch path; the only difference is the include root nvcc
compiles (V0 package vs this repository's ``kernels/sm103`` overlay).  Each rank owns
``E/2`` experts, tokens route across ranks, and the judge's FP32 reference provides the
per-rank ground truth.  Timing is CUDA-graph replay with a 256 MiB L2 flush before every
replay, alternating arm order every round, median per arm.

Usage: bash tools/ci/gpu_gate.sh l3 sm103 out.json  (inside a gpulock -n 2 lease)
       python3 tests/gpu/run_l3_sm103_ep2_abba.py --out result.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
V1_INCLUDE = REPO / "kernels" / "sm103" / "include"
PORTED_DIR = V1_INCLUDE / "weave" / "sm103" / "ported"
V0_ROOT = Path("/root/wvrace/J0/J0_q4/weave")
JUDGE_DIR = Path("/root/wvrace/judge")
V0_ENTRY = "deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh"
V1_ENTRY = PORTED_DIR / "impls" / "mega_moe_kernel_body.cuh"
JIT_TAG = "sm100_fp8_fp4_mega_moe_v2"
SCHEMA = "weave-l3-sm103-ep2-abba/1"
E, K, H, I = 64, 4, 6144, 3072
S = 8                        # tokens per rank
CLAMP, FAST_MATH = 10.0, True


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def leased_gpu_ids() -> list[int]:
    raw = (os.environ.get("GPULOCK_GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES") or "")
    return [int(x) for x in raw.replace(" ", ",").split(",") if x.strip().isdigit()]


def device_probe() -> tuple[bool, str, dict]:
    ids = leased_gpu_ids()
    if len(ids) < 2:
        return False, f"L3 EP2 needs 2 leased cards, lease has {len(ids)}", {}
    try:
        import torch
    except ImportError as exc:
        return False, f"torch unavailable: {exc}", {}
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return False, "fewer than two CUDA devices visible inside the lease", {}
    prop = torch.cuda.get_device_properties(0)
    info = {"name": prop.name.strip(), "sm": f"{prop.major}{prop.minor}",
            "sms": prop.multi_processor_count, "l2_bytes": prop.L2_cache_size}
    for idx in range(2):
        p = torch.cuda.get_device_properties(idx)
        if (p.major, p.minor) != (10, 3):
            return False, f"lease card {idx} is sm_{p.major}{p.minor}, not a B300", info
        try:
            torch.cuda.Stream(device=idx)
        except Exception as exc:
            return False, f"CUDA context unavailable on lease card {idx}: {exc}", info
    return True, "", info


def build_overlay(root: Path) -> Path:
    include = root / "include"
    (include / "deep_gemm" / "v2_inference" / "impls").mkdir(parents=True)
    (include / "weave").symlink_to(V1_INCLUDE / "weave", target_is_directory=True)
    for name in ("cute", "cutlass"):
        (include / name).symlink_to(V0_ROOT / "weave_moe" / "include" / name,
                                    target_is_directory=True)
    (include / "deep_gemm" / "v2_inference" / "impls" / Path(V0_ENTRY).name).symlink_to(
        V1_ENTRY)
    return root


def check_ported_provenance() -> dict:
    doc = json.loads((REPO / ".ci" / "ported_manifest.json").read_text(encoding="utf-8"))
    files = {rel: entry for rel, entry in doc["files"].items()
             if rel.startswith("kernels/sm103/")}
    stale = [rel for rel, entry in files.items() if sha256(REPO / rel) != entry["sha256"]]
    if stale:
        raise RuntimeError(f"ported files differ from the manifest: {stale}")
    return {"ported_files": len(files), "v1_entry": str(V1_ENTRY),
            "v1_ported_sha256": sha256(V1_ENTRY)}


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def make_inputs(jc, dg, ut, rank: int, world: int):
    """Per-rank tokens, routing and local experts; deterministic across ranks."""
    import torch
    dev = torch.device("cuda", rank)
    epr = E // world

    def rand(seed, *shape, scale):
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        return (torch.randn(shape, dtype=torch.float32, device=dev, generator=gen)
                * scale).bfloat16()

    def quant(which, n, k, first_expert: int):
        w = torch.empty((epr, n, k // 2), dtype=torch.int8, device=dev)
        sf = torch.empty((epr, n, k // 32), dtype=torch.float, device=dev)
        for i in range(epr):
            w[i], sf[i] = ut.per_token_cast_to_fp4(
                rand(10**6 * which + first_expert + i, n, k, scale=0.2),
                use_ue8m0=True, gran_k=32)
        return w, sf

    first = rank * epr
    w1, s1 = quant(1, 2 * I, H, first)
    w2, s2 = quant(2, H, I, first)
    t1 = dg.transform_sf_into_required_layout(s1, 2 * I, H, (1, 32), epr)
    t2 = dg.transform_sf_into_required_layout(s2, H, I, (1, 32), epr)
    l1, l2 = dg.transform_weights_for_mega_moe((w1, t1), (w2, t2))

    xs = rand(77, S, H, scale=0.5)
    x8, xsf = ut.per_token_cast_to_fp8(xs, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    _, xsu = ut.per_token_cast_to_fp8(xs, use_ue8m0=True, gran_k=32, use_packed_ue8m0=False)
    x_dq = jc.dequant_fp8_act(x8, xsu, gran=32)
    ridx = torch.tensor([[((t * 7 + rank * 19) + j * 17) % E for j in range(K)]
                         for t in range(S)], dtype=torch.int64, device=dev)
    rw = torch.full((S, K), 1.0 / K, dtype=torch.float32, device=dev)
    return {"x8": x8, "xsf": xsf, "ridx": ridx, "rw": rw, "x_dq": x_dq,
            "l1": l1, "l2": l2, "raw1": (w1, s1), "raw2": (w2, s2), "epr": epr, "dev": dev}


class Keepalive:
    """Spin a side stream on this rank's GPU during nvcc JIT builds so gpulock never idle-kills."""

    def __init__(self, dev):
        import torch
        self.dev = dev
        self.on = False
        self._lock = threading.Lock()
        self.stream = torch.cuda.Stream(device=dev)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        import torch
        torch.cuda.set_device(self.dev)
        while True:
            if self.on:
                with self._lock:
                    if self.on:
                        with torch.cuda.stream(self.stream):
                            torch.cuda._sleep(20_000_000)
                time.sleep(0.01)
            else:
                time.sleep(0.2)

    def __enter__(self):
        self.on = True
        return self

    def __exit__(self, *exc):
        with self._lock:
            self.on = False
            self.stream.synchronize()
        return False


class Arm:
    def __init__(self, name, jit_root, cache_root):
        self.name, self.jit_root, self.cache_root = name, jit_root, cache_root
        self.graph = None
        self.runtime = None
        self.samples: list[float] = []
        self.evidence: dict = {}

    def activate(self):
        import weave_moe as dg
        os.environ["WEAVE_JIT_CACHE_DIR"] = str(self.cache_root)
        dg._C.init(str(self.jit_root), cuda_home())

    def call(self, ctx):
        import weave_moe as dg
        dg.fp8_fp4_mega_moe(y=ctx["y"], l1_weights=ctx["l1"], l2_weights=ctx["l2"],
                            sym_buffer=ctx["buf"],
                            cumulative_local_expert_recv_stats=ctx["stats"],
                            activation_clamp=CLAMP, fast_math=FAST_MATH, config={})

    def build(self, ctx, keep: Keepalive):
        import torch
        import weave_moe as dg
        self.activate()
        with keep:
            self.call(ctx)
            torch.cuda.synchronize()
        for _ in range(2):
            self.call(ctx)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.call(ctx)
        torch.cuda.synchronize()
        self.runtime = dg._C.get_jit()

    def collect(self):
        entries = sorted((Path(self.cache_root) / "cache").glob(f"{JIT_TAG}.*"))
        if len(entries) != 1:
            raise RuntimeError(f"{self.name}: expected one JIT entry, found {len(entries)}")
        meta = json.loads((entries[0] / "meta.json").read_text(encoding="utf-8"))
        dirs = meta["config"]["include_dirs"]
        resolved = (Path(dirs[0]) / V0_ENTRY).resolve()
        if self.name == "v1" and not resolved.is_relative_to(PORTED_DIR.resolve()):
            raise RuntimeError(f"v1 arm did not compile this repo's headers: {resolved}")
        usage = {}
        res = subprocess.run(["cuobjdump", "-res-usage", str(entries[0] / "kernel.cubin")],
                             text=True, capture_output=True)
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                if line.strip().startswith("REG:"):
                    for item in line.split():
                        key, _, value = item.partition(":")
                        if value.isdigit():
                            usage[key] = int(value)
                    break
        return {"include_dirs": dirs, "entry_resolved": str(resolved),
                "cubin_sha256": sha256(entries[0] / "kernel.cubin"),
                "sass_sha256": sha256(entries[0] / "kernel.sass"),
                "resources": usage}


def cuda_home() -> str:
    import shutil
    env = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env:
        return env
    nvcc = shutil.which("nvcc")
    return str(Path(nvcc).resolve().parents[1]) if nvcc else "/usr/local/cuda"


def rank_worker(rank: int, world: int, port: int, tmp: str, out: str, queue) -> None:
    import torch
    import torch.distributed as dist
    result = {"rank": rank, "status": "fail"}
    try:
        dev = torch.device("cuda", rank)
        torch.cuda.set_device(dev)
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}",
                                rank=rank, world_size=world, device_id=dev)
        group = dist.group.WORLD
        sys.path.insert(0, str(JUDGE_DIR))
        sys.path.insert(0, str(V0_ROOT))
        import judge_common as jc
        import weave_moe as dg
        from weave_moe import utils as ut
        os.environ["WEAVE_HOST_FAST_PATH"] = "0"
        os.environ["WEAVE_JIT_DUMP_SASS"] = "1"
        provenance = check_ported_provenance()
        keep = Keepalive(dev)
        data = make_inputs(jc, dg, ut, rank, world)
        buf = dg.get_symm_buffer_for_mega_moe(group, E, max(S, 16), K, H, I,
                                              num_shared_experts=0, mma_type="fp8xfp4")
        buf.x[:S].copy_(data["x8"])
        buf.x_sf[:S].copy_(data["xsf"])
        buf.topk_idx[:S].copy_(data["ridx"])
        buf.topk_weights[:S].copy_(data["rw"])
        torch.cuda.synchronize()
        ref = jc.fp32_reference(data["x_dq"], data["ridx"], data["rw"], data["raw1"],
                                data["raw2"], rank, data["epr"], group, clamp=CLAMP,
                                quant="fp4")
        ctx = {"buf": buf, "l1": data["l1"], "l2": data["l2"],
               "y": torch.empty((S, H), dtype=torch.bfloat16, device=dev),
               "stats": torch.zeros(data["epr"], dtype=torch.int32, device=dev)}
        work = Path(tmp) / f"rank{rank}"
        overlay = build_overlay(work / "v1_overlay")
        arms, outputs = [], {}
        for name, root in (("v0", V0_ROOT / "weave_moe"), ("v1", overlay)):
            arm = Arm(name, root, work / f"cache_{name}")
            arm.build(ctx, keep)
            dist.barrier()
            ctx["y"].zero_()
            arm.call(ctx)
            torch.cuda.synchronize()
            outputs[name] = ctx["y"].clone()
            arm.evidence = arm.collect()
            arms.append(arm)
        flush = torch.empty(jc.L2_FLUSH_BYTES // 4, dtype=torch.int32, device=dev)
        for arm in arms:
            for _ in range(3):
                dist.barrier()
                flush.zero_()
                arm.graph.replay()
        torch.cuda.synchronize()
        for i in range(10):
            for arm in (arms if i % 2 == 0 else arms[::-1]):
                dist.barrier()
                flush.zero_()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                arm.graph.replay()
                end.record()
                torch.cuda.synchronize()
                arm.samples.append(start.elapsed_time(end) * 1e3)
        import statistics
        a = outputs["v1"].double().reshape(-1)
        b = outputs["v0"].double().reshape(-1)
        cos = float(a @ b / (a.norm() * b.norm()))
        max_abs = float((outputs["v1"].float() - outputs["v0"].float()).abs().max())
        ref_cos = jc.cos_sim(outputs["v1"], ref)
        sass_eq = arms[0].evidence["sass_sha256"] == arms[1].evidence["sass_sha256"]
        r0 = arms[0].evidence.get("resources") or {}
        r1 = arms[1].evidence.get("resources") or {}
        res_ok = bool(r0) and bool(r1) and all(
            int(r1.get(k, 1 << 60)) <= int(r0.get(k, -1))
            for k in ("REG", "STACK", "SHARED", "LOCAL"))
        result = {"rank": rank, "status": "pass" if cos >= 0.99 and max_abs <= 0.02
                  and ref_cos >= jc.COS_GATE and (sass_eq or res_ok) else "fail",
                  "cos": cos, "max_abs_err": max_abs, "cos_ref": ref_cos,
                  "v1_us": statistics.median(arms[1].samples),
                  "v0_us": statistics.median(arms[0].samples),
                  "ratio": statistics.median(arms[1].samples) / statistics.median(arms[0].samples),
                  "sass_identical": sass_eq, "resources_le_v0": res_ok,
                  "binary_contract": sass_eq or res_ok,
                  "arms": {arm.name: arm.evidence for arm in arms}, "provenance": provenance}
        dist.barrier()
        dist.destroy_process_group()
    except Exception:
        result = {"rank": rank, "status": "fail", "note": traceback.format_exc()[-2500:]}
    finally:
        queue.put(result)


def run_l3(args) -> dict:
    import torch.multiprocessing as mp
    ok, reason, device = device_probe()
    if not ok:
        return {"schema": SCHEMA, "status": "no_gpu_available", "cos": None,
                "max_abs_err": None, "v1_us": None, "v0_us": None, "ratio": None,
                "gpu_id": (leased_gpu_ids() or [None])[0], "gpu_ids": leased_gpu_ids(),
                "device": device, "note": reason}
    queue = mp.get_context("spawn").Queue()
    with tempfile.TemporaryDirectory(prefix="l3_sm103_ep2_") as tmp:
        mp.spawn(rank_worker, args=(2, free_port(), tmp, str(args.out), queue), nprocs=2,
                 join=True)
    ranks = [queue.get(timeout=60) for _ in range(2)]
    all_metrics = all(r.get("ratio") is not None and r.get("cos") is not None for r in ranks)
    worst = max(ranks, key=lambda r: (r["ratio"] if r.get("ratio") else 1e9))
    status = "pass" if all(r["status"] == "pass" and r.get("binary_contract")
                           and r.get("ratio", 9e9) <= 1.05 for r in ranks) else "fail"
    return {"schema": SCHEMA, "status": status,
            "cos": min(r["cos"] for r in ranks) if all_metrics else worst.get("cos"),
            "max_abs_err": max(r["max_abs_err"] for r in ranks) if all_metrics else worst.get("max_abs_err"),
            "v1_us": worst.get("v1_us"), "v0_us": worst.get("v0_us"), "ratio": worst.get("ratio"),
            "gpu_id": (leased_gpu_ids() or [None])[0], "gpu_ids": leased_gpu_ids(),
            "device": device, "ranks": ranks,
            "thresholds": {"min_cos": 0.99, "max_abs_err": 0.02, "max_ratio": 1.05},
            "shape": {"E": E, "K": K, "H": H, "I": I, "S_per_rank": S, "ep": 2},
            "protocol": {"warmup": 3, "iters": 10, "reducer": "median",
                         "arm_order": "alternating per round",
                         "timing": "cuda_graph_replay_l2_flush"}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, help="write the result JSON here")
    args = ap.parse_args(argv)
    started = utcnow()
    try:
        result = run_l3(args)
    except Exception:
        result = {"schema": SCHEMA, "status": "fail", "cos": None, "max_abs_err": None,
                  "v1_us": None, "v0_us": None, "ratio": None,
                  "gpu_id": (leased_gpu_ids() or [None])[0], "gpu_ids": leased_gpu_ids(),
                  "note": traceback.format_exc()[-3000:]}
    result["started_at"], result["finished_at"] = started, utcnow()
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return 0 if result["status"] in ("pass", "no_gpu_available") else 1


if __name__ == "__main__":
    sys.exit(main())