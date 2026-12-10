#!/usr/bin/env python3
"""L2 single-card SM103 parity smoke: V0 original vs the V1 ported headers.

One B300, one shape, two arms. Both arms go through the *same* V0 host launch
path (``weave_moe.fp8_fp4_mega_moe`` -> csrc/apis/mega_moe_v2.cpp -> deep_jit);
the only difference is which device headers nvcc compiles:

  v0  JIT include root = the V0 package itself (read-only).
  v1  JIT include root = a symlink overlay whose
      ``deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh``
      entry resolves to this repository's
      ``backends/sm103/include/weave/sm103/ported/impls/mega_moe_kernel_body.cuh``.

The overlay contains no generated code and no kernel source: it is four
symlinks, so every device instruction the v1 arm runs is the ported V0 code in
this tree. ``meta.json`` written by deep_jit next to each cubin records the
nvcc command and include dirs, which is the evidence that the v1 arm really
compiled this repository's headers.

Shape, seeds, quantization, FP32 reference, L2 flush, warm-up and median come
from the read-only V0 judge (/root/wvrace/judge, judge_common.py). The judge's
cells are EP2; on one card the same cell runs EP1 with all S tokens on rank 0.

Timing: CUDA graph replay, 256 MiB L2 flush before every timed replay (outside
the events), >=3 discarded warm-ups per arm, then >=10 rounds where the two arms
alternate order, median per arm. cos / max_abs_err are v1 against v0.

Usage: python3 tests/gpu/l2_sm103_parity.py [--out result.json]
Must run inside a gpulock lease; without one it reports no_gpu_available.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import statistics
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
SCHEMA = "weave-l2-sm103-parity/1"
MIN_COS = 0.99
MAX_ABS = 0.02
MAX_RATIO = 1.05


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def leased_gpu_ids() -> list[int]:
    raw = (os.environ.get("GPULOCK_GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES") or "")
    return [int(x) for x in raw.replace(" ", ",").split(",") if x.strip().isdigit()]


def device_probe() -> tuple[bool, str, dict]:
    """Fail-closed card check: a lease, a visible CUDA device, and sm_103."""
    ids = leased_gpu_ids()
    if not ids:
        return False, "no gpulock lease (GPULOCK_GPUS / CUDA_VISIBLE_DEVICES unset)", {}
    try:
        import torch
    except ImportError as exc:
        return False, f"torch unavailable: {exc}", {}
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        return False, "no CUDA device visible inside the lease", {}
    prop = torch.cuda.get_device_properties(0)
    info = {"name": prop.name.strip(), "sm": f"{prop.major}{prop.minor}",
            "sms": prop.multi_processor_count, "l2_bytes": prop.L2_cache_size}
    if (prop.major, prop.minor) != (10, 3):
        return False, f"lease card is sm_{prop.major}{prop.minor}, not a B300 (sm_103)", info
    try:
        torch.cuda.Stream()
    except Exception as exc:
        return False, f"CUDA context unavailable inside lease: {exc}", info
    return True, "", info


def build_overlay(root: Path) -> Path:
    """Symlink-only include view: V0 entry path -> this repo's ported kernel body."""
    include = root / "include"
    (include / "deep_gemm" / "v2_inference" / "impls").mkdir(parents=True)
    (include / "weave").symlink_to(V1_INCLUDE / "weave", target_is_directory=True)
    for name in ("cute", "cutlass"):
        (include / name).symlink_to(V0_ROOT / "weave_moe" / "include" / name,
                                    target_is_directory=True)
    (include / "deep_gemm" / "v2_inference" / "impls" / Path(V0_ENTRY).name).symlink_to(V1_ENTRY)
    return root


def check_ported_provenance() -> dict:
    """The v1 arm must run the pinned ported bytes, from the pinned V0 commit."""
    doc = json.loads((REPO / ".ci" / "ported_manifest.json").read_text(encoding="utf-8"))
    manifest = {rel: entry for rel, entry in doc["files"].items()
                if rel.startswith("kernels/sm103/")}
    stale = []
    for rel, entry in sorted(manifest.items()):
        path = REPO / rel
        if sha256(path) != entry["sha256"]:
            stale.append(rel)
    if stale:
        raise RuntimeError(f"ported files differ from .ci/ported_manifest.json: {stale}")
    import subprocess
    head = subprocess.run(["git", "-C", str(V0_ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    commits = {e["v0_commit"] for e in manifest.values()}
    if commits != {head}:
        raise RuntimeError(f"V0 tree {head} is not the pinned ported commit {sorted(commits)}")
    return {"ported_files": len(manifest), "v0_commit": head,
            "v1_ported_sha256": sha256(V1_ENTRY),
            "v1_entry": str(V1_ENTRY), "manifest": ".ci/ported_manifest.json"}


def cuda_home() -> str:
    env = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env:
        return env
    nvcc = shutil.which("nvcc")
    return str(Path(nvcc).resolve().parents[1]) if nvcc else "/usr/local/cuda"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Keepalive:
    """judge_worker.py's idle-killer guard: spin a side stream during JIT builds."""

    def __init__(self):
        import torch
        self.on = False
        self.stream = torch.cuda.Stream()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        import torch
        while True:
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
        self.on = False
        return False


class Arm:
    def __init__(self, name: str, jit_root: Path, cache_root: Path, ctx: dict):
        self.name = name
        self.jit_root = jit_root
        self.cache_root = cache_root
        self.ctx = ctx
        self.graph = None
        self.runtime = None
        self.samples: list[float] = []
        self.counts_ok = False
        self.cos_ref = float("nan")
        self.evidence: dict = {}

    def activate(self):
        import weave_moe as dg
        os.environ["WEAVE_JIT_CACHE_DIR"] = str(self.cache_root)
        dg._C.init(str(self.jit_root), cuda_home())

    def call(self):
        import weave_moe as dg
        c = self.ctx
        dg.fp8_fp4_mega_moe(y=c["y"], l1_weights=c["l1"], l2_weights=c["l2"],
                            sym_buffer=c["buf"],
                            cumulative_local_expert_recv_stats=c["stats"],
                            activation_clamp=c["clamp"], fast_math=c["fast_math"], config={})

    def build(self, keep: Keepalive):
        import torch
        import weave_moe as dg
        self.activate()
        with keep:
            self.call()
            torch.cuda.synchronize()
        for _ in range(2):
            self.call()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.call()
        torch.cuda.synchronize()
        # Re-initing the JIT for the next arm drops the global Runtime; without
        # this owner its Kernel would cuLibraryUnload under the captured graph.
        self.runtime = dg._C.get_jit()

    def collect_evidence(self) -> dict:
        entries = sorted((self.cache_root / "cache").glob(f"{JIT_TAG}.*"))
        if len(entries) != 1:
            raise RuntimeError(f"{self.name}: expected 1 JIT cache entry, found {len(entries)}")
        entry = entries[0]
        meta = json.loads((entry / "meta.json").read_text(encoding="utf-8"))
        dirs = meta["config"]["include_dirs"]
        resolved = (Path(dirs[0]) / V0_ENTRY).resolve()
        usage = {}
        res = subprocess.run(["cuobjdump", "-res-usage", str(entry / "kernel.cubin")],
                             text=True, capture_output=True)
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                if line.strip().startswith("REG:"):
                    for item in line.split():
                        key, _, value = item.partition(":")
                        if value.isdigit():
                            usage[key] = int(value)
                    break
        out = {"jit_root": str(self.jit_root), "include_dirs": dirs,
               "entry_resolved": str(resolved), "cache_entry": entry.name,
               "cubin_sha256": sha256(entry / "kernel.cubin"),
               "sass_sha256": sha256(entry / "kernel.sass"),
               "resources": usage,
               "nvcc": meta["compiler_info"]["version"].strip().splitlines()[-1]}
        if self.name == "v1" and not resolved.is_relative_to(PORTED_DIR.resolve()):
            raise RuntimeError(f"v1 arm did not compile this repo's ported headers: {resolved}")
        return out


def build_inputs(jc, dg, ut, model: str, phase: str, size: int):
    """Judge protocol (judge_worker.py): seeds, scales, FP4/FP8 casts, EP1 buffer."""
    import torch
    import torch.distributed as dist

    spec = jc.cell_spec(model, phase, size)
    if len(spec["calls"]) != 1:
        raise ValueError(f"{model}/{phase}/{size} needs {len(spec['calls'])} calls; "
                         "the single-card smoke runs one call")
    E, K, H, I = spec["E"], spec["K"], spec["H"], spec["I"]
    S = spec["S"]
    dev = torch.device("cuda", 0)
    ridx, rw = jc.load_routing(model, S, JUDGE_DIR / "routes")
    ntok = ridx.shape[0]

    def rand(seed, *shape, scale):
        g = torch.Generator(device=dev)
        g.manual_seed(seed)
        return (torch.randn(shape, dtype=torch.float32, device=dev, generator=g) * scale).bfloat16()

    def quant(which, n, k):
        w = torch.empty((E, n, k // 2), dtype=torch.int8, device=dev)
        sf = torch.empty((E, n, k // 32), dtype=torch.float, device=dev)
        for i in range(E):
            w[i], sf[i] = ut.per_token_cast_to_fp4(rand(10**6 * which + i, n, k, scale=0.2),
                                                 use_ue8m0=True, gran_k=32)
        return w, sf

    w1, s1 = quant(1, 2 * I, H)
    w2, s2 = quant(2, H, I)
    t1 = dg.transform_sf_into_required_layout(s1, 2 * I, H, (1, 32), E)
    t2 = dg.transform_sf_into_required_layout(s2, H, I, (1, 32), E)
    l1, l2 = dg.transform_weights_for_mega_moe((w1, t1), (w2, t2))

    xs = rand(77, ntok, H, scale=0.5)
    x8, xsf = ut.per_token_cast_to_fp8(xs, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    _, xsu = ut.per_token_cast_to_fp8(xs, use_ue8m0=True, gran_k=32, use_packed_ue8m0=False)
    x_dq = jc.dequant_fp8_act(x8, xsu, gran=32)
    del xs

    port = free_port()
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0,
                            world_size=1, device_id=dev)
    group = dist.group.WORLD
    tmax = max(S, 16)
    buf = dg.get_symm_buffer_for_mega_moe(group, E, tmax, K, H, I,
                                        num_shared_experts=0, mma_type="fp8xfp4")
    buf.x[:S].copy_(x8)
    buf.x_sf[:S].copy_(xsf)
    buf.topk_idx[:S].copy_(ridx)
    buf.topk_weights[:S].copy_(rw)
    torch.cuda.synchronize()

    ref = jc.fp32_reference(x_dq, ridx.to(dev), rw.to(dev), (w1, s1), (w2, s2), 0, E, group,
                            clamp=jc.CLAMP, quant="fp4")
    want = torch.bincount(ridx.reshape(-1), minlength=E)
    ctx = {"buf": buf, "l1": l1, "l2": l2, "clamp": jc.CLAMP, "fast_math": jc.FAST_MATH,
           "y": torch.empty((S, H), dtype=torch.bfloat16, device=dev),
           "stats": torch.zeros(E, dtype=torch.int32, device=dev)}
    shape = {"model": model, "phase": phase, "size": size, "ep": 1, "S": S,
             "E": E, "K": K, "H": H, "I": I, "num_tokens": S,
             "num_max_tokens_per_rank": buf.num_max_tokens_per_rank,
             "mma_type": "fp8xfp4", "kernel_base": buf.kernel_base,
             "activation": "swiglu", "activation_clamp": jc.CLAMP, "fast_math": jc.FAST_MATH,
             "routing_rows": [0, S], "touched_experts": int(want.nonzero().numel())}
    return ctx, shape, ref, want, group


def run_parity(args) -> dict:
    import torch
    sys.path.insert(0, str(JUDGE_DIR))
    sys.path.insert(0, str(V0_ROOT))
    import judge_common as jc
    import weave_moe as dg
    from weave_moe import utils as ut

    if not dg._HAS_CUDA_EXT:
        raise RuntimeError("V0 weave_moe loaded without its _C CUDA extension")
    os.environ["WEAVE_HOST_FAST_PATH"] = "0"
    os.environ["WEAVE_JIT_DUMP_SASS"] = "1"
    provenance = check_ported_provenance()
    keep = Keepalive()
    ctx, shape, ref, want, group = build_inputs(jc, dg, ut, args.model, args.phase, args.size)
    flush = torch.empty(jc.L2_FLUSH_BYTES // 4, dtype=torch.int32, device="cuda")
    torch.cuda.empty_cache()

    arms, outputs = [], {}
    with tempfile.TemporaryDirectory(prefix="l2_sm103_parity_") as tmp:
        work = Path(tmp)
        overlay = build_overlay(work / "v1_overlay")
        for name, root in (("v0", V0_ROOT / "weave_moe"), ("v1", overlay)):
            arm = Arm(name, root, work / f"cache_{name}", ctx)
            arm.build(keep)
            ctx["stats"].zero_()
            ctx["y"].zero_()
            arm.call()
            torch.cuda.synchronize()
            outputs[name] = ctx["y"].clone()
            arm.counts_ok = bool(torch.equal(ctx["stats"].cpu().long(), want))
            arm.cos_ref = jc.cos_sim(outputs[name], ref)
            arm.evidence = arm.collect_evidence()
            arms.append(arm)

        v0, v1 = arms
        for arm in arms:
            for _ in range(args.warmup):
                flush.zero_()
                arm.graph.replay()
        torch.cuda.synchronize()
        for i in range(args.iters):
            for arm in (arms if i % 2 == 0 else arms[::-1]):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                flush.zero_()
                start.record()
                arm.graph.replay()
                end.record()
                torch.cuda.synchronize()
                arm.samples.append(start.elapsed_time(end) * 1e3)

        a, b = outputs["v1"].double().reshape(-1), outputs["v0"].double().reshape(-1)
        cos = float(a @ b / (a.norm() * b.norm()))
        max_abs = float((outputs["v1"].float() - outputs["v0"].float()).abs().max())
        v0_us = statistics.median(v0.samples)
        v1_us = statistics.median(v1.samples)
        ratio = v1_us / v0_us
        sass_equal = v0.evidence["sass_sha256"] == v1.evidence["sass_sha256"]
        r0 = v0.evidence.get("resources") or {}
        r1 = v1.evidence.get("resources") or {}
        resources_ok = bool(r0) and bool(r1) and all(
            int(r1.get(key, 1 << 60)) <= int(r0.get(key, -1))
            for key in ("REG", "STACK", "SHARED", "LOCAL"))
        gates = {"cos": cos >= MIN_COS, "max_abs_err": max_abs <= MAX_ABS,
                 "ratio": ratio <= MAX_RATIO,
                 "v0_cos_ref": v0.cos_ref >= jc.COS_GATE,
                 "v1_cos_ref": v1.cos_ref >= jc.COS_GATE,
                 "token_counts": v0.counts_ok and v1.counts_ok,
                 "sass_identical": sass_equal, "resources_le_v0": resources_ok,
                 "binary_contract": sass_equal or resources_ok}
        contract = {key: value for key, value in gates.items()
                    if key not in ("sass_identical", "resources_le_v0")}
        result = {
            "schema": SCHEMA, "status": "pass" if all(contract.values()) else "fail",
            "cos": cos, "max_abs_err": max_abs, "v1_us": v1_us, "v0_us": v0_us,
            "ratio": ratio, "gpu_id": (leased_gpu_ids() or [None])[0],
            "gpu_ids": leased_gpu_ids(), "shape": shape,
            "thresholds": {"min_cos": MIN_COS, "max_abs_err": MAX_ABS, "max_ratio": MAX_RATIO,
                           "min_cos_ref": jc.COS_GATE},
            "gates": gates,
            "protocol": {"warmup": args.warmup, "iters": args.iters, "reducer": "median",
                         "arm_order": "alternating per round", "l2_flush_bytes": jc.L2_FLUSH_BYTES,
                         "timing": "cuda_graph_replay", "ep": 1,
                         "judge_dir": str(JUDGE_DIR), "judge_version": jc_hash()},
            "reference": {"v0_cos": v0.cos_ref, "v1_cos": v1.cos_ref,
                          "v0_token_counts_ok": v0.counts_ok, "v1_token_counts_ok": v1.counts_ok},
            "samples_us": {"v0": v0.samples, "v1": v1.samples},
            "arms": {"v0": v0.evidence, "v1": v1.evidence},
            "provenance": provenance,
            "device": device_probe()[2],
            "v1_commit": git_head(REPO),
            "note": "cos/max_abs_err are v1 vs v0; *_cos_ref is each arm vs the judge FP32 reference",
        }
        group.barrier()
        import torch.distributed as dist
        dist.destroy_process_group()
        return result


def jc_hash() -> str:
    h = hashlib.sha256()
    for name in ("judge_common.py", "judge_worker.py", "judge_moe.py"):
        h.update((JUDGE_DIR / name).read_bytes())
    return h.hexdigest()[:12]


def git_head(root: Path) -> str:
    import subprocess
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=False).stdout.strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, help="write the result JSON here (GPU CI bridge contract)")
    ap.add_argument("--model", default="qwen38", choices=["qwen38", "kimik3"])
    ap.add_argument("--phase", default="decode", choices=["decode", "prefill"])
    ap.add_argument("--size", type=int, default=4, help="bs (decode) or seq len (prefill)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args(argv)
    if args.warmup < 3 or args.iters < 10:
        ap.error("the L2 smoke contract requires --warmup >= 3 and --iters >= 10")

    started = utcnow()
    ok, reason, device = device_probe()
    if not ok:
        result = {"schema": SCHEMA, "status": "no_gpu_available", "cos": None,
                  "max_abs_err": None, "v1_us": None, "v0_us": None, "ratio": None,
                  "gpu_id": (leased_gpu_ids() or [None])[0],
                  "gpu_ids": leased_gpu_ids(), "shape": None, "device": device,
                  "note": reason, "started_at": started, "finished_at": utcnow()}
    else:
        try:
            result = run_parity(args)
        except Exception:
            result = {"schema": SCHEMA, "status": "fail", "cos": None, "max_abs_err": None,
                      "v1_us": None, "v0_us": None, "ratio": None,
                      "gpu_id": (leased_gpu_ids() or [None])[0],
                      "gpu_ids": leased_gpu_ids(), "shape": None, "device": device,
                      "note": traceback.format_exc()[-3000:],
                      "started_at": started, "finished_at": utcnow()}
    result["started_at"] = started
    result["finished_at"] = utcnow()
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return 0 if result["status"] in ("pass", "no_gpu_available") else 1


if __name__ == "__main__":
    sys.exit(main())
