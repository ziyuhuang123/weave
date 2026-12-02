"""L0 hardware probe for the Weave cost model.

Compiles ``hwprobe/mb.cu`` with nvcc, runs it on the GPUs visible to this process (>= 2 for the
peer tests; use the same GPUs / EP size you deploy on) and reduces the raw JSON lines into a
``costmodel.HwProfile``:

    python -m deep_gemm.mega.hwprobe --ep 4 [--out hw.json] [--raw raw.jsonl] [--from-raw raw.jsonl]

Every field is a direct measurement:
  b_hbm_gbps   max hbm_read over SM counts (16 warps x 4 KiB in flight per warp)
  b_copy_gbps  copy fan=1, read+write bytes
  l_peer_us    dependent peer load, L2-resident chain, second pass
  l_flag_us    median one-way flag latency (ping-pong RTT / 2)
  b_w_gbps     single-peer pull with 32 SMs x 1 warp (latency-bound regime) / 32, per bytes in flight
  b_in_gbps    all-to-all pull, mean over GPUs, best over bytes-in-flight, per (warps/SM, SMs)
  b_out_gbps   all-to-all posted store, same reduction
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from . import costmodel as cm

_HERE = Path(__file__).resolve().parent
MB_SRC = _HERE / "hwprobe" / "mb.cu"
TESTS = ("hbm", "copy", "lat", "flag", "p2p_read", "a2a_read", "a2a_write")


def build(work: Path) -> Path:
    import torch
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}a" if major >= 9 else f"sm_{major}{minor}"
    exe = work / "weave_mb"
    nvcc = os.environ.get("NVCC", "nvcc")
    subprocess.run([nvcc, "-O3", "-std=c++17", f"-arch={arch}", "-o", str(exe), str(MB_SRC)], check=True)
    return exe


def run(exe: Path, tests=TESTS, timeout: int = 600) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for t in tests:
        out = subprocess.run([str(exe), t], capture_output=True, text=True, timeout=timeout)
        if out.returncode != 0:
            raise RuntimeError(f"mb {t} failed: {out.stderr[-2000:]}")
        rows += [json.loads(l) for l in out.stdout.splitlines() if l.startswith("{")]
    return rows


def _public_device_name(info: Dict[str, Any]) -> str:
    from .autotune import normalize_device_name, normalize_gcn_arch
    cc_str = str(info.get("cc", "") or "").strip()
    gcn = normalize_gcn_arch(str(info.get("gcn_arch", "") or cc_str))
    cc_major, cc_minor = 0, 0
    if not gcn and "." in cc_str:
        parts = cc_str.split(".", 1)
        if parts[0].isdigit() and parts[1].isdigit():
            cc_major, cc_minor = int(parts[0]), int(parts[1])
    nsm = int(info.get("nsm", 0) or 0)
    return normalize_device_name(str(info.get("name", "")), cc_major, cc_minor, nsm, gcn)


def _sanitize_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        if r.get("test") == "info" and "name" in r:
            r = dict(r, name=_public_device_name(r))
        out.append(r)
    return out


def reduce(rows: List[Dict[str, Any]], hw_id: str, family: str) -> cm.HwProfile:
    info = next(r for r in rows if r["test"] == "info")
    nsm = int(info["nsm"])
    hbm = max(r["GBps"] for r in rows if r["test"] == "hbm_read" and r["nsm"] <= nsm)
    copy = max(r["GBps_rd_plus_wr"] for r in rows if r["test"] == "copy" and r["fan"] == 1)
    lat = [r for r in rows if r["test"] == "lat" and r["target"] == "peer" and r["chain"] == "l2_warm"]
    l_peer = lat[0]["ns_per_hop_second_pass"] / 1e3 if lat else float("nan")
    flags = [r["one_way_ns"] for r in rows if r["test"] == "flag"]
    l_flag = statistics.median(flags) / 1e3 if flags else float("nan")
    bw = {}
    for r in rows:
        if r["test"] == "p2p_read" and r["nsm"] == 32 and r["wps"] == 1 and r["footprint_MB"] < 100:
            bw[str(r["inflight_B_per_warp"])] = round(r["GBps"] / 32.0, 4)

    def curve(test):
        acc = defaultdict(list)
        for r in rows:
            if r["test"] == test and r["nsm"] <= nsm:
                acc[(r["wps"], r["nsm"], r["U"])].append(r["GBps"])
        best = defaultdict(dict)
        for (w, n, u), v in acc.items():
            m = statistics.mean(v)
            best[w][n] = max(best[w].get(n, 0.0), m)
        return {str(w): [[n, round(g, 2)] for n, g in sorted(d.items())] for w, d in sorted(best.items())}

    return cm.HwProfile(hw_id=hw_id, family=family, num_sms=nsm, b_hbm_gbps=round(hbm, 2),
                        b_copy_gbps=round(copy, 2), l_peer_us=round(l_peer, 4), l_flag_us=round(l_flag, 4),
                        b_w_gbps=bw, b_in_gbps=curve("a2a_read"), b_out_gbps=curve("a2a_write"),
                        source=dict(device=_public_device_name(info), cc=info["cc"], ndev=info["ndev"],
                                    tool="hwprobe/mb.cu"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ep", type=int, required=True, help="EP size the profile is for (hardware fingerprint)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--raw", default=None, help="also save the raw JSON lines here")
    ap.add_argument("--from-raw", default=None, help="skip measuring; reduce an existing raw JSONL")
    args = ap.parse_args(argv)
    from .autotune import query_fingerprint
    fp = query_fingerprint(args.ep)
    if args.from_raw:
        rows = [json.loads(l) for l in Path(args.from_raw).read_text().splitlines() if l.startswith("{")]
    else:
        with tempfile.TemporaryDirectory() as d:
            import torch
            tests = TESTS if torch.cuda.device_count() >= 2 else ("hbm", "copy")
            rows = run(build(Path(d)), tests)
    rows = _sanitize_rows(rows)
    if args.raw:
        Path(args.raw).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    prof = reduce(rows, fp.hw_id, fp.family)
    out = Path(args.out) if args.out else cm.hw_profile_path(fp.hw_id)
    cm.save_json(prof.to_dict(), out)
    print(json.dumps(dict(path=str(out), hardware_env=prof.hardware_env(ep=args.ep), b_hbm=prof.b_hbm_gbps,
                          b_in_w4=(prof.b_in(prof.num_sms, 4) if prof.b_in_gbps.get("4") else None),
                          l_flag_us=prof.l_flag_us)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
