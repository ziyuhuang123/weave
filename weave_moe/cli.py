"""Unified ``weave-moe`` command-line interface.

Subcommands:
    weave-moe hwprobe      ...   Run L0 hardware microbenchmark probe
    weave-moe calibrate    ...   Run L1 per-variant roofline calibration
    weave-moe recalibrate  ...   Run resumable L0/L1/holdout/report/bundle pipeline
    weave-moe select       ...   Offline L2 variant selection preview
    weave-moe info               Inspect version, GPU fingerprint, toolchains, and profiles
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence

from .__version__ import __version__
from .mega import config as _cfg
from .mega import costmodel as _cm
from .mega import costmodel_calibrate as _calib
from .mega import fingerprint as _fp
from .mega import hwprobe as _hwprobe
from .mega import precision as _precision
from .mega import recalibrate as _recalibrate


def _cmd_info(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="weave-moe info", description="Show Weave MoE environment and cached profiles.")
    ap.add_argument("--ep", type=int, default=4, help="EP size used to display the hardware fingerprint (default: 4)")
    args = ap.parse_args(argv)

    startup = _cfg.get_startup_env()
    dirs = _cm.search_dirs(startup.costmodel_dir)
    info: Dict[str, Any] = {
        "package": "weave-moe",
        "module": "weave_moe",
        "version": __version__,
        "cache_root": str(_cm.default_cache_root()),
        "jit_cache_dir": os.environ.get("WEAVE_JIT_CACHE_DIR", str(_cm.default_cache_root() / "jit")),
        "costmodel_dir": str(_cm.default_dir(startup.costmodel_dir)),
        "bundled_profiles_dir": str(_cm.bundled_dir()),
        "search_dirs": [str(d) for d in dirs],
        "toolchains": {
            "nvcc": shutil.which(os.environ.get("NVCC", "nvcc")),
            "hipcc": shutil.which(os.environ.get("HIPCC", "hipcc")),
        },
        "cuda_extension_loaded": False,
        "gpu": None,
        "profiles": {"hw": [], "op": []},
    }
    import weave_moe as wm
    info["cuda_extension_loaded"] = bool(getattr(wm, "_HAS_CUDA_EXT", False))

    try:
        import torch
        if torch.cuda.is_available():
            fp = _fp.query_fingerprint(args.ep)
            info["gpu"] = fp.to_dict()
            info["gpu"]["device_count"] = int(torch.cuda.device_count())
            info["gpu"]["hip_version"] = getattr(torch.version, "hip", None)
            info["gpu"]["cuda_version"] = getattr(torch.version, "cuda", None)
    except Exception as exc:
        info["gpu_probe_error"] = str(exc)

    seen_hw, seen_op = set(), set()
    for d in dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("hw__*.json")):
            if p.name not in seen_hw:
                seen_hw.add(p.name)
                info["profiles"]["hw"].append(str(p))
        for p in sorted(d.glob("op__*.json")):
            if p.name not in seen_op:
                seen_op.add(p.name)
                info["profiles"]["op"].append(str(p))

    print(json.dumps(info, indent=2))
    return 0


def _cmd_select(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="weave-moe select",
        description="Offline L2 cost-model selection preview without launching multi-GPU kernels.",
    )
    ap.add_argument("--model", default=None, help="model preset name")
    ap.add_argument("--hf-config", default=None, help="HuggingFace model directory or config.json")
    ap.add_argument("--num-experts", type=int, default=None)
    ap.add_argument("--top-k", "--num-topk", dest="top_k", type=int, default=None)
    ap.add_argument("--hidden-size", "--hidden", dest="hidden_size", type=int, default=None)
    ap.add_argument("--intermediate-size", "--intermediate-hidden", dest="intermediate_size", type=int, default=None)
    ap.add_argument("--precision", default="auto")
    ap.add_argument("--ep", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=4096, help="global token count S_global")
    ap.add_argument("--routing", default="uniform", help="uniform | concentrated")
    ap.add_argument("--profile", default=None, help="explicit path to an op__*.json profile")
    ap.add_argument("--hw-id", default=None, help="explicit hw_id override for offline lookup")
    args = ap.parse_args(argv)

    startup = _cfg.get_startup_env()
    if args.profile:
        prof = _cm.load_op_profile(args.profile)
        m = prof.model
        E, K, H, I = int(m["E"]), int(m["K"]), int(m["H"]), int(m["I"])
        ep = int(m.get("ep", args.ep))
        mma = str(m.get("mma_type", "fp8xfp4"))
        profile_path = str(args.profile)
    else:
        E, K, H, I, _ = _calib._resolve_shape_from_args(args)
        ep = int(args.ep)
        hw_id = args.hw_id
        fam = "blackwell"
        if not hw_id:
            try:
                fp = _fp.query_fingerprint(ep)
                hw_id = fp.hw_id
                fam = fp.family or "blackwell"
            except Exception as exc:
                raise SystemExit(f"Cannot query local GPU ({exc}); pass --profile or --hw-id") from exc
        else:
            if hw_id.startswith("sm90"):
                fam = "hopper"
            elif hw_id.startswith("gfx942"):
                fam = "cdna3"
        mma = (
            _fp.default_mma_type(fam)
            if args.precision in ("", "auto")
            else _precision.canonical_precision(args.precision)
        )
        p = _cm.find_op_profile_path(
            hw_id, E, K, H, I, 0, mma,
            override_file=startup.costmodel_file, override_dir=startup.costmodel_dir)
        if p is None:
            raise SystemExit(
                f"No OpProfile found for hw_id={hw_id!r}, E={E}, K={K}, H={H}, I={I}, mma={mma}. "
                f"Searched: {[str(d) for d in _cm.search_dirs(startup.costmodel_dir)]}"
            )
        prof = _cm.load_op_profile(p)
        profile_path = str(p)

    bms = prof.block_ms()
    if args.routing == "concentrated":
        epr = max(1, E // ep)
        rows_per_rank = max(1, (args.tokens * K + ep - 1) // ep)
        hot = max(1, min(epr, K))
        base, rem = divmod(rows_per_rank, hot)
        hist = [base + (1 if i < rem else 0) for i in range(hot)] + [0] * (epr - hot)
        r_in = int(round(rows_per_rank * (ep - 1) / float(ep))) if ep > 1 else 0
        u_in = min(r_in, max(1, args.tokens // ep)) if ep > 1 else 0
        feat = _cm.features_from_hists([hist], bms)[0]
        feat["r_in"] = r_in
        feat["u_in"] = u_in
        feats = [dict(feat, k_tiles=dict(feat["k_tiles"])) for _ in range(ep)]
    else:
        feats = _cm.balanced_expected_features(ep, E, K, args.tokens, bms)

    env, preds = _cm.select_features(prof, feats)
    result = {
        "profile": profile_path,
        "hw_id": prof.hw_id,
        "shape": {"E": E, "K": K, "H": H, "I": I, "ep": ep, "mma_type": mma},
        "tokens": args.tokens,
        "routing": args.routing,
        "selected_variant": preds[0].variant,
        "predicted_us": round(preds[0].us, 3),
        "env": env,
        "ranking": [
            {"variant": p.variant, "us": round(p.us, 3), "bottleneck_rank": int(p.bottleneck_rank),
             "k_tiles": int(p.k_tiles), "rows": int(p.rows)}
            for p in preds
        ],
    }
    print(json.dumps(result, indent=2))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv_list: List[str] = list(sys.argv[1:] if argv is None else argv)
    if not argv_list or argv_list[0] in ("-h", "--help"):
        print(
            f"weave-moe {__version__}\n\n"
            "Usage: weave-moe <command> [args...]\n\n"
            "Commands:\n"
            "  hwprobe      Measure L0 hardware bandwidth/latency parameters\n"
            "  calibrate    Calibrate L1 per-variant roofline cost model\n"
            "  recalibrate  Run resumable L0/L1/holdout/report/bundle pipeline\n"
            "  select       Preview L2 offline variant selection\n"
            "  info         Show version, GPU fingerprint, and cached profiles\n"
        )
        return 0
    if argv_list[0] in ("-V", "--version"):
        print(f"weave-moe {__version__}")
        return 0

    cmd, rest = argv_list[0], argv_list[1:]
    if cmd == "hwprobe":
        return int(_hwprobe.main(rest))
    if cmd == "calibrate":
        return int(_calib.main(rest))
    if cmd == "recalibrate":
        return int(_recalibrate.main(rest))
    if cmd == "select":
        return int(_cmd_select(rest))
    if cmd == "info":
        return int(_cmd_info(rest))

    print(f"weave-moe: unknown command {cmd!r} (expected hwprobe, calibrate, recalibrate, select, info)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
