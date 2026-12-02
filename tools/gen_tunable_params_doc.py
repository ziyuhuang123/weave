#!/usr/bin/env python3
"""Generate the machine-verified tunable-parameter reference.

The schema lives in deep_gemm/mega/knobs.py. Each entry names a host parse
needle and a kernel consumption needle; this generator resolves both to the
current line numbers and writes:

  * docs/TUNABLE_PARAMETERS.md
  * the compact parameter section of README.md and README_zh.md

Run from the repository root:

    python tools/gen_tunable_params_doc.py           # regenerate the three files
    python tools/gen_tunable_params_doc.py --check   # exit 1 if any file is stale
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "deep_gemm" / "mega" / "knobs.py"

CATEGORY_ZH = {"Spatial": "空间", "Temporal": "时间", "Implementation": "实现"}

HEADERS_FULL_EN = [
    "Parameter", "Category", "Accepted values",
    "Default", "Mechanism", "Host parse", "Kernel consumption",
]

HEADERS_COMPACT_EN = [
    "Parameter", "Category", "Values (`0` = auto)", "Mechanism",
    "Code (`host` / `kernel`)",
]
HEADERS_COMPACT_ZH = [
    "参数", "分类", "取值（`0` = 自动）", "作用机制",
    "代码位置（`Host` / `Kernel`）",
]


def load_schema():
    spec = importlib.util.spec_from_file_location("weave_knob_schema", SCHEMA_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def resolve(rel: str, needle: str) -> str:
    path = ROOT / rel
    if not path.exists():
        raise SystemExit(f"missing file: {rel}")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for idx, line in enumerate(lines, 1):
        if needle in line:
            return f"{rel}:{idx}"
    raise SystemExit(f"needle not found in {rel}: {needle!r}")


def row_full(knob) -> str:
    host = resolve(knob.host_file, knob.host_needle)
    kernel = resolve(knob.kernel_file, knob.kernel_needle)
    cells = [
        f"`{knob.name}`", knob.category, knob.values, knob.default,
        knob.mechanism, f"`{host}`", f"`{kernel}`",
    ]
    return "| " + " | ".join(cells) + " |"


def row_compact(knob, lang: str) -> str:
    host = resolve(knob.host_file, knob.host_needle)
    kernel = resolve(knob.kernel_file, knob.kernel_needle)
    if lang == "zh":
        cells = [
            f"`{knob.name}`", CATEGORY_ZH[knob.category], knob.compact_values_zh,
            knob.compact_mech_zh, f"`{host}` / `{kernel}`",
        ]
    else:
        cells = [
            f"`{knob.name}`", knob.category, knob.compact_values_en,
            knob.compact_mech_en, f"`{host}` / `{kernel}`",
        ]
    return "| " + " | ".join(cells) + " |"


def table_full(knobs) -> str:
    out = [
        "| " + " | ".join(HEADERS_FULL_EN) + " |",
        "|" + "|".join(["---"] * len(HEADERS_FULL_EN)) + "|",
    ]
    for knob in knobs:
        out.append(row_full(knob))
    return "\n".join(out)


def table_compact(knobs, lang: str) -> str:
    headers = HEADERS_COMPACT_ZH if lang == "zh" else HEADERS_COMPACT_EN
    out = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for knob in knobs:
        out.append(row_compact(knob, lang))
    return "\n".join(out)


def parameter_section(schema, lang: str) -> str:
    groups = {c: [k for k in schema.KNOBS if k.category == c] for c in schema.CATEGORIES}
    if lang == "zh":
        intro = (
            "Weave 通过统一的 **14 个参数（空间 5 / 时间 3 / 实现 6）** 控制跨卡、跨 SM/CU、单 SM/CU 内配比，以及时间角色切换与四算子独立实现。未显式设置时均由离线校准与在线代价模型自动选择；完整说明见 [docs/TUNABLE_PARAMETERS.md](docs/TUNABLE_PARAMETERS.md) 与 [docs/AUTOTUNE_AND_TUNING_GUIDE.md](docs/AUTOTUNE_AND_TUNING_GUIDE.md)。\n"
        )
        headings = {
            "Spatial": "### 空间维度（Spatial）",
            "Temporal": "### 时间维度（Temporal）",
            "Implementation": "### 单算子实现维度（Implementation）",
        }
    else:
        intro = (
            "Weave exposes **14 unified parameters across 3 axes** (Spatial 5 / Temporal 3 / Implementation 6) covering cross-SM/CU and intra-SM/CU partitioning, dynamic temporal role transitions, and independent per-operator configurations. Unset parameters (`0` / `auto`) are selected automatically from the calibrated hardware profile and live routing statistics; see [docs/TUNABLE_PARAMETERS.md](docs/TUNABLE_PARAMETERS.md) and [docs/AUTOTUNE_AND_TUNING_GUIDE.md](docs/AUTOTUNE_AND_TUNING_GUIDE.md).\n"
        )
        headings = {
            "Spatial": "### Spatial",
            "Temporal": "### Temporal",
            "Implementation": "### Implementation",
        }
    parts = [intro]
    for category in schema.CATEGORIES:
        parts.append(headings[category] + "\n")
        parts.append(table_compact(groups[category], lang))
        parts.append("")
    return "\n".join(parts)


def render_docs(schema) -> str:
    groups = {c: [k for k in schema.KNOBS if k.category == c] for c in schema.CATEGORIES}
    parts = [
        "# Weave Tunable Parameters Reference\n",
        "Weave exposes one unified **14-knob surface across 3 orthogonal axes** "
        "(Spatial 5, Temporal 3, Implementation 6) shared across NVIDIA SM100/SM103, NVIDIA H20, and AMD MI308X. "
        "When left at `0` (`auto`), parameters are chosen automatically by the offline hardware profile and online routing-adaptive cost model "
        "(see [AUTOTUNE_AND_TUNING_GUIDE.md](AUTOTUNE_AND_TUNING_GUIDE.md)).\n",
    ]
    for title, category in (
        ("1. Spatial scheduling (5 knobs)", "Spatial"),
        ("2. Temporal scheduling (3 knobs)", "Temporal"),
        ("3. Independent operator implementation (6 knobs)", "Implementation"),
    ):
        parts.append(f"## {title}\n")
        parts.append(table_full(groups[category]))
        parts.append("")
    parts.append("## 4. Coupled per-operator pipelines and built-in handoffs\n")
    parts.append(
        "Selecting `WEAVE_GEMM1_CONFIG` or `WEAVE_GEMM2_CONFIG` (either automatically from `(M_expected, N, K)` at `0`, "
        "or via an explicit tuple `BM[:STORE_BM[:BK[:STAGES[:EPI]]]]`) locks the paired `(blockM, blockN, blockK, mainloop_stages)` "
        "and multi-stage epilogue register pipeline (`EPI = 1..4`) for each GEMM independently. "
        "Cross-stage tile arrival counters (`Dispatch -> GEMM1`), intermediate tile-ready bitmaps/rings (`GEMM1 -> GEMM2`), "
        "multi-stage `reg` / `smem` / `hbm` scatter handoffs, and per-token (`k/k`) acquire-ready all-warp Combine reduction "
        "are always enabled.\n"
    )
    parts.append("## 5. Hardware support summary\n")
    parts.append(
        "| Parameter group | SM103 (`fp8xfp4`) | SM103 (`fp4xfp4` / `bf16`) | H20 (`fp8`) | MI308X (`fp8` EP8) | MI308X (`fp8` EP16) |\n"
        "|---|---|---|---|---|---|\n"
        "| Spatial: `DISPATCH_ACTIVE_SMS` | yes | yes | yes | yes | yes |\n"
        "| Spatial: `SCATTER_ACTIVE_SMS` | yes (`hbm` mode) | no | yes | yes | yes |\n"
        "| Spatial: `DISPATCH_WARPS` | yes | yes | yes | no | yes (Path-B) |\n"
        "| Spatial: `SCATTER_WARPS` | yes | no | yes | no | yes (Path-B) |\n"
        "| Spatial: `CU_WAVE_SPLIT` | no (parsed no-op) | no (parsed no-op) | yes (task-queue lag) | yes (`0-8` / `4-4` / `8-0`) | yes (`0-8` / `4-4` / `8-0`) |\n"
        "| Temporal: `V_HEAD` | yes (rounds, `0`=off) | yes (tokens, `0`=auto) | yes (tokens, `0`=auto) | yes (claim batch) | yes (Pass-0 pct) |\n"
        "| Temporal: `READY_GROUP_SIZE` | yes (`shared=0`) | no | yes (`group_m` swizzle) | no | yes (Path-B claim) |\n"
        "| Temporal: `SCATTER_OWNER` | yes | no | yes | yes | yes |\n"
        "| Implementation: `PRECISION_MODE` | yes (`0`) | yes (`1` / `3`) | validated (`2`) | validated (`2`) | validated (`2`) |\n"
        "| Implementation: `GEMM1_CONFIG`, `GEMM2_CONFIG` | yes (full tuple, `EPI=1..4`) | yes (envelope `BM`) | yes (integer `BM`) | yes (integer `BM`) | yes (integer `BM` / preset) |\n"
        "| Implementation: `REG_PULL_BYTES` | yes (`0..4096`, divides row) | no | yes (`0..4096`) | yes (`0..4096`; `8192` rejected) | yes (`0..8192`) |\n"
        "| Implementation: `DEDUP_MODE` | yes (topology-gated) | no | yes | yes (default `1`) | yes |\n"
        "| Implementation: `SCATTER_STAGING` | yes (`reg` / `smem` / `hbm`) | no | yes (`reg` / `smem` / `hbm`) | no | yes (Path-B) |\n"
    )
    parts.append("\n## 6. Effective precedence order (`BLOCK_M` and all `WEAVE_*` knobs)\n")
    parts.append(
        "All legacy heuristic threshold rules and unmeasured analytical tables are removed; `BLOCK_M` and runtime "
        "knobs converge onto one host-to-JIT/AOT path in `deep_gemm/mega/autotune.py` (`RuntimeSelector.select`) -> "
        "`csrc/jit_kernels/heuristics/` (or MI308X build scripts) -> compile-time macros:\n\n"
        "1. **`WEAVE_AUTOTUNE=0`** (`source=\"disabled\"`): disables automatic selection; explicit environment variables "
        "or compiled host shape fallbacks are used directly.\n"
        "2. **Explicit `WEAVE_*` overrides** (`source=\"manual\"`): any non-empty tuning variable in the process "
        "environment (such as `WEAVE_GEMM1_CONFIG` / `WEAVE_GEMM2_CONFIG`) overrides automatic selection and is "
        "resolved by the platform host parser into JIT/AOT macros (`BLOCK_M` and phase store/stage macros).\n"
        "3. **Measured L0/L1/L2 Cost Model** (`WEAVE_COSTMODEL=1`, default; `source=\"costmodel\"`): loads the "
        "calibrated `OpProfile` (`deep_gemm/mega/costmodel.py`) for `(hw_id, E, K, H, I, shared, mma_type)`, scores "
        "every verified variant on live per-rank routing features, and injects the winning `WEAVE_*` env for the call.\n"
        "4. **Legacy bucket profile / Cold-start fallback** (`source=\"profile\"` or `source=\"cold_start\"`): when no "
        "`OpProfile` exists, falls back to a calibrated `weave_autotune/v1` bucket winner (no hardcoded threshold rules) "
        "or architecture-family defaults (`csrc/jit_kernels/heuristics/`).\n"
    )
    parts.append("\n## 7. Runtime control and platform-internal `WEAVE_*` variables read in code\n")
    parts.append(
        "Every non-public `WEAVE_*` environment variable read across the three hardware backends and Python runtime is "
        "listed below (1-to-1 with source lookups; legacy compat aliases in `deep_gemm/mega/knobs.py` remain accepted "
        "by host parsers):\n\n"
        "| Scope / Platform | Variables read in code |\n"
        "|---|---|\n"
        "| On-device dispatch policy (coefficients the cost model injects at JIT time; not set by hand) | `WEAVE_CTA0_ENABLE`, `WEAVE_CTA0_B_HBM_GBPS`, `WEAVE_CTA0_B_COPY_GBPS`, `WEAVE_CTA0_B_IN_FULL_GBPS`, `WEAVE_CTA0_B_IN_MID_GBPS`, `WEAVE_CTA0_MID_WARPS`, `WEAVE_CTA0_L_PEER_US`, `WEAVE_CTA0_L_FLAG_US`, `WEAVE_CTA0_TAU_US`, `WEAVE_CTA0_TAU_EXTRA_US`, `WEAVE_CTA0_GAMMA_US`, `WEAVE_CTA0_T0_US` |\n"
        "| Python runtime & tools | `WEAVE_ABLATION_PRESET`, `WEAVE_AUTOTUNE`, `WEAVE_AUTOTUNE_DIR`, `WEAVE_AUTOTUNE_FILE`, `WEAVE_AUTOTUNE_ROUTING`, `WEAVE_COSTMODEL`, `WEAVE_COSTMODEL_ASYNC_PREV`, `WEAVE_COSTMODEL_DIR`, `WEAVE_COSTMODEL_FILE`, `WEAVE_COSTMODEL_SYNC`, `WEAVE_KNOB_PRECISION_MODE`, `WEAVE_MI308X_BENCH_RUNNER`, `WEAVE_PROFILER_LEVEL`, `WEAVE_REPO_ROOT` |\n"
        "| SM10x (CUDA host & JIT) | `WEAVE_ACCUM_STAGES`, `WEAVE_BLOCK_K`, `WEAVE_BLOCK_M`, `WEAVE_BLOCK_N`, `WEAVE_COMBINE_GROUP_TILES`, `WEAVE_COMBINE_REDUCE_WARPS`, `WEAVE_COMBINE_SYNC_CHUNK`, `WEAVE_DEDUP_SCHED`, `WEAVE_DISPATCH_THREADS`, `WEAVE_DISP_REGS`, `WEAVE_DYN_EPILOGUE`, `WEAVE_DYN_TMA_A`, `WEAVE_EARLY_STREAM_REDUCE`, `WEAVE_ENABLE_BLOCK_TUNING`, `WEAVE_ENABLE_MULTICAST`, `WEAVE_EPILOGUE_WARPGROUPS`, `WEAVE_EPI_REGS`, `WEAVE_EPI_REG_STAGES`, `WEAVE_EXPERTS_PER_WAVE`, `WEAVE_EXPERT_STEP_MODE`, `WEAVE_GEMM_STAGES`, `WEAVE_HEAD_PULL_CHUNK`, `WEAVE_HETERO_SM_LIMIT`, `WEAVE_L2_KBLOCK_DEP`, `WEAVE_LOCALITY_DOMAINS`, `WEAVE_LOCAL_SCATTER_DEDUP`, `WEAVE_NON_EPILOGUE_THREADS`, `WEAVE_NUM_BYTES_PER_PULL`, `WEAVE_OVERLAP_EXPERT_SMEM`, `WEAVE_READY_QUEUE`, `WEAVE_REDUCE_WARPS`, `WEAVE_REG_BALANCE`, `WEAVE_RING_BLOCKS`, `WEAVE_SCATTER_HANDOFF_WAIT`, `WEAVE_SCATTER_SMEM_ALIAS`, `WEAVE_SCHED_L2_RATIO`, `WEAVE_SCHED_MODE`, `WEAVE_SCHED_STAGES`, `WEAVE_SHARED_L2_EARLY_BLOCKS`, `WEAVE_SM0_STREAM_SCHED`, `WEAVE_STATIC_EXPERT_ORDER`, `WEAVE_STATIC_EXPERT_ORDER_FILE`, `WEAVE_STORE_BLOCK_M`, `WEAVE_STORE_BLOCK_M_L1`, `WEAVE_STORE_BLOCK_M_L2`, `WEAVE_TMA_STORE_STAGES`, `WEAVE_TMEM_PIPELINE_MODE`, `WEAVE_WARP_SPLIT_MODE` |\n"
        "| H20 SM90 (CUDA host & JIT) | `WEAVE_ALL_IDLE_COMBINE`, `WEAVE_BLOCK_K`, `WEAVE_BLOCK_N_L1`, `WEAVE_BLOCK_N_L2`, `WEAVE_COMBINE_SYNC_CHUNK`, `WEAVE_DBG_DEFINES`, `WEAVE_DEDUP_DISPATCH`, `WEAVE_DEDUP_SCATTER`, `WEAVE_DYN_SCHED`, `WEAVE_EARLY_STREAM_REDUCE`, `WEAVE_EPI_REG_STAGES`, `WEAVE_FAST_PULL`, `WEAVE_FORCE_OFFICIAL`, `WEAVE_H20_CONFIG`, `WEAVE_HBM_SCATTER_QUEUE`, `WEAVE_HEAD_PULL_CHUNK`, `WEAVE_HETERO_MASK_MODE`, `WEAVE_HOT_COLD`, `WEAVE_INLINE_ROLES`, `WEAVE_INTERLEAVE_L1_L2`, `WEAVE_L2_KBLOCK_DEP`, `WEAVE_LOCAL_SCATTER_DEDUP`, `WEAVE_MCAST`, `WEAVE_PIPE_WGMMA`, `WEAVE_PROFILER_LEVEL`, `WEAVE_PROFILER_SKIP_AUTO_CLEAR`, `WEAVE_READY_QUEUE`, `WEAVE_REDUCE_WARPS`, `WEAVE_REG_BALANCE`, `WEAVE_REG_COMBINE`, `WEAVE_RING_BLOCKS`, `WEAVE_SCATTER_ROLE_DISP`, `WEAVE_SM0_STREAM_SCHED`, `WEAVE_SWAPAB_AUTO`, `WEAVE_SWAPAB_EPI_WG`, `WEAVE_SWAPAB_MAX_LOAD`, `WEAVE_SWAPAB_MIN_LOAD`, `WEAVE_SWAPAB_PAD_PCT`, `WEAVE_SWAP_PIPE`, `WEAVE_SWIZZLE_TILES`, `WEAVE_WAGS_L1`, `WEAVE_WAGS_L2` |\n"
        "| MI308X (HIP build & runner) | `WEAVE_ABLATION_PRESET`, `WEAVE_AITER_SITE`, `WEAVE_ALL_WAVE_COMBINE`, `WEAVE_AMD_8WAVE_MIN_TOK`, `WEAVE_BN2_MODE`, `WEAVE_BUILD_DIR`, `WEAVE_CLANG`, `WEAVE_COMBINE_SYNC_CHUNK`, `WEAVE_DRY_RUN`, `WEAVE_DUALGROUP_MIN_TOKENS`, `WEAVE_EARLY_STREAM_REDUCE`, `WEAVE_L2_KBLOCK_DEP`, `WEAVE_LLD`, `WEAVE_LOCALITY_DOMAINS`, `WEAVE_LOCAL_SCATTER_DEDUP`, `WEAVE_META_CHUNK_SLOTS`, `WEAVE_OVERLAP_PIPELINE`, `WEAVE_PARALLEL_ROUTE_PLAN`, `WEAVE_PROFILER_LEVEL`, `WEAVE_PY`, `WEAVE_PY_SITE`, `WEAVE_READY_GROUP_SIZE`, `WEAVE_REDUCE_WARPS`, `WEAVE_RET_CHUNK`, `WEAVE_RING_BLOCKS`, `WEAVE_S2_NGROUP_MODE`, `WEAVE_SCATTER_ENV`, `WEAVE_SLOT_CHUNK`, `WEAVE_SM0_STREAM_SCHED`, `WEAVE_SNAP_DIR`, `WEAVE_TH_BM128`, `WEAVE_TH_BM64`, `WEAVE_TURBO_MODES`, `WEAVE_V3225_DIR` |\n"
    )
    return "\n".join(parts)


def render_readme(path: pathlib.Path, lang: str, body: str) -> str:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    start = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if (stripped.startswith("## ") and "WEAVE_*" in stripped
                and "SM103" not in stripped and "H20" not in stripped
                and "AMD" not in stripped):
            start = i
            break
    if start is None:
        raise SystemExit(f"unified parameter heading not found in {path}")
    end = None
    for j in range(start + 1, len(lines)):
        stripped = lines[j].strip()
        if stripped.startswith("## ") and "WEAVE_*" not in stripped:
            end = j
            break
    if end is None:
        raise SystemExit(f"next section not found in {path}")
    heading_line = lines[start].rstrip("\n")
    return "".join(lines[:start]) + heading_line + "\n\n" + body.strip() + "\n\n" + "".join(lines[end:])


def render_all(schema) -> dict:
    """Return {path: text} for every generated file (nothing is written here)."""
    return {
        ROOT / "docs" / "TUNABLE_PARAMETERS.md": render_docs(schema),
        ROOT / "README.md": render_readme(
            ROOT / "README.md", "en", parameter_section(schema, "en")),
        ROOT / "README_zh.md": render_readme(
            ROOT / "README_zh.md", "zh", parameter_section(schema, "zh")),
    }


def _normalized(text: str) -> str:
    return text.replace("\r\n", "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="do not write; exit 1 when a generated file is stale")
    args = parser.parse_args(argv)
    schema = load_schema()
    outputs = render_all(schema)
    if args.check:
        stale = []
        for path, text in outputs.items():
            on_disk = _normalized(path.read_bytes().decode("utf-8")) if path.exists() else None
            if on_disk != _normalized(text):
                stale.append(path.relative_to(ROOT).as_posix())
        if stale:
            print("STALE generated file(s), run `python tools/gen_tunable_params_doc.py`: "
                  + ", ".join(stale))
            return 1
        print(f"generated files are up to date: {len(schema.KNOBS)} parameter rows "
              f"in {len(schema.CATEGORIES)} categories")
        return 0
    for path, text in outputs.items():
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    print(f"generated {len(schema.KNOBS)} parameter rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
