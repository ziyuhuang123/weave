# Benchmarks and reproduction

Every number in this repository's documentation comes from a receipt checked into `results/`
or `data/`. This page says what each receipt measures, how to recompute the published numbers,
and what you cannot reproduce from a clean clone.

Verify all quoted numbers at once, on any CPU-only host:

```bash
python scripts/verify_docs_numbers.py
```

## Measurement contract

All launchers in [`baselines/`](../baselines/) and [`ablation/`](../ablation/) hold to one
contract:

- Every rank checks its complete rank-local output against a same-precision reference before
  the first timed iteration. A missing dependency or a missing per-rank receipt is an error,
  never a zero.
- Timing excludes model loading, tokenization, routing generation and graph capture.
- Reported TFLOPS is per GPU, never a cluster aggregate.
- Cross-rank aggregation keeps both the cross-rank median and the slowest-rank median. The
  end-to-end tables below use the slowest rank, because a step finishes when its slowest rank
  finishes.
- Paired comparisons interleave arms in palindromic windows (ABBA / ABCCBA) so drift affects
  both arms equally.

A cell receipt contains `metadata.json` (shape, precision, world size, versions, hashes),
`rank_<r>.json` (correctness receipt and latency samples), `summary.json` (aggregates) and
`command.txt` (exact argv and environment).

## What is shipped, and what is not

| Artifact | Shipped | Notes |
|---|---|---|
| `results/bound_utilization_90cells_3hw.json` | yes | 90 cells, per-system latency and utilization for every cell |
| `results/ablation/*.json` | yes | H20 EP8 and MI308X EP8, 48 cells × 4 arms, per-cell |
| `results/costmodel/h20_ep8/*.json` | yes | H20 EP8 L0 profile, 6 L1 profiles, 6 validation receipts |
| `results/costmodel/knobs_b300/` | yes | SM103 EP4 `fp8xfp4` knob delta summary, README, and hold9 + ref24 validation summary (`validation_summary.json`) |
| `results/costmodel/b300_ep4_fp4/` | yes | SM103 EP4 `fp4xfp4` (6 models) + `bf16` (2 models) holdout/ref validation summary (`metrics_final.json`) and EP4/EP8 comparison (`readme_compare.md`) |
| `results/costmodel/knobs_amd/` | yes | MI308X EP8 `fp8xfp8` knob delta summary and holdout + ref24 validation reports (`step9_*_report.json`) |
| `results/costmodel/knobs_h20/` | yes | H20 EP8 `fp8xfp8` variant manifest, knob delta summary, and compact holdout/ref validation summary (`compact_val_summary.json`) |
| `results/gcmoe_same_precision_ep4.json` | yes | Matched-precision paired comparison |
| `results/ep16_mi308x_v*_16gpu_champion.json` | yes | EP16 30-cell sweep and 6-model race |
| `data/routing/**` | yes | Routing statistics and histograms, including EPLB |
| Upstream per-baseline CSVs and routing tensors (`paper_data/`) | **no** | 11 of the 12 entries in the ledger's `sources` list point here |

The 90-cell ledger is self-contained: it stores every system's latency per cell, so the
published speedup and utilization numbers recompute without the upstream files. The upstream
files are only needed to regenerate the ledger from raw measurements.

## End-to-end latency: 90 cells

3 hardware platforms × 6 MoE models × 5 global token counts `S ∈ {16, 128, 1024, 8192, 16384}`,
real ShareGPT routing. Receipt:
[`results/bound_utilization_90cells_3hw.json`](../results/bound_utilization_90cells_3hw.json).

**Precisions are not uniform across systems.** Read this table together with the precision
column; a speedup between different numeric formats is not a same-precision result.

| Platform | System | Precision | Role |
|---|---|---|---|
| SM103 (148-SM), EP8 | Weave | **NVFP4 × NVFP4** | `ours_nvfp4_geo_table_us` |
| SM103 (148-SM), EP8 | DeepGEMM-MegaMoE | **FP8 × FP4** | official arm, `--precision fp8xfp4` (the runner default) |
| SM103 (148-SM), EP8 | FlashInfer, SGLang, mKernel, FlashMoE, NanoFlow | not recorded in the shipped receipt | see caveat below |
| H20 (SM90), EP8 | Weave, DeepGEMM-MegaMoE, FlashInfer | FP8 × FP8 | SM90 native FP8 MegaMoE |
| MI308X (CDNA3), 2-node EP16 | Weave, AITER-1stage, vLLM | FP8 × FP8 | vLLM arm is RCCL + 2-stage CK |

Caveat: the shipped ledger records which column each latency was taken from, but does not
record a numeric format for FlashInfer, SGLang, mKernel, FlashMoE or NanoFlow on SM103. Those
columns are reported as measured, without a precision claim. The matched-precision comparison
is the GC-MoE table below.

Speedup is against the fastest baseline in the same cell. Utilization is Weave's bound-resource
utilization, defined in the next section.

| Platform | Cells | Speedup geomean | Speedup peak | Util. geomean | Util. peak | Cells where Weave is fastest |
|---|---:|---:|---:|---:|---:|---:|
| SM103 (148-SM), EP8 | 30 | 1.219× | 1.97× | 32.5% | 64.4% | 30 / 30 |
| H20 (SM90), EP8 | 30 | 1.212× | 1.61× | 53.6% | 85.5% | 30 / 30 |
| MI308X (CDNA3), 2-node EP16 | 30 | 1.875× | 2.87× | 16.1% | 81.5% | 30 / 30 |

AITER-1stage is excluded on MiniMax-M3: AITER 0.1.11 one-stage ASM fails FP64 verification
there, so that cell compares against vLLM only.

## Bound-resource utilization

```
util_pct[system] = 100 · T_bound_us / measured_latency_us[system]
T_bound_us       = max over ranks of max(T_compute_us, T_memory_us, T_interconnect_us)
```

One bound function for all three platforms:
[`scripts/weave_bound.py`](../scripts/weave_bound.py). It uses **theoretical peaks only** —
vendor datasheet values, or units × max clock × per-clock rate. No measured ceilings enter this
metric. (The cost model uses measured ceilings instead; see [cost-model.md](cost-model.md).)

- `T_compute_us = p[r] · 6 · H · I / F_peak`
- `T_memory_us = t[r] · 3 · H · I · w_bytes / B_hbm`, counting only expert weights actually
  touched on that rank.
- Interconnect counts only rows that leave the GPU: one dispatch row and one combine row per
  `(token, destination rank)`, which is the minimum any implementation must move. Per direction
  it takes `max(tx, rx)`. NVSwitch platforms use one per-GPU port; MI308X bounds the busiest
  xGMI GPU-pair link and the pooled node NICs separately.

| Platform | Compute peak | HBM | Interconnect |
|---|---|---|---|
| SM103 | 148 SM × 2032 MHz, NVFP4 | 8 TB/s | NVLink 900 GB/s per direction |
| H20 | 296 TFLOPS FP8 dense | 4.0 TB/s | NVLink4 450 GB/s per direction |
| MI308X | 80 CU × 1850 MHz, FP8 | 5.3 TB/s | 64 GB/s per intra-node xGMI pair; 4 × 400GbE per node inter-node |

The ledger also carries `T_bound_nodedup_us`, which counts every `(token, expert)` pair. That is
**not** a lower bound — an implementation that de-duplicates remote rows can beat it — and it
is kept for reference only.

## Four-arm progressive ablation

The arms progressively disable spatial scheduling (`-S`), temporal role overlap (`-S-T`) and
selective remote-pull deduplication (`-S-T-C`).

| Arm | Spatial | Temporal overlap | Selective dedup |
|---|---|---|---|
| `Weave` | on | on | on |
| `-S` | fixed default ratio | on | on |
| `-S-T` | fixed default ratio | off | on |
| `-S-T-C` | fixed default ratio | off | off |

Receipts, re-measured on the unified 14-knob codebase, 48 cells each (6 models × 8 per-rank
`S ∈ {32, 128, 1024, 2048, 4096, 8192, 16384, 20000}`), real ShareGPT true-prefix routes:

- [`results/ablation/h20_ep8_48cells_progressive_ablation.json`](../results/ablation/h20_ep8_48cells_progressive_ablation.json)
- [`results/ablation/mi308x_ep8_48cells_progressive_ablation.json`](../results/ablation/mi308x_ep8_48cells_progressive_ablation.json)

Geometric-mean speedup over each platform's official baseline, recomputed from the per-cell
rows:

| Platform | Cells | `Weave` | `-S` | `-S-T` | `-S-T-C` |
|---|---:|---:|---:|---:|---:|
| H20 EP8 | 48 | 1.091 | 1.036 | 1.022 | 1.059 |
| H20 EP8, `S ≤ 128` | 12 | 1.194 | 1.111 | 1.102 | 1.105 |
| MI308X EP8 (single node) | 48 | 0.977 | 0.930 | 0.877 | 0.828 |
| MI308X EP8, `S ≤ 128` | 12 | 1.768 | 1.501 | 1.387 | 1.348 |

Read these honestly:

- On single-node MI308X EP8 the unified build is **slower than the official baseline overall**
  (0.977×). Its advantage is concentrated at small batch: 1.768× at `S ≤ 128`. Single-node EP8
  runs over intra-node xGMI with no inter-node RDMA bottleneck, which removes much of the
  overlap opportunity Weave exploits. The 90-cell table above uses **2-node EP16**, a different
  configuration.
- On H20, `-S-T-C` (1.059) beats `-S-T` (1.022) on the full grid: at medium and large batch,
  disabling deduplication avoids intra-node dedup metadata overhead. The four arms are not
  monotonic on H20. They are monotonic on MI308X EP8 in every bucket.

Run the arms yourself:

```bash
python ablation/run_progressive_ablation.py --backend h20    --presets 0,1,2,3 --dry-run
python ablation/run_progressive_ablation.py --backend mi308x --presets 0,1,2,3 --dry-run
python ablation/run_progressive_ablation.py --backend sm103  --presets 0,1,2,3 --dry-run
```

Each arm uses an isolated `WEAVE_JIT_CACHE_DIR`. `--dry-run` prints the plan without a GPU.

## Matched-precision comparison (GC-MoE, EP4)

This is the comparison where both sides run the same numeric format, `num_shared_experts = 0`,
5-round palindromic ABBA/ABCCBA, CUDA Graph replay, 256 MiB L2 flush. Receipt:
[`results/gcmoe_same_precision_ep4.json`](../results/gcmoe_same_precision_ep4.json). The SM90
native-FP8 weight patch is bundled at
[`baselines/patches/gc_moe_sm90_native_fp8.patch`](../baselines/patches/gc_moe_sm90_native_fp8.patch).

| Platform | Precision | Workload | Speedup of Weave's best arm over GC-MoE |
|---|---|---|---:|
| H20 | FP8 × FP8 | Qwen3.8-Max, `S_rank=32` | 1.059× |
| H20 | FP8 × FP8 | Qwen3.8-Max, `S_rank=128` | 1.102× |
| H20 | FP8 × FP8 | Qwen3.8-Max, `S_rank=256` | 1.679× |
| H20 | FP8 × FP8 | Qwen3.8-Max, `S_rank=1024` | 2.276× |
| SM103 | FP8 × MXFP4 | Qwen3.8-Max, `S_rank=1024` | 1.055× |
| SM103 | FP8 × MXFP4 | 416E, `S_rank=1024` | 1.042× |

Two caveats the receipt makes explicit. First, these are Weave's **best measured arm**, not
necessarily the arm the runtime selector picks. Second, the same receipt contains smaller-batch
SM103 cells where Weave is slower than GC-MoE (`S_rank=128`: 0.947× and 0.927×; `S_rank=256`:
0.957× and 0.934×). The table above is the large-batch subset, not the whole sweep.

## EPLB compatibility

Weave composes with expert-parallel load balancing. What is shipped is **routing statistics**,
not end-to-end latency: [`data/routing/ep8_eplb/`](../data/routing/ep8_eplb/).

Across the 22 workloads in
[`eplb/summary.json`](../data/routing/ep8_eplb/eplb/summary.json) (6 models × ShareGPT, plus
COIG / Dolly / MetaMath variants, 32 redundant experts), the mean per-workload rank imbalance
(`max routes / mean routes` across the 8 ranks):

| | Mean rank imbalance |
|---|---:|
| Original placement | 1.361 |
| With EPLB, 32 redundant experts | 1.001 |

`eplb/redundancy_sweep.json` sweeps +0 / +8 / +16 / +32 / +64 redundant experts. No end-to-end
latency receipt for EPLB is shipped, so this repository makes no EPLB speedup claim.

## Evaluated and not merged: NVFP4 local combine pre-reduction (`WEAVE_COMBINE_MERGE`)

We evaluated local sender-side BF16 pre-reduction before NVLink combine scatter for NVFP4 on
SM103 (`B300`, `WEAVE_COMBINE_MERGE=1`): when a token hits multiple experts on the same remote
rank, contributors pre-reduce into a local scratch buffer and send one merged row instead of
one per hit. Correctness passed on all six model shapes (`cos >= 0.999993` vs FP32 reference),
and NVLink combine row traffic dropped to `0.199x` (EP2 `qwen3.8-2.4t` S=16384: 41071 → 8187
rows/rank) and `0.378x` (EP4 `qwen3.8-2.4t` S=16384: 30666 → 11587 rows/rank), matching the
analytic traffic prediction.

However, **every single measured cell was slower** (+24% to +172% across all 10 measured EP2
and EP4 cells; CUDA-graph replay with L2 flush, palindromic windows):

- EP2 `qwen3.8-2.4t`: S=1024 +24% (1149.3 → 1427.1 µs), S=4096 +94% (1337.8 → 2602.0 µs),
  S=8192 +132% (1624.0 → 3765.1 µs), S=16384 +148% (2735.9 → 6798.1 µs);
- EP4 `qwen3.8-2.4t`: S=16384 +172% (1493.5 → 4062.3 µs);
- EP2 S=1024 across the other five models: +26% to +73% slower (`minimax-m3` +26%,
  `dskv4-flash` +31%, `qwen3.5-397b` +46%, `qwen3.5-122b` +64%, `qwen3.5-35b` +73%).

Overhead attribution on EP2 `qwen3.8-2.4t` S=16384 showed that `atom.acq_rel.gpu` barriers at
NVFP4's `BLOCK_N = 128` subtile granularity (64 rendezvous per H=8192 row) accounted for ~1330 µs,
and **even with all arrival barriers removed in an unsafe diagnostic probe, `merge=1` remained
+96% slower** (2785.6 → 5466.6 µs) due to 168M `bf16x2` global reduction ops per rank,
dependent leader read-back, and a 268 MB scratch buffer spilling L2. Because the NVLink combine
saving is smaller than the local pre-reduce cost at 128-column task granularity, this prototype
is **not merged** into `weave_moe`.

## Figures

| Figure | Script | Reproduces from a clean clone |
|---|---|---|
| `weave_eval_3hw_speedup.png` | `scripts/render_fig7_eval_speedup_3hw.py` | needs matplotlib + Arial |
| `weave_bound_utilization_3hw.png` | `scripts/render_fig7_bound_utilization_3hw.py` | needs matplotlib + Arial + upstream `paper_data/` |
| `weaveprofiler_*_timeline.png` | `ablation/render_weaveprofiler_moe_timeline.py` | needs a fresh profiler capture |

Both figure scripts assert that the **Arial** font is installed and fail immediately otherwise.
On a host without Arial, install it or the render aborts with `AssertionError: Arial font
required`. The utilization script reads the upstream measurement directory, which is not
shipped; point it at your own copy with `WEAVE_PAPER_DATA_DIR`:

```bash
python scripts/render_fig7_eval_speedup_3hw.py                    # reads the shipped ledger
WEAVE_PAPER_DATA_DIR=/path/to/paper_data \
    python scripts/render_fig7_bound_utilization_3hw.py           # regenerates the ledger
```

## WeaveProfiler timelines

Capture paired cycle-accurate software traces and hardware counters in one execution:

```bash
# NVIDIA: nsys GPU metrics at 200 kHz plus WeaveProfiler
WEAVE_PROFILER_LEVEL=2 nsys profile --trace=cuda,nvtx,osrt --gpu-metrics-devices=all \
    -o results/profiler/run python tests/bench_b300_ep8.py

# AMD: rocprofiler-sdk PMC plus WeaveProfiler
WEAVE_PROFILER_LEVEL=2 rocprofv3 --hip-trace --kernel-trace \
    -o results/profiler/run -- python tests/bench_mi308x_ep8_ep16.py --ep 16

# Render the 4-panel figure
python ablation/capture_weaveprofiler_timeline.py \
    --trace results/profiler/run.sw_hw.perfetto.json.gz --out-png results/profiler/run.png
```

On MI308X, Panel A reports Matrix Core pipe duty in the cycle domain,
`100 · dSQ_VALU_MFMA_BUSY_CYCLES / (80 · dGRBM_GUI_ACTIVE)`, so a static datasheet denominator
does not distort the result under dynamic clocks. Inter-node RDMA NIC counters are omitted
rather than zero-filled when GPU-initiated rings bypass the host NIC path.

## Baseline installation

```bash
bash baselines/install_baselines.sh nvidia   # SM103 or H20 host
bash baselines/install_baselines.sh amd      # MI308X host
```

`weave-moe` (`weave_moe` / `weave_moe._C`) is isolated from upstream `deep_gemm`
(`~/.cache/weave_moe/jit`, `WEAVE_*` prefix, and Linux `-Wl,-Bsymbolic` + version script on
`weave_moe._C`), so it can coexist in the same Python environment as upstream DeepGEMM or
SGLang. See [`baselines/README.md`](../baselines/README.md) for per-platform arms and runners,
and [SGLANG_INTEGRATION.md](SGLANG_INTEGRATION.md) for coexistence details.
