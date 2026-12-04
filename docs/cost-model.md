# Cost model

Weave picks a kernel configuration per decoding step. It does not look up a table keyed by
token count. It evaluates a small measured cost model on the routing of the current step and
takes the cheapest verified variant.

Three inputs, each measured separately:

| Level | What it measures | How often | Produced by | Stored as |
|---|---|---|---|---|
| **L0** | Hardware constants: bandwidths and latencies | Once per GPU model and EP size | `weave_moe/mega/hwprobe.py` (`weave-moe hwprobe`, runs `hwprobe/mb.cu`) | `weave_costmodel_hw/v1` |
| **L1** | Per-variant operator cost coefficients | Once per kernel build × MoE shape | `weave_moe/mega/costmodel_calibrate.py` (`weave-moe calibrate`) | `weave_costmodel_op/v1` |
| **L2** | Routing features of step `n - lag` | Every step | All-reduced routing vector (`weave_moe/mega/features.py`) | not stored |

Implementation: [`weave_moe/mega/costmodel.py`](../weave_moe/mega/costmodel.py). It is pure
Python and imports no torch, so the selector, the tests and offline analysis all use the same
code. Bundled L0/L1 profiles for the reference models ship inside `weave_moe/mega/profiles/`.

## L0 — hardware constants

`hwprobe` measures, on the live device:

- `b_hbm_gbps` — streaming HBM read with all SMs.
- `b_copy_gbps` — local HBM→HBM copy, counting read plus write bytes.
- `l_peer_us` — dependent peer load with an L2-resident source.
- `l_flag_us` — one-way cross-GPU flag (`st.release.sys` → `ld.acquire.sys`).
- `b_w_gbps[q]` — per-warp pull bandwidth against bytes in flight per warp `q`.
- `b_in_gbps[w][D]` — all-to-all ingress against active SM count `D` and warps per SM `w`.
- `b_out_gbps[w][K]` — posted-store egress against active SM count `K` and warps per SM `w`.

Measured values for H20 EP8 are checked in at
[`results/costmodel/h20_ep8/hw_h20_ep8.json`](../results/costmodel/h20_ep8/hw_h20_ep8.json):
78 SMs, `b_hbm_gbps = 2665.64`, `b_copy_gbps = 3066.47`, `l_peer_us = 0.8566`,
`l_flag_us = 1.2565`. These are measured ceilings, not datasheet peaks. The datasheet peaks are
used only for the bound-utilization metric in [benchmarks.md](benchmarks.md), never here.

L0 fixes three knobs directly, with no search and no routing input
(`HwProfile.hardware_env`):

- `WEAVE_DISPATCH_ACTIVE_SMS` — the smallest `D` whose ingress reaches 95% of the all-SM value.
  Returns `0` (all SMs) when no smaller subset qualifies.
- `WEAVE_REG_PULL_BYTES` — the smallest legal chunk `q` with `N · w · b_w(q) ≥ B_in(N, w)`. A
  chunk is legal only if it divides one token row; if none qualifies the result is `0`, which
  selects the shared-memory pull path. Blackwell only.
- `WEAVE_SCATTER_OWNER` — `epilogue_only` on Blackwell, where the epilogue warps are not the MMA
  issuers; `comm_only` on Hopper, where the WGMMA math warpgroups run the epilogue scatter. On
  Hopper this also sets `WEAVE_SCATTER_STAGING=smem`.

With `ep == 1` there is no remote traffic, so `hardware_env` returns `{}` and the compiled
defaults stay in place.

## L1 — per-variant operator cost

The kernel never sub-tiles an expert, so tile height `BM` determines how many M tiles an expert
with `m` rows produces: `ceil(m / BM)`. Calibration fits each compiled variant on synthetic
routings where every active expert gets exactly `r` rows, sweeping `r` and the active-expert
count.

Each variant carries these coefficients (see `Variant` in `costmodel.py`):

| Coefficient | Meaning |
|---|---|
| `t0_us` | Per-step cost that does not scale with work: launch, barriers, tail-combine floor |
| `tau_us` | First M tile of an expert: one full weight pass from HBM plus the `BM`-row MMA |
| `tau_extra_us` | Each further M tile of the same expert, whose weights are partly L2-resident |
| `block_m2`, `tau_extra2_us` | GEMM2 tile height and its further-tile cost, when GEMM2 uses its own tuple |
| `gamma_us` | Exposed cost per routed row |
| `psi_us`, `dup_us` | Exposed cost per unique remote `(src rank, token)` and per duplicate slot `max(0, r_in - u_in)` |
| `imbal_us` | Exposed cost per row above the mean rank load `max(0, rows - mean_rows)` |
| `overlap_inv_p` | Compute/communication overlap exponent, `1/p` in `(0, 1]` |
| `hot_us` | Exposed per-row penalty on the hottest local expert |
| `flat_us`, `adaptive_plan`, `tile_workers`, `switch_margin` | MI308X compute flatness / greedy tile-plan scoring, wave quantization, and calibration-derived switching guard (zero-neutral when unused) |

The fit is a non-negative roofline p-norm (`fit.form = "roofline_pnorm"`). Each variant records
its own residual statistics: for example `h32x64+comm` on H20 EP8 `qwen3.8-2.4t` fits 41 points
with `rms_rel = 0.0136` and `max_abs_rel = 0.0302`.

Only variants that compiled and passed the accuracy guard are calibrated. A variant that fails
either gate is absent from the profile and can never be selected.

## L2 — per-step routing and selection

From the top-k table, per rank `j`:

- `experts_j` — number of local experts with at least one row.
- `rows_j` — total routed rows, `sum_e m_e`.
- `k_tiles_j(BM)` — `sum_e ceil(m_e / BM)`, evaluated at every candidate tile height.
- `hot_rows_j` — rows on the busiest local expert, `max_e m_e`.
- `r_in_j` — remote slots received.
- `u_in_j` — unique remote `(src rank, token)` pairs received.

For variant `v` on rank `j`, the single canonical formula `rank_cost_us` computes:

```
comp = tau·experts + tau_extra·(k_tiles(BM) − experts)
       + tau_extra2·(k_tiles(BM2) − experts)      # only when GEMM2 has its own envelope
       + flat_us·flat_val                         # MI308X flatness / greedy plan padding (0 elsewhere)
comm = gamma·rows + psi·u_in + dup·max(0, r_in − u_in)
       + imbal_us·max(0, rows − mean_rows)

c    = comp + comm                                # overlap_inv_p ≥ 0.999 (additive)
     | max(comp, comm)                            # overlap_inv_p ≤ 0.02  (fully overlapped)
     | mx·((comp/mx)^p + (comm/mx)^p)^(1/p)       # otherwise, p = 1/overlap_inv_p, mx = max(comp, comm)
     + hot_us·hot_rows

T_v  = t0 + max_j c_j                             # the slowest rank sets the step
```

The selected variant is `argmin_v T_v`. The p-norm is what lets one model express both the
additive and the fully-overlapped regime, and everything in between, with a single fitted
exponent.

## A complete worked example

Every number below is checked into the repository and recomputed by
[`scripts/verify_docs_numbers.py`](../scripts/verify_docs_numbers.py).

**Setup.** H20 EP8, `qwen3.8-2.4t` (`E=512, K=10, H=8192, I=2048`, `fp8xfp8`), global `S=1024`,
`zipf:1.5` routing. Sources:
[`op_qwen3.8-2.4t_ep8.json`](../results/costmodel/h20_ep8/op_qwen3.8-2.4t_ep8.json) and
[`val_qwen3.8-2.4t_ep8.json`](../results/costmodel/h20_ep8/val_qwen3.8-2.4t_ep8.json).

**Step 1 — routing features.** The eight ranks receive
`rows = [1380, 1393, 1507, 770, 666, 2029, 951, 1544]`. Rank 5 is the bottleneck. Its features:

```
experts = 57      rows = 2029     hot_rows = 972
k_tiles = {32: 110, 64: 82, 128: 68}
r_in    = 1786    u_in = 888      duplicate slots = 1786 − 888 = 898
```

Note the skew: rank 5 holds 2029 rows against a mean of 1280, and one expert alone holds 972.
A table keyed only on `S=1024` cannot see this.

**Step 2 — evaluate the selected variant `h32x64`.** Its coefficients are
`t0 = 93.268`, `tau = 13.52459`, `tau_extra = 5.8979`, `BM = 32`, `BM2 = 64`,
`tau_extra2 = 4.06821`, `gamma = 0.365608`, `psi = 0.0005001`, `dup = 0.007852`,
`overlap_inv_p = 0.3465`, `hot_us = 0.046792`.

```
comp = 13.52459·57 + 5.8979·(110 − 57) + 4.06821·(82 − 57)
     = 770.902 + 312.589 + 101.705                    = 1185.196 us
comm = 0.365608·2029 + 0.0005001·888 + 0.007852·898
     = 741.819 + 0.444 + 7.051                        =  749.314 us

p    = 1 / 0.3465 = 2.8860,  mx = 1185.196
c    = 1185.196·((1185.196/1185.196)^2.8860 + (749.314/1185.196)^2.8860)^0.3465
     = 1286.220 us
hot  = 0.046792·972                                  =   45.482 us

T    = 93.268 + 1286.220 + 45.482                    = 1424.970 us
```

The overlap exponent matters: treating compute and communication as additive would predict
2073.259 us, and taking `max` would predict 1323.945 us. The fitted p-norm lands between them.

**Step 3 — compare all seven variants.** Predictions recomputed with the shipping selector
against the receipt, and against the measured latency of each arm:

| Variant | `BM`/`BM2` | Predicted us | Receipt us | Measured us |
|---|---|---:|---:|---:|
| `h_split` | 64/64 | 1653.030 | 1653.03 | 2050.464 |
| `h32` | 32/32 | 1596.168 | 1596.168 | 1685.6 |
| **`h32x64`** | **32/64** | **1424.970** | **1424.97** | **1518.96** |
| `h64` | 64/64 | 1628.333 | 1628.333 | 1558.608 |
| `h128` | 128/128 | 3360.565 | 3360.565 | 3339.104 |
| `h32x64+comm` | 32/64 | 1437.519 | 1437.519 | 1515.952 |
| `h64+comm` | 64/64 | 1551.999 | 1551.999 | 1490.72 |

**Step 4 — selection.** `argmin` is `h32x64`. The injected environment is:

```
WEAVE_GEMM1_CONFIG=32
WEAVE_GEMM2_CONFIG=64
```

The measured fastest arm in this cell is `h64+comm` (1490.72 us), so the selection regret is
`1518.96 / 1490.72 − 1 = 1.89%`: the model's top two predictions (`h32x64` 1424.97,
`h32x64+comm` 1437.519) sit 12.5 us apart, inside the measurement noise band, and the measured
ordering of the near-tied arms differs. This is the tie-breaking loss quantified in
[AUTOTUNE_AND_TUNING_GUIDE.md](AUTOTUNE_AND_TUNING_GUIDE.md) §7.2, reported as measured.

The measured compiled default for this cell is 2050.464 us, so the selected configuration runs
at `0.741×` the compiled default latency. Prediction error on the selected arm is
`1424.970 / 1518.96 − 1 = −6.2%`; the model ranks correctly even where it is not exact.

## Accuracy on the reference validation grid

Six models × 24 cells (S ∈ {256, 1024, 4096, 16384} × routing ∈ {uniform, skew, zipf:1.0,
zipf:1.5, concentrated, spread}), H20 EP8, `fp8xfp8`. Recomputed from the per-cell receipts in
[`results/costmodel/h20_ep8/`](../results/costmodel/h20_ep8/):

| Model | Geomean selected/oracle | Max regret | Geomean selected/compiled default |
|---|---:|---:|---:|
| `qwen3.8-2.4t` | 1.0046 | 5.69% | 0.8279 |
| `qwen3.5-35b` | 1.0052 | 3.43% | 0.8825 |
| `qwen3.5-122b` | 1.0008 | 1.33% | 0.8804 |
| `qwen3.5-397b` | 1.0119 | 19.37% | 0.8416 |
| `minimax-m3` | 1.0029 | 2.72% | 0.8936 |
| `dskv4-flash` | 1.0040 | 3.54% | 0.9078 |

`oracle` is the fastest measured arm in that cell, so `selected/oracle ≥ 1` and a value of 1.0
means the model picked the best available variant. Every model is faster than the compiled
default on geomean. The 19.37% reference-grid maximum is one cell, `qwen3.5-397b` S=256
`zipf:1.5` (picked `h64+comm` 273.936 us vs oracle `h32x64` 229.488 us); it is reported as
measured. The reference grid is informational — the release gate is the held-out grid below.

**Held-out gate grid.** Six models × 9 cells (S ∈ {2048, 6144, 12288} × routing ∈
{zipf:0.7, zipf:1.2, zipf:2.0}), none of which appears in calibration
(`val_holdout_<model>_ep8.json` in the same directory):

| Model | Geomean selected/oracle | Max regret | Geomean selected/compiled default |
|---|---:|---:|---:|
| `qwen3.8-2.4t` | 1.00525 | 2.22% | 0.89480 |
| `qwen3.5-35b` | 1.00768 | 4.90% | 0.90358 |
| `qwen3.5-122b` | 1.00734 | 4.41% | 0.94676 |
| `qwen3.5-397b` | 1.00597 | 2.76% | 0.91743 |
| `minimax-m3` | 1.00017 | 0.15% | 0.94892 |
| `dskv4-flash` | 1.00080 | 0.72% | 0.91274 |

All six models pass the published gates on the holdout: geomean selected/compiled default
≤ 1.02 and max regret ≤ 5%.

**Calibration and validation are separate.** The calibration points recorded in
`method.points[].kind` are `grid` (31–33 synthetic points per model), `comm` (4),
`concentrated` (2) and `skew` (4), 39–43 points per model (`minimax-m3` ships the 39-point
profile without `skew`). The validation grids above use the routing types listed; the holdout
types (`zipf:0.7/1.2/2.0`) never appear in calibration. `concentrated` appears on both sides.
The calibration `skew` points and the validation `skew` routing share a name but not a
generator: calibration uses the synthetic `grid_topk_skew` construction (a fixed active-expert
count with `hot_pct` of the rows on one hot expert), while validation `skew` draws random
scores with a permuted linear bias — different families, no shared draws. The synthetic `grid`
points sweep active-expert count and rows per expert independently, which is how the fit sees
imbalance without consuming validation routings.

## Runtime selection order

`weave_mega_moe` calls `RuntimeSelector.select` in
[`weave_moe/mega/selector.py`](../weave_moe/mega/selector.py) across all four precisions
(`fp8xfp4`, `fp4xfp4`, `fp8xfp8`, `bf16`). In order:

1. Explicit per-call `config=WeaveConfig(...)` → used verbatim (`source="explicit"`).
2. Any startup `WEAVE_*` tuning variable set at import time → your values are used verbatim
   (`source="manual"`). `WEAVE_PRECISION_MODE` selects the backend and does not count as tuning.
3. `WEAVE_COSTMODEL=0` → compiled host defaults (`source="disabled"`).
4. Matching `OpProfile` found (user cache `~/.cache/weave_moe/costmodel/` first, then bundled
   `weave_moe/mega/profiles/`) → `PeriodicEngine` extracts the all-reduced routing features once
   every `RECOMPUTE_N=16` steps and evaluates `rank_cost_us` through `select_table_vec` (the C++
   `CoeffTable` selector, with a bit-identical flat-table Python fallback); other steps return the
   cached selection (`source="costmodel"`). `select_matrix` / `select_features` remain the offline
   reference API used to recompute the receipts on this page.
5. Otherwise (no matching profile, or during the first `WEAVE_COSTMODEL_LAG` warmup steps) →
   compiled host defaults (`source="compiled_default"`).
6. During CUDA graph capture → reuses the pre-capture pinned config for `(sym_buffer, site)`
   without issuing collectives (`source="graph_pinned"`).

The selected immutable `WeaveConfig` is passed directly into C++ as `WeaveLaunchConfig`; the
process environment is never mutated.

## Reproducing this page

```bash
# Recompute every number on this page from the checked-in receipts (no GPU needed).
python scripts/verify_docs_numbers.py

# Re-measure L0 on your own device, at the EP size you deploy on.
weave-moe hwprobe --ep 8

# Re-calibrate L1 for one model shape on top of that L0 profile.
weave-moe calibrate --model qwen3.8-2.4t --ep 8 \
    --hw-profile ~/.cache/weave_moe/costmodel/hw__<hw_id>.json

# Score a calibrated profile against a measured multi-arm validation receipt.
python ablation/eval_cost_model_vs_oracle.py --op-profile op.json --oracle-json val.json
```

See [benchmarks.md](benchmarks.md) for the full measurement contract.
