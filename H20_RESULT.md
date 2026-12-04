# H20 (8x, EP8): tuned Weave against upstream-style settings - 30-cell token-level ShareGPT

> The `reference` column is this repository's SM90 kernel run with upstream-style settings. It is **not** the
> official DeepGEMM package; a comparison with the official SM90 MegaMoE has not been published yet.

Same machine, same token-level ShareGPT routing, fp8xfp8, slowest-rank median,
palindromic 5-round alternating measurement. `best` = fastest Weave arm found by
the parameter search; each speedup is a same-run ratio against the reference arm.
The table combines several measurement rounds; see
[Provenance](#provenance-and-what-recomputes) for which columns reproduce from the
shipped receipts and which do not.

| model | S | reference us | Weave default | Weave costmodel | Weave best | x default | x costmodel | x best | % of bound | best arm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen3.5-35b | 16 | 56.4 | 55.2 | 55.2 | 50.0 | 1.022 | 1.021 | **1.120** | 14.3% | h16x64+comm+dw8 |
| qwen3.5-35b | 128 | 87.3 | 77.1 | 77.2 | 76.9 | 1.132 | 1.132 | **1.136** | 24.6% | h32x64+comm |
| qwen3.5-35b | 1024 | 147.9 | 146.1 | 135.2 | 135.1 | 1.013 | 1.094 | **1.095** | 24.8% | h32x64 |
| qwen3.5-35b | 8192 | 447.2 | 370.9 | 374.6 | 370.9 | 1.206 | 1.194 | **1.206** | 56.5% | weave_default |
| qwen3.5-35b | 16384 | 817.5 | 677.8 | 683.3 | 677.8 | 1.206 | 1.196 | **1.206** | 63.2% | weave_default |
| qwen3.5-122b | 16 | 91.4 | 88.1 | 83.7 | 80.3 | 1.038 | 1.092 | **1.139** | 38.1% | h16 |
| qwen3.5-122b | 128 | 155.2 | 132.6 | 134.4 | 126.4 | 1.170 | 1.155 | **1.228** | 50.4% | h32 |
| qwen3.5-122b | 1024 | 281.4 | 229.8 | 225.2 | 224.7 | 1.225 | 1.250 | **1.253** | 38.6% | h32x64 |
| qwen3.5-122b | 8192 | 958.5 | 891.0 | 890.7 | 890.7 | 1.076 | 1.076 | **1.076** | 73.6% | weave_costmodel |
| qwen3.5-122b | 16384 | 1686.5 | 1595.5 | 1595.5 | 1595.5 | 1.057 | 1.057 | **1.057** | 78.7% | weave_default |
| qwen3.5-397b | 16 | 126.0 | 123.1 | 126.0 | 109.9 | 1.024 | 1.001 | **1.129** | 37.5% | h32x64 |
| qwen3.5-397b | 128 | 274.8 | 248.7 | 234.9 | 232.6 | 1.105 | 1.170 | **1.183** | 62.2% | weave_costmodel |
| qwen3.5-397b | 1024 | 544.8 | 385.3 | 385.0 | 381.9 | 1.414 | 1.415 | **1.425** | 51.9% | h32x64 |
| qwen3.5-397b | 8192 | 1517.7 | 1388.6 | 1389.2 | 1387.4 | 1.093 | 1.093 | **1.094** | 72.5% | h64+comm+r0 |
| qwen3.5-397b | 16384 | 2699.2 | 2575.9 | 2580.8 | 2542.5 | 1.048 | 1.046 | **1.060** | 76.1% | h64+comm+lag24 |
| dskv4-flash | 16 | 150.9 | 153.4 | 142.5 | 136.7 | 0.984 | 1.058 | **1.094** | 57.5% | h16x64+comm+dw8 |
| dskv4-flash | 128 | 302.6 | 278.8 | 281.3 | 271.2 | 1.085 | 1.076 | **1.116** | 74.2% | h16 |
| dskv4-flash | 1024 | 411.0 | 375.7 | 375.2 | 372.5 | 1.094 | 1.095 | **1.103** | 54.1% | h32x64 |
| dskv4-flash | 8192 | 1735.1 | 1637.7 | 1639.5 | 1637.0 | 1.060 | 1.058 | **1.060** | 76.8% | h64+comm+r0 |
| dskv4-flash | 16384 | 3059.6 | 2985.6 | 2985.5 | 2983.6 | 1.025 | 1.025 | **1.025** | 82.0% | h64+comm |
| minimax-m3 | 16 | 196.1 | 159.0 | 152.6 | 152.0 | 1.233 | 1.285 | **1.290** | 65.3% | h16 |
| minimax-m3 | 128 | 295.9 | 258.3 | 257.4 | 249.5 | 1.146 | 1.150 | **1.186** | 73.8% | h16 |
| minimax-m3 | 1024 | 663.5 | 521.4 | 517.1 | 509.3 | 1.273 | 1.283 | **1.303** | 60.0% | h64+comm+lag16 |
| minimax-m3 | 8192 | 2934.1 | 2824.0 | 2821.7 | 2821.7 | 1.039 | 1.040 | **1.040** | 85.0% | weave_costmodel |
| minimax-m3 | 16384 | 5520.6 | 5426.6 | 5423.8 | 5423.8 | 1.017 | 1.018 | **1.018** | 87.8% | weave_costmodel |
| qwen3.8-2.4t | 16 | 323.7 | 290.6 | 299.6 | 287.4 | 1.114 | 1.081 | **1.126** | 69.7% | h16 |
| qwen3.8-2.4t | 128 | 706.5 | 641.5 | 640.9 | 632.9 | 1.101 | 1.102 | **1.116** | 79.8% | h16 |
| qwen3.8-2.4t | 1024 | 1676.0 | 1158.7 | 1157.6 | 1157.5 | 1.446 | 1.448 | **1.452** | 65.2% | h32x64 |
| qwen3.8-2.4t | 8192 | 5559.9 | 5086.3 | 5080.6 | 5075.0 | 1.093 | 1.094 | **1.096** | 80.0% | h64+comm+d66 |
| qwen3.8-2.4t | 16384 | 10525.3 | 10015.3 | 10011.9 | 10106.0 | 1.051 | 1.051 | **1.052** | 85.4% | h64+comm+lag16 |

- **default**: n=30 geomean **1.1147**, min 0.9837, max 1.4464, cells <1.05x: 9, cells slower than reference: 1
- **costmodel**: n=30 geomean **1.1236**, min 1.0006, max 1.4478, cells <1.05x: 6, cells slower than reference: 0
- **best**: n=30 geomean **1.1449**, min 1.0179, max 1.4515, cells <1.05x: 3, cells slower than reference: 0

## Cells below the 1.05x goal (best arm)

| cell | x best | reference us | needed <= | short by |
|---|---:|---:|---:|---:|
| dskv4-flash S=16384 | 1.0255 | 3059.6 | 2913.9 | 69.7 us |
| minimax-m3 S=8192 | 1.0399 | 2934.1 | 2794.4 | 27.2 us |
| minimax-m3 S=16384 | 1.0179 | 5520.6 | 5257.8 | 166.0 us |

## Cells where default or costmodel is slower than reference

- dskv4-flash S=16: default 0.9837x, costmodel 1.0584x (picked h32x64); searched best 1.0942x

Minimum cosine across every measured arm and cell: **0.999619** (goal >0.99).

## Provenance and what recomputes

All rounds are shipped under [`results/h20_ep8_sharegpt/`](results/h20_ep8_sharegpt/):

| round | files | what it measured |
|---|---|---|
| first full 30-cell pass | `sgpt_<model>.json`, `sharegpt_30cell.json` | all 6 models x 5 sizes |
| S=16 re-measurement | `s16_<model>.json` | the S=16 cell of every model |
| lag-rung re-measurement | `sgptlag_qwen3.5-397b.json`, `sgptlag_qwen3.8-2.4t.json` | all 5 sizes of those two models |
| targeted weak-cell re-search | `weak_<model>.json` | a wider arm pool on the cells that were below goal |

**Recomputes exactly** (`python scripts/verify_docs_numbers.py`, 180 checks): the
`reference us`, `Weave default`, `Weave costmodel`, `x default` and `x costmodel`
columns of all 30 rows, taken from the latest round that measured that cell
(`s16_*` for S=16, else `sgptlag_*` where it exists, else `sgpt_*`); the `default`
and `costmodel` summary lines (n, geomean, min, max, cells <1.05x, cells slower);
the minimum cosine (over every positive per-arm cosine in every shipped round);
the losing-cell line; and the below-goal table's own arithmetic.

**Does not recompute**: the `Weave best`, `x best`, `best arm` and `% of bound`
columns, and the `best` summary line. `best` is a best-of across the rounds above,
assembled by hand: for some cells a named knob arm was kept over a marginally
faster `weave_default`/`weave_costmodel` measurement from a different round, so no
single documented rule reproduces the selection, and the assembling scaffolding
was not shipped. Every `x best` is still a same-run ratio taken from the round
that produced that best time, not a ratio across rounds. The headline
cost-model claim (30/30 cells not slower than reference, geomean 1.1236x) is in the
recomputing group.
