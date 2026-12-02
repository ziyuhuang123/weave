# Weave Measured L0/L1/L2 Scheduling Architecture

Weave schedules fused MoE megakernels through a single converged pipeline built over the unified **14-knob surface** (Spatial 5, Temporal 3, Implementation 6; see [TUNABLE_PARAMETERS.md](TUNABLE_PARAMETERS.md)). Every `WEAVE_*` tuning knob defaults to `0` (`auto`), while any explicit `WEAVE_*` override deterministically bypasses automatic selection.

```text
L0  (Hardware Profile)                        once per (GPU architecture, EP size)
    deep_gemm/mega/hwprobe.py -> mb.cu
    Measures streaming HBM BW, peer copy BW, p2p_read b_w(q),
    all-to-all B_in(D, w) / B_out(K, w), peer latency, flag latency
        |
L1  (Per-Variant Operator Profile)            once per (Hardware, EP, Model shape, Precision)
    deep_gemm/mega/costmodel_calibrate.py
    Measures compiled + accuracy-verified variants on synthetic grid/comm routings;
    fits non-negative Lp roofline model (T0, tau, tau_x1, tau_x2, gamma, pi, psi, dup, p)
        |
L2  (Per-Step Routing Adaptation)             every weave_mega_moe launch
    deep_gemm/mega/costmodel.py + autotune.py RuntimeSelector
    Extracts per-rank routing features (experts, k1, k2, rows, r_in, u_in)
    and selects argmin_v T_v -> injects WEAVE_GEMM1_CONFIG / WEAVE_GEMM2_CONFIG & comm knobs
```

## 1. Converged `BLOCK_M` and Tuning Precedence

All legacy heuristic threshold tables and analytical unmeasured guesses have been retired in favor of one host-side selection chain:

1. **`WEAVE_AUTOTUNE=0`**: disables automatic selection (`Selection.source = "disabled"`), leaving compiled defaults or user environment variables untouched.
2. **Explicit `WEAVE_*` tuning overrides** (such as `WEAVE_GEMM1_CONFIG` / `WEAVE_GEMM2_CONFIG`): immediately take precedence (`Selection.source = "manual"`), parsed by the platform host heuristics into JIT/AOT compile macros.
3. **Measured L0/L1/L2 Cost Model (`WEAVE_COSTMODEL=1`, default)**: loads the calibrated `OpProfile` for `(hw_id, E, K, H, I, shared, mma_type)`, scores all verified variants on the current routing features, and injects the winning configuration into the backend launch.
4. **Profile / Cold-start fallback**: if no `OpProfile` exists for the shape, falls back to any calibrated `weave_autotune/v1` profile or architecture-family defaults (`csrc/jit_kernels/heuristics/`).

## 2. Independent GEMM1 & GEMM2 Envelope Selection

GEMM1 (`N1 = 2I, K1 = H`) and GEMM2 (`N2 = H, K2 = I`) accept independent tile tuples (`WEAVE_GEMM1_CONFIG`, `WEAVE_GEMM2_CONFIG`) across each backend's legal tile set:

| Backend | `BLOCK_N` | `BLOCK_K` | `BLOCK_M` |
|---|---|---|---|
| NVIDIA SM103 | `64 / 128 / 256` | `128 / 256` | `16, 32, 64, 80, 96, 128, 192, 240, 256` |
| NVIDIA H20 | `64 / 128 / 256 / 512` | `128 / 256` | `16, 32, 64, 128, 192, 256` |
| AMD MI308X | `64 / 128 / 256` | `64 / 128 / 256` | `16, 32, 64, 128` |

Calibrate an operator profile with:

```bash
python -m deep_gemm.mega.hwprobe --ep 4
python -m deep_gemm.mega.costmodel_calibrate --model qwen3.8-2.4t --num-processes 4 --design roofline
```
