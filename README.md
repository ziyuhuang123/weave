# Weave MoE 1.0

Weave is a four-directory MoE kernel and offline physical-planning package for
SGLang/PyTorch-adjacent deployments. The Python installation is CPU-only and has
**no torch dependency**: use it with an existing CUDA or ROCm PyTorch environment.
Device compilation still requires the corresponding external compiler/toolchain;
installing the wheel does not pretend to provide one.

## Layout

- `probe/` — measured hardware, communication, and GEMM profiles (`profiles/*.json`).
- `planner/` — the two-stage physical cost model, five-knob contract, closed-form
  GEMM derivation, and CPU C++17 timeline engine (`csrc/`).
- `kernels/` — ported B300/SM103, H20/SM90, and MI308X/GFX942 device headers under
  each platform's `include/` tree.
- `runtime/` — host launchers, JIT support, the public Python API, and CLIs.

There are no legacy `weave/`, `backends/`, or top-level `csrc/` roots.

## Two stages, three workload dimensions

The offline planner takes model geometry (`HIDDENxINTER`), total expert-routed rows
`S` (including top-k and EP), and a Zipf routing exponent. It constructs an exact
per-expert histogram and evaluates the measured physical model without a GPU.

Stage 1 prices the grouped GEMMs and selects tile height `BM`. Stage 2 prices
communication using the spatial dispatch-SM count, platform comm ratio, temporal
V-head rounds, and scatter owner. These are the only five dynamic knobs:

1. `WEAVE_BM`
2. `WEAVE_DISPATCH_ACTIVE_SMS`
3. `WEAVE_DISPATCH_WARPS` on NVIDIA, or `WEAVE_CU_WAVE_SPLIT` on AMD
4. `WEAVE_V_HEAD`
5. `WEAVE_SCATTER_OWNER`

The other GEMM values are never searched. `derive_gemm_config(platform, bm)` derives
exactly seven values in closed form: `bn`, `bk`, `main_stages`, `epi_stages`, `epi_m`,
`epi_n`, and `epi_k`.

## Install

```bash
python3 -m pip install .
```

The wheel and sdist include all profiles, planner C++ sources/headers, and every
`.cuh`, `.hpp`, `.h`, and `.hip` kernel header. No CUDA/ROCm or torch installation is
needed for `weave-info`, `weave-plan`, or the CPU C++ engine.

## CLI

Inspect the installed package and its bundled assets:

```bash
weave-info
```

Select and explain a plan offline:

```bash
weave-plan --platform B300 --model default --S 4096 --zipf 1.1
weave-plan --platform H20 --model 6144x3072 --S 8192 --zipf 0.8
weave-plan --platform MI308X --model 6144x3072 --S 4096 --zipf 0
```

`default` means `6144x3072` with 64 experts. Use `--experts` to change the expert
count and `--ep` to select another bundled EP profile. The output contains all five
chosen knobs, all seven derived GEMM parameters, and `predicted_us`.

## Python API

```python
from runtime.api import select_plan

plan, prediction = select_plan("B300", model="6144x3072", S=4096, zipf=1.1)
print(plan.knobs())
print(plan.gemm.as_dict())
print(prediction["predicted_us"])
```

`runtime.api` also exports `__version__`, `WeavePlan`, `derive_gemm_config`,
`available_profiles()`, `kernel_include_dir(platform)`, and `build_cpp_engine()`.
The include helper returns an installed path suitable for a JIT include flag; the
C++ builder uses the system `g++` and does not invoke a GPU.

## Three-tier CI

1. **GitHub CPU:** [Weave CI](../../actions/workflows/ci.yml) runs repository guards,
   negative-control checks, CPU/C++ parity tests, and the packaging job. Packaging
   builds both archives, checks their assets, and smoke-tests an isolated venv.
2. **GPU L2:** real one-card kernel/correctness gates on supported hardware.
3. **GPU L3:** real multi-card EP2+ ABBA gates.

GPU evidence is published to the
[`ci-gpu-results` branch](../../tree/ci-gpu-results); missing hardware evidence is
never reported as a pass. See `docs/gpu_ci.md` for the runner protocol.
