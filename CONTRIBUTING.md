# Contributing

## Setup

```bash
git clone --recursive https://github.com/ziyuhuang123/weave.git
cd weave
# If you cloned without --recursive:
git submodule update --init --recursive
```

Two submodules are required for the CUDA build: `third-party/cutlass` and
`third-party/deep_jit`. `setup.py` copies their headers into the build tree, so an empty
submodule directory fails the build.

For a development build that can run kernels, install non-editable:

```bash
pip install --no-build-isolation .
```

This copies the CUTLASS/CuTe and deep_jit headers into the installed package's
`weave_moe/include` and builds the `weave_moe._C` extension against your installed PyTorch.
For a distribution package use `python -m build --no-isolation`.

**Editable installs cannot run kernels.** `pip install --no-build-isolation -e .` builds
`weave_moe._C` and is fine for pure-Python work (selector, cost model, CLI, the CPU test
suite), but the header copy lands in the build directory rather than the source tree, so the
runtime JIT — which compiles against `<repo>/weave_moe/include` — cannot find CUTLASS:

```
fatal error: cutlass/arch/barrier.h: No such file or directory
```

Reinstall non-editable before running any GPU test or example.

Requirements: Linux, a CUDA toolkit with `CUDA_HOME` set, a C++20 compiler, and PyTorch built
against that CUDA version. `setup.py` imports torch at build time. AMD EP16 uses its own
builder, `weave_moe/include/deep_gemm/impls/amd/ep16/build_port.py`, and needs a ROCm toolchain.

Useful build variables:

| Variable | Effect |
|---|---|
| `WEAVE_SKIP_CUDA_BUILD=1` | Skip the CUDA extension; pure-Python work only (`DG_SKIP_CUDA_BUILD=1` alias accepted) |
| `WEAVE_TARGET=rocm` | Build a pure-Python ROCm package without CUDA |
| `WEAVE_USE_LOCAL_VERSION=1` | Opt in to appending `+git<rev>` to the package version (requires a clean git tree) |
| `WEAVE_JIT_CACHE_DIR` | Where JIT-compiled kernels are cached (default `~/.cache/weave_moe/jit`) |

## Tests that run without a GPU

The selector, the cost model, packaging checks, and the documentation verifier are pure Python.
These run on any CPU-only host and are the fastest way to check a change:

```bash
python -m pytest tests/test_costmodel.py tests/test_runtime_selector.py \
                 tests/test_runtime_multiproc.py tests/test_bundled_profiles_discovery.py \
                 tests/test_weave_moe_packaging.py tests/test_cleanup_contracts.py \
                 tests/test_perf_link_c1.py tests/test_itest_harnesses.py \
                 tests/test_weave_moe_coexistence.py tests/test_weave_moe_idle_rank_sync.py -q
python scripts/verify_docs_numbers.py
```

The second command recomputes every performance number quoted in the documentation from the
receipts in `results/` and `data/`.

Other CPU-only checks:

```bash
python tests/check_weave_knob_schema.py
python tests/check_precision_mode_wiring.py
python tests/check_kernel_policy_wiring.py --no-write
python tests/verify_tunable_params_doc.py
python tools/gen_tunable_params_doc.py --check
python tests/test_amd_build_knob_dry_run.py
python ablation/run_progressive_ablation.py --backend h20 --presets 0,1,2,3 --dry-run
python baselines/run_b300_baselines.py --baseline all --dry-run
```

## Tests that need a GPU

`tests/bench_*.py` and the correctness suites (`test_fp8_fp4.py`, `test_bf16.py`,
`test_mega_moe_sm90.py`, …) need the matching device. Run them on the hardware you are
changing, and say which device you used.

## Rules for changes

**Correctness before speed.** Every measured arm checks its complete rank-local output against
a same-precision reference before timing. A new kernel variant must pass that guard before it
can enter a calibration profile. A missing receipt is an error, never a zero.

**Every published number needs a shipped receipt.** If you add a performance claim to a
document, check the per-cell receipt into `results/` and add a check to
`scripts/verify_docs_numbers.py`. A number that cannot be traced to a shipped file does not go
into the documentation.

**State the precision.** Comparisons across different numeric formats must say so per system.
Weave's SM103 end-to-end numbers are NVFP4 × NVFP4 while the official DeepGEMM arm defaults to
FP8 × FP4; a table that hides this is misleading.

**Keep calibration and validation separate.** Record the calibration point kinds in
`method.points[].kind`. Do not calibrate on the routing types you then validate on.

**Regenerate the parameter reference, do not hand-edit it.** `docs/TUNABLE_PARAMETERS.md` is
produced by `tools/gen_tunable_params_doc.py`. Change the generator or the knob definitions,
then regenerate.

**Report negative results.** If a change makes a configuration slower, say so with the measured
numbers and the shape it applies to. Several documented results in this repository are losses,
and they are kept because they are true.

## Public files only

This repository is public. Do not commit internal device names, hostnames, absolute paths from
a private machine, usernames, or internal network interface names. In generated profiles and
JSON, use public product names for `hw_id` and `device`.

## Style

- Short sentences. Concrete claims. No marketing language.
- English and Chinese READMEs must stay consistent: change both in the same commit.
- Python, shell and Markdown files use LF line endings (enforced by `.gitattributes`).
- Follow the surrounding code's naming and structure.
- `I` is the established name for the MoE intermediate size, so the ambiguous-name lint
  (`E741`) is not enforced.

## Continuous integration

`.github/workflows/ci.yml` runs three GPU-free lanes on every push and pull request:

| Lane | What it checks |
|---|---|
| `cpu-tests` | The CPU test suite above, the wiring and generated-doc checks, harness dry runs, `scripts/verify_docs_numbers.py`, and the offline selection example |
| `packaging` | Builds the sdist and wheel, asserts the JIT headers / bundled profiles / CLI entry points are inside, then installs the wheel into a clean venv and imports it outside the source tree |
| `style` | `ruff`, `black`, `isort`, shell syntax, and a local-link check over the README and docs |

The style lane is scoped to the user-facing surface: `examples/*.py` plus
`weave_moe/__init__.py`, `weave_moe/cli.py` and `weave_moe/exceptions.py`. `black` is enforced
on `examples/` only. The wider host and kernel tree carries pre-existing lint debt (unused
imports, undefined names, long lines) that is not cleaned up by this lane; tightening the
scope is a separate change that should fix the findings, not silence them.

Run the same gates locally:

```bash
pip install ruff black isort
ruff check --select E,F,W --ignore E741 --line-length 120 \
    examples/*.py weave_moe/cli.py weave_moe/exceptions.py
ruff check --select E,F,W --ignore E741,F401,E402 --line-length 120 weave_moe/__init__.py
black --check --line-length 120 --target-version py310 examples/*.py
isort --check-only --profile black --line-length 120 \
    examples/*.py weave_moe/cli.py weave_moe/exceptions.py
```

`weave_moe/__init__.py` is a re-export facade, so unused-import (`F401`) and late-import
(`E402`) warnings there are by design.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE). This repository derives from DeepGEMM; keep
the existing copyright notice intact.
