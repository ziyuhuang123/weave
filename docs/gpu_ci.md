# GPU CI: agent-mail bridge for L2/L3

GitHub-hosted runners have no GPU. `refactor/v1` therefore gets its L2/L3 evidence
from a real GPU box (`b300-mail-2`), driven through agent-mail by a bridge that runs
on the Windows host. The bridge only dispatches; the measurement lives in the repo
as `tools/ci/gpu_gate.sh`, so moving CI to another GPU host changes one path, not
the definition of a layer.

```
GitHub refs/heads/refactor/v1
        │  git ls-remote, every 120 s (no credentials)
        ▼
tools/ci/agentmail_gpu_bridge.py  (host, Python 3 stdlib)
        │  send/read/log --device b300-mail-2 --config <ossutil config>
        ▼
b300-mail-2: /root/weave_ci/<sha>  (git fetch + checkout, sha asserted)
        │  /root/bin/gpulock_run.sh -n 1|2 -g "1 2 4 6 7" -t 1100 -- \
        │        bash tools/ci/gpu_gate.sh <layer> sm103 <out.json>
        ▼
GPU_CI_RESULT_BEGIN … GPU_CI_RESULT_END
        │  parse JSON
        ▼
ci-gpu-results (orphan branch): results/<sha>/<layer>-sm103.json + README.md
        └ optional GitHub commit status gpu/<layer>-sm103 (WEAVE_CI_STATUS_TOKEN)
```

## What each layer measures

| layer | cards | gate content | status when evidence is missing |
| --- | --- | --- | --- |
| `l2 sm103` | 1 | `pytest -m gpu1 tests/gpu`, then `tests/gpu/run_l2_sm103_onecard.py` if present | `no_real_test` |
| `l3 sm103` | 2 | two-rank NCCL all-reduce smoke, `-m gpu1` smoke, then `tests/gpu/run_l3_sm103_ep2_abba.py` if present | `no_real_test` |
| `l2 sm90`, `l2 gfx942` | 0 | compile-only (`runtime/sm90.py`, `runtime/gfx942.py`) | `compile_only` |

A V0 comparison runner is a script that accepts `--out <path>` and writes
`cos`, `max_abs_err`, `v1_us`, `v0_us`, `ratio` (and optionally `gpu_ids`).
`status=pass` requires that runner to have succeeded **and** `cos ≥ 0.99`,
`max_abs_err ≤ 0.02`, `ratio ≤ 1.05` (override with `GPU_GATE_MIN_COS`,
`GPU_GATE_MAX_ABS`, `GPU_GATE_MAX_RATIO`). Without a runner the gate reports
`no_real_test` even when the smoke passes: a smoke test is not a correctness pass.
The bridge re-checks this and refuses to publish a `pass` that has no real test.

## GPU red line

* Cards are only ever acquired through `/root/bin/gpulock_run.sh`; `gpu_gate.sh`
  refuses to run unless `GPULOCK_GPUS` is set by the lock.
* The allow-list is explicit: `-g "1 2 4 6 7"`. Card 0 is someone else's, cards
  3 and 5 are bad. The gate re-checks the leased ids and reports `error` if a
  banned id ever appears.
* No `nvidia-smi -r`, no edits to `bad_gpus.conf`, no killing other processes.
* If the lock cannot admit the job (`gpulock` rc=2) the result is
  `no_gpu_available` — neither pass nor fail — and the bridge retries on later polls.

## Starting the bridge on the host

Prerequisites: Python 3, `git` on `PATH`, the agent-mail checkout at
`C:\Users\HP\work\agent_mail`, and a host clone of `weave` with push rights to
`ci-gpu-results` through the existing credential helper.

```bat
cd C:\path\to\weave
python tools\ci\agentmail_gpu_bridge.py --once          :: one poll, useful as a smoke
python tools\ci\agentmail_gpu_bridge.py                 :: resident loop, 120 s
python tools\ci\agentmail_gpu_bridge.py --layers l2     :: L2 only
```

Useful flags: `--interval`, `--max-attempts`, `--no-push`, `--repo`, `--remote`,
`--ref`, `--mailbox`, `--config`, `--device`, `--state`, `--log`.

State is `.weave_ci/state.json` (seen shas, finished `sha/layer` keys, attempt
counts), logs are `.weave_ci/bridge.log`, and each task's full mailbox log is kept
in `.weave_ci/<sha>-<layer>.log`. A `sha/layer` is dispatched once; only
`no_gpu_available` is retried, up to `--max-attempts`. One task is in flight at a
time, so a device never runs two gates concurrently. A transient agent-mail failure
is retried once with the same idempotency key (`gpu-ci-<sha>-<layer>`).

## Credentials

The bridge never opens the ossutil config or the git credential store; it passes
the config *path* to the CLI and lets git authenticate the push. Log lines are
sanitized (`//user:token@host` → `//***@host`, `token=…` → `token=***`), and the
GitHub status token is only read from `WEAVE_CI_STATUS_TOKEN`, never echoed. If the
variable is unset, commit statuses are skipped.

## Tests

`python3 -m pytest tests/test_gpu_bridge.py -q` exercises the bridge's pure helpers
(packing, result parsing, fail-closed normalisation, script red line, state) and the
gate's refusal paths. It covers the allow-listed cards, the 30 KB command budget, and
the rule that `no_real_test` / `no_gpu_available` can never be published as a pass.
The tests use no GPU, no network and no sleeps.