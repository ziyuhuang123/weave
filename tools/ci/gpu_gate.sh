#!/usr/bin/env bash
# Weave V1 GPU gate: defines what one layer measures on one platform.
#
# Usage: gpu_gate.sh <layer> <platform> [out.json]
#
# Must run inside a gpulock lease (GPULOCK_GPUS is set by /root/bin/gpulock_run.sh).
# The result JSON is the only machine-readable output; logs go to stderr.
# status=pass requires a real V0 comparison to have run and met the thresholds.
set -uo pipefail

LAYER=${1:-}
PLATFORM=${2:-}
OUT=${3:-gpu_gate_result.json}
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd) || exit 2
cd "$ROOT" || exit 2
STARTED=$(date -u +%FT%TZ)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/gpu_gate.XXXXXX") || exit 2
trap 'rm -rf "$TMP"' EXIT

MIN_COS=${GPU_GATE_MIN_COS:-0.99}
MAX_ABS=${GPU_GATE_MAX_ABS:-0.02}
MAX_RATIO=${GPU_GATE_MAX_RATIO:-1.05}
BANNED=" 0 3 5 "

R_STATUS=error
R_NOTE=""
R_REAL_STATUS=no_real_test
R_REAL_REASON=""
R_REAL_RUNNER=""
R_COS="" R_ABS="" R_V1="" R_V0="" R_RATIO=""
R_SMOKE_STATUS=not_run
R_SMOKE_TESTS=0 R_SMOKE_FAILED=0 R_SMOKE_SKIPPED=0
R_EP2_STATUS=not_run
R_COMPILE_STATUS=not_run
R_COMPILE_REASON=""

log() { printf '[gpu_gate] %s\n' "$*" >&2; }

write_result() {
  R_STATUS=$1 R_FINISHED="$(date -u +%FT%TZ)" \
  R_SMOKE_LOG_FILE="$TMP/smoke.log" R_EP2_LOG_FILE="$TMP/ep2.log" \
  R_LAYER="$LAYER" R_PLATFORM="$PLATFORM" R_STARTED="$STARTED" \
  R_MIN_COS="$MIN_COS" R_MAX_ABS="$MAX_ABS" R_MAX_RATIO="$MAX_RATIO" \
  R_NOTE="$R_NOTE" R_REAL_STATUS="$R_REAL_STATUS" R_REAL_REASON="$R_REAL_REASON" \
  R_REAL_RUNNER="$R_REAL_RUNNER" R_COS="$R_COS" R_ABS="$R_ABS" R_V1="$R_V1" \
  R_V0="$R_V0" R_RATIO="$R_RATIO" R_SMOKE_STATUS="$R_SMOKE_STATUS" \
  R_EP2_STATUS="$R_EP2_STATUS" R_COMPILE_STATUS="$R_COMPILE_STATUS" \
  R_SMOKE_TESTS="$R_SMOKE_TESTS" R_SMOKE_FAILED="$R_SMOKE_FAILED" \
  R_SMOKE_SKIPPED="$R_SMOKE_SKIPPED" \
  R_COMPILE_REASON="$R_COMPILE_REASON" \
  python3 - "$OUT" "$ROOT" <<'PY'
import json, os, subprocess, sys
from pathlib import Path

out, root = Path(sys.argv[1]), Path(sys.argv[2])
env = os.environ


def number(name):
    try:
        return float(env.get(name, ""))
    except ValueError:
        return None


def tail(name, limit=1500):
    path = Path(env.get(name, "") or "")
    if not path.is_file():
        return ""
    return path.read_text(errors="replace")[-limit:]


raw_ids = (env.get("GPULOCK_GPUS") or env.get("CUDA_VISIBLE_DEVICES") or "").replace(" ", ",")
ids = [part for part in raw_ids.split(",") if part]
gpu_ids = [int(x) for x in ids if x.isdigit()]
names = []
if gpu_ids:
    proc = subprocess.run(["nvidia-smi", "-i", ",".join(str(g) for g in gpu_ids),
                           "--query-gpu=name", "--format=csv,noheader"],
                          text=True, capture_output=True, check=False)
    names = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                     text=True, capture_output=True, check=False).stdout.strip()
result = {
    "schema": "weave-gpu-gate/1",
    "status": env["R_STATUS"],
    "layer": env.get("R_LAYER", ""),
    "platform": env.get("R_PLATFORM", ""),
    "sha": sha,
    "gpu_id": gpu_ids[0] if gpu_ids else None,
    "gpu_ids": gpu_ids,
    "gpu_names": names,
    "cards": len(gpu_ids),
    "cos": number("R_COS"),
    "max_abs_err": number("R_ABS"),
    "v1_us": number("R_V1"),
    "v0_us": number("R_V0"),
    "ratio": number("R_RATIO"),
    "thresholds": {"min_cos": number("R_MIN_COS"), "max_abs_err": number("R_MAX_ABS"),
                   "max_ratio": number("R_MAX_RATIO")},
    "smoke": {"status": env.get("R_SMOKE_STATUS", "not_run"),
              "tests": int(env.get("R_SMOKE_TESTS", "0") or 0),
              "failed": int(env.get("R_SMOKE_FAILED", "0") or 0),
              "skipped": int(env.get("R_SMOKE_SKIPPED", "0") or 0),
              "log_tail": tail("R_SMOKE_LOG_FILE")},
    "ep2": {"status": env.get("R_EP2_STATUS", "not_run"), "log_tail": tail("R_EP2_LOG_FILE")},
    "real_test": {"status": env.get("R_REAL_STATUS", "no_real_test"),
                  "runner": env.get("R_REAL_RUNNER", ""),
                  "reason": env.get("R_REAL_REASON", "")},
    "compile": {"status": env.get("R_COMPILE_STATUS", "not_run"),
                "reason": env.get("R_COMPILE_REASON", "")},
    "note": env.get("R_NOTE", ""),
    "started_at": env.get("R_STARTED", ""),
    "finished_at": env.get("R_FINISHED", ""),
}
result["pass"] = result["status"] == "pass"
out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"[gpu_gate] wrote {out} status={result['status']} gpu_ids={gpu_ids}", file=sys.stderr)
PY
}

# --- helpers ---------------------------------------------------------------
parse_junit_counts() {  # $1=junit xml -> PASSED FAILED SKIPPED
  read -r PASSED FAILED SKIPPED < <(python3 - "$1" <<'PY'
import sys
import xml.etree.ElementTree as ET

tests = failures = skipped = 0
try:
    root = ET.parse(sys.argv[1]).getroot()
except Exception:
    root = None
if root is not None:
    suites = [root] if root.tag == "testsuite" else root.iter("testsuite")
    for suite in suites:
        tests += int(suite.get("tests", 0))
        failures += int(suite.get("failures", 0)) + int(suite.get("errors", 0))
        skipped += int(suite.get("skipped", 0))
print(tests, failures, skipped)
PY
)
}

run_smoke() {  # gpu1 tests on the leased cards
  log "smoke: pytest -m gpu1 tests/gpu"
  timeout 900 python3 -m pytest -m gpu1 tests/gpu -q -p no:cacheprovider \
    --no-header -rs --junitxml="$TMP/smoke.xml" >"$TMP/smoke.log" 2>&1
  local rc=$?
  parse_junit_counts "$TMP/smoke.xml"
  R_SMOKE_TESTS=$PASSED R_SMOKE_FAILED=$FAILED R_SMOKE_SKIPPED=$SKIPPED
  log "smoke rc=$rc tests=$PASSED failed=$FAILED skipped=$SKIPPED"
  if [ "$rc" -eq 5 ] || { [ "$PASSED" -eq 0 ] && [ "$FAILED" -eq 0 ]; }; then
    # An empty gpu1 selection is not a failure: the real runner below is the gate.
    R_SMOKE_STATUS=skipped
  elif [ "$rc" -ne 0 ] || [ "$FAILED" -ne 0 ]; then
    R_SMOKE_STATUS=fail
  elif [ $((PASSED - SKIPPED)) -gt 0 ]; then
    R_SMOKE_STATUS=pass
  else
    R_SMOKE_STATUS=skipped
  fi
}

run_ep2_smoke() {  # real two-card NCCL all-reduce across the leased pair
  log "ep2: two-rank NCCL all-reduce smoke"
  timeout 300 python3 - >"$TMP/ep2.log" 2>&1 <<'PY'
import os, socket, sys, tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]

def worker(rank, world, port, path):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=world, device_id=device)
    try:
        value = torch.full((4,), float(rank + 1), device=device, dtype=torch.float32)
        dist.all_reduce(value)
        got = world * (world + 1) / 2
        if not torch.allclose(value, torch.full_like(value, got)):
            raise SystemExit(f"rank {rank}: all_reduce gave {value.tolist()} expected {got}")
        peer = (rank + 1) % world
        dist.broadcast(value, src=peer)
        print(f"rank {rank} device {device} peer {peer} ok sum={got}")
    finally:
        dist.destroy_process_group()

port = free_port()
with tempfile.NamedTemporaryFile() as handle:
    mp.spawn(worker, args=(2, port, handle.name), nprocs=2, join=True)
PY
  local rc=$?
  log "ep2 rc=$rc"
  if [ "$rc" -eq 0 ]; then R_EP2_STATUS=pass; else R_EP2_STATUS=fail; fi
}

run_real_runner() {  # $1=runner path; contract: --out JSON with cos/max_abs_err/v1_us/v0_us/ratio
  local runner=$1 metrics="$TMP/metrics.json" rc
  log "real test: python3 $runner --out $metrics"
  timeout 1200 python3 "$runner" --out "$metrics" >>"$TMP/smoke.log" 2>&1
  rc=$?
  rc_runner=$rc
  R_REAL_RUNNER=$runner
  if [ ! -s "$metrics" ]; then
    R_REAL_STATUS=fail
    R_REAL_REASON="runner exited rc=$rc without metrics"
    return 1
  fi
  eval "$(python3 - "$metrics" <<'PY'
import json, shlex, sys
mapping = {"status": "R_RUNNER_STATUS", "note": "R_RUNNER_NOTE",
           "cos": "R_COS", "max_abs_err": "R_ABS", "v1_us": "R_V1",
           "v0_us": "R_V0", "ratio": "R_RATIO"}
data = json.load(open(sys.argv[1]))
for key, name in mapping.items():
    value = data.get(key)
    print(f"{name}={shlex.quote('' if value is None else str(value))}")
PY
)"
  if [ "${R_RUNNER_STATUS:-}" = "no_gpu_available" ]; then
    R_REAL_STATUS=no_gpu_available
    R_REAL_REASON="${R_RUNNER_NOTE:-runner reported no_gpu_available}"
    return 1
  fi
  if [ -z "$R_COS" ] || [ -z "$R_RATIO" ] || [ -z "$R_V1" ] || [ -z "$R_ABS" ]; then
    R_REAL_STATUS=fail
    R_REAL_REASON="runner JSON lacks cos/max_abs_err/v1_us/ratio"
    return 1
  fi
  R_REAL_STATUS=pass
  awk -v c="$R_COS" -v a="${R_ABS:-0}" -v r="$R_RATIO" \
      -v mc="$MIN_COS" -v ma="$MAX_ABS" -v mr="$MAX_RATIO" 'BEGIN {
    if (c + 0 < mc + 0) exit 1
    if (a + 0 > ma + 0) exit 2
    if (r + 0 > mr + 0) exit 3
    exit 0 }'
  rc=$?
  if [ "$rc" -ne 0 ]; then
    R_REAL_STATUS=fail
    R_REAL_REASON="threshold miss (cos=$R_COS abs=$R_ABS ratio=$R_RATIO code=$rc)"
    return 1
  fi
  if [ "$rc_runner" -ne 0 ]; then
    R_REAL_STATUS=fail
    R_REAL_REASON="runner rc=$rc_runner (internal gate failed)"
    return 1
  fi
  return 0
}

compile_only() {  # reserved platforms: build only, never launch
  case "$PLATFORM" in
    sm90) R_COMPILE_ENTRY=runtime.sm90:Sm90Launcher ;;
    gfx942) R_COMPILE_ENTRY=runtime.gfx942:Gfx942Launcher ;;
    *) R_COMPILE_STATUS=unavailable; R_COMPILE_REASON="no compile path for $PLATFORM"; return ;;
  esac
  local module=${R_COMPILE_ENTRY%%:*} class=${R_COMPILE_ENTRY##*:}
  timeout 600 python3 - "$module" "$class" "$PLATFORM" >"$TMP/compile.log" 2>&1 <<'PY'
import importlib, pathlib, sys, tempfile
from planner.plan import WeavePlan
module, klass, platform = sys.argv[1], sys.argv[2], sys.argv[3]
launcher = getattr(importlib.import_module(module), klass)(cache_dir=pathlib.Path(tempfile.mkdtemp()))
result = launcher.compile(WeavePlan(platform=platform, bm=64))
print(result)
raise SystemExit(0 if result.get("status") == "pass" else 1)
PY
  local rc=$?
  if [ "$rc" -eq 0 ]; then
    R_COMPILE_STATUS=pass
  else
    R_COMPILE_STATUS=fail
    R_COMPILE_REASON=$(tail -c 300 "$TMP/compile.log" | tr '\n' ' ')
  fi
}

# --- argument validation ---------------------------------------------------
case "$LAYER" in l2|l3) ;; *)
  R_NOTE="usage: gpu_gate.sh <l2|l3> <sm103|gfx942|sm90> [out.json]"
  write_result error; exit 2 ;;
esac
case "$PLATFORM" in sm103|gfx942|sm90) ;; *)
  R_NOTE="unknown platform $PLATFORM"
  write_result error; exit 2 ;;
esac
if [ "$PLATFORM" != sm103 ]; then
  compile_only
  R_REAL_STATUS=no_real_test
  R_REAL_REASON="reserved interface: compile-level only"
  write_result compile_only
  exit 0
fi

# --- GPU red line ----------------------------------------------------------
IDS=$(printf '%s' "${GPULOCK_GPUS:-}" | tr ',' ' ')
if [ -z "$IDS" ]; then
  R_NOTE="refusing to run outside a gpulock lease (GPULOCK_GPUS is unset)"
  write_result no_gpu_available
  exit 0
fi
for gid in $IDS; do
  case "$gid" in ''|*[!0-9]*)
    R_NOTE="cannot verify card policy for non-numeric device $gid"
    write_result error; exit 0 ;;
  esac
  case "$BANNED" in *" $gid "*)
    R_NOTE="refusing banned GPU $gid (0=in use, 3/5=bad cards)"
    write_result error; exit 0 ;;
  esac
done
COUNT=$(printf '%s\n' $IDS | wc -l)
WANT=1
[ "$LAYER" = l3 ] && WANT=2
if [ "$COUNT" -lt "$WANT" ]; then
  R_NOTE="layer $LAYER needs $WANT card(s), lease has $COUNT"
  write_result no_gpu_available
  exit 0
fi

# --- layer definitions -----------------------------------------------------
case "$LAYER $PLATFORM" in
  "l2 sm103")
    run_smoke
    for cand in tests/gpu/run_l2_sm103_onecard.py tests/gpu/run_l2_sm103_smoke.py; do
      if [ -f "$cand" ]; then run_real_runner "$cand" && REAL_OK=1 || REAL_OK=0; break; fi
    done
    ;;
  "l3 sm103")
    run_ep2_smoke
    run_smoke
    for cand in tests/gpu/run_l3_sm103_ep2_abba.py tests/gpu/run_l3_sm103_smoke.py; do
      if [ -f "$cand" ]; then run_real_runner "$cand" && REAL_OK=1 || REAL_OK=0; break; fi
    done
    ;;
esac

if [ -z "${REAL_OK:-}" ]; then
  R_REAL_STATUS=no_real_test
  R_REAL_REASON="no V0 comparison runner found (tests/gpu/run_l2_sm103_*.py or run_l3_sm103_*.py)"
fi
log "real_test=$R_REAL_STATUS smoke=$R_SMOKE_STATUS ep2=$R_EP2_STATUS"

# --- verdict ---------------------------------------------------------------
if [ "$R_SMOKE_STATUS" = fail ]; then
  R_STATUS=fail
  R_NOTE="gpu1 smoke failed on the leased card(s)"
elif [ "${R_EP2_STATUS:-not_run}" = fail ]; then
  R_STATUS=fail
  R_NOTE="EP2 cross-card smoke failed"
elif [ "$R_REAL_STATUS" = pass ]; then
  R_STATUS=pass
  R_NOTE="real V0 comparison met cos/abs/ratio thresholds"
elif [ "$R_REAL_STATUS" = no_gpu_available ]; then
  R_STATUS=no_gpu_available
  R_NOTE="${R_REAL_REASON:-no usable GPU inside lease}"
elif [ "$R_REAL_STATUS" = fail ]; then
  R_STATUS=fail
  R_NOTE="real V0 comparison did not meet thresholds"
else
  R_STATUS=no_real_test
  R_NOTE="smoke passed but no executable V0 comparison exists; this is not a pass"
fi
write_result "$R_STATUS"
exit 0