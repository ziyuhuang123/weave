#!/usr/bin/env python3
"""Host-side GPU CI bridge: poll refactor/v1, run the gate on b300-mail-2, publish results.

Runs on the Windows host with plain Python 3 (stdlib only).  Credentials are never
read here: the agent-mail CLI gets the ossutil config path and git uses its own
credential helper.  One task is in flight at a time; every action is logged.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

REPO_URL = "https://github.com/ziyuhuang123/weave"
REF = "refs/heads/refactor/v1"
DEVICE = "b300-mail-2"
MAILBOX = r"C:\Users\HP\work\agent_mail\mailbox\oss_mailbox.py"
CONFIG = r"C:\Users\HP\work\agent_mail\mailbox\config\ossutilconfig"
FORBIDDEN = (0, 3, 5)
ALLOWED_CARDS = " ".join(str(i) for i in range(8) if i not in FORBIDDEN)
LAYER_CARDS = {"l2": 1, "l3": 2}
BEGIN, END = "GPU_CI_RESULT_BEGIN", "GPU_CI_RESULT_END"
MAX_COMMAND = 30000
STATUS_STATE = {"pass": "success", "fail": "failure", "error": "error", "timeout": "error"}
CREDENTIALS = re.compile(r"(//)[^/@\s]+@")
SECRET_KV = re.compile(r"(?i)(token|secret|password)=[^&\s]+")


def sanitize(text: str) -> str:
    """Strip anything that looks like a URL credential or a token before logging."""
    return SECRET_KV.sub(r"\1=***", CREDENTIALS.sub(r"\1***@", text))


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def pack_command(script: str) -> str:
    """Pack a long remote bash script under the Windows 32KB command-line limit."""
    blob = base64.b64encode(zlib.compress(script.encode("utf-8"), 9)).decode("ascii")
    packed = (
        "python3 -c 'import base64,subprocess,sys,zlib;"
        f's=zlib.decompress(base64.b64decode("{blob}")).decode();'
        "sys.exit(subprocess.run([\"bash\",\"-s\"],input=s,text=True).returncode)'"
    )
    if len(packed) >= MAX_COMMAND:
        raise ValueError(f"packed command is {len(packed)} bytes, limit {MAX_COMMAND}")
    return packed


def parse_result(text: str) -> dict | None:
    """Pull the last gate JSON block out of a mailbox read/log transcript."""
    results = []
    pos = 0
    while True:
        start = text.find(BEGIN, pos)
        if start < 0:
            break
        end = text.find(END, start)
        if end < 0:
            break
        try:
            block = json.loads(text[start + len(BEGIN):end].strip())
        except json.JSONDecodeError:
            block = None
        if isinstance(block, dict):
            results.append(block)
        pos = end + len(END)
    return results[-1] if results else None


def normalize_result(result: dict) -> dict:
    """Fail closed: enforce the GPU red line and the shape of a real pass."""
    out = dict(result)
    status = str(out.get("status", "error"))
    ids = out.get("gpu_ids") or []
    numeric = [int(x) for x in ids if isinstance(x, (int, str)) and str(x).isdigit()]
    if any(card in FORBIDDEN for card in numeric):
        status = "error"
        out["note"] = f"banned gpu in result: {numeric}"
    if status == "pass":
        real = out.get("real_test") or {}
        if out.get("pass") is not True or real.get("status") != "pass":
            status = "no_real_test"
            out["note"] = "bridge refused pass without a real V0 comparison"
    if status not in {"pass", "fail", "no_real_test", "no_gpu_available", "compile_only",
                      "error", "timeout"}:
        status = "error"
    out["status"] = status
    out["pass"] = status == "pass"
    return out


class Bridge:
    def __init__(self, args):
        self.repo = Path(args.repo).resolve()
        self.ci = self.repo / ".weave_ci"
        self.ci.mkdir(parents=True, exist_ok=True)
        self.state_path = Path(args.state) if args.state else self.ci / "state.json"
        self.state_path = self.state_path if self.state_path.is_absolute() else self.repo / self.state_path
        self.log_path = Path(args.log) if args.log else self.ci / "bridge.log"
        self.log_path = self.log_path if self.log_path.is_absolute() else self.repo / self.log_path
        self.mailbox = args.mailbox
        self.config = args.config
        self.device = args.device
        self.remote = args.remote
        self.ref = args.ref
        self.layers = {name: LAYER_CARDS[name] for name in args.layers.split(",") if name}
        self.max_attempts = args.max_attempts
        self.push = not args.no_push
        self.retry_delay = args.retry_delay

    # -- plumbing -----------------------------------------------------------
    def log(self, message: str) -> None:
        line = f"{utcnow()} {sanitize(message)}"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        print(line, flush=True)

    def git(self, *args, input=None, env=None):
        return subprocess.run(["git", "-C", str(self.repo), *args], text=True,
                              capture_output=True, input=input, env=env)

    def load_state(self) -> dict:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"seen": {}, "done": {}, "attempts": {}}
        state.setdefault("seen", {})
        state.setdefault("done", {})
        state.setdefault("attempts", {})
        return state

    def save_state(self, state: dict) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.state_path)

    def remote_head(self) -> str | None:
        proc = subprocess.run(["git", "ls-remote", self.remote, self.ref],
                              text=True, capture_output=True, timeout=120)
        if proc.returncode != 0:
            self.log(f"ls-remote failed rc={proc.returncode}: {proc.stderr[-200:]}")
            return None
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) == 2 and re.fullmatch(r"[0-9a-f]{40}", parts[0]):
                return parts[0]
        self.log("ls-remote returned no ref")
        return None

    # -- agent-mail ---------------------------------------------------------
    def mailbox_call(self, *args, timeout=180) -> str:
        command = [sys.executable, str(self.mailbox), "--config", str(self.config), *args]
        proc = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"mailbox {args[0]} rc={proc.returncode}: {proc.stderr[-300:]}")
        return proc.stdout

    def remote_script(self, sha: str, layer: str, cards: int) -> str:
        """The exact shell the GPU box runs; gpulock is the only way to a card."""
        out = f"/tmp/gpu_ci_{sha}_{layer}.json"
        template = r"""set -u
SHA=@SHA@
LAYER=@LAYER@
CARDS=@CARDS@
OUT=@OUT@
URL=@URL@
ALLOW='@ALLOW@'
emit() { printf 'GPU_CI_RESULT_BEGIN\n%s\nGPU_CI_RESULT_END\n' "$1"; }
fail() { emit "{\"schema\":\"weave-gpu-gate/1\",\"status\":\"$1\",\"layer\":\"$LAYER\",\"platform\":\"sm103\",\"sha\":\"$SHA\",\"gpu_ids\":[],\"note\":\"$2\"}"; }
REPO=/root/weave_ci/$SHA
mkdir -p /root/weave_ci
if [ ! -d "$REPO/.git" ]; then git init -q "$REPO" && git -C "$REPO" remote add origin "$URL"; fi
git -C "$REPO" fetch -q --depth 1 origin "$SHA" 2>/dev/null || git -C "$REPO" fetch -q origin refs/heads/refactor/v1 || { fail error fetch_failed; exit 0; }
git -C "$REPO" checkout -q -f "$SHA" 2>/dev/null || git -C "$REPO" checkout -q -f FETCH_HEAD || { fail error checkout_failed; exit 0; }
HEAD_SHA=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || true)
[ "$HEAD_SHA" = "$SHA" ] || { fail error sha_mismatch; exit 0; }
cd "$REPO" || { fail error repo_missing; exit 0; }
[ -f tools/ci/gpu_gate.sh ] || { fail error gate_script_absent; exit 0; }
LOCK=/root/bin/gpulock_run.sh
[ -x "$LOCK" ] || { fail no_gpu_available gpulock_missing; exit 0; }
grep -q -- '-n K' "$LOCK" && grep -q -- '-g' "$LOCK" && grep -q -- '-t' "$LOCK" || { fail no_gpu_available gpulock_interface_changed; exit 0; }
rm -f "$OUT"
timeout 1200 "$LOCK" -n "$CARDS" -g "$ALLOW" -t 1100 -- bash tools/ci/gpu_gate.sh "$LAYER" sm103 "$OUT"
RC=$?
case "$RC" in
  2) [ -s "$OUT" ] || fail no_gpu_available gpulock_could_not_admit ;;
  124) [ -s "$OUT" ] || fail timeout gpulock_20min_hold ;;
  0) : ;;
  *) [ -s "$OUT" ] || fail error "gpulock_rc_$RC" ;;
esac
if [ -s "$OUT" ]; then emit "$(cat "$OUT")"; fi
"""
        replacements = {"@SHA@": sha, "@LAYER@": layer, "@CARDS@": str(cards),
                        "@OUT@": out, "@URL@": self.remote, "@ALLOW@": ALLOWED_CARDS}
        for placeholder, value in replacements.items():
            template = template.replace(placeholder, value)
        return template

    def dispatch(self, sha: str, layer: str, cards: int) -> dict:
        script = self.remote_script(sha, layer, cards)
        command = pack_command(script)
        key = f"gpu-ci-{sha}-{layer}"
        self.log(f"dispatch {key} device={self.device} cards={cards} bytes={len(command)}")
        task = self.mailbox_call("send", "--device", self.device, "--cwd", "/tmp",
                                 "--command", command, "--idempotency-key", key).strip()
        found = re.search(r"\b[0-9a-f]{32}\b", task)
        if not found:
            raise RuntimeError(f"send returned no task id: {task[-200:]}")
        task_id = found.group(0)
        self.log(f"task {task_id} sent, following")
        transcript = self.mailbox_call("read", "--device", self.device, "--task", task_id,
                                       "--follow", timeout=1500)
        full_log = self.mailbox_call("log", "--device", self.device, "--task", task_id, "--full")
        (self.ci / f"{sha}-{layer}.log").write_text(full_log, encoding="utf-8")
        result = parse_result(full_log) or parse_result(transcript)
        if result is None:
            return {"schema": "weave-gpu-gate/1", "status": "error", "layer": layer,
                    "platform": "sm103", "sha": sha, "gpu_ids": [],
                    "note": "no GPU_CI_RESULT block in mailbox transcript"}
        return normalize_result(result)

    def dispatch_with_retry(self, sha: str, layer: str, cards: int) -> dict:
        last = None
        for attempt in (1, 2):  # transient agent-mail failures retry once
            try:
                return self.dispatch(sha, layer, cards)
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                last = exc
                self.log(f"dispatch attempt {attempt} failed: {exc}")
                if attempt == 1:
                    time.sleep(self.retry_delay)
        return {"schema": "weave-gpu-gate/1", "status": "error", "layer": layer,
                "platform": "sm103", "sha": sha, "gpu_ids": [],
                "note": f"dispatch failed twice: {last}"}

    # -- results branch -----------------------------------------------------
    def read_branch(self, ref: str) -> dict[str, str]:
        entries = {}
        listing = self.git("ls-tree", "-r", "--name-only", ref)
        if listing.returncode != 0:
            return entries
        for path in listing.stdout.splitlines():
            if path.startswith("results/") and path.endswith(".json"):
                blob = self.git("cat-file", "blob", f"{ref}:{path}")
                if blob.returncode == 0:
                    entries[path] = blob.stdout
        return entries

    def publish(self, sha: str, layer: str, platform: str, result: dict) -> None:
        ref = "refs/heads/ci-gpu-results"
        exists = self.git("rev-parse", "--verify", ref).returncode == 0
        entries = self.read_branch(ref) if exists else {}
        entries[f"results/{sha}/{layer}-{platform}.json"] = (
            json.dumps(result, indent=2, sort_keys=True) + "\n")
        entries["README.md"] = render_readme(entries)
        index = self.ci / "index.tmp"
        if index.exists():
            index.unlink()
        env = dict(os.environ, GIT_INDEX_FILE=str(index))
        self.git("read-tree", "--empty", env=env)
        for path, content in sorted(entries.items()):
            blob = self.git("hash-object", "-w", "--stdin", input=content)
            if blob.returncode != 0:
                raise RuntimeError(f"hash-object failed for {path}: {blob.stderr[-200:]}")
            add = self.git("update-index", "--add", "--cacheinfo", "100644",
                           blob.stdout.strip(), path, env=env)
            if add.returncode != 0:
                raise RuntimeError(f"update-index failed for {path}: {add.stderr[-200:]}")
        tree = self.git("write-tree", env=env).stdout.strip()
        parent = ["-p", ref] if exists else []
        message = f"gpu-ci: {sha} {layer}-{platform} {result.get('status')}"
        commit = self.git("-c", "user.name=weave-gpu-ci", "-c", "user.email=weave-gpu-ci@localhost",
                          "commit-tree", tree, *parent, "-m", message)
        if commit.returncode != 0:
            raise RuntimeError(f"commit-tree failed: {commit.stderr[-200:]}")
        self.git("update-ref", ref, commit.stdout.strip())
        self.log(f"results branch updated: results/{sha}/{layer}-{platform}.json")
        if self.push:
            pushed = self.git("push", "-q", "origin", f"{ref}:{ref}")
            if pushed.returncode != 0:
                self.log(f"push failed rc={pushed.returncode}: {pushed.stderr[-300:]}")
            else:
                self.log("pushed ci-gpu-results")

    def commit_status(self, sha: str, layer: str, platform: str, result: dict) -> None:
        token = os.environ.get("WEAVE_CI_STATUS_TOKEN")
        if not token:
            return
        status = result.get("status")
        state = STATUS_STATE.get(status, "pending")
        description = f"{status}: cos={result.get('cos')} ratio={result.get('ratio')}"
        body = json.dumps({"state": state, "context": f"gpu/{layer}-{platform}",
                           "description": description[:140]}).encode("utf-8")
        request = urllib.request.Request(
            f"https://api.github.com/repos/ziyuhuang123/weave/statuses/{sha}", data=body,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                     "Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                self.log(f"commit status {layer}-{platform} {state} http={response.status}")
        except Exception as exc:  # never echo the response body or the token
            self.log(f"commit status failed: {type(exc).__name__}")

    # -- loop ---------------------------------------------------------------
    def run_once(self) -> int:
        sha = self.remote_head()
        if not sha:
            return 1
        state = self.load_state()
        state["seen"].setdefault(sha, utcnow())
        for layer, cards in self.layers.items():
            key = f"{sha}/{layer}"
            if key in state["done"]:
                continue
            result = normalize_result(self.dispatch_with_retry(sha, layer, cards))
            result.setdefault("sha", sha)
            self.log(f"{key} status={result.get('status')} gpu_ids={result.get('gpu_ids')}")
            self.publish(sha, layer, "sm103", result)
            self.commit_status(sha, layer, "sm103", result)
            attempts = state["attempts"].get(key, 0) + 1
            state["attempts"][key] = attempts
            if result.get("status") == "no_gpu_available" and attempts < self.max_attempts:
                self.log(f"{key} no card yet (attempt {attempts}/{self.max_attempts}); requeue next poll")
            else:
                state["done"][key] = {"status": result.get("status"), "at": utcnow()}
            self.save_state(state)
        self.save_state(state)
        return 0


def render_readme(entries: dict[str, str]) -> str:
    rows = []
    for path, text in sorted(entries.items()):
        if not path.startswith("results/") or not text.strip():
            continue
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            continue
        rows.append(data)
    rows.sort(key=lambda d: (d.get("finished_at") or "", d.get("sha") or ""), reverse=True)

    def cell(value, spec="{}"):
        return "-" if value is None else spec.format(value)

    lines = ["# GPU CI results", "",
             "Written by `tools/ci/agentmail_gpu_bridge.py`; one row per (commit, layer).", "",
             "| sha | layer | platform | status | cos | v1_us | v0_us | ratio | cards | finished |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        sha = str(row.get("sha") or "")[:12]
        cards = ",".join(str(c) for c in (row.get("gpu_ids") or [])) or "-"
        lines.append("| " + " | ".join([
            sha, str(row.get("layer", "")), str(row.get("platform", "")),
            str(row.get("status", "")), cell(row.get("cos"), "{:.5f}"),
            cell(row.get("v1_us"), "{:.2f}"), cell(row.get("v0_us"), "{:.2f}"),
            cell(row.get("ratio"), "{:.3f}"), cards, str(row.get("finished_at", ""))]) + " |")
    lines += ["", "`no_real_test` and `no_gpu_available` are **not** passes.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--once", action="store_true", help="single poll, then exit")
    parser.add_argument("--interval", type=int, default=120)
    parser.add_argument("--repo", default=".")
    parser.add_argument("--state", default=None)
    parser.add_argument("--log", default=None)
    parser.add_argument("--mailbox", default=MAILBOX)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--remote", default=REPO_URL)
    parser.add_argument("--ref", default=REF)
    parser.add_argument("--layers", default="l2,l3")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=15.0)
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args(argv)
    bridge = Bridge(args)
    bridge.log(f"bridge start device={bridge.device} layers={sorted(bridge.layers)} "
               f"remote={bridge.remote} ref={bridge.ref} push={bridge.push}")
    while True:
        bridge.run_once()
        if args.once:
            return 0
        time.sleep(max(5, args.interval))


if __name__ == "__main__":
    sys.exit(main())