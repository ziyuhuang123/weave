"""Host bridge tests with a fake agent-mail CLI; no GPU, no network, no credentials."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools" / "ci"))
import agentmail_gpu_bridge as bridge  # noqa: E402

FAKE_MAILBOX = r'''
import base64, json, os, re, sys, zlib
from pathlib import Path

args = sys.argv[1:]
root = Path(os.environ["FAKE_MAIL_ROOT"])
with (root / "calls.log").open("a") as handle:
    handle.write(json.dumps(args) + "\n")
if "--config" not in args:
    sys.exit("missing --config")
args = args[args.index("--config") + 2:]
action = args[0]

if action == "send":
    seq_file = root / "seq"
    seq = int(seq_file.read_text()) if seq_file.exists() else 0
    seq_file.write_text(str(seq + 1))
    if seq < int(os.environ.get("FAKE_SEND_FAIL", "0")):
        print("transient transport error", file=sys.stderr)
        sys.exit(9)
    tid = f"{seq:032x}"
    tasks = root / "tasks"
    tasks.mkdir(exist_ok=True)
    command = args[args.index("--command") + 1]
    (tasks / f"{tid}.b64").write_text(command)
    (tasks / f"{tid}.key").write_text(args[args.index("--idempotency-key") + 1])
    blob = re.search(r'base64\.b64decode\("([^"]+)"\)', command).group(1)
    (tasks / f"{tid}.sh").write_text(zlib.decompress(base64.b64decode(blob)).decode("latin-1"))
    print(tid)
elif action == "read":
    tid = args[args.index("--task") + 1]
    with (root / "reads.log").open("a") as handle:
        handle.write(tid + "\n")
    seq = int(tid, 16)
    table = json.loads(os.environ.get("FAKE_RESULTS", "{}"))
    body = table.get(str(seq), table.get("*", "no result"))
    print("task running\nGPU_CI_RESULT_BEGIN\n" + body + "\nGPU_CI_RESULT_END\nrc=0")
elif action == "log":
    print("fake full log " + args[args.index("--task") + 1])
else:
    sys.exit("unknown action " + action)
'''


def git(cwd, *args, check=True):
    proc = subprocess.run(["git", "-C", str(cwd), *args], text=True,
                          capture_output=True, check=False)
    if check and proc.returncode != 0:
        raise AssertionError(f"git {args} failed: {proc.stderr}")
    return proc.stdout


def commit(work, name, body="x"):
    (work / name).write_text(body)
    git(work, "add", ".")
    git(work, "commit", "-qm", name)
    return git(work, "rev-parse", "HEAD").strip()


def make_sandbox(tmp_path):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    work = tmp_path / "work"
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    git(work, "config", "user.email", "t@example.com")
    git(work, "config", "user.name", "tester")
    first = commit(work, "one")
    git(work, "push", "-q", str(remote), "HEAD:refs/heads/refactor/v1")
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    git(repo, "config", "user.email", "b@example.com")
    git(repo, "config", "user.name", "bridge")
    git(repo, "remote", "add", "origin", str(remote))
    (repo / "seed").write_text("seed")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "seed")
    mail = tmp_path / "mail"
    mail.mkdir()
    mailbox = tmp_path / "fake_mailbox.py"
    mailbox.write_text(FAKE_MAILBOX)
    config = tmp_path / "ossutilconfig"
    config.write_text("accessKeySecret = super-secret-oss-key\n")
    return SimpleNamespace(remote=remote, work=work, repo=repo, mail=mail,
                           mailbox=mailbox, config=config, first=first)


@pytest.fixture
def box(tmp_path, monkeypatch):
    sandbox = make_sandbox(tmp_path)
    monkeypatch.setenv("FAKE_MAIL_ROOT", str(sandbox.mail))
    monkeypatch.delenv("WEAVE_CI_STATUS_TOKEN", raising=False)
    return sandbox


def run(box, monkeypatch, results=None, extra=(), push=False, layers="l2"):
    monkeypatch.setenv("FAKE_RESULTS", json.dumps(results or {}))
    argv = ["--once", "--repo", str(box.repo), "--remote", str(box.remote),
            "--ref", "refs/heads/refactor/v1", "--mailbox", str(box.mailbox),
            "--config", str(box.config), "--device", "b300-mail-2",
            "--layers", layers, "--retry-delay", "0"]
    if not push:
        argv.append("--no-push")
    return bridge.main(argv + list(extra))


def sent_count(box):
    calls = [json.loads(line) for line in (box.mail / "calls.log").read_text().splitlines()]
    return sum(1 for call in calls if "send" in call)


def published(box, sha, layer="l2"):
    ref = f"refs/heads/ci-gpu-results:results/{sha}/{layer}-sm103.json"
    return json.loads(git(box.repo, "show", ref))


PASS_BODY = json.dumps({"schema": "weave-gpu-gate/1", "status": "pass", "pass": True,
                        "layer": "l2", "platform": "sm103", "gpu_ids": [1],
                        "gpu_names": ["NVIDIA L20D"], "cos": 0.99999, "max_abs_err": 1e-05,
                        "v1_us": 120.5, "v0_us": 118.0, "ratio": 1.021,
                        "smoke": {"status": "pass"}, "real_test": {"status": "pass"},
                        "finished_at": "2026-12-10T00:00:00Z"})


def test_new_sha_is_detected_and_published(box, monkeypatch):
    assert run(box, monkeypatch, {"*": PASS_BODY}) == 0
    result = published(box, box.first)
    assert result["status"] == "pass" and result["cos"] == pytest.approx(0.99999)
    state = json.loads((box.repo / ".weave_ci" / "state.json").read_text())
    assert box.first in state["seen"]
    assert state["done"][f"{box.first}/l2"]["status"] == "pass"
    readme = git(box.repo, "show", "refs/heads/ci-gpu-results:README.md")
    assert box.first[:12] in readme and "| pass |" in readme
    assert (box.repo / ".weave_ci" / f"{box.first}-l2.log").is_file()


def test_second_poll_dedupes(box, monkeypatch):
    run(box, monkeypatch, {"*": PASS_BODY})
    assert sent_count(box) == 1
    run(box, monkeypatch, {"*": PASS_BODY})
    assert sent_count(box) == 1


def test_new_commit_triggers_second_dispatch(box, monkeypatch):
    run(box, monkeypatch, {"*": PASS_BODY})
    second = commit(box.work, "two")
    git(box.work, "push", "-q", str(box.remote), "HEAD:refs/heads/refactor/v1")
    run(box, monkeypatch, {"*": PASS_BODY})
    assert sent_count(box) == 2
    assert published(box, second)["status"] == "pass"
    assert published(box, box.first)["status"] == "pass"


def test_result_parsing_skips_noise_and_keeps_last_block():
    text = ("starting\nGPU_CI_RESULT_BEGIN\n{\"status\":\"no_gpu_available\",\"gpu_ids\":[]}\n"
            "GPU_CI_RESULT_END\nretry\nGPU_CI_RESULT_BEGIN\n"
            "{\"status\":\"fail\",\"gpu_ids\":[2]}\nGPU_CI_RESULT_END\ndone")
    parsed = bridge.parse_result(text)
    assert parsed["status"] == "fail" and parsed["gpu_ids"] == [2]
    assert bridge.parse_result("no markers here") is None


def test_no_gpu_available_is_not_pass_and_requeues(box, monkeypatch):
    body = json.dumps({"status": "no_gpu_available", "pass": False, "gpu_ids": [],
                       "note": "gpulock_could_not_admit", "real_test": {"status": "no_real_test"}})
    extra = ["--max-attempts", "2"]
    run(box, monkeypatch, {"*": body}, extra=extra)
    result = published(box, box.first)
    assert result["status"] == "no_gpu_available"
    assert result["pass"] is False
    state = json.loads((box.repo / ".weave_ci" / "state.json").read_text())
    assert f"{box.first}/l2" not in state["done"]
    assert state["attempts"][f"{box.first}/l2"] == 1
    run(box, monkeypatch, {"*": body}, extra=extra)
    assert sent_count(box) == 2
    state = json.loads((box.repo / ".weave_ci" / "state.json").read_text())
    assert state["done"][f"{box.first}/l2"]["status"] == "no_gpu_available"


def test_no_real_test_is_not_pass(box, monkeypatch):
    body = json.dumps({"status": "no_real_test", "pass": False, "gpu_ids": [1],
                       "smoke": {"status": "pass"},
                       "real_test": {"status": "no_real_test", "reason": "no runner"}})
    run(box, monkeypatch, {"*": body})
    result = published(box, box.first)
    assert result["status"] == "no_real_test" and result["pass"] is False


def test_claimed_pass_without_real_test_is_downgraded():
    claimed = {"status": "pass", "pass": True, "gpu_ids": [1],
               "real_test": {"status": "no_real_test"}}
    assert bridge.normalize_result(claimed)["status"] == "no_real_test"
    banned = {"status": "pass", "pass": True, "gpu_ids": [0, 3, 5],
              "real_test": {"status": "pass"}}
    assert bridge.normalize_result(banned)["status"] == "error"


def test_packed_command_is_small_and_round_trips():
    script = bridge.Bridge.remote_script(
        SimpleNamespace(remote="https://github.com/ziyuhuang123/weave"),
        "a" * 40, "l2", 1)
    packed = bridge.pack_command(script)
    assert len(packed) < 30000
    assert packed.startswith("python3 -c 'import base64,zlib")
    import base64
    import re
    import zlib
    blob = re.search(r'base64\.b64decode\("([^"]+)"\)', packed).group(1)
    assert zlib.decompress(base64.b64decode(blob)).decode() == script


def test_remote_script_uses_gpulock_allowlist(box, monkeypatch):
    run(box, monkeypatch, {"*": PASS_BODY})
    task = next((box.mail / "tasks").glob("*.sh"))
    script = task.read_text()
    assert "/root/bin/gpulock_run.sh" in script
    assert "-n \"$CARDS\" -g \"$ALLOW\"" in script
    assert "ALLOW='1 2 4 6 7'" in script
    assert "-t 1100" in script and "timeout 1200" in script
    assert "GPU_CI_RESULT_BEGIN" in script and "GPU_CI_RESULT_END" in script
    assert "/root/weave_ci/$SHA" in script
    assert "bad_gpus.conf" not in script and "nvidia-smi -r" not in script
    key = next((box.mail / "tasks").glob("*.key")).read_text()
    assert key == f"gpu-ci-{box.first}-l2"


def test_no_credentials_are_logged_or_published(box, monkeypatch, capsys):
    sentinel = "ghp_SENTINEL0123456789"
    monkeypatch.setenv("WEAVE_CI_STATUS_TOKEN", sentinel)

    def denied(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr("urllib.request.urlopen", denied)
    run(box, monkeypatch, {"*": PASS_BODY})
    texts = [capsys.readouterr().out, capsys.readouterr().err]
    for path in (box.repo / ".weave_ci").rglob("*"):
        if path.is_file():
            texts.append(path.read_text(errors="replace"))
    texts.append(git(box.repo, "show", "refs/heads/ci-gpu-results:README.md"))
    texts.append(git(box.repo, "show",
                     f"refs/heads/ci-gpu-results:results/{box.first}/l2-sm103.json"))
    joined = "\n".join(texts)
    assert sentinel not in joined
    assert "super-secret-oss-key" not in joined


def test_transient_send_failure_retries_once(box, monkeypatch):
    monkeypatch.setenv("FAKE_SEND_FAIL", "1")
    run(box, monkeypatch, {"*": PASS_BODY})
    assert sent_count(box) == 2
    assert published(box, box.first)["status"] == "pass"


def test_missing_result_block_is_an_error(box, monkeypatch):
    run(box, monkeypatch, {"*": "totally not json"})
    result = published(box, box.first)
    assert result["status"] == "error" and result["pass"] is False


def test_push_updates_origin_branch(box, monkeypatch):
    run(box, monkeypatch, {"*": PASS_BODY}, push=True)
    remote_refs = git(box.remote, "for-each-ref", "refs/heads/ci-gpu-results")
    assert "ci-gpu-results" in remote_refs
    shown = git(box.remote, "show",
                f"refs/heads/ci-gpu-results:results/{box.first}/l2-sm103.json")
    assert json.loads(shown)["status"] == "pass"