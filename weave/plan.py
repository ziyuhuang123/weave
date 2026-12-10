"""The one and only WeavePlan contract and 7-knob environment parser."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from typing import Mapping

PUBLIC_KNOBS = (
    "WEAVE_DEDUP_MODE",
    "WEAVE_REG_PULL_BYTES",
    "WEAVE_WARP_SPLIT",
    "WEAVE_COMM_SMS",
    "WEAVE_V_HEAD",
    "WEAVE_SCATTER_OWNER",
    "WEAVE_DEBUG_OVERRIDE",
)
WARP_SPLITS = ("auto", "4d4n8e", "8d4n8e", "0-8", "4-4", "8-0")
SCATTER_OWNERS = ("auto", "epilogue_only", "comm_only")
WARP_SPLIT_CODES = {name: i for i, name in enumerate(WARP_SPLITS)}
SCATTER_OWNER_CODES = {name: i for i, name in enumerate(SCATTER_OWNERS)}


@dataclass(frozen=True)
class WeavePlan:
    dedup_mode: int = 0
    reg_pull_bytes: int = 2048
    warp_split: str = "auto"
    comm_sms: int = 0
    v_head: int = 0
    scatter_owner: str = "auto"
    debug_override: str = ""
    source: str = "hwmodel"

    def evolve(self, **changes: object) -> "WeavePlan":
        return replace(self, **changes)


def _bad(name: str, raw: str, expected: str) -> ValueError:
    return ValueError(f"invalid {name}={raw!r}: expected {expected}")


def _parse_int(name: str, raw: str, allowed: tuple[int, ...] | None, lo: int, hi: int) -> int:
    try:
        value = int(raw, 10)
    except ValueError:
        raise _bad(name, raw, f"an integer in [{lo}, {hi}]") from None
    if allowed is not None and value not in allowed:
        raise _bad(name, raw, "|".join(str(x) for x in allowed))
    if not lo <= value <= hi:
        raise _bad(name, raw, f"an integer in [{lo}, {hi}]")
    return value


def _parse_debug(raw: str) -> str:
    if not raw.strip():
        return ""
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise _bad("WEAVE_DEBUG_OVERRIDE", raw, f"a JSON object ({exc.msg})") from None
    if not isinstance(value, dict):
        raise _bad("WEAVE_DEBUG_OVERRIDE", raw, "a JSON object")
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def parse_plan_from_env(environ: Mapping[str, str] | None = None) -> WeavePlan:
    """Parse the only 7 public knobs. Absence of every knob means source='hwmodel'."""
    env = os.environ if environ is None else environ
    unknown = sorted(k for k in env if k.startswith("WEAVE_") and k not in PUBLIC_KNOBS)
    if unknown:
        raise ValueError(f"unregistered WEAVE_* environment variable(s): {', '.join(unknown)}")
    used = [k for k in PUBLIC_KNOBS if k in env]
    dedup = _parse_int("WEAVE_DEDUP_MODE", env.get("WEAVE_DEDUP_MODE", "0"), (0, 1), 0, 1)
    reg = _parse_int("WEAVE_REG_PULL_BYTES", env.get("WEAVE_REG_PULL_BYTES", "2048"),
                     (1024, 2048, 4096), 1024, 4096)
    warp = env.get("WEAVE_WARP_SPLIT", "auto")
    if warp not in WARP_SPLITS:
        raise _bad("WEAVE_WARP_SPLIT", warp, "|".join(WARP_SPLITS))
    comm = _parse_int("WEAVE_COMM_SMS", env.get("WEAVE_COMM_SMS", "0"), None, 0, 148)
    v_head = _parse_int("WEAVE_V_HEAD", env.get("WEAVE_V_HEAD", "0"), None, 0, 64)
    owner = env.get("WEAVE_SCATTER_OWNER", "auto")
    if owner not in SCATTER_OWNERS:
        raise _bad("WEAVE_SCATTER_OWNER", owner, "|".join(SCATTER_OWNERS))
    return WeavePlan(
        dedup_mode=dedup,
        reg_pull_bytes=reg,
        warp_split=warp,
        comm_sms=comm,
        v_head=v_head,
        scatter_owner=owner,
        debug_override=_parse_debug(env.get("WEAVE_DEBUG_OVERRIDE", "")),
        source="env" if used else "hwmodel",
    )