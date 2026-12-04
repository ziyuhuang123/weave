"""One-time cross-rank agreement on *whether* and *how* this buffer selects.

Every rank must take the same branch before any rank enters the feature
tracker's ``all_reduce``: a rank that skips selection while another one joins the
collective deadlocks the EP group.  The first non-capturing call for a
``(sym_buffer, mma_type)`` pair therefore exchanges a canonical plan string
covering the selection source, the hardware id, the lag and the full op-profile
content (base_env, variants, coefficients).  A mismatch raises on **every** rank
with the offending ranks named; it never silently downgrades one rank.

The result is cached per buffer, so steady-state selection pays nothing.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Optional


def plan_digest(profile: Optional[Any], hw_id: str, lag: int) -> str:
    """Canonical identity of everything that steers selection on this rank.

    Called once per loaded profile (the result is stored on ``_LoadedProfile``),
    never per step: serialising the whole profile is far too slow for that.
    """
    body = "no-profile" if profile is None else json.dumps(profile.to_dict(), sort_keys=True)
    return hashlib.sha256(f"{hw_id}|lag={int(lag)}|{body}".encode("utf-8")).hexdigest()[:32]


def agree(sym_buffer, mma_type: str, source: str, digest: str, cache: Dict[str, str],
          *, global_tokens: Optional[int] = None) -> None:
    """``global_tokens`` rides along in the same exchange, at no extra collective cost.

    Ranks that disagree on it scale the sampled features differently and can launch
    different variants of a collective kernel, so refuse instead of diverging.
    Only the first call per (buffer, mma_type) is exchanged, so this catches a
    systematically wrong hint, not one that starts correct and changes later.
    """
    hint = "" if global_tokens is None else f"global_tokens={int(global_tokens)}"
    plan = f"{source}|{digest}" + (f"|{hint}" if hint else "")
    key = str(mma_type)
    if cache.get(key) == plan:
        return
    group = sym_buffer.group
    world = int(group.size())
    if world > 1:
        import torch.distributed as dist
        gathered = [None] * world
        dist.all_gather_object(gathered, plan, group=group)
        bad = [f"rank{r}={p}" for r, p in enumerate(gathered) if p != plan]
        if bad:
            raise RuntimeError(
                f"Weave runtime selection differs across ranks for (buffer, mma_type={mma_type}): "
                f"local rank{int(group.rank())}={plan}; " + ", ".join(bad)
                + ". Every rank must start with the same WEAVE_* overrides, the same "
                  "WEAVE_COSTMODEL* settings and the same op-profile file, and pass the "
                  "same num_global_tokens (the global token count, not this rank's share).")
    cache[key] = plan
