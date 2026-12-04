"""Periodic batched selection engine unified with the flat-table C++ selector.

Design:
  * Samples the routing once every ``RECOMPUTE_N`` sampled steps. Only steps above the
    decode threshold count, so decode steps in between neither consume the sampling
    slot nor discard a sample that has not been used yet.
  * A sample stays in use until the next one. Every step is evaluated for its own
    global token count: the sampled per-expert rows are scaled to it and the result is
    cached per token bin, so repeated step sizes cost one dictionary lookup. Between
    samples there is zero feature extraction, zero collective and zero D2H copy.
  * On extract/recompute steps (default ``lag >= 1``):
      - When called via ``weave_mega_moe`` (``defer_sample=True``), ``select()``
        performs zero pre-kernel GPU ops; ``record_sample()`` runs
        ``extract_routing_vec`` right after MegaMoE (race-free on ``topk_idx``),
        and after the last site of a steady-state extract step offloads the ONE
        batched ``all_reduce`` + non-blocking D2H copy for ALL sites onto a
        dedicated CUDA side stream (zero main-stream critical-path bubble).
      - When called directly without ``record_sample`` (``defer_sample=False``),
        extracts synchronously during ``select()`` and batches the single
        ``all_reduce`` + async D2H on the first site of the recompute step.
  * Evaluation runs directly through the single compact ``CoeffTable`` C++
    selector (``costmodel.select_table_vec`` -> ``_C.select_variant_from_vec``
    when compiled, or the bit-identical flat-table Python fallback), with zero
    per-step ``env`` / CTA-0 path resolution.
  * ``lag == 0`` (``WEAVE_COSTMODEL_LAG=0`` / ``WEAVE_COSTMODEL_SYNC=1``) extracts and
    all-reduces synchronously **once per call site** (``flush_slice``), so every rank
    must register the same set of sites on a buffer or the collective counts diverge
    and NCCL hangs. The batched ``lag >= 1`` path flushes once per step and tolerates
    rank-local site differences.
  * Decode (globally consistent ``num_global_tokens <= DECODE_GLOBAL_TOKENS``)
    uses a cached deterministic fixed config with zero extraction, zero
    collective, and zero pipeline allocation.
  * On SM100 dynamic-``BLOCK_M`` profiles (no explicit ``env == {}`` default
    variant), applies the fit-error regret guard against the host heuristic's
    ``BLOCK_M`` so within-error predictions do not override compiled defaults.
"""
from __future__ import annotations

import math
import warnings
import weakref
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from . import costmodel
from .features import BatchedFeaturePipeline

RECOMPUTE_N = 16
# Steps to wait after an extract before reading its host copy. The read blocks until the GPU
# reaches the extract point, so reading at lag 1 drains the whole launch queue and leaves the
# GPU starved while the CPU rebuilds run-ahead; a few steps of lag leave work queued instead.
CONSUME_LAG = 4
DECODE_GLOBAL_TOKENS = 128
NOISE_MARGIN = 0.01
_BUCKET_EDGES = (8.5, 16.5, 32.5, 64.5, 96.5)
_NVFP4_DEFAULT_BM = (16, 32, 64, 96, 128, 192)
_UNSET = object()
_CPP_BLOCK_M_WARNED = False
_HINT_WARNED = False
_MISSING_HINT_WARNING = (
    "weave_mega_moe is running multi-rank cost-model selection without num_global_tokens, "
    "and this rank's token count changed by more than 20% since the routing sample was taken. "
    "Selection keeps the sample's token count until the next extract, so it can lag up to "
    f"{RECOMPUTE_N} steps. Pass num_global_tokens (the globally consistent token count across "
    "ranks) to rescale the sample every step, or tokens_uniform=True when every rank provably "
    "has the same local token count. The local count is never substituted for the global one: "
    "that would make ranks select different variants.")

# (config, source, variant, predicted_us, features_age, sample_step); config None -> compiled_default.
Result = Tuple[Any, str, Optional[str], Optional[float], Optional[int], Optional[int]]
_V2_LAUNCH_CFG: Optional[Any] = None
_CPP_BM_CACHE: Dict[Tuple[Any, ...], int] = {}


def _token_bucket(global_tokens: float, num_experts: int, num_topk: int) -> int:
    expected = float(global_tokens) * num_topk / max(1, num_experts)
    for i, edge in enumerate(_BUCKET_EDGES):
        if expected <= edge:
            return i
    return len(_BUCKET_EDGES)


def _cpp_default_block_m(mma: str, kb: str, E: int, K: int, W: int,
                         global_tokens: float, cap: int) -> Optional[int]:
    """Ask the host heuristic for its own BLOCK_M instead of mirroring it in Python.

    Used for the v2 inference base, whose ladder differs from the v1 one mirrored in
    ``_host_default_guard``. ``_C.get_block_m_for_mega_moe`` dispatches on
    ``WEAVE_KERNEL_BASE``, so this is the same code path the launch will take.
    Returns None when the extension is unavailable (CPU-only runs).
    """
    global _V2_LAUNCH_CFG
    if kb != "v2" or cap <= 0:
        return None
    try:
        from .. import _C
        from .config import WeaveConfig, to_cpp_config
        from .precision import SYMM_BUFFER_MMA_TYPES
        fn = getattr(_C, "get_block_m_for_mega_moe", None)
        if fn is None:
            return None
        nt = max(0, int(global_tokens) // max(1, W))
        ck = (id(fn), mma, kb, E, K, W, nt, cap)
        hit = _CPP_BM_CACHE.get(ck)
        if hit is not None:
            return hit
        if _V2_LAUNCH_CFG is None:
            _V2_LAUNCH_CFG = WeaveConfig.from_env({"WEAVE_KERNEL_BASE": "v2"}, allow_extra=True)
        cpp_cfg = to_cpp_config(_V2_LAUNCH_CFG)
        if cpp_cfg is None:
            return None
        # The binding takes the C++ mma spelling ("bf16xbf16"), not the public one ("bf16").
        val = int(fn(W, E, cap, nt, K, SYMM_BUFFER_MMA_TYPES.get(mma, mma), cpp_cfg))
        if len(_CPP_BM_CACHE) < 4096:
            _CPP_BM_CACHE[ck] = val
        return val
    except (ImportError, AttributeError):
        return None
    except Exception as exc:
        global _CPP_BLOCK_M_WARNED
        if not _CPP_BLOCK_M_WARNED:
            _CPP_BLOCK_M_WARNED = True
            warnings.warn(
                f"Weave could not query the v2 host BLOCK_M heuristic ({type(exc).__name__}: {exc}); "
                "the regret guard falls back to the v1 ladder, which can pick a different BLOCK_M. "
                "Rebuild the CUDA extension if this persists.", RuntimeWarning, stacklevel=2)
        return None


def _host_default_guard(loaded, global_tokens: float, E: int, K: int, W: int,
                        cap: int = 0) -> Tuple[Optional[int], Optional[float]]:
    """Return ``(default_block_m, min_gain)`` regret-guard target for SM100 dynamic-BM profiles.

    * Hopper (``h_split``) and CDNA3 (``auto``) include an explicit compiled-default variant
      (``default_idx >= 0``) directly in the profile -> ``(None, None)``.
    * SM100 ``fp4xfp4`` uses the full summed fit-rms error-clearing guard (``min_gain=None``),
      preventing out-of-distribution tail-block mis-selections while keeping 6/6 paper PASS.
    * SM100 ``fp8xfp4`` / ``bf16`` use a 1% noise-floor guard (``min_gain=0.01``) over the
      exact ``mega_moe.hpp`` host heuristic ``BLOCK_M``, avoiding no-op overrides while
      preserving genuine extended-knob speedups (measured on ``results/costmodel/``: 13/14 PASS
      vs 9/14 PASS with full rms_sum).
    """
    if loaded.coeff_table.default_idx >= 0:
        return None, None
    mma = str(loaded.profile.model.get("mma_type", "")).strip().lower()
    expected = float(global_tokens) * K / max(1, E)
    if mma == "fp4xfp4":
        return _NVFP4_DEFAULT_BM[_token_bucket(global_tokens, E, K)], None
    if mma in ("fp8xfp4", "bf16", "bf16xbf16"):
        kb = str(loaded.profile.model.get("kernel_base", "v1"))
        queried = _cpp_default_block_m(mma, kb, E, K, W, global_tokens, cap)
        if queried is not None:
            return queried, NOISE_MARGIN
        # Mirror csrc/jit_kernels/heuristics/mega_moe.hpp:150-211 (d3_opt == false).
        # This is the v1 ladder; it is only reached for v1 profiles, or on CPU-only
        # runs where the v2 heuristic cannot be queried.
        covered = expected + math.sqrt(max(0.0, expected))
        epr = E // max(1, W)
        is_fp8 = mma == "fp8xfp4"
        if expected <= 8.5:
            return 16, NOISE_MARGIN
        if expected <= 16.5:
            return 32, NOISE_MARGIN
        if expected <= 32.5:
            return (32 if (covered <= 32.0 and epr > 64) else 64), NOISE_MARGIN
        if expected <= 64.5:
            return (80 if (covered <= 80.0 and is_fp8) else 96), NOISE_MARGIN
        if expected <= 96.5:
            if is_fp8 and (covered <= 80.0 or (covered <= 96.0 and epr <= 64)):
                return 80, NOISE_MARGIN
            return 128, NOISE_MARGIN
        num_blocks = int(math.ceil(covered / 240.0))
        if num_blocks == 1 and covered > 192.0 and epr < 14:
            num_blocks = 2
        for cand in (64, 80, 96, 128, 192, 240):
            if num_blocks * cand >= covered:
                return cand, NOISE_MARGIN
        return 240, NOISE_MARGIN
    return None, None


def _token_bin(tokens: float) -> int:
    """Quarter-octave bin of the global token count (steps within about 19% share a decision)."""
    return int(round(4.0 * math.log2(max(1.0, float(tokens)))))


def _scaled_vec(vec: List[int], ratio: float) -> Any:
    """Scale a sampled routing vector to another token count (deterministic on every rank)."""
    vals = [int(v * ratio + 0.5) for v in vec]
    try:
        import torch
        return torch.tensor(vals, dtype=torch.int32)  # enables the compiled selector
    except (ImportError, AttributeError):
        return vals


def _slice_global_rows(cpu_slice: Any, num_experts: int) -> int:
    if hasattr(cpu_slice, "sum") and hasattr(cpu_slice, "scatter_add_"):
        return int(cpu_slice[:num_experts].sum().item())
    vals = cpu_slice.tolist() if hasattr(cpu_slice, "tolist") else list(cpu_slice)
    return int(sum(vals[:num_experts]))


@dataclass
class _Site:
    idx: int = -1
    sampled: int = -1  # step of this site's latest extracted sample
    used: int = -1     # step of the sample held in ``vec``
    vec: Any = None    # private CPU tensor (or list in torch-free tests)
    vec_tokens: float = 0.0
    vec_bin: int = -999999
    sampled_local_tokens: int = -1  # this rank's token count when the sample was extracted
    last_tokens: float = -1.0
    last_res: Optional[Result] = None
    by_bin: Dict[int, Result] = field(default_factory=dict)
    decode: Dict[int, Result] = field(default_factory=dict)


@dataclass
class _Buf:
    sites: Dict[Any, _Site] = field(default_factory=dict)
    first_site: Any = _UNSET
    world: int = 0
    step: int = -1      # forward steps above the decode threshold
    forwards: int = 0   # all forward steps
    calls: int = 0
    pipeline: Optional[BatchedFeaturePipeline] = None
    known_sites: int = 0
    pending_step: int = -1
    extracted_step: int = -1
    extracted_in_step: int = 0
    flushed_for_step: int = -1
    step_pending: bool = False
    pending_sites: Dict[Any, int] = field(default_factory=dict)


class PeriodicEngine:
    """Per-process periodic batched selector engine (weak-keyed by buffer, GC-safe)."""

    def __init__(self):
        self._bufs: "weakref.WeakKeyDictionary[Any, _Buf]" = weakref.WeakKeyDictionary()

    def clear(self) -> None:
        self._bufs.clear()

    def _buf(self, sym_buffer) -> _Buf:
        b = self._bufs.get(sym_buffer)
        if b is None:
            b = _Buf()
            self._bufs[sym_buffer] = b
        return b

    def wait_if_side_inflight(self, sym_buffer) -> None:
        """Guard persistent MegaMoE launches against overlapping a side-stream collective."""
        b = self._bufs.get(sym_buffer)
        if b is not None and b.pipeline is not None:
            b.pipeline.wait_if_side_inflight()

    def _synthetic(self, loaded, global_tokens: int, E: int, K: int, W: int,
                   cap: int = 0) -> Result:
        """Deterministic balanced-routing selection (CPU only, zero collective).

        Used for the fixed decode config; identical on every rank because
        ``global_tokens`` is the globally consistent hint.
        """
        vec = [0] * (E + 2 * W)
        per_expert = max(0, int(global_tokens) * K // max(1, E))
        for e in range(E):
            vec[e] = per_expert
        rows_local = max(0, int(global_tokens) // max(1, W)) * K
        for j in range(W):
            vec[E + j] = rows_local * (W - 1) // max(1, W)
            vec[E + W + j] = rows_local * (W - 1) // max(1, W)
        def_bm, min_gain = _host_default_guard(loaded, global_tokens, E, K, W, cap)
        idx, pred, _ = costmodel.select_table_vec(
            loaded.coeff_table, vec, E, W, default_block_m=def_bm, min_gain=min_gain)
        return (loaded.variant_list[idx], "decode_fixed", loaded.coeff_table.names[idx], pred, 0, None)

    def select(self, sym_buffer, site: Any, num_tokens: int,
               num_global_tokens: Optional[int], loaded, *,
               lag: int = 1, defer_sample: bool = False) -> Result:
        global _HINT_WARNED
        b = self._buf(sym_buffer)
        E = int(sym_buffer.num_experts)
        K = int(sym_buffer.num_topk)
        W = b.world
        if W <= 0:
            W = b.world = int(sym_buffer.group.size())
        cap = int(getattr(sym_buffer, "num_max_tokens_per_rank", 0) or 0)

        # Decode steps use a fixed config and do not advance ``step``. The count is globally
        # consistent, so every rank takes the same branch.
        is_decode = num_global_tokens is not None and num_global_tokens <= DECODE_GLOBAL_TOKENS

        # Step bookkeeping: the first registered site marks a new forward step.
        if b.first_site is _UNSET:
            b.first_site = site
        if site == b.first_site:
            if b.calls > 0:
                b.known_sites = len(b.sites)
            b.calls = 0
            b.forwards += 1
            b.step_pending = True
        # Advance on the first non-decode call of the forward, not on the first call.
        # A buffer whose first-registered site is always decode-sized would otherwise
        # never advance ``step``, so its prefill sites would never sample and would run
        # compiled_default forever. Decode-only forwards still do not advance.
        if b.step_pending and not is_decode:
            b.step += 1
            b.step_pending = False
        b.calls += 1
        step = b.step

        st = b.sites.get(site)
        if st is None:
            st = _Site(idx=len(b.sites))
            b.sites[site] = st
            if b.forwards > 1:
                # Site first seen after the first forward: re-count the sites at the next step.
                b.known_sites = 0

        if is_decode:
            if b.pipeline is not None:
                b.pipeline.wait_if_side_inflight()
            bucket = _token_bucket(num_global_tokens, E, K)
            res = st.decode.get(bucket)
            if res is None:
                res = self._synthetic(loaded, num_global_tokens, E, K, W, cap)
                st.decode[bucket] = res
            return res

        if lag <= 0:
            is_extract = (step % RECOMPUTE_N == 0 or b.extracted_step < 0 or b.extracted_step == step)
            is_recompute = is_extract
            age = 0
            if is_extract:
                if b.pipeline is None:
                    b.pipeline = BatchedFeaturePipeline(sym_buffer, capacity=16, auto_grow=True)
                b.pipeline.extract(st.idx, sym_buffer, num_tokens)
                b.extracted_step = st.sampled = step
                st.sampled_local_tokens = int(num_tokens)
        else:
            is_extract = (step == 0 or step % RECOMPUTE_N == 0
                          or b.extracted_step < 0 or b.pending_step == step)
            is_recompute = (not is_extract and st.used != st.sampled
                            and (st.used < 0 or step - st.sampled >= CONSUME_LAG))
            age = RECOMPUTE_N
            if is_extract:
                if b.pending_step != step:
                    b.pending_step = step
                    b.extracted_in_step = 0
                if defer_sample:
                    # Zero pre-kernel GPU ops: extract + side-stream all_reduce run post-kernel.
                    if b.pipeline is not None:
                        b.pipeline.wait_if_side_inflight()
                    b.pending_sites[site] = step
                else:
                    if b.pipeline is None:
                        b.pipeline = BatchedFeaturePipeline(sym_buffer, capacity=16, auto_grow=True)
                    b.pipeline.extract(st.idx, sym_buffer, num_tokens)
                    b.extracted_step = st.sampled = step
                    st.sampled_local_tokens = int(num_tokens)
                    b.extracted_in_step += 1

        cpu_vec = None
        if is_recompute:
            if b.pipeline is None:
                b.pipeline = BatchedFeaturePipeline(sym_buffer, capacity=16, auto_grow=True)
            if lag <= 0:
                b.pipeline.flush_slice(st.idx, sym_buffer.group)
            elif b.flushed_for_step != b.extracted_step:
                if defer_sample:
                    b.pipeline.flush_async(sym_buffer.group)
                else:
                    b.pipeline.flush(sym_buffer.group)
                b.flushed_for_step = b.extracted_step
            cpu_vec = b.pipeline.cpu_slice(st.idx)
            st.vec_tokens = _slice_global_rows(cpu_vec, E) / max(1, K)
            st.vec_bin = _token_bin(st.vec_tokens) if st.vec_tokens > 0 else -999999
            # The host buffer is overwritten by the next sample, so keep a private copy.
            if hasattr(cpu_vec, "clone") and hasattr(cpu_vec, "scatter_add_"):
                st.vec = cpu_vec.clone()
            else:
                st.vec = [int(v) for v in (cpu_vec.tolist() if hasattr(cpu_vec, "tolist") else cpu_vec)]
            st.by_bin.clear()
            st.last_tokens = -1.0
            st.last_res = None
            st.used = st.sampled
        elif b.pipeline is not None and b.pipeline._side_inflight:
            b.pipeline.wait_if_side_inflight()
        if (not _HINT_WARNED and num_global_tokens is None and W > 1
                and st.vec is not None and st.sampled_local_tokens > 0
                and abs(int(num_tokens) - st.sampled_local_tokens) > 0.2 * st.sampled_local_tokens):
            _HINT_WARNED = True
            warnings.warn(_MISSING_HINT_WARNING, RuntimeWarning, stacklevel=3)
        return self._evaluate(st, loaded, num_global_tokens, E, K, W, age, cpu_vec, cap)

    def _evaluate(self, st: _Site, loaded, num_global_tokens: Optional[int],
                  E: int, K: int, W: int, age: int, live_vec: Any = None,
                  cap: int = 0) -> Result:
        """Pick the variant for this step's token count from the site's current sample.

        ``live_vec`` is the sample still in the host buffer; it spares a copy when no scaling is needed.
        """
        if st.vec is None:
            return (None, "compiled_default", None, None, None, None)
        req_tokens = st.vec_tokens if num_global_tokens is None else float(num_global_tokens)
        if req_tokens == st.last_tokens and st.last_res is not None:
            return st.last_res
        tokens = req_tokens
        key = _token_bin(tokens)
        res = st.by_bin.get(key)
        if res is None:
            same = st.vec_tokens <= 0 or key == st.vec_bin
            if same:
                tokens = st.vec_tokens
                vec = live_vec if live_vec is not None else st.vec
                scale = 1.0
            else:
                vec = st.vec
                scale = tokens / st.vec_tokens
            def_bm, min_gain = _host_default_guard(loaded, tokens, E, K, W, cap)
            idx, pred, _ = costmodel.select_table_vec(
                loaded.coeff_table, vec, E, W, default_block_m=def_bm, min_gain=min_gain, scale=scale)
            res = (loaded.variant_list[idx], "costmodel", loaded.coeff_table.names[idx],
                   pred, age, st.used if st.used >= 0 else None)
            st.by_bin[key] = res
        st.last_tokens = req_tokens
        st.last_res = res
        return res

    def record_sample(self, sym_buffer, site: Any, num_tokens: int) -> None:
        """Complete deferred post-kernel extract; on the last site of a steady-state
        extract step, fire ONE batched ``all_reduce`` + async D2H on the side stream."""
        b = self._bufs.get(sym_buffer)
        if b is None or not b.pending_sites:
            return
        rec_step = b.pending_sites.pop(site, None)
        if rec_step is None:
            return
        st = b.sites.get(site)
        if st is None or b.flushed_for_step == rec_step:
            return  # a site first seen after this step's reduce waits for the next sample
        if b.pipeline is None:
            b.pipeline = BatchedFeaturePipeline(sym_buffer, capacity=16, auto_grow=True)
        b.pipeline.extract(st.idx, sym_buffer, num_tokens)
        b.extracted_step = st.sampled = rec_step
        st.sampled_local_tokens = int(num_tokens)
        b.extracted_in_step += 1
        if (b.known_sites > 0 and b.extracted_in_step == b.known_sites
                and b.flushed_for_step != rec_step):
            b.pipeline.flush_async(sym_buffer.group)
            b.flushed_for_step = rec_step
