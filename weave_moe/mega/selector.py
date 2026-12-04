"""Cross-rank-consistent runtime variant selector (cost model only).

Invariants: cost-model only (no threshold rules/cold-start); returns immutable ``WeaveConfig``
(never mutates ``os.environ``); per-(buffer, site) state in ``WeakKeyDictionary`` (GC-safe);
fixed-lag all-reduced features (independent of rank-local tokens/clock); cross-rank branch
agreement before collectives; CUDA graph capture uses pinned config only.
"""
from __future__ import annotations

import threading
import warnings
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from . import agreement, costmodel
from .config import (CDNA3_EP8_PROFILE_KNOBS, COMPILED_DEFAULT_CONFIG, StartupEnv,
                     WeaveConfig, get_startup_env)
from .fingerprint import HardwareFingerprint, model_key, query_fingerprint
from .periodic import PeriodicEngine
from .v2 import buffer_kernel_base
try:
    from ..exceptions import WeaveCalibrationWarning
except ImportError:
    WeaveCalibrationWarning = RuntimeWarning  # type: ignore[misc,assignment]


@dataclass(frozen=True)
class Selection:
    config: WeaveConfig
    source: str
    profile_path: Optional[str] = None
    variant: Optional[str] = None
    predicted_us: Optional[float] = None
    features_age: Optional[int] = None
    sample_step: Optional[int] = None


@dataclass
class _LoadedProfile:
    profile: costmodel.OpProfile
    path: Path
    bms: Tuple[int, ...]
    variant_configs: Dict[str, WeaveConfig]
    digest: str
    coeff_table: costmodel.CoeffTable
    variant_list: Tuple[WeaveConfig, ...]


@dataclass
class _SiteState:
    pinned: Optional[Selection] = None


@dataclass
class _BufferState:
    sites: Dict[Any, _SiteState]
    # mma_type -> the plan every rank agreed on (one collective per buffer/mma_type)
    agreed: Dict[str, str]
    # mma_type -> (source, loaded) cached once agreement succeeds
    resolved: Dict[str, Tuple[str, Optional[_LoadedProfile]]]

_WARNED: set = set()
_IS_CAPTURING_FN: Any = None

def _warn_once(msg: str) -> None:
    if msg not in _WARNED:
        _WARNED.add(msg); warnings.warn(msg, WeaveCalibrationWarning, stacklevel=3)

def _is_stream_capturing(sym_buffer) -> bool:
    global _IS_CAPTURING_FN
    if not getattr(getattr(sym_buffer, "topk_idx", None), "is_cuda", False):
        return False
    if _IS_CAPTURING_FN is None:
        import torch
        _IS_CAPTURING_FN = getattr(getattr(torch, "cuda", None), "is_current_stream_capturing", False)
    return bool(_IS_CAPTURING_FN()) if _IS_CAPTURING_FN else False

def _device_index(sym_buffer) -> Optional[int]:
    dev = getattr(getattr(sym_buffer, "topk_idx", None), "device", None)
    idx = getattr(dev, "index", None) if getattr(dev, "type", None) == "cuda" else None
    return None if idx is None else int(idx)


class RuntimeSelector:
    """Per-process cost-model selector managing per-(buffer, site) state."""

    def __init__(self, startup_env: Optional[StartupEnv] = None, hw_querier=None):
        self._env = startup_env if startup_env is not None else get_startup_env()
        self._hw_querier = query_fingerprint if hw_querier is None else hw_querier
        self._lock = threading.Lock()
        self._hw_cache: Dict[Tuple[int, Optional[int]], HardwareFingerprint] = {}
        self._profiles: Dict[Tuple[Any, ...], Optional[_LoadedProfile]] = {}
        self._no_profile_digest: Dict[Tuple[str, int], str] = {}
        self._manual_plan = self._env.manual_config.cache_key()
        self._buffer_sites: "weakref.WeakKeyDictionary[Any, _BufferState]" = weakref.WeakKeyDictionary()
        self._periodic = PeriodicEngine()

    @property
    def startup_env(self) -> StartupEnv: return self._env

    def clear(self) -> None:
        with self._lock:
            self._hw_cache.clear(); self._profiles.clear()
            self._no_profile_digest.clear(); self._buffer_sites.clear()
            self._periodic.clear()

    def _get_hw(self, sym_buffer) -> HardwareFingerprint:
        ep = int(sym_buffer.group.size())
        dev_idx = _device_index(sym_buffer)
        key = (ep, dev_idx)
        with self._lock:
            hw = self._hw_cache.get(key)
        if hw is None:
            hw = self._hw_querier(ep, dev_idx) if dev_idx is not None else self._hw_querier(ep)
            with self._lock:
                self._hw_cache[key] = hw
        return hw

    def _get_buffer_state(self, sym_buffer, *, create: bool) -> Optional[_BufferState]:
        bs = self._buffer_sites.get(sym_buffer)
        if bs is not None or not create:
            return bs
        with self._lock:
            bs = self._buffer_sites.get(sym_buffer)
            if bs is None:
                bs = _BufferState(sites={}, agreed={}, resolved={})
                self._buffer_sites[sym_buffer] = bs
            return bs

    def _get_site_state(self, sym_buffer, site: Any, *, create: bool) -> Optional[_SiteState]:
        bs = self._get_buffer_state(sym_buffer, create=create)
        if bs is None:
            return None
        state = bs.sites.get(site)
        if state is not None or not create:
            return state
        with self._lock:
            state = bs.sites.get(site)
            if state is None:
                state = _SiteState()
                bs.sites[site] = state
            return state

    def pin(self, sym_buffer, config: WeaveConfig, *, site: Any = None,
            variant: Optional[str] = None) -> Selection:
        """Pin a config for ``(sym_buffer, site)`` to reuse during CUDA graph capture."""
        sel = Selection(config=config, source="explicit", variant=variant)
        state = self._get_site_state(sym_buffer, site, create=True)
        assert state is not None
        state.pinned = sel
        return sel

    def _load_profile(self, hw: HardwareFingerprint, sym_buffer, mma_type: str) -> Optional[_LoadedProfile]:
        E, K = int(sym_buffer.num_experts), int(sym_buffer.num_topk)
        H, I = int(sym_buffer.hidden), int(sym_buffer.intermediate_hidden)
        shared = int(getattr(sym_buffer, "num_shared_experts", 0))
        mk, kb = model_key(E, K, H, I, shared, mma_type), buffer_kernel_base(sym_buffer)
        cache_key = (hw.hw_id, mk, kb, self._env.costmodel_file, self._env.costmodel_dir)
        with self._lock:
            if cache_key in self._profiles:
                return self._profiles[cache_key]

        path = costmodel.resolve_op_profile_path(
            hw.hw_id, E, K, H, I, shared, mma_type,
            override_file=self._env.costmodel_file, override_dir=self._env.costmodel_dir)
        loaded: Optional[_LoadedProfile] = None
        if not path.exists():
            _warn_once(costmodel.missing_profile_warning(hw.hw_id, E, K, H, I, shared, mma_type, hw.ep, path))
        else:
            try:
                prof = costmodel.load_op_profile(path)
                m = prof.model
                if (prof.hw_id != hw.hw_id or int(m.get("E", -1)) != E or int(m.get("K", -1)) != K or
                        int(m.get("H", -1)) != H or int(m.get("I", -1)) != I or
                        int(m.get("shared", 0)) != shared or str(m.get("mma_type", "")) != mma_type or
                        int(m.get("ep", hw.ep)) != hw.ep):
                    _warn_once(f"Weave cost-model profile {path} does not match {hw.hw_id} / {mk}; using compiled defaults")
                elif costmodel.profile_kernel_base(m) != kb:
                    _warn_once(costmodel.kernel_base_mismatch_warning(path, m, kb))
                elif not prof.variants:
                    _warn_once(f"Weave cost-model profile {path} has no variants; using compiled defaults")
                else:
                    var_cfgs: Dict[str, WeaveConfig] = {}
                    extra_ok = CDNA3_EP8_PROFILE_KNOBS if hw.family == "cdna3" else frozenset()
                    for v in prof.variants:
                        vcfg = WeaveConfig.from_env({**prof.base_env, **v.env}, extra_allowed=extra_ok)
                        cta0 = {} if kb in ("v2", "v2_sgl") else costmodel.cta0_env_for_profile(prof, v, override_dir=self._env.costmodel_dir)
                        var_cfgs[v.name] = vcfg.merge(WeaveConfig.from_env(cta0, allow_extra=True)) if cta0 else vcfg
                    bms_t = tuple(prof.block_ms())
                    ctab = costmodel.pack_coeff_table(prof, bms_t)
                    loaded = _LoadedProfile(
                        profile=prof, path=path, bms=bms_t, variant_configs=var_cfgs,
                        digest=agreement.plan_digest(prof, hw.hw_id, self._env.effective_lag),
                        coeff_table=ctab, variant_list=tuple(var_cfgs[n] for n in ctab.names))
            except Exception as exc:
                _warn_once(f"Weave cost-model profile {path} unusable ({exc}); using compiled defaults")

        with self._lock:
            self._profiles[cache_key] = loaded
        return loaded

    def _plan(self, sym_buffer, mma_type: str) -> Tuple[str, str, Optional[_LoadedProfile]]:
        """What this rank would do, decided without touching any collective."""
        if self._env.manual_keys:
            return "manual", self._manual_plan, None
        if not self._env.costmodel_enabled:
            return "disabled", "", None
        try:
            hw = self._get_hw(sym_buffer)
            loaded = self._load_profile(hw, sym_buffer, mma_type)
        except Exception as exc:
            return "error", f"{type(exc).__name__}: {exc}", None
        if loaded is not None:
            return "costmodel", loaded.digest, loaded
        key = (hw.hw_id, self._env.effective_lag)
        if key not in self._no_profile_digest:
            self._no_profile_digest[key] = agreement.plan_digest(None, *key)
        return "compiled_default", self._no_profile_digest[key], None

    def select(self, sym_buffer, num_tokens: int, mma_type: str, *,
               site: Any = None, config: Optional[WeaveConfig] = None,
               num_global_tokens: Optional[int] = None,
               defer_sample: bool = False) -> Selection:
        """Choose the immutable ``WeaveConfig`` for one MegaMoE step."""
        if config is not None:
            if not _is_stream_capturing(sym_buffer):
                self._periodic.wait_if_side_inflight(sym_buffer)
            return Selection(config=config, source="explicit")
        if _is_stream_capturing(sym_buffer):
            bs = self._get_buffer_state(sym_buffer, create=False)
            state = bs.sites.get(site) if bs is not None else None
            if state is not None and state.pinned is not None:
                p = state.pinned
                return Selection(config=p.config, source="graph_pinned", profile_path=p.profile_path,
                                 variant=p.variant, predicted_us=p.predicted_us)
            if self._env.manual_keys:
                return Selection(config=self._env.manual_config, source="manual")
            if (int(sym_buffer.group.size()) > 1 and self._env.costmodel_enabled
                    and (bs is None or mma_type not in bs.agreed)):
                raise RuntimeError(
                    "CUDA graph capture on a multi-rank buffer before any eager warmup or pin() "
                    "is disallowed (would deadlock if another rank is not capturing); "
                    "run at least one eager step or call selector.pin() on all ranks first")
            return Selection(config=COMPILED_DEFAULT_CONFIG, source="compiled_default")
        bs = self._get_buffer_state(sym_buffer, create=True)
        assert bs is not None
        hit = bs.resolved.get(mma_type)
        if hit is None:
            source, digest, loaded = self._plan(sym_buffer, mma_type)
            agreement.agree(sym_buffer, mma_type, source, digest, bs.agreed, global_tokens=num_global_tokens)
            if source == "error":
                raise RuntimeError(f"Weave runtime selection failed identically on all ranks: {digest}")
            hit = (source, loaded)
            bs.resolved[mma_type] = hit
        source, loaded = hit
        if source == "manual":
            self._periodic.wait_if_side_inflight(sym_buffer)
            return Selection(config=self._env.manual_config, source="manual")
        if loaded is None:
            self._periodic.wait_if_side_inflight(sym_buffer)
            return Selection(config=COMPILED_DEFAULT_CONFIG, source=source)
        state = bs.sites.get(site)
        if state is None:
            state = self._get_site_state(sym_buffer, site, create=True)
            assert state is not None
        cfg, src, var_name, pred_us, age, sstep = self._periodic.select(
            sym_buffer, site, int(num_tokens), num_global_tokens, loaded,
            lag=self._env.effective_lag, defer_sample=defer_sample)
        sel = Selection(COMPILED_DEFAULT_CONFIG if cfg is None else cfg, src, str(loaded.path),
                        var_name, pred_us, age, sstep)
        state.pinned = sel
        return sel

    def record_sample(self, sym_buffer, num_tokens: int, *, site: Any = None) -> None:
        """Complete deferred post-kernel routing sample for ``(sym_buffer, site)``."""
        self._periodic.record_sample(sym_buffer, site, int(num_tokens))


_SELECTOR: Optional[RuntimeSelector] = None


def get_runtime_selector() -> RuntimeSelector:
    global _SELECTOR
    if _SELECTOR is None:
        _SELECTOR = RuntimeSelector()
    return _SELECTOR


def select_launch_config(sym_buffer, num_tokens: int, mma_type: str, *,
                         site: Any = None, config: Optional[WeaveConfig] = None,
                         num_global_tokens: Optional[int] = None,
                         defer_sample: bool = False) -> Selection:
    return get_runtime_selector().select(sym_buffer, num_tokens, mma_type, site=site,
                                         config=config, num_global_tokens=num_global_tokens,
                                         defer_sample=defer_sample)
