"""Variable-token, cross-rank-consistent routing feature extraction.

Design invariants:
  - Fixed memory per (sym_buffer, site): ONE GPU int32 vector of length
    ``E + 2 * world`` and ``lag + 1`` pre-allocated pinned CPU ring slots.
    Resource usage does NOT grow with step count or distinct token counts.
  - Zero CUDA graph capture per shape (variable ``num_tokens`` uses one single
    JIT-compiled CUDA kernel ``_C.extract_routing_vec``, compiled at most once
    per index dtype).
  - Handles unequal per-rank ``num_tokens`` including ``num_tokens == 0``
    without ever skipping ``dist.all_reduce`` (zero collective hangs).
  - Fixed lag (default 1 step): step ``n`` consumes the all-reduced features
    from exact step ``n - lag``.  If that step's event is not yet complete,
    it waits (``event.synchronize()``) — never picks "latest completed".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _resolve_cpp() -> Tuple[Any, Any]:
    """Bind the two ``_C`` entry points ONCE, at module load.

    No ``_C`` at all (CPU-only unit tests, stub package) -> pure Python path.
    ``_C`` present but missing an entry point -> hard error: silently taking the
    slow path on some ranks would make the ranks disagree.
    """
    try:
        from .. import _C
    except (ImportError, ValueError):
        return None, None
    if _C is None or getattr(_C, "_weave_rocm_stub", False):
        return None, None
    extract = getattr(_C, "extract_routing_vec", None)
    reduce_ = getattr(_C, "reduce_routing_vec", None)
    if extract is None or reduce_ is None:
        raise RuntimeError(
            "weave_moe._C is loaded but lacks extract_routing_vec / reduce_routing_vec; "
            "rebuild the extension (python setup.py build)")
    return extract, reduce_


_CPP_EXTRACT, _CPP_REDUCE = _resolve_cpp()


def _extract_routing_vec_fallback(sym_buffer, num_tokens: int,
                                  num_experts: int, world: int, rank: int,
                                  out_vec) -> None:
    """Fallback used when ``_C.extract_routing_vec`` is unavailable or tensors
    live on CPU / test mocks.  Always writes ``E + 2*world`` int32 values."""
    out_vec.zero_()
    if num_tokens <= 0:
        return

    ti = sym_buffer.topk_idx[:num_tokens]
    num_topk = int(ti.shape[1])
    if num_topk <= 0:
        return

    epr = num_experts // world
    if not hasattr(out_vec, "scatter_add_"):
        # Pure-Python path for torch-free unit-test tensor doubles.
        buf = [0] * (num_experts + 2 * world)
        rows = ti.tolist()
        for row in rows:
            seen = set()
            for x in row:
                e = int(x)
                if 0 <= e < num_experts:
                    buf[e] += 1
                    dst = e // epr
                    if dst != rank:
                        buf[num_experts + dst] += 1
                        seen.add(dst)
            for dst in seen:
                buf[num_experts + world + dst] += 1
        out_vec.copy_(buf)
        return

    import torch
    dev = out_vec.device
    flat = ti.reshape(-1)
    if flat.dtype != torch.int64:
        flat = flat.to(torch.int64)

    idx = (flat + 1).clamp(0, num_experts)
    valid = (flat >= 0) & (flat < num_experts)
    hist_pad = torch.zeros(num_experts + 1, dtype=torch.int32, device=dev)
    hist_pad.scatter_add_(0, idx, valid.to(torch.int32))
    hist_local = hist_pad[1:]
    out_vec[:num_experts].copy_(hist_local)

    if world > 1:
        rmask = torch.ones(world, dtype=torch.int32, device=dev)
        rmask[rank] = 0
        r_local = hist_local.view(world, epr).sum(dim=1, dtype=torch.int32) * rmask
        out_vec[num_experts:num_experts + world].copy_(r_local)

        ti_i64 = ti if ti.dtype == torch.int64 else ti.to(torch.int64)
        valid_2d = (ti_i64 >= 0) & (ti_i64 < num_experts)
        dst = torch.where(valid_2d, ti_i64 // epr, torch.full_like(ti_i64, -1))
        ranks = torch.arange(world, dtype=torch.int64, device=dev)
        ranks[rank] = -2
        u_local = (dst.unsqueeze(-1) == ranks.view(1, 1, world)).any(dim=1).sum(dim=0, dtype=torch.int32)
        out_vec[num_experts + world:num_experts + 2 * world].copy_(u_local)


def extract_routing_vec(sym_buffer, num_tokens: int,
                        num_experts: int, world: int, rank: int,
                        out_vec) -> None:
    """Populate ``out_vec`` (int32, length ``E + 2*world``) with local routing counts."""
    if (_CPP_EXTRACT is not None and getattr(out_vec, "is_cuda", False)
            and getattr(sym_buffer.topk_idx, "is_cuda", False)):
        _CPP_EXTRACT(sym_buffer.topk_idx, int(num_tokens), int(num_experts), int(world), int(rank), out_vec)
        return
    _extract_routing_vec_fallback(sym_buffer, int(num_tokens), int(num_experts), int(world), int(rank), out_vec)


def reduce_routing_vec(cpu_vec, num_experts: int, world: int,
                       bms: Tuple[int, ...]) -> List[List[int]]:
    """Reduce an all-reduced CPU vector ``[hist(E), r_in(world), u_in(world)]`` into
    ``world`` integer feature rows
    ``[experts, rows, *k_tiles(bms), r_in, u_in, hot_rows, flat_rows, plan_pad, plan_tiles]``."""
    if (_CPP_REDUCE is not None and getattr(cpu_vec, "is_cpu", False)
            and hasattr(cpu_vec, "scatter_add_")):
        return _CPP_REDUCE(cpu_vec, int(num_experts), int(world), list(bms))

    vals = cpu_vec.tolist() if hasattr(cpu_vec, "tolist") else list(cpu_vec)
    epr = num_experts // world
    n_bm = len(bms)
    rows: List[List[int]] = []
    for j in range(world):
        base = j * epr
        experts = 0
        total_rows = 0
        hot_rows = 0
        plan_pad = 0
        plan_tiles = 0
        kt = [0] * n_bm
        for e in range(epr):
            m = int(vals[base + e])
            if m > 0:
                experts += 1
                total_rows += m
                if m > hot_rows:
                    hot_rows = m
                for b_idx, bm in enumerate(bms):
                    kt[b_idx] += (m + bm - 1) // bm
                q = (m + 15) // 16
                qbase, rem = q // 16, q % 16
                n256 = qbase + (1 if rem >= 12 else 0)
                n128 = 1 if 6 <= rem <= 11 else 0
                n64 = 1 if rem in (3, 4, 5, 11) else 0
                n32 = 1 if rem in (2, 10) else 0
                n16 = 1 if rem in (1, 5, 9) else 0
                plan_tiles += n256 + n128 + n64 + n32 + n16
                plan_pad += 256 * n256 + 128 * n128 + 64 * n64 + 32 * n32 + 16 * n16
        r_in = int(vals[num_experts + j])
        u_in = int(vals[num_experts + world + j])
        flat_rows = (total_rows * total_rows) // max(1, experts * hot_rows)
        rows.append([experts, total_rows, *kt, r_in, u_in, hot_rows, flat_rows, plan_pad, plan_tiles])
    return rows


def rows_to_feature_dicts(rows: Sequence[Sequence[int]],
                          bms: Tuple[int, ...]) -> List[Dict[str, Any]]:
    """Convert integer rows from ``reduce_routing_vec`` into costmodel feature dicts."""
    n_bm = len(bms)
    mean_rows = sum(int(r[1]) for r in rows) / max(1, len(rows))
    out: List[Dict[str, Any]] = []
    for r in rows:
        d: Dict[str, Any] = {
            "experts": int(r[0]),
            "rows": int(r[1]),
            "mean_rows": mean_rows,
            "k_tiles": {int(bm): int(r[2 + i]) for i, bm in enumerate(bms)},
            "r_in": int(r[2 + n_bm]),
            "u_in": int(r[3 + n_bm]),
            "hot_rows": int(r[4 + n_bm]),
        }
        if len(r) >= 8 + n_bm:
            d["flat_rows"] = int(r[5 + n_bm])
            d["plan_pad"] = int(r[6 + n_bm])
            d["plan_tiles"] = int(r[7 + n_bm])
        out.append(d)
    return out


@dataclass
class _RingSlot:
    gpu: Any
    cpu: Any
    event: Any
    extract_event: Any = None
    step: int = -1


class FixedLagFeatureTracker:
    """Fixed-lag ring tracker for one ``(sym_buffer, site)``.

    On step ``n``:
      1. Extracts local routing vector into ``slots[n % (lag + 1)].gpu``,
         all-reduces across the EP group (even when ``num_tokens == 0``), and
         starts a non-blocking D2H copy into ``slots[n % (lag + 1)].cpu``.
      2. If ``n < lag``, returns ``(None, None)`` (caller uses compiled default).
      3. Otherwise waits if needed on ``slots[(n - lag) % (lag + 1)].event`` and
         returns the exact all-reduced feature matrix for step ``n - lag``.

    When using the split ``read_lagged()`` / ``record_sample()`` path with
    ``lag > 0`` on CUDA, ``extract_routing_vec`` runs on the caller's stream
    right after MegaMoE (race-free on ``topk_idx``), while ``all_reduce`` and
    the D2H copy run on a dedicated side stream after MegaMoE releases all SMs.
    """

    def __init__(self, sym_buffer, lag: int = 1):
        import torch
        if lag < 0:
            raise ValueError(f"lag must be >= 0, got {lag}")
        self.lag = int(lag)
        self.num_experts = int(sym_buffer.num_experts)
        self.world = int(sym_buffer.group.size())
        self.rank = int(sym_buffer.group.rank()) if hasattr(sym_buffer.group, "rank") else 0
        self.vec_len = self.num_experts + 2 * self.world
        self._step = 0

        dev = sym_buffer.topk_idx.device
        is_cuda = getattr(dev, "type", str(dev)) == "cuda"
        self._device = dev
        self._stream = (
            torch.cuda.Stream(device=dev)
            if (is_cuda and self.lag > 0 and hasattr(torch, "cuda") and hasattr(torch.cuda, "Stream"))
            else None
        )
        self._slots: Tuple[_RingSlot, ...] = tuple(
            _RingSlot(
                gpu=torch.zeros(self.vec_len, dtype=torch.int32, device=dev),
                cpu=torch.empty(self.vec_len, dtype=torch.int32, device="cpu", pin_memory=is_cuda),
                event=_make_event(torch, is_cuda),
                extract_event=_make_event(torch, is_cuda) if self._stream is not None else None,
            )
            for _ in range(self.lag + 1)
        )
        self._gpu_vec = self._slots[0].gpu
        self._last_slot: Optional[_RingSlot] = None

    @property
    def step_count(self) -> int:
        return self._step

    @property
    def num_slots(self) -> int:
        return len(self._slots)

    def read_lagged(self, bms: Tuple[int, ...]) -> Tuple[Optional[List[List[int]]], Optional[int]]:
        """Read step ``n - lag`` features before launching MegaMoE (no GPU ops on main stream)."""
        ring_len = len(self._slots)
        target = self._step - self.lag
        if target < 0:
            if self._last_slot is not None and self._stream is not None:
                import torch
                torch.cuda.current_stream(self._device).wait_event(self._last_slot.event)
            return None, None

        prev = self._slots[target % ring_len]
        if not prev.event.query():
            prev.event.synchronize()
        if (self.lag > 1 and self._last_slot is not None and self._last_slot is not prev
                and self._stream is not None):
            import torch
            torch.cuda.current_stream(self._device).wait_event(self._last_slot.event)
        rows = reduce_routing_vec(prev.cpu, self.num_experts, self.world, bms)
        return rows, self.lag

    def record_sample(self, sym_buffer, num_tokens: int) -> None:
        """Sample step ``n`` after MegaMoE; offloads ``all_reduce`` + D2H to ``self._stream``."""
        import torch
        import torch.distributed as dist
        ring_len = len(self._slots)
        step_idx = self._step
        self._step = step_idx + 1

        cur = self._slots[step_idx % ring_len]
        if cur.step >= 0 and not cur.event.query():
            cur.event.synchronize()

        extract_routing_vec(sym_buffer, int(num_tokens), self.num_experts, self.world, self.rank, cur.gpu)
        if self._stream is not None:
            cur.extract_event.record()
            self._stream.wait_event(cur.extract_event)
            with torch.cuda.stream(self._stream):
                if self.world > 1:
                    dist.all_reduce(cur.gpu, op=dist.ReduceOp.SUM, group=sym_buffer.group)
                cur.cpu.copy_(cur.gpu, non_blocking=True)
                cur.event.record(self._stream)
        else:
            if self.world > 1:
                dist.all_reduce(cur.gpu, op=dist.ReduceOp.SUM, group=sym_buffer.group)
            cur.cpu.copy_(cur.gpu, non_blocking=True)
            cur.event.record()
        cur.step = step_idx
        self._last_slot = cur

    def step_vec(self, sym_buffer, num_tokens: int) -> Tuple[Optional[Any], Optional[int]]:
        """Run one fixed-lag step and return the synced all-reduced CPU vector ``(cpu_vec, age)``."""
        import torch.distributed as dist
        ring_len = len(self._slots)
        step_idx = self._step
        self._step = step_idx + 1

        cur = self._slots[step_idx % ring_len]
        if cur.step >= 0 and not cur.event.query():
            cur.event.synchronize()

        extract_routing_vec(sym_buffer, int(num_tokens), self.num_experts, self.world, self.rank, cur.gpu)
        if self.world > 1:
            dist.all_reduce(cur.gpu, op=dist.ReduceOp.SUM, group=sym_buffer.group)
        cur.cpu.copy_(cur.gpu, non_blocking=True)
        cur.event.record()
        cur.step = step_idx
        self._last_slot = cur

        target = step_idx - self.lag
        if target < 0:
            return None, None

        prev = self._slots[target % ring_len]
        if not prev.event.query():
            prev.event.synchronize()
        return prev.cpu, self.lag

    def step(self, sym_buffer, num_tokens: int,
             bms: Tuple[int, ...]) -> Tuple[Optional[List[List[int]]], Optional[int]]:
        cpu_vec, age = self.step_vec(sym_buffer, int(num_tokens))
        if cpu_vec is None:
            return None, None
        return reduce_routing_vec(cpu_vec, self.num_experts, self.world, bms), age


class _ImmediateEvent:
    """No-op event used when running CPU-only unit tests without CUDA."""
    def record(self, stream=None) -> None:
        return None

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        return None


def _make_event(torch_mod, is_cuda: bool):
    if is_cuda and hasattr(torch_mod, "cuda") and hasattr(torch_mod.cuda, "Event"):
        return torch_mod.cuda.Event()
    return _ImmediateEvent()


_SIDE_STREAMS: Dict[Any, Any] = {}


def _get_side_stream(torch_mod, dev):
    if not (hasattr(torch_mod, "cuda") and hasattr(torch_mod.cuda, "Stream")):
        return None
    dev_idx = getattr(dev, "index", None)
    if dev_idx is None and hasattr(torch_mod.cuda, "current_device"):
        try:
            dev_idx = int(torch_mod.cuda.current_device())
        except Exception:
            dev_idx = 0
    key = (id(torch_mod.cuda.Stream), dev_idx)
    stream = _SIDE_STREAMS.get(key)
    if stream is None:
        stream = torch_mod.cuda.Stream(device=dev)
        _SIDE_STREAMS[key] = stream
    return stream


class BatchedFeaturePipeline:
    """One batched all-reduce per recompute step for ALL sites of a buffer.

    Sites extract their local routing vector into a private slice of a single
    concat GPU vector on *extract* steps. In deferred post-kernel mode
    (``weave_mega_moe``), ``extract`` runs on the caller's stream right after
    MegaMoE (race-free on ``topk_idx``) and ``flush_async`` offloads the single
    batched ``all_reduce`` + non-blocking D2H copy to a dedicated CUDA side
    stream (zero main-stream critical-path bubble).
    """

    def __init__(self, sym_buffer, capacity: int = 256, *, auto_grow: bool = False):
        import torch
        self.num_experts = int(sym_buffer.num_experts)
        self.world = int(sym_buffer.group.size())
        self.rank = int(sym_buffer.group.rank()) if hasattr(sym_buffer.group, "rank") else 0
        self.vec_len = self.num_experts + 2 * self.world
        self.capacity = int(capacity)
        self._auto_grow = bool(auto_grow)
        self._active_sites = 0
        dev = sym_buffer.topk_idx.device
        is_cuda = getattr(dev, "type", str(dev)) == "cuda"
        self._is_cuda = is_cuda
        self._device = dev
        self._stream = _get_side_stream(torch, dev) if is_cuda else None
        self._gpu = torch.zeros(self.capacity * self.vec_len, dtype=torch.int32, device=dev)
        self._cpu = torch.empty(self.capacity * self.vec_len, dtype=torch.int32, device="cpu",
                                pin_memory=is_cuda)
        self._event = _make_event(torch, is_cuda)
        self._extract_event = _make_event(torch, is_cuda) if self._stream is not None else None
        self._side_inflight = False

    def _grow(self, min_capacity: int) -> None:
        import torch
        self.wait_if_side_inflight()
        if not self._event.query():
            self._event.synchronize()
        new_cap = max(self.capacity * 2, int(min_capacity))
        new_gpu = torch.zeros(new_cap * self.vec_len, dtype=torch.int32, device=self._device)
        new_cpu = torch.empty(new_cap * self.vec_len, dtype=torch.int32, device="cpu",
                              pin_memory=self._is_cuda)
        n_prev = self._active_sites * self.vec_len
        if n_prev > 0:
            new_gpu[:n_prev].copy_(self._gpu[:n_prev])
            new_cpu[:n_prev].copy_(self._cpu[:n_prev])
        self._gpu = new_gpu
        self._cpu = new_cpu
        self.capacity = new_cap

    def wait_if_side_inflight(self) -> None:
        """Ensure any side-stream collective finished before persistent MegaMoE claims all SMs."""
        if not self._side_inflight:
            return
        if self._event.query():
            self._side_inflight = False
            return
        if self._stream is not None:
            import torch
            torch.cuda.current_stream(self._device).wait_event(self._event)
        else:
            self._event.synchronize()
        self._side_inflight = False

    def extract(self, idx: int, sym_buffer, num_tokens: int) -> None:
        if idx >= self.capacity:
            if not self._auto_grow:
                raise RuntimeError(f"BatchedFeaturePipeline capacity {self.capacity} exceeded")
            self._grow(idx + 1)
        self.wait_if_side_inflight()
        if idx + 1 > self._active_sites:
            self._active_sites = idx + 1
        sl = self._gpu[idx * self.vec_len:(idx + 1) * self.vec_len]
        extract_routing_vec(sym_buffer, int(num_tokens), self.num_experts, self.world, self.rank, sl)

    def _active_buffers(self):
        if not self._is_cuda:
            return self._gpu, self._cpu
        n_el = max(1, self._active_sites) * self.vec_len
        return self._gpu[:n_el], self._cpu[:n_el]

    def flush_async(self, group) -> None:
        """Offload one batched ``all_reduce`` + async D2H to ``self._stream`` (if CUDA)."""
        import torch
        import torch.distributed as dist
        g_buf, c_buf = self._active_buffers()
        if self._stream is not None:
            self._extract_event.record()
            self._stream.wait_event(self._extract_event)
            with torch.cuda.stream(self._stream):
                if self.world > 1:
                    dist.all_reduce(g_buf, op=dist.ReduceOp.SUM, group=group)
                c_buf.copy_(g_buf, non_blocking=True)
                self._event.record(self._stream)
            self._side_inflight = True
        else:
            if self.world > 1:
                dist.all_reduce(g_buf, op=dist.ReduceOp.SUM, group=group)
            c_buf.copy_(g_buf, non_blocking=True)
            self._event.record()

    def flush(self, group) -> None:
        import torch.distributed as dist
        # Re-recording _event on the caller's stream would hide a side-stream copy that
        # is still writing _cpu, and would all-reduce _gpu concurrently with it.
        self.wait_if_side_inflight()
        g_buf, c_buf = self._active_buffers()
        if self.world > 1:
            dist.all_reduce(g_buf, op=dist.ReduceOp.SUM, group=group)
        c_buf.copy_(g_buf, non_blocking=True)
        self._event.record()
        self._side_inflight = False

    def flush_slice(self, idx: int, group) -> None:
        """All-reduce + D2H copy a single site slice (used when ``lag=0`` synchronous mode)."""
        import torch.distributed as dist
        self.wait_if_side_inflight()
        lo, hi = idx * self.vec_len, (idx + 1) * self.vec_len
        g_sl = self._gpu[lo:hi]
        if self.world > 1:
            dist.all_reduce(g_sl, op=dist.ReduceOp.SUM, group=group)
        self._cpu[lo:hi].copy_(g_sl, non_blocking=True)
        self._event.record()
        self._side_inflight = False

    def cpu_slice(self, idx: int):
        if not self._event.query():
            self._event.synchronize()
        self._side_inflight = False
        return self._cpu[idx * self.vec_len:(idx + 1) * self.vec_len]

    def site_rows_sum(self, idx: int) -> int:
        sl = self.cpu_slice(idx)
        if hasattr(sl, "sum") and hasattr(sl, "scatter_add_"):
            return int(sl[:self.num_experts].sum().item())
        vals = sl.tolist() if hasattr(sl, "tolist") else list(sl)
        return int(sum(vals[:self.num_experts]))

    def rows(self, idx: int, bms: Tuple[int, ...]) -> List[List[int]]:
        return reduce_routing_vec(self.cpu_slice(idx), self.num_experts, self.world, bms)
