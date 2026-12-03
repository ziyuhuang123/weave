"""Pure-Python host-runnable regression contracts for GOAL_CORRECTNESS fixes.

Runs without torch/numpy so every fix can be verified locally on the host in
addition to the B300 EP4 GPU tests.
"""
from __future__ import annotations

import importlib.util
import re
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

REPO = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


class _FakeTensor:
    def __init__(self, shape=(64,), *, is_cuda=True, events=None):
        self._shape = tuple(shape)
        self.is_cuda = is_cuda
        self._events = events if events is not None else []
        self._ptr = id(self)
        self.nbytes = 1
        for d in self._shape:
            self.nbytes *= max(1, d)

    def dim(self):
        return len(self._shape)

    def size(self, dim):
        return self._shape[dim]

    def numel(self):
        n = 1
        for d in self._shape:
            n *= d
        return n

    def data_ptr(self):
        return self._ptr

    def zero_(self):
        self._events.append("zero_")
        return self


def _load_mega_with_fakes(monkeypatch, *, events=None, ring_tokens=3840, sf_ring_tokens=3840):
    events = events if events is not None else []
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.int8 = "int8"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.empty = lambda nbytes, dtype=None, device=None: _FakeTensor(
        (nbytes,), is_cuda=(device == "cuda"), events=events
    )
    fake_cuda = types.SimpleNamespace(
        synchronize=lambda: events.append("synchronize"),
        is_available=lambda: False,
        get_device_capability=lambda dev=None: (10, 3),
    )
    fake_torch.cuda = fake_cuda
    fake_dist = types.ModuleType("torch.distributed")
    fake_dist.ProcessGroup = object
    fake_symm = types.ModuleType("torch.distributed._symmetric_memory")
    fake_symm.empty = lambda nbytes, dtype=None, device=None: _FakeTensor(
        (nbytes,), is_cuda=(device == "cuda"), events=events
    )
    fake_symm.rendezvous = lambda buf, group=None: types.SimpleNamespace(
        buffer_ptrs=[buf.data_ptr()] * group.size()
    )
    fake_torch.distributed = fake_dist
    fake_dist._symmetric_memory = fake_symm

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)
    monkeypatch.setitem(sys.modules, "torch.distributed._symmetric_memory", fake_symm)

    pkg = types.ModuleType("_dg_corr_test")
    pkg.__path__ = []

    def _slicer(raw):
        views = [
            _FakeTensor((1920, 512), is_cuda=raw.is_cuda, events=events),  # x
            _FakeTensor((1920, 4), is_cuda=raw.is_cuda, events=events),    # x_sf
            _FakeTensor((1920, 2), is_cuda=raw.is_cuda, events=events),    # topk_idx
            _FakeTensor((1920, 2), is_cuda=raw.is_cuda, events=events),    # topk_weights
            _FakeTensor((1920, 512), is_cuda=raw.is_cuda, events=events),  # shared_l1_acts
            _FakeTensor((), is_cuda=raw.is_cuda, events=events),           # shared_l1_acts_sf
            _FakeTensor((), is_cuda=raw.is_cuda, events=events),           # shared_l2_acts
            _FakeTensor((), is_cuda=raw.is_cuda, events=events),           # shared_l2_acts_sf
            _FakeTensor((ring_tokens, 512), is_cuda=raw.is_cuda, events=events),     # l1_acts
            _FakeTensor((sf_ring_tokens, 4), is_cuda=raw.is_cuda, events=events),    # l1_acts_sf
            _FakeTensor((ring_tokens, 256), is_cuda=raw.is_cuda, events=events),     # l2_acts
            _FakeTensor((sf_ring_tokens, 2), is_cuda=raw.is_cuda, events=events),    # l2_acts_sf
        ]
        return tuple(views)

    def _sm90_slicer(raw):
        return tuple(_FakeTensor((128, 256), is_cuda=raw.is_cuda, events=events) for _ in range(8))

    pkg._C = types.SimpleNamespace(
        get_num_sms=Mock(return_value=148),
        get_token_alignment_for_mega_moe=lambda mma="fp8xfp4": 384 if mma == "fp4xfp4" else 1920,
        get_token_alignment_for_sm90_mega_moe=lambda: 128,
        get_symm_buffer_size_for_mega_moe=Mock(return_value=(4096, _slicer)),
        get_symm_buffer_size_for_sm90_mega_moe=Mock(return_value=(4096, _sm90_slicer)),
        fp8_fp4_mega_moe=Mock(),
        bf16_mega_moe=Mock(),
        fp4_fp4_mega_moe=Mock(),
        fp8_mega_moe=Mock(),
        extract_routing_vec=Mock(),
        reduce_routing_vec=Mock(),
    )
    utils = types.ModuleType("_dg_corr_test.utils")
    math_mod = types.ModuleType("_dg_corr_test.utils.math")
    math_mod.align = lambda n, alignment: (n + alignment - 1) // alignment * alignment
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    monkeypatch.setitem(sys.modules, math_mod.__name__, math_mod)

    mega_pkg = types.ModuleType("_dg_corr_test.mega")
    mega_pkg.__path__ = [str(REPO / "weave_moe" / "mega")]
    monkeypatch.setitem(sys.modules, mega_pkg.__name__, mega_pkg)

    # Load real pure-Python mega submodules without requiring compiled _C.
    for sub in ("knobs", "precision", "costmodel"):
        spec = importlib.util.spec_from_file_location(
            f"_dg_corr_test.mega.{sub}", REPO / "weave_moe" / "mega" / f"{sub}.py"
        )
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, mod)
        spec.loader.exec_module(mod)
        setattr(mega_pkg, sub, mod)

    spec = importlib.util.spec_from_file_location(
        "_dg_corr_test.mega", REPO / "weave_moe" / "mega" / "__init__.py"
    )
    mega_mod = importlib.util.module_from_spec(spec)
    mega_mod.__path__ = [str(REPO / "weave_moe" / "mega")]
    monkeypatch.setitem(sys.modules, spec.name, mega_mod)
    spec.loader.exec_module(mega_mod)
    # Keep GPU arch detection deterministic (SM103/B300) without torch CUDA.
    monkeypatch.setattr(mega_mod._precision, "current_gpu_arch", lambda device=None: None)
    return mega_mod, pkg._C, events


# ---------------------------------------------------------------------------
# CORR-05: D1 ready-group multi-group loop, multi-word bitmap reads, 4-bit
# rank guard, and full 28-bit descriptor mask when D7 local dedup is inactive.
# ---------------------------------------------------------------------------


def test_corr05_d1_multi_group_loop_and_multi_word_bitmap():
    cuh = _read("weave_moe/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh")
    sched = _read("weave_moe/include/deep_gemm/scheduler/mega_moe.cuh")
    hpp = _read("csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp")

    # 1. Must not use the broken 2-group-only `g1 = g0 + 1u; add1 = end_slot - g0_end` logic.
    assert "const uint32_t g1 = g0 + 1u;" not in cuh
    assert "for (uint32_t g = g0; g <= g_last; ++g)" in cuh

    # 2. Both D1 ready-bitmap consumers (kernel dispatch + scheduler) must sum
    #    __popcll across all bitmap words instead of reading only word 0.
    assert "workspace.get_d1_ready_bitmap_word_ptr(expert_idx, 0)" not in cuh
    assert "workspace.get_d1_ready_bitmap_word_ptr(expert_idx, 0)" not in sched
    assert "workspace.get_d1_ready_bitmap_word_ptr(expert_idx, w)" in cuh
    assert "workspace.get_d1_ready_bitmap_word_ptr(expert_idx, w)" in sched

    # 3. 4-bit rank_idx guard (static assert in kernel + host assert when d1_g > 0).
    assert "kNumRanks <= 16u" in cuh
    assert "args.num_ranks <= 16" in hpp

    # 4. Descriptor unpack must not silently truncate to 18 bits when D7 local dedup is off.
    assert "kD7LocalDedupActive ? (desc & 0x0003ffffu) : (desc & 0x0fffffffu)" in cuh


# ---------------------------------------------------------------------------
# CORR-07.1: activation="situ" must fail closed until kernel implements SiTU.
# ---------------------------------------------------------------------------


def test_corr07_1_situ_rejected_in_python_and_cpp(monkeypatch):
    mega, _C, _ = _load_mega_with_fakes(monkeypatch)
    group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0, barrier=lambda: None)

    with pytest.raises((NotImplementedError, ValueError)):
        mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4", activation="situ")

    with pytest.raises((NotImplementedError, ValueError)):
        mega.transform_weights_for_mega_moe(None, None, activation="situ")

    buf = mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4", activation="swiglu")
    with pytest.raises((NotImplementedError, ValueError)):
        mega.fp8_fp4_mega_moe(
            _FakeTensor((16, 512)), (None, None), (None, None), buf,
            activation="situ", situ_beta=1.0, situ_linear_beta=1.0,
        )
    _C.fp8_fp4_mega_moe.assert_not_called()

    # C++ entry points must also fail closed on "situ".
    api_hpp = _read("csrc/apis/mega_moe.hpp")
    impl_hpp = _read("csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp")
    assert 'activation == "swiglu" or (mma_type == "fp8xfp4" and activation == "situ")' not in api_hpp
    assert 'activation == "swiglu" or activation == "situ"' not in api_hpp
    assert "DG_HOST_ASSERT(not use_situ" in impl_hpp


# ---------------------------------------------------------------------------
# CORR-04: from_blob views retain underlying buffer storage, destroy() clears
# all 12 views, and cross-layout base reuse synchronizes, zeros, and barriers.
# ---------------------------------------------------------------------------


def test_corr04_destroy_clears_all_views_and_base_reuse_zeros(monkeypatch):
    events = []
    mega, _C, _ = _load_mega_with_fakes(monkeypatch, events=events)
    group = types.SimpleNamespace(
        size=lambda: 2, rank=lambda: 0, barrier=lambda: events.append("barrier")
    )

    base = mega.SymmBuffer(group, 4, 3840, 2, 512, 256, mma_type="fp8xfp4")
    events.clear()

    # Identical layout reuse must NOT redundantly zero the buffer.
    same = mega.SymmBuffer(group, 4, 3840, 2, 512, 256, mma_type="fp8xfp4", base=base)
    assert "zero_" not in events

    # Different layout reuse MUST synchronize, zero, and barrier.
    events.clear()
    shrunk = mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4", base=base)
    assert "zero_" in events
    assert "synchronize" in events
    assert "barrier" in events
    z_idx = events.index("zero_")
    assert events.index("synchronize") < z_idx
    assert any(i > z_idx and e == "synchronize" for i, e in enumerate(events))
    assert any(i > z_idx and e == "barrier" for i, e in enumerate(events))

    # destroy() must clear ALL 12 view attributes plus buffer/handle/group.
    shrunk.destroy()
    for attr in (
        "handle", "buffer", "group",
        "x", "x_sf", "topk_idx", "topk_weights",
        "shared_l1_acts", "shared_l1_acts_sf",
        "shared_l2_acts", "shared_l2_acts_sf",
        "l1_acts", "l1_acts_sf", "l2_acts", "l2_acts_sf",
    ):
        assert getattr(shrunk, attr) is None, f"SymmBuffer.destroy() leaked {attr}"

    same.destroy()
    base.destroy()

    # C++ slice functions must not use deleter-less torch::from_blob directly.
    for rel in ("csrc/apis/mega_moe.hpp", "csrc/apis/nvfp4_mega_moe.hpp", "csrc/apis/sm90_mega.hpp"):
        src = _read(rel)
        assert "torch::from_blob(" not in src, f"deleter-less torch::from_blob still in {rel}"
        assert "make_buffer_view(" in src
    helper = _read("csrc/apis/mega_moe_buffer_view.hpp")
    assert "[keep = buffer]" in helper


# ---------------------------------------------------------------------------
# CORR-03: Allocation-time layout parameters (num_ring_tokens,
# num_sf_ring_tokens) are saved on SymmBuffer and forwarded to launch; launch
# must not re-derive buffer offsets from WEAVE_RING_BLOCKS / WEAVE_BLOCK_M.
# ---------------------------------------------------------------------------


def test_corr03_persists_layout_params_to_launch(monkeypatch):
    mega, _C, _ = _load_mega_with_fakes(monkeypatch, ring_tokens=7680, sf_ring_tokens=15360)
    group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0, barrier=lambda: None)

    buf = mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4")
    assert getattr(buf, "num_ring_tokens", None) == 7680
    assert getattr(buf, "num_sf_ring_tokens", None) == 15360

    y = _FakeTensor((16, 512))
    mega.fp8_fp4_mega_moe(y, (None, None), (None, None), buf)
    assert _C.fp8_fp4_mega_moe.called
    kw = _C.fp8_fp4_mega_moe.call_args.kwargs
    assert kw.get("num_ring_tokens") == 7680
    assert kw.get("num_sf_ring_tokens") == 15360

    mega.bf16_mega_moe(y, None, None, buf)
    assert _C.bf16_mega_moe.called
    kw_bf16 = _C.bf16_mega_moe.call_args.kwargs
    assert kw_bf16.get("num_ring_tokens") == 7680

    # C++ launch entries must accept explicit layout params and slice without env lookup.
    api_hpp = _read("csrc/apis/mega_moe.hpp")
    nv_hpp = _read("csrc/apis/nvfp4_mega_moe.hpp")
    heur_hpp = _read("csrc/jit_kernels/heuristics/mega_moe.hpp")
    assert "num_ring_tokens_opt" in api_hpp
    assert "num_ring_tokens_opt" in nv_hpp
    assert "build_mega_moe_buffer_and_slicer(" in api_hpp
    assert "build_mega_moe_buffer_and_slicer(" in nv_hpp
    assert "num_ring_tokens % block_m == 0" in heur_hpp


# ---------------------------------------------------------------------------
# CORR-09.1: SymmBuffer and SM90SymmBuffer init order must be
# zero_() -> torch.cuda.synchronize() -> group.barrier().
# ---------------------------------------------------------------------------


def test_corr09_1_symm_buffer_init_sync_before_barrier(monkeypatch):
    events = []
    mega, _C, _ = _load_mega_with_fakes(monkeypatch, events=events)
    group = types.SimpleNamespace(
        size=lambda: 2, rank=lambda: 0, barrier=lambda: events.append("barrier")
    )

    events.clear()
    b1 = mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4")
    assert events == ["zero_", "synchronize", "barrier"], f"SymmBuffer init order wrong: {events}"
    b1.destroy()

    events.clear()
    b2 = mega.SM90SymmBuffer(group, 4, 128, 2, 512, 256)
    assert events == ["zero_", "synchronize", "barrier"], f"SM90SymmBuffer init order wrong: {events}"
    b2.destroy()


# ---------------------------------------------------------------------------
# CORR-09.3: SM90 split-L2 recv count spin must use ld_acq_sys and timeout.
# ---------------------------------------------------------------------------


def test_corr09_3_sm90_recv_count_spin_uses_acquire_and_timeout():
    cuh = _read("weave_moe/include/deep_gemm/impls/sm90_fp8_mega_moe.cuh")
    assert "ptx::ld_volatile(workspace.get_expert_recv_count_sum_ptr(e))" not in cuh
    # Confirm the split-L2 branch spins with ld_acq_sys and kNumTimeoutCycles.
    m = re.search(
        r"while\s*\(static_cast<uint32_t>\(v >> 32\) != kNumSMs \* kNumRanks\)",
        cuh,
    )
    assert m is not None
    window = cuh[max(0, m.start() - 350) : m.end()]
    assert "ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(e))" in window
    assert "comm::kNumTimeoutCycles" in window


# ---------------------------------------------------------------------------
# CORR-11.1 & CORR-11.2: Shared NVIDIA MegaMoE argument validation across all
# 4 entries, and per-device sync-free locality_domain cache.
# ---------------------------------------------------------------------------


def test_corr11_shared_validation_and_per_device_locality_domain():
    val_hpp = _read("csrc/apis/mega_moe_validation.hpp")
    assert "validate_mega_moe_common_args(" in val_hpp
    assert "a.y.dim() == 2" in val_hpp
    assert "a.y.is_cuda()" in val_hpp
    assert "torch::kBFloat16" in val_hpp
    assert "a.y.is_contiguous()" in val_hpp
    assert "a.hidden > 0 and a.intermediate_hidden > 0" in val_hpp
    assert "layout::kNumMaxRanks" in val_hpp
    assert "a.sym_buffer_ptrs[a.rank_idx] == reinterpret_cast<int64_t>(a.sym_buffer.data_ptr())" in val_hpp

    # All 4 NVIDIA entry points must call the shared validator.
    mega_hpp = _read("csrc/apis/mega_moe.hpp")
    nv_hpp = _read("csrc/apis/nvfp4_mega_moe.hpp")
    sm90_hpp = _read("csrc/apis/sm90_mega.hpp")
    assert mega_hpp.count("validate_mega_moe_common_args(") >= 2
    assert nv_hpp.count("validate_mega_moe_common_args(") >= 1
    assert sm90_hpp.count("validate_mega_moe_common_args(") >= 1

    # CORR-11.2: locality_domain must cache per device, drop `.item()`/`.nonzero()`
    # from the default balanced path, and handle non-multiple-of-4 SM counts.
    loc_hpp = _read("csrc/apis/locality_domain.hpp")
    loc_code = "\n".join(line.split("//", 1)[0] for line in loc_hpp.splitlines())
    rt_hpp = _read("csrc/runtime/runtime.hpp")
    assert "balanced_sm_locality_domains_by_device" in rt_hpp
    assert "locality_domain_mutex" in rt_hpp
    assert "currentStreamCaptureStatusMayInitCtx()" in loc_code
    assert ".item<int64_t>()" not in loc_code
    assert ".nonzero()" not in loc_code
    assert "DG_HOST_ASSERT(num_sms % (kNumSMsPerTPC * kNumDeviceLocalityDomains) == 0);" not in loc_code


# ---------------------------------------------------------------------------
# CORR-10: 64-bit workspace offset math, overflow guards for the remaining
# 32-bit capacity fields, narrow-bitfield guards, and the SM90 BLOCK_M envelope.
# The numeric behaviour is covered by tests/test_corr10_layout_offsets.py.
# ---------------------------------------------------------------------------


def test_corr10_widened_offsets_and_capacity_guards():
    sm100 = _read("weave_moe/include/deep_gemm/layout/mega_moe.cuh")
    sm90 = _read("weave_moe/include/deep_gemm/layout/nv_moe_workspace.cuh")

    # 1. `E_local * R * (R * S_max)` element indices must be computed in 64 bits.
    for src in (sm100, sm90):
        assert "expert_idx * (num_ranks * num_max_recv_tokens_per_expert)" not in src
        assert "static_cast<uint64_t>(expert_idx) * num_ranks * num_max_recv_tokens_per_expert" in src
        assert "static_cast<uint64_t>(rank_idx) * num_experts_per_rank + expert_idx" in src

    # 2. Byte-size accumulators must not multiply two uint32 counts first.
    assert "num_experts_per_rank * num_ranks * num_max_recv_tokens_per_expert * sizeof(int)" not in sm90
    assert "get_num_scatter_slots() * get_max_scatter_chunks() * sizeof(uint32_t)" not in sm90
    assert "get_num_scatter_chunk_count_words()" in sm90

    # 3. Remaining 32-bit capacity fields are guarded, not silently truncated.
    for src in (sm100, sm90):
        assert "get_num_max_pool_tokens<uint64_t>(" in src
    assert "DG_UNIFIED_ASSERT(d7_queue_capacity_raw <= 0xffffffffull);" in sm100

    # 4. `S_max * R * topk` is derived in 64 bits with a representability guard.
    for rel in ("csrc/apis/mega_moe.hpp", "csrc/apis/nvfp4_mega_moe.hpp"):
        api = _read(rel)
        assert "num_max_tokens_per_rank * num_ranks * num_active_topk" not in api
        assert "static_cast<int64_t>(num_max_tokens_per_rank) * num_ranks * num_active_topk" in api
        assert "num_max_routed_tokens <= std::numeric_limits<int>::max()" in api

    # 5. D4 ready queue: 7-bit expert / 12-bit block fields and the aliased queue.
    impl = _read("weave_moe/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh")
    assert 'DG_STATIC_ASSERT(kNumExpertsPerRank <= 128u' in impl
    assert 'DG_STATIC_ASSERT(kNumRingBlocks <= 4096u' in impl
    assert 'DG_STATIC_ASSERT(BLOCK_M >= 2u * layout::kMinCandidateBlockM' in impl
    impl_hpp = _read("csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp")
    assert "if (d4_readyq != 0) {" in impl_hpp
    assert "args.num_experts / args.num_ranks <= 128" in impl_hpp

    # 6. D4 LUT: runtime guards on the actual packed fields (all branches).
    sched = _read("weave_moe/include/deep_gemm/scheduler/mega_moe.cuh")
    assert "DG_DEVICE_ASSERT(num_total_m_blocks <= 0xfffu);" in sched
    assert "DG_DEVICE_ASSERT(tok <= 0xfffffu);" in sched
    assert "DG_DEVICE_ASSERT(math::ceil_div(tok, select_expert_bm<BLOCK_M>(tok)) <= 0xffu);" in sched

    # 7. SM90 BLOCK_M must stay inside the pool padding / ring alignment envelope.
    sm90_heur = _read("csrc/jit_kernels/heuristics/sm90_mega_moe.hpp")
    assert "one_of({0, 16, 32, 64, 80, 96, 128, 192, 240, 256});" not in sm90_heur
    assert "one_of({0, 8, 16, 32, 64, 96, 128, 192});" in sm90_heur
    sm90_impl = _read("csrc/jit_kernels/impls/sm90_fp8_mega_moe.hpp")
    assert "bm <= layout::nv_moe::kMaxCandidateBlockM" in sm90_impl
    assert "layout::nv_moe::kLCMCandidateBlockM % bm == 0" in sm90_impl


# ---------------------------------------------------------------------------
# CORR-06: the tile profiler must write into a dedicated, capacity-bounded
# buffer, never into `cumulative_local_expert_recv_stats`.
# ---------------------------------------------------------------------------


def test_corr06_tile_profiler_uses_bounded_dedicated_buffer(monkeypatch):
    cuh = _read("weave_moe/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh")
    hpp = _read("csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp")
    api = _read("csrc/apis/mega_moe.hpp")

    # 1. The magic scheduler-coupled trigger is gone.
    assert "(DG_SHARED_L2_EARLY_BLOCKS == 77u)" not in cuh

    # 2. No record site may target the recv-stats tensor any more.
    assert "tile_prof::record(cumulative_local_expert_recv_stats" not in cuh
    assert cuh.count("tile_prof::record(tile_prof_buf, tile_prof_max_records, ") >= 20

    # 3. Device-side bound: the slot is computed in 64 bits and checked.
    assert "const uint64_t slot = (static_cast<uint64_t>(sm_idx) * kMaxWarpsPerSM + warp_idx)" in cuh
    assert "if (slot < max_records) {" in cuh

    # 4. The kernel takes the buffer and its capacity, and the host passes both.
    assert "int* tile_prof_buf," in cuh
    assert "const uint32_t tile_prof_max_records," in cuh
    assert hpp.count("args.tile_prof_buf,") == 2
    assert hpp.count("args.tile_prof_max_records,") == 2
    assert ".tile_prof_buf = tile_prof_buf_ptr," in hpp
    assert ".tile_prof_max_records = tile_prof_max_records," in hpp

    # 5. Host validates the dedicated buffer and derives the capacity from it.
    assert "pb.scalar_type() == torch::kInt" in hpp
    assert "const int64_t capacity = (pb.numel() - kHeaderWords) / kWordsPerRecord;" in hpp
    assert "DG_HOST_ASSERT(profiler_max_records <= capacity);" in hpp
    assert "args.tile_prof_buf != nullptr" in hpp

    # 6. The Python entry point can actually hand a buffer down.
    mega, _C, _ = _load_mega_with_fakes(monkeypatch)
    group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0, barrier=lambda: None)
    buf = mega.SymmBuffer(group, 4, 1920, 2, 512, 256, mma_type="fp8xfp4")
    prof = _FakeTensor((1024 + 4 * 64,))
    mega.fp8_fp4_mega_moe(_FakeTensor((16, 512)), (None, None), (None, None), buf,
                          profiler_buf=prof, profiler_max_records=64)
    kw = _C.fp8_fp4_mega_moe.call_args.kwargs
    assert kw.get("profiler_buf") is prof
    assert kw.get("profiler_max_records") == 64
    assert 'pybind11::arg("profiler_buf")' in api
    assert 'pybind11::arg("profiler_max_records")' in api


# ---------------------------------------------------------------------------
# Decoupled GEMM1/GEMM2 BLOCK_M and 20-warp (dispatch/scatter warps = 8)
# deadlock and TMEM overlap correctness contracts.
# ---------------------------------------------------------------------------


def test_deadlock_20warp_cta_register_pool_cap():
    cuh = _read("weave_moe/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh")

    # CTA register pool must be derived from __launch_bounds__(kNumThreads, 1)
    # rather than hardcoded 64512 (which exceeds 640 * 96 = 61440 for 20-warp).
    assert "kLaunchMaxRegsPerThread = (65536u / kNumThreads) & ~7u;" in cuh
    assert "kMaxCtaRegisters = kNumThreads * kLaunchMaxRegsPerThread - 1024u;" in cuh
    assert "(kMaxCtaRegisters - kAutoDispRegs * kNumDispatchThreads - kAutoNonEpiRegs * kNumNonEpilogueThreads)" in cuh
    assert "kNumEpilogueRegisters * kNumEpilogueThreads <= kMaxCtaRegisters" in cuh
    assert "kNumDispatchRegisters <= kLaunchMaxRegsPerThread" in cuh
    assert "kNumEpilogueRegisters >= kLaunchMaxRegsPerThread" in cuh
    # WEAVE_REG_BALANCE must not force 64/56/192 (72704 regs) onto 20-warp CTAs.
    assert "(WEAVE_REG_BALANCE != 0 and not kUseMoreEpilogueRegisters and not kD2Is20Warp)" in cuh


def test_deadlock_dyn_epi_overlap_barrier_all_warpgroups():
    cuh = _read("weave_moe/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh")

    # Under DG_D3_DYN_EPI > 0 both epilogue warpgroups share [0..valid_m), so
    # overlap_empty_barriers must expect all epilogue threads from both CTAs.
    assert "constexpr bool kOverlapBarrierAllEpiWgs = (DG_D3_DYN_EPI > 0);" in cuh
    assert "kOverlapBarrierAllEpiWgs ? (2u * kNumEpilogueThreads) : (2u * 128u)" in cuh
    # No unguarded WG-only overlap arrive inside the DG_D3_DYN_EPI > 0 branches.
    assert cuh.count("if (DG_D3_DYN_EPI > 0 or (accum_stage_idx == 0u ? (epilogue_wg_idx == kNumEpilogueWarpgroups - 1u) : (epilogue_wg_idx == 0u)))") == 3


def test_deadlock_decoupled_scheduler_and_host_guards():
    sched = _read("weave_moe/include/deep_gemm/scheduler/mega_moe.cuh")
    heur = _read("csrc/jit_kernels/heuristics/mega_moe.hpp")
    impl_hpp = _read("csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp")
    api = _read("csrc/apis/mega_moe.hpp")
    ptx = _read("weave_moe/include/deep_gemm/ptx/ld_st.cuh")

    # 1. CAS-bounded pool-block-aware decoupled scheduler replaces fixed ratio.
    assert "atom.global.cas.b32" in ptx
    assert "uint32_t try_claim_task_lt(" in sched
    assert "uint32_t tile_to_pool_block(" in sched
    assert "uint32_t pool_block_to_tile_end(" in sched
    assert "interleave_l1_credit" not in sched
    assert "if constexpr (kL2KBlockDep != 0u and not kSubTileActive)" in sched

    # 2. Odd SF TMEM column sub-tiles (e.g. 32x*, 96x192, 192x96) and
    #    EPI_REG_STAGES >= 2 with dynamic epilogue rejected pre-launch on host.
    assert "lo % 64 != 0" in heur
    assert "kTileBML1 % 64u == 0u or kTileBML1 == BLOCK_M" in sched
    assert "kTileBML2 % 64u == 0u or kTileBML2 == BLOCK_M" in sched
    assert "knobs.epi_reg_stages >= 2u and codegen.dyn_epi != 0" in heur

    # 3. Locality domains require num_sms % 4 == 0 and ring alignment uses std::lcm.
    assert "args.launch_args.grid_dim.first % 4 == 0" in impl_hpp
    assert "ring_alignment = static_cast<int>(std::lcm(" in api


def test_arch01_set_num_sms_unified_and_jit_cache_mutex():
    cfg_hpp = _read("csrc/apis/config.hpp")
    cache_hpp = _read("csrc/jit/cache.hpp")
    impl_hpp = _read("csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp")
    sm90_api = _read("csrc/apis/sm90_mega.hpp")

    assert "runtime->set_num_sms(new_num_sms);" in cfg_hpp
    assert "device_runtime->set_num_sms(new_num_sms);" in cfg_hpp
    assert "std::mutex mutex_;" in cache_hpp
    assert "std::lock_guard<std::mutex> lock(mutex_);" in cache_hpp
    assert "const auto num_sms = runtime->get_num_sms();" in impl_hpp
    assert "device_runtime->get_num_sms()" not in impl_hpp
    # Fast plan must run before slice(sym_buffer) so hits avoid 8 view allocations.
    assert sm90_api.index("try_launch_weave_sm90_sm90_fast_plan(") < sm90_api.index("= slice(sym_buffer);")


def test_heapfix_process_exit_guard_covers_all_tus():
    exit_hpp = _read("csrc/utils/process_exit.hpp")
    dev_rt = _read("csrc/jit/device_runtime.hpp")
    rt = _read("csrc/runtime/runtime.hpp")
    v2_rt = _read("csrc/v2/runtime/runtime.hpp")
    v2_cpp = _read("csrc/apis/mega_moe_v2.cpp")
    v2_heur_rt = _read("csrc/v2/jit_kernels/heuristics/runtime.hpp")

    # Inline singletons ensure one shared exit flag across python_api.cpp, mega_moe_v2.cpp, python_api_v2.cpp.
    assert "inline std::atomic<bool>& process_exiting_flag()" in exit_hpp
    assert "inline void register_process_exit_flag()" in exit_hpp
    assert "inline bool process_exiting()" in exit_hpp

    # Both cuBLASLt-owning singletons register exit flag and skip cublasLtDestroy during process exit.
    for src in (dev_rt, rt):
        assert '#include "../utils/process_exit.hpp"' in src
        assert "register_process_exit_flag();" in src
        assert "not process_exiting()" in src

    # v2 translation units reuse the shared protected runtime singleton and own no raw cuBLASLt handles.
    assert "inline auto runtime = deep_jit::LazyInit<Runtime>" in rt
    assert '#include "../../runtime/runtime.hpp"' in v2_rt
    assert '#include "../runtime/runtime.hpp"' in v2_cpp
    for src in (v2_rt, v2_cpp, v2_heur_rt):
        assert "cublasLtCreate" not in src
        assert "cublasLtDestroy" not in src








