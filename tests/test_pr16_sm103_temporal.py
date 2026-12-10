from pathlib import Path

import numpy as np
import pytest

from backends.sm103.launcher import block_m_for, temporal_plan
from sm103_support import (INCLUDE, assert_zero_spill, build_host, iptr, ptxas)
from weave.jit.include_parser import parse_closure
from weave.plan import WeavePlan
from weave.testing.routing import expert_histogram, generate_routing

ROOT = Path(__file__).resolve().parents[1]
MEGAKERNEL = ROOT / "backends" / "sm103" / "include" / "weave" / "sm103" / "megakernel_entry.cuh"
TEMPORAL = ROOT / "backends" / "sm103" / "include" / "weave" / "sm103" / "temporal_sm0_fifo.cuh"


def test_temporal_closure_and_full_megakernel_zero_spill():
    closure = parse_closure(MEGAKERNEL, [INCLUDE])
    assert "weave/sm103/temporal_sm0_fifo.cuh" in closure.digests
    temporal = parse_closure(TEMPORAL, [INCLUDE])
    assert "weave/sm103/scheduler_formula.cuh" in temporal.digests
    result = ptxas("#include <weave/sm103/megakernel_entry.cuh>\n")
    assert_zero_spill(result, "megakernel-temporal")
    assert "weave_sm103_megakernel" in result["log"]


HOST = r"""
#include <weave/sm103/megakernel_entry.cuh>
using namespace weave::sm103;
extern "C" int sm103_v_head_tasks(int v_head, int total) {
    return v_head_tasks(v_head, total);
}
extern "C" int sm103_v_head_done(int completed, int v_head, int total) {
    return v_head_done(completed, v_head, total) ? 1 : 0;
}
extern "C" int sm103_v_head_exit(int v_head, int total) {
    return v_head_exit_task(v_head, total);
}
extern "C" int sm103_ready_groups(int m, int group) { return ready_groups(m, group); }
extern "C" int sm103_ready_rows(int m, int ready, int group) {
    return gemm1_ready_rows(m, ready, group);
}
extern "C" int sm103_block_m(int m) { return gemm1_profile_for_m(m).block_m; }
extern "C" int sm103_formula_count(const int* m_e, int n) {
    return formula_task_count(m_e, n);
}
extern "C" int sm103_task_rows(const int* m_e, int n, int task) {
    return sm0_task_rows(m_e, n, task);
}
extern "C" long long sm103_makespan_dynamic(const int* m_e, int n, int workers) {
    return sm0_makespan_dynamic(m_e, n, workers);
}
extern "C" long long sm103_makespan_static(const int* m_e, int n, int workers) {
    return sm0_makespan_static(m_e, n, workers);
}
extern "C" int sm103_fill(const int* m_e, int n, int start, int* slots, int* head,
                          int* tail, int capacity) {
    return sm0_fill_from_formula(m_e, n, start, slots, head, tail, capacity);
}
extern "C" int sm103_drain(int* slots, int* head, int* tail, int capacity, int* out,
                           int max) {
    Sm0FifoScheduler fifo{slots, head, tail, capacity};
    return sm0_drain(fifo, out, max);
}
extern "C" int sm103_task_at(const int* m_e, int n, int index, int* expert, int* tile) {
    return formula_task_at(m_e, n, index, expert, tile) ? 1 : 0;
}
"""


@pytest.fixture(scope="module")
def host_lib(tmp_path_factory):
    return build_host(tmp_path_factory.mktemp("pr16"), "pr16_host", HOST)


def test_v_head_boundary_is_closed_and_seamless(host_lib):
    assert host_lib.sm103_v_head_tasks(0, 10) == 0
    assert host_lib.sm103_v_head_tasks(3, 10) == 3
    assert host_lib.sm103_v_head_tasks(10, 10) == 10
    assert host_lib.sm103_v_head_tasks(20, 10) == 10
    assert host_lib.sm103_v_head_tasks(-1, 10) == 0
    assert host_lib.sm103_v_head_done(2, 3, 10) == 0
    assert host_lib.sm103_v_head_done(3, 3, 10) == 1
    assert host_lib.sm103_v_head_done(4, 3, 10) == 1
    assert host_lib.sm103_v_head_exit(3, 10) == 3
    assert host_lib.sm103_v_head_exit(0, 10) == 0
    assert host_lib.sm103_v_head_exit(20, 10) == 10


def test_group_readiness_starts_gemm_before_full_expert(host_lib):
    assert host_lib.sm103_ready_groups(100, 16) == 7
    assert host_lib.sm103_ready_groups(1, 16) == 1
    assert host_lib.sm103_ready_groups(0, 16) == 0
    assert host_lib.sm103_ready_rows(100, 15, 16) == 0
    assert host_lib.sm103_ready_rows(100, 16, 16) == 16
    assert host_lib.sm103_ready_rows(100, 47, 16) == 32
    assert host_lib.sm103_ready_rows(100, 48, 16) == 48
    assert host_lib.sm103_ready_rows(100, 100, 16) == 100
    assert host_lib.sm103_ready_rows(10, 5, 16) == 0
    assert host_lib.sm103_ready_rows(10, 10, 16) == 10


def test_sm0_fifo_is_bijective_with_formula_scheduler(host_lib):
    ids = generate_routing(4096, 8, "zipf:1.1", seed=23)
    m_e = expert_histogram(ids, 8).astype(np.int32)
    m_e[0] = 0
    total = host_lib.sm103_formula_count(iptr(m_e), 8)
    assert total == sum(0 if m == 0 else (int(m) + host_lib.sm103_block_m(int(m)) - 1)
                        // host_lib.sm103_block_m(int(m)) for m in m_e)
    slots = np.full(total + 1, -1, dtype=np.int32)
    head = np.zeros(1, dtype=np.int32)
    tail = np.zeros(1, dtype=np.int32)
    assert host_lib.sm103_fill(iptr(m_e), 8, 0, iptr(slots), iptr(head), iptr(tail),
                               total + 1) == total
    assert int(head[0]) == total and int(tail[0]) == 0
    drained = np.full(total + 1, -1, dtype=np.int32)
    assert host_lib.sm103_drain(iptr(slots), iptr(head), iptr(tail), total + 1,
                                iptr(drained), total + 1) == total
    assert list(drained[:total]) == list(range(total))
    seen = set()
    expert = np.zeros(1, dtype=np.int32)
    tile = np.zeros(1, dtype=np.int32)
    for task in drained[:total]:
        assert host_lib.sm103_task_at(iptr(m_e), 8, int(task),
                                      iptr(expert), iptr(tile)) == 1
        seen.add((int(expert[0]), int(tile[0])))
    assert len(seen) == total
    plan = WeavePlan(v_head=5)
    host = temporal_plan(plan, [int(m) for m in m_e], ready_group=4)
    assert host["total_tasks"] == total
    assert host["head_tasks"] == min(5, total)
    assert host["queue"] == list(range(min(5, total), total))
    assert host["scheduler_mode"] == 1


def test_sm0_fifo_capacity_bounds_and_head_prefix(host_lib):
    m_e = np.array([300, 300, 300], dtype=np.int32)
    total = host_lib.sm103_formula_count(iptr(m_e), 3)
    slots = np.full(total + 1, -1, dtype=np.int32)
    head = np.zeros(1, dtype=np.int32)
    tail = np.zeros(1, dtype=np.int32)
    assert host_lib.sm103_fill(iptr(m_e), 3, 0, iptr(slots), iptr(head), iptr(tail), 4) == 4
    drained = np.full(total + 1, -1, dtype=np.int32)
    assert host_lib.sm103_drain(iptr(slots), iptr(head), iptr(tail), 4, iptr(drained),
                                4) == 4
    assert list(drained[:4]) == [0, 1, 2, 3]
    assert host_lib.sm103_fill(iptr(m_e), 3, 1, iptr(slots), iptr(head), iptr(tail),
                               total + 1) == total - 1
    assert host_lib.sm103_drain(iptr(slots), iptr(head), iptr(tail), total + 1,
                                iptr(drained), 4) == 4
    assert list(drained[:4]) == [1, 2, 3, 4]


def test_sm0_fifo_balances_zipf_better_than_static(host_lib):
    ids = generate_routing(4096, 8, "zipf:1.1", seed=29)
    m_e = expert_histogram(ids, 8).astype(np.int32)
    dynamic = host_lib.sm103_makespan_dynamic(iptr(m_e), 8, 4)
    static = host_lib.sm103_makespan_static(iptr(m_e), 8, 4)
    assert dynamic > 0 and static > 0
    assert dynamic * 3 <= static * 2
    assert dynamic < static
    for m in range(1, 513):
        assert host_lib.sm103_block_m(m) == block_m_for(m)