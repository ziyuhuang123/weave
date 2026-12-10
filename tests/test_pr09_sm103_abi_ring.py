from pathlib import Path

import pytest

from weave.jit.include_parser import parse_closure
from sm103_support import INCLUDE, assert_zero_spill, build_host, ptxas

ROOT = Path(__file__).resolve().parents[1]
SM103 = Path(__file__).resolve().parent.parent / "backends" / "sm103" / "include"
ABI = SM103 / "weave" / "sm103" / "abi_types.cuh"
RING = SM103 / "weave" / "sm103" / "ring_buffer.cuh"


def test_angle_bracket_closure_covers_abi_and_ring():
    for source in (ABI, RING):
        closure = parse_closure(source, [INCLUDE])
        assert closure.files[0] == source
        assert all(p.is_file() for p in closure.files)
        text = source.read_text(encoding="utf-8")
        assert '#include "' not in text
        assert "\t" not in text
    ring = parse_closure(RING, [INCLUDE])
    assert "weave/sm103/abi_types.cuh" in ring.digests
    assert ring.sha256 == parse_closure(RING, [INCLUDE]).sha256


def test_real_nvcc_abi_and_ring_probe_zero_spill():
    source = """
#include <weave/sm103/abi_types.cuh>
#include <weave/sm103/ring_buffer.cuh>
__global__ void abi_probe(weave::sm103::DeviceWeaveArgs* out) {
  weave::sm103::HostWeavePlan p{4, 128, 256, 512, 8, 1, 2048, 1, 4, 8, 1, 0, 4};
  weave::sm103::DeviceWeaveArgs a = weave::sm103::pack_device_args(p);
  if (threadIdx.x == 0) out[0] = a;
}
"""
    result = ptxas(source)
    assert_zero_spill(result, "abi+ring")
    assert "Used" in result["log"]


HOST = r"""
#include <weave/sm103/abi_types.cuh>
#include <weave/sm103/ring_buffer.cuh>
using namespace weave::sm103;
extern "C" int sm103_args_size() { return static_cast<int>(sizeof(DeviceWeaveArgs)); }
extern "C" int sm103_pack_magic(int dedup, int bytes, int owner, int comm) {
    HostWeavePlan p{4, 128, 256, 512, 8, dedup, bytes, 1, comm, 8, owner, 0, 4};
    return static_cast<int>(pack_device_args(p).magic);
}
extern "C" int sm103_pack_owner(int owner, int comm) {
    HostWeavePlan p{4, 128, 256, 512, 8, 0, 2048, 1, comm, 8, owner, 0, 4};
    return static_cast<int>(pack_device_args(p).scatter_owner_code);
}
extern "C" int sm103_ring_wrap_ok(int slots, int tiles) {
    int state[64] = {0};
    BoundedRingBuffer ring{nullptr, 0, slots, L2KBlockDependency{state, slots}};
    for (int t = 0; t < tiles; ++t) {
        if (!ring.dep.is_free(t)) return 0;
        if (!ring.dep.publish(t)) return 0;
        if (!ring.dep.ready(t)) return 0;
        if (ring.dep.publish(t)) return 0;
        if (t + slots < tiles && ring.dep.is_free(t + slots)) return 0;
        if (!ring.dep.release(t)) return 0;
        if (t + slots < tiles && !ring.dep.is_free(t + slots)) return 0;
    }
    return 1;
}
extern "C" int sm103_ring_pressure_ok(int slots) {
    int state[64] = {0};
    L2KBlockDependency dep{state, slots};
    for (int t = 0; t < slots; ++t) {
        if (!dep.publish(t) || !dep.ready(t)) return 0;
    }
    return dep.is_free(slots) ? 0 : 1;
}
extern "C" int sm103_ring_release_frees(int slots) {
    int state[64] = {0};
    L2KBlockDependency dep{state, slots};
    for (int t = 0; t < slots; ++t) dep.publish(t);
    if (dep.is_free(slots)) return 0;
    if (!dep.release(0)) return 0;
    if (!dep.is_free(slots)) return 0;
    if (!dep.publish(slots)) return 0;
    return dep.ready(slots) ? 1 : 0;
}
extern "C" int sm103_ring_comp(int tokens, int bm, int slots) {
    return ring_hbm_compression_permille(tokens, bm, slots);
}
extern "C" int sm103_reg_pull(int bytes) { return reg_pull_per_lane(bytes); }
"""


@pytest.fixture(scope="module")
def host_lib(tmp_path_factory):
    return build_host(tmp_path_factory.mktemp("pr09"), "pr09_host", HOST)


def test_host_abi_layout_and_plan_mapping(host_lib):
    assert host_lib.sm103_args_size() == 232
    magic = 0x57415645
    assert host_lib.sm103_pack_magic(0, 1024, 1, 0) == magic
    assert host_lib.sm103_pack_magic(1, 4096, 2, 8) == magic
    assert host_lib.sm103_pack_magic(2, 2048, 1, 0) == 0
    assert host_lib.sm103_pack_magic(0, 512, 1, 0) == 0
    assert host_lib.sm103_pack_magic(0, 2048, 9, 0) == 0
    for bad in (1536, 3072, 8192):
        assert host_lib.sm103_pack_magic(0, bad, 1, 0) == 0
    assert host_lib.sm103_pack_owner(0, 0) == 1
    assert host_lib.sm103_pack_owner(0, 4) == 2
    assert host_lib.sm103_pack_owner(1, 4) == 1
    assert host_lib.sm103_pack_owner(2, 0) == 2
    assert host_lib.sm103_reg_pull(1024) == 8
    assert host_lib.sm103_reg_pull(2048) == 16
    assert host_lib.sm103_reg_pull(4096) == 32
    assert host_lib.sm103_reg_pull(1536) == 0


def test_bounded_ring_full_empty_wraparound(host_lib):
    for slots in (1, 2, 4, 8, 13):
        assert host_lib.sm103_ring_wrap_ok(slots, 40) == 1
    assert host_lib.sm103_ring_pressure_ok(4) == 1
    assert host_lib.sm103_ring_release_frees(4) == 1


def test_ring_hbm_compression_is_eight_to_nine_x(host_lib):
    assert host_lib.sm103_ring_comp(8192, 128, 8) == 8000
    assert host_lib.sm103_ring_comp(8192, 112, 8) == 9142
    assert 8000 <= host_lib.sm103_ring_comp(8192, 128, 8) < 9000
    assert host_lib.sm103_ring_comp(0, 128, 8) == 0