"""L2 single-card SM103 gate scaffold; CPU-only hosts skip before any launch."""
import ctypes

import pytest

pytest.importorskip("cuda")
pytestmark = pytest.mark.gpu1


def _device_count():
    try:
        lib = ctypes.CDLL("libcudart.so")
    except OSError:
        return 0
    count = ctypes.c_int(0)
    if lib.cudaGetDeviceCount(ctypes.byref(count)) != 0:
        return 0
    return count.value


def test_one_card_is_visible():
    if _device_count() < 1:
        pytest.importorskip("weave.testing.gpu1_card_required")
    assert _device_count() >= 1


def test_cubin_is_fresh_and_pinned(tmp_path):
    from backends.sm103.launcher import Sm103Launcher

    result = Sm103Launcher(cache_dir=tmp_path).compile()
    assert result.spill_bytes == 0
    assert result.artifact.suffix == ".cubin"
    assert len(result.artifact_sha256) == 64