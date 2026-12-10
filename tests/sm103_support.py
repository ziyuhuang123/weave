"""Offline SM103 toolchain helpers: real nvcc cubins and g++ host libraries."""
import ctypes
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backends" / "sm103"
INCLUDE = BACKEND / "include"
ARCH = "sm_103a"


def _ptxas_module():
    spec = importlib.util.spec_from_file_location(
        "weave_check_ptxas", ROOT / "tools" / "ci" / "check_ptxas.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ptxas(source, arch=ARCH):
    return _ptxas_module().inspect(source, arch, (INCLUDE,))


def assert_zero_spill(result, label):
    assert result["fresh_compile"] is True, label
    assert result["stack_bytes"] == 0, f"{label}: {result['stack_bytes']} stack bytes"
    assert result["spill_bytes"] == 0, f"{label}: {result['spill_bytes']} spill bytes"


def build_host(tmp_path, name, body, include=INCLUDE):
    from weave.jit.compiler import JitCompiler

    source = tmp_path / f"{name}.cpp"
    source.write_text(body, encoding="utf-8")
    compiler = JitCompiler(cache_dir=tmp_path / "host_cache")
    result = compiler.compile_shared(source, [include])
    assert compiler.verify(result)
    return ctypes.CDLL(str(result.artifact))


def fptr(array):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def iptr(array):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_int))