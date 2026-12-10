import hashlib
from pathlib import Path

import pytest

from weave.jit.compiler import JitCompiler
from weave.jit.include_parser import parse_closure

ROOT = Path(__file__).resolve().parents[1]


def write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def header_tree(tmp_path):
    include = tmp_path / "include"
    write(include, "weave/a.cuh", "#pragma once\n#include <weave/b.cuh>\nconstexpr int A = 1;\n")
    write(include, "weave/b.cuh", "#pragma once\n#include <weave/c.cuh>\nconstexpr int B = 2;\n")
    write(include, "weave/c.cuh", "#pragma once\nconstexpr int C = 3;\n")
    source = write(tmp_path, "probe.cu", '#include <weave/a.cuh>\nint x = A + B + C;\n')
    return include, source


def test_closure_recurses_and_hashes_every_header(tmp_path):
    include, source = header_tree(tmp_path)
    closure = parse_closure(source, [include])
    assert [p.name for p in closure.files] == ["probe.cu", "a.cuh", "b.cuh", "c.cuh"]
    assert set(closure.digests) == {"probe.cu", "weave/a.cuh", "weave/b.cuh", "weave/c.cuh"}
    assert closure.headers == tuple(closure.files[1:])
    first = closure.sha256
    write(include, "weave/b.cuh", "#pragma once\n#include <weave/c.cuh>\nconstexpr int B = 99;\n")
    second = parse_closure(source, [include])
    assert second.sha256 != first
    assert second.digests["weave/b.cuh"] != closure.digests["weave/b.cuh"]
    assert second.digests["weave/c.cuh"] == closure.digests["weave/c.cuh"]


@pytest.mark.parametrize("body,message", [
    ('#include "weave/a.cuh"\n', "strict"),
    ("#include  <weave/a.cuh>\n", "strict"),
    ("#include<weave/a.cuh>\n", "strict"),
    ("   #include <weave/a.cuh>\n", "strict"),
    ("#include <weave/missing.cuh>\n", "dangling"),
])
def test_strict_include_rejections(tmp_path, body, message):
    include = tmp_path / "include"
    write(include, "weave/a.cuh", "#pragma once\n")
    source = write(tmp_path, "bad.cu", body)
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        parse_closure(source, [include])


def test_include_cycle_is_rejected(tmp_path):
    include = tmp_path / "include"
    write(include, "weave/a.cuh", '#include <weave/b.cuh>\n')
    write(include, "weave/b.cuh", '#include <weave/a.cuh>\n')
    source = write(tmp_path, "probe.cu", '#include <weave/a.cuh>\n')
    with pytest.raises(ValueError, match="include cycle"):
        parse_closure(source, [include])


def cuda_tree(tmp_path):
    include = tmp_path / "include"
    write(include, "weave/probe.cuh", "#pragma once\n"
          "__device__ __forceinline__ float weave_scale(float x) { return x * 2.0f; }\n")
    source = write(tmp_path, "probe.cu",
                   "#include <weave/probe.cuh>\n"
                   "__global__ void probe(float* out) { out[threadIdx.x] = weave_scale(out[threadIdx.x]); }\n")
    return include, source


def test_real_nvcc_cubin_spill_and_sha_fingerprint(tmp_path):
    include, source = cuda_tree(tmp_path)
    compiler = JitCompiler(cache_dir=tmp_path / "cache", arch="sm_90")
    first = compiler.compile_cubin(source, [include])
    assert first.cached is False
    assert first.spill_bytes == 0
    assert first.artifact.suffix == ".cubin" and first.artifact.is_file()
    assert first.artifact_sha256 == hashlib.sha256(first.artifact.read_bytes()).hexdigest()
    assert compiler.verify(first)
    second = compiler.compile_cubin(source, [include])
    assert second.cached is True and second.key == first.key
    assert second.artifact_sha256 == first.artifact_sha256


def test_header_edit_invalidates_cache(tmp_path):
    include, source = cuda_tree(tmp_path)
    compiler = JitCompiler(cache_dir=tmp_path / "cache", arch="sm_90")
    first = compiler.compile_cubin(source, [include])
    write(include, "weave/probe.cuh", "#pragma once\n"
          "__device__ __forceinline__ float weave_scale(float x) { return x * 3.0f; }\n")
    rebuilt = compiler.compile_cubin(source, [include])
    assert rebuilt.cached is False
    assert rebuilt.key != first.key
    assert rebuilt.artifact_sha256 != first.artifact_sha256
    assert compiler.verify(first) and compiler.verify(rebuilt)


def test_tampered_artifact_is_rebuilt(tmp_path):
    include, source = cuda_tree(tmp_path)
    compiler = JitCompiler(cache_dir=tmp_path / "cache", arch="sm_90")
    first = compiler.compile_cubin(source, [include])
    first.artifact.write_bytes(b"not a cubin")
    rebuilt = compiler.compile_cubin(source, [include])
    assert rebuilt.cached is False
    assert rebuilt.artifact_sha256 == first.artifact_sha256  # deterministic rebuild restored it
    assert hashlib.sha256(rebuilt.artifact.read_bytes()).hexdigest() == rebuilt.artifact_sha256
    assert compiler.verify(rebuilt)


def test_compile_flags_participate_in_cache_key(tmp_path):
    include, source = cuda_tree(tmp_path)
    compiler = JitCompiler(cache_dir=tmp_path / "cache", arch="sm_90")
    a = compiler.compile_cubin(source, [include])
    b = compiler.compile_cubin(source, [include], ["-DWEAVE_EXTRA=1"])
    assert a.key != b.key


def test_shared_library_freshness_and_header_invalidation(tmp_path):
    include = tmp_path / "include"
    write(include, "weave/probe.hpp", "#pragma once\ninline float weave_host(float x) { return x * 4.0f; }\n")
    source = write(tmp_path, "probe.cpp",
                   '#include <weave/probe.hpp>\nextern "C" float probe(float x) { return weave_host(x); }\n')
    compiler = JitCompiler(cache_dir=tmp_path / "cache")
    first = compiler.compile_shared(source, [include])
    assert first.cached is False and first.artifact.suffix == ".so" and first.artifact.is_file()
    assert compiler.verify(first)
    second = compiler.compile_shared(source, [include])
    assert second.cached is True and second.key == first.key
    write(include, "weave/probe.hpp", "#pragma once\ninline float weave_host(float x) { return x * 5.0f; }\n")
    rebuilt = compiler.compile_shared(source, [include])
    assert rebuilt.cached is False and rebuilt.key != first.key
    assert compiler.verify(rebuilt)