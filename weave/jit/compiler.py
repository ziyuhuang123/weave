"""Minimal deterministic JIT: content-keyed cache with real artifact SHA-256 freshness."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .include_parser import parse_closure

SPILL = re.compile(r"(\d+) bytes spill (?:stores|loads)")
NVCC_13_2 = re.compile(r"release\s+13\.2(?:\D|$)")


@dataclass(frozen=True)
class JitResult:
    key: str
    artifact: Path
    cached: bool
    spill_bytes: int
    artifact_sha256: str
    log: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class JitCompiler:
    def __init__(self, cache_dir: str | Path | None = None, nvcc: str = "nvcc",
                 gxx: str = "g++", arch: str = "sm_90"):
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path.cwd() / ".weave_cache" / "jit"
        self.nvcc = nvcc
        self.gxx = gxx
        self.arch = arch
        self._versions: dict[str, str] = {}

    def _version(self, executable: str, cuda: bool = False) -> str:
        if executable not in self._versions:
            proc = subprocess.run([executable, "--version"], text=True, encoding="utf-8",
                                  errors="replace", capture_output=True)
            if proc.returncode != 0:
                raise RuntimeError(f"cannot query {executable} version:\n{proc.stderr}")
            if cuda and not NVCC_13_2.search(proc.stdout):
                raise RuntimeError(f"nvcc 13.2 required, got:\n{proc.stdout}")
            self._versions[executable] = hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest()
        return self._versions[executable]

    def _key(self, kind: str, source: Path, include_dirs: Sequence[Path],
             flags: Sequence[str], executable: str) -> tuple[str, Path, Path, object]:
        closure = parse_closure(source, include_dirs)
        digest = hashlib.sha256()
        parts = [kind.encode(), self._version(executable, cuda=kind == "cubin").encode(),
                 "|".join(flags).encode(), "|".join(str(p) for p in include_dirs).encode(),
                 source.read_bytes(), closure.sha256.encode()]
        for part in parts:
            digest.update(part)
            digest.update(b"\0")
        key = digest.hexdigest()
        return key, self.cache_dir / f"{key}.json", self.cache_dir / f"{key}{'.cubin' if kind == 'cubin' else '.so'}", closure

    def _fresh(self, manifest: Path, artifact: Path) -> dict | None:
        if not manifest.is_file() or not artifact.is_file():
            return None
        try:
            meta = json.loads(manifest.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            return None
        if meta.get("artifact_sha256") != _sha256(artifact):
            return None
        return meta

    def _run(self, kind: str, source: str | Path, include_dirs: Sequence[str | Path],
             extra_flags: Sequence[str]) -> JitResult:
        source = Path(source).resolve()
        include_dirs = tuple(Path(p).resolve() for p in include_dirs)
        flags = (f"-arch={self.arch}", *extra_flags) if kind == "cubin" else ("-O3", "-std=c++17", "-shared", "-fPIC", *extra_flags)
        executable = self.nvcc if kind == "cubin" else self.gxx
        key, manifest, artifact, closure = self._key(kind, source, include_dirs, flags, executable)
        previous = self._fresh(manifest, artifact)
        if previous is not None and (kind != "cubin" or int(previous.get("spill_bytes", -1)) == 0):
            return JitResult(key, artifact, True, int(previous.get("spill_bytes", 0)),
                             previous["artifact_sha256"], "")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="build_", dir=self.cache_dir))
        try:
            built = work / f"artifact{artifact.suffix}"
            if kind == "cubin":
                command = [self.nvcc, f"-arch={self.arch}", "-cubin", "--ptxas-options=-v"]
            else:
                command = [self.gxx, "-O3", "-std=c++17", "-shared", "-fPIC"]
            command.extend(extra_flags)
            for include in include_dirs:
                command.extend(["-I", str(include)])
            command.extend(["-o", str(built), str(source)])
            proc = subprocess.run(command, cwd=work, text=True, encoding="utf-8",
                                  errors="replace", capture_output=True)
            log = proc.stdout + proc.stderr
            if proc.returncode != 0:
                raise RuntimeError(f"{kind} build failed ({proc.returncode}):\n{log}")
            spill_bytes = sum(int(x) for x in SPILL.findall(log))
            if kind == "cubin" and spill_bytes:
                raise RuntimeError(f"cubin has {spill_bytes} spill bytes:\n{log}")
            artifact_sha = _sha256(built)
            os.replace(built, artifact)
            meta = {"key": key, "kind": kind, "source": str(source), "flags": list(flags),
                    "closure_sha256": closure.sha256, "artifact_sha256": artifact_sha,
                    "spill_bytes": spill_bytes, "dependencies": closure.digests}
            temp_meta = work / "manifest.json"
            temp_meta.write_text(json.dumps(meta, indent=2, sort_keys=True),
                                 encoding="utf-8", errors="replace")
            os.replace(temp_meta, manifest)
            return JitResult(key, artifact, False, meta["spill_bytes"], artifact_sha, log)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def compile_cubin(self, source: str | Path, include_dirs: Sequence[str | Path] = (),
                      extra_flags: Sequence[str] = ()) -> JitResult:
        return self._run("cubin", source, include_dirs, extra_flags)

    def compile_shared(self, source: str | Path, include_dirs: Sequence[str | Path] = (),
                       extra_flags: Sequence[str] = ()) -> JitResult:
        return self._run("shared", source, include_dirs, extra_flags)

    def verify(self, result: JitResult) -> bool:
        return (result.artifact.is_file() and _sha256(result.artifact) == result.artifact_sha256
                and (result.artifact.suffix != ".cubin" or result.spill_bytes == 0))