#!/usr/bin/env python3
"""Offline nvcc -cubin --ptxas-options=-v gate with a forced-fresh build directory."""
import argparse, re, shutil, subprocess, sys, tempfile
from pathlib import Path
SPILL = re.compile(r"(\d+) bytes spill stores")
STACK = re.compile(r"(\d+) bytes stack frame")
COMPILE = re.compile(r"Compile time\s*=")
def inspect(source, arch, include_dirs=()):
    work = Path(tempfile.mkdtemp(prefix="weave_ptxas_"))
    try:
        src = work / "probe.cu"; src.write_text(source, encoding="utf-8")
        cmd = ["nvcc", f"-arch={arch}", "-cubin", "--ptxas-options=-v",
               "-o", str(work / "probe.cubin"), str(src)]
        for inc in include_dirs: cmd.extend(["-I", inc])
        proc = subprocess.run(cmd, cwd=work, text=True, capture_output=True)
        log = proc.stdout + proc.stderr
        if proc.returncode != 0:
            raise RuntimeError(f"nvcc failed ({proc.returncode}):\n{log}")
        return {"ok": True, "spill_bytes": sum(int(x) for x in SPILL.findall(log)),
                "stack_bytes": sum(int(x) for x in STACK.findall(log)), "fresh_compile": bool(COMPILE.search(log)), "log": log}
    finally: shutil.rmtree(work, ignore_errors=True)
CLEAN = """
__global__ void clean(const float* __restrict__ x, float* __restrict__ y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  y[i] = x[i] * 2.0f;
}
"""
SPILL_SRC = """
__global__ void spill(const float* __restrict__ in, float* __restrict__ out) {
  float a[512];
  #pragma unroll
  for (int i = 0; i < 512; ++i) a[i] = in[i];
  #pragma unroll
  for (int i = 0; i < 512; ++i) a[i] = a[i] * a[(i + 1) % 512] + a[(i + 7) % 512];
  float s = 0.0f;
  #pragma unroll
  for (int i = 0; i < 512; ++i) s += a[i];
  out[threadIdx.x] = s;
}
"""
def self_test(arch):
    clean, dirty = inspect(CLEAN, arch), inspect(SPILL_SRC, arch)
    ok = clean["spill_bytes"] == 0 and dirty["spill_bytes"] > 0 and clean["fresh_compile"] and dirty["fresh_compile"]
    print(f"[self-test] clean spills={clean['spill_bytes']} negative spills={dirty['spill_bytes']} "
          f"stack={dirty['stack_bytes']} fresh={clean['fresh_compile'] and dirty['fresh_compile']}")
    print("[PASS] zero-spill probe clean, spill negative detected" if ok else "[FAIL] ptxas self-test")
    return 0 if ok else 1
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--source")
    ap.add_argument("--arch", default="sm_90")
    ap.add_argument("--include", action="append", default=[])
    ns = ap.parse_args(argv)
    if ns.self_test:
        return self_test(ns.arch)
    if not ns.source:
        print("[ERROR] provide --source or --self-test")
        return 2
    result = inspect(Path(ns.source).read_text(encoding="utf-8"), ns.arch, tuple(ns.include))
    print(f"spill_bytes={result['spill_bytes']} stack_bytes={result['stack_bytes']} fresh={result['fresh_compile']}")
    return 0 if result["spill_bytes"] == 0 else 1
if __name__ == "__main__":
    sys.exit(main())