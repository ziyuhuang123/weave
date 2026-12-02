#!/bin/bash
set -euo pipefail

EP8="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HIPCC="${WEAVE_HIPCC:-/opt/rocm/bin/hipcc}"
if [ ! -x "$HIPCC" ]; then
  HIPCC="$(command -v hipcc)"
fi

mkdir -p "$EP8/runtime" "$EP8/support"
LAUNCHER_TMP="$EP8/runtime/frozen_host_launcher.so.$$.tmp"
IPC_TMP="$EP8/support/libc406_ipc_driver.so.$$.tmp"
trap 'rm -f "$LAUNCHER_TMP" "$IPC_TMP"' EXIT
"$HIPCC" -O3 -std=c++17 -fPIC -shared \
  "$EP8/runtime/frozen_host_launcher.cpp" -o "$LAUNCHER_TMP"
mv -f "$LAUNCHER_TMP" "$EP8/runtime/frozen_host_launcher.so"
"$HIPCC" -O3 -std=c++17 -fPIC -shared \
  "$EP8/support/c406_ipc_driver.cpp" -o "$IPC_TMP"
mv -f "$IPC_TMP" "$EP8/support/libc406_ipc_driver.so"
