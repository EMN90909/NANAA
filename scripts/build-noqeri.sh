#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
COMPILER=${1:-/home/antigravity/EMN90909/Noqeri/build/noqeri}
OUT=${2:-$ROOT/build-noqeri}

mkdir -p "$OUT"

echo "=== [1/3] Compiling Noqeri src/noqeri/nanaa_entry.noqeri -> C11 ==="
t0=$(date +%s%N)
"$COMPILER" emit-c "$ROOT/src/noqeri/nanaa_entry.noqeri" "$OUT/nanaa_noqeri.c" -O3
cc -std=c11 -O3 -fPIC -DNOQERI_NO_MAIN -c "$OUT/nanaa_noqeri.c" -o "$OUT/nanaa_noqeri.o"
cc -std=c11 -O3 -fPIC -I"$ROOT/include" -c "$ROOT/src/noqeri/host_abi.c" -o "$OUT/host_abi.o"
t1=$(date +%s%N)
noqeri_ms=$(( (t1 - t0) / 1000000 ))
echo "Noqeri emit-c + C11 compile time: ${noqeri_ms} ms"

echo "=== [2/3] Building Noqeri-backed libnanaa_noqeri.so & nanaa-noqeri CLI ==="
c++ -std=c++17 -O3 -fPIC -I"$ROOT/include" -I"$ROOT/src" \
    "$ROOT/src/nanaa_formats.cpp" "$ROOT/src/nanaa_core.cpp" "$ROOT/src/nanaa_kernels.cpp" \
    "$OUT/nanaa_noqeri.o" "$OUT/host_abi.o" -shared -lm -ldl -lpthread -o "$OUT/libnanaa_noqeri.so"

c++ -std=c++17 -O3 -I"$ROOT/include" -I"$ROOT/src" \
    "$ROOT/src/nanaa_cli.cpp" "$ROOT/src/nanaa_formats.cpp" "$ROOT/src/nanaa_core.cpp" "$ROOT/src/nanaa_kernels.cpp" \
    "$OUT/nanaa_noqeri.o" "$OUT/host_abi.o" -lm -ldl -lpthread -o "$OUT/nanaa-noqeri"

echo "=== [3/3] Building & running parity test ==="
c++ -std=c++17 -O3 -I"$ROOT/include" -I"$ROOT/src" \
    "$ROOT/tests/nanaa_test.cpp" "$ROOT/src/nanaa_formats.cpp" "$ROOT/src/nanaa_core.cpp" "$ROOT/src/nanaa_kernels.cpp" \
    "$OUT/nanaa_noqeri.o" "$OUT/host_abi.o" -lm -ldl -lpthread -o "$OUT/nanaa_test"
"$OUT/nanaa_test"

c++ -std=c++17 -O3 -I"$ROOT/include" -I"$ROOT/src" \
    "$ROOT/tests/noqeri_parity_test.cpp" "$ROOT/src/nanaa_formats.cpp" "$ROOT/src/nanaa_core.cpp" "$ROOT/src/nanaa_kernels.cpp" \
    "$OUT/nanaa_noqeri.o" "$OUT/host_abi.o" -lm -ldl -lpthread -o "$OUT/noqeri_parity_test"
"$OUT/noqeri_parity_test"
