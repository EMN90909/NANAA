#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
COMPILER=${1:-/home/antigravity/EMN90909/Noqeri/build/noqeri}
OUT=${2:-$ROOT/build-noqeri}

mkdir -p "$OUT"

echo "=== [1/3] Compiling Noqeri src/*.noqeri -> C11 ==="
t0=$(date +%s%N)
"$COMPILER" emit-c "$ROOT/src/nanaa_core.noqeri" "$OUT/nanaa_noqeri.c" -O3
cc -std=c11 -O3 -fPIC -DNOQERI_NO_MAIN -c "$OUT/nanaa_noqeri.c" -o "$OUT/nanaa_noqeri.o"
cc -std=c11 -O3 -fPIC -I"$ROOT/include" -c "$ROOT/src/host_abi.c" -o "$OUT/host_abi.o"
cc -std=c11 -O3 -fPIC -I"$ROOT/include" -c "$ROOT/src/host_formats.c" -o "$OUT/host_formats.o"
t1=$(date +%s%N)
echo "Noqeri emit-c + C11 compile time: $(( (t1 - t0) / 1000000 )) ms"

echo "=== [2/3] Linking libnanaa_noqeri.so & nanaa-noqeri CLI ==="
cc -shared "$OUT/nanaa_noqeri.o" "$OUT/host_abi.o" "$OUT/host_formats.o" -lm -ldl -lpthread -o "$OUT/libnanaa_noqeri.so"
cc -std=c11 -O3 -I"$ROOT/include" "$ROOT/src/nanaa_cli.c" \
    "$OUT/nanaa_noqeri.o" "$OUT/host_abi.o" "$OUT/host_formats.o" -lm -ldl -lpthread -o "$OUT/nanaa-noqeri"

echo "=== [3/3] Running nanaa_test & noqeri_parity_test ==="
c++ -std=c++17 -O3 -I"$ROOT/include" "$ROOT/tests/nanaa_test.cpp" \
    "$OUT/nanaa_noqeri.o" "$OUT/host_abi.o" "$OUT/host_formats.o" -lm -ldl -lpthread -o "$OUT/nanaa_test"
"$OUT/nanaa_test"

c++ -std=c++17 -O3 -I"$ROOT/include" "$ROOT/tests/noqeri_parity_test.cpp" \
    "$OUT/nanaa_noqeri.o" "$OUT/host_abi.o" "$OUT/host_formats.o" -lm -ldl -lpthread -o "$OUT/noqeri_parity_test"
"$OUT/noqeri_parity_test"
