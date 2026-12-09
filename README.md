# NANAA — Noqeri-Native BitNet 1.58-bit & Multi-Format AI Engine

**NANAA** is the Noqeri-native AI inference and weight-compression engine. It works natively with Noqeri's AI formats (**NQNX** G1 `.nqnx` containers, **NQNX** external transformer `model.nqonl` / `model.nqon` directories, **NQONL**, and **NQSV**), compresses existing model weights into **BitNet 1.58-bit (`b158`) ternary `{-1, 0, +1}`**, and executes inference across 7 CPU execution architectures and 52 quantization/backend kernels.

---

## Core Capabilities

- **BitNet 1.58-bit Compression**: Quantizes `f32`, `f16`, `bf16`, `i8`, and `i4` weights to ternary `{-1, 0, +1}` using per-tensor absmean scaling. The default NQNX/external export is canonical **T5** packing: five trits per byte (`3^5 = 243` valid codes, 1.6 bits/weight), with legacy I2/B158 decoding retained.
- **Packed-weight inference**: T5 models are consumed directly from their packed bytes for external-transformer matvecs and NQNX MatMul nodes; the runtime does not materialize the complete ternary weight set as FP32.
- **Zero-Multiply Ternary MatVec/GEMM**: Accumulates activations using pure addition/subtraction (`+x` / `-x` / skip) and applies the per-tensor scale once per row.
- **Noqeri Format Native**:
  - **NQNX G1 (`.nqnx`)**: 64-byte header, FNV-1a-64 payload integrity, NQON/NQONL metadata (`nqnx-model-1` / `nqnx-model-2`), 64-byte aligned weights.
  - **NQNX External Transformer (`model.nqonl` / `model.nqon`)**: SHA-256 verified tensor shards, RoPE, RMSNorm, SwiGLU, KV-cache generation.
  - **NQONL (`.nqonl`) & NQSV (`.nqsv`)**: Native C++ parsers and validators with zero Node.js or Python runtime dependencies.

---

## Built from BitNet + Noqeri Tech Stack

**NANAA** was built from BitNet and re-engineered on Noqeri's native compute and compiler stack:

- **Leash**: 64-byte aligned bounded arena memory ownership (`LeashArena`) and bounded transient buffers.
- **NIR**: Validated compute kernel dispatch descriptors (`NirComputeNode`).
- **Etch**: Compile-time & runtime ISA specialization (`etch_select_arch`).
- **Swarm**: Bounded multi-threaded parallel-for row and tile execution (`swarm_parallel_for`).
- **Loom**: Deterministic binary embedding and release linking descriptors.
- **Core Compute**: Runtime CPU detection and persistent worker-backed format decoders.
- **NQNX**: Packed tensor metadata remains mmap-friendly; callers can keep model sections file-backed.
- **Spark**: Noqeri GPU compute kernel descriptors (`gpu/src/spark_kernels.noqeri`) and host bridge (`gpu/src/nanaa_gpu.noqeri`).

---

## Charlotte Model Performance (Original BitNet without Noqeri vs NANAA Noqeri)

Measured via [benchmarks/bench_charlotte.py](benchmarks/bench_charlotte.py) on the `charlotte-1M` models:

| Benchmark | Original BitNet (C++ / FP32 without Noqeri) | NANAA (Noqeri + C11 `b158`) | Improvement |
|---|---|---|---|
| **Charlotte Classifier Size** | 2,964 bytes | **610 bytes** | **4.86× smaller** |
| **Charlotte Classifier Latency** | 0.0502 ms | **0.0504 ms** | Parity |
| **Charlotte LLM (16 tokens, Python Bridge)** | 98.258 ms (162.8 tok/s) | **48.705 ms (328.5 tok/s)** | **2.02× faster** |
| **Charlotte LLM (16 tokens, Native Noqeri)** | 98.258 ms (162.8 tok/s) | **15.964 ms (1,002.2 tok/s)** | **6.15× faster** |
| **Clean Build Time (`-O3`)** | 15,834 ms (C++ without Noqeri) | **5,310 ms (Noqeri + C11)** | **2.98× faster compile** |

---

## Supported CPU Execution Architectures

`nanaa_set_cpu_arch` / `nanaa_dot_f64` / `nanaa_ternary_matvec_arch_f64` dispatch across:

1. **CISC** (`NANAA_ARCH_CISC`) — fused memory-operand accumulation
2. **RISC** (`NANAA_ARCH_RISC`) — explicit load-store 4-register pipeline
3. **VLIW** (`NANAA_ARCH_VLIW`) — 4-wide independent instruction bundles
4. **EPIC** (`NANAA_ARCH_EPIC`) — predicated 8-wide rotating-register bundles
5. **Vector / SIMD** (`NANAA_ARCH_SIMD`) — AVX2 / SSE2 / ARM NEON intrinsics
6. **Stack-based** (`NANAA_ARCH_STACK`) — explicit operand stack-machine evaluation
7. **Accumulator** (`NANAA_ARCH_ACCUMULATOR`) — single-accumulator FMA register loop

---

## Supported Kernels & Backends

- **Ternary / BitNet**: `B158`, `I2_S`, `TL1`, `TL2`, `TQ1_0`, `TQ2_0`
- **K-Quants**: `Q2_K`, `Q3_K_S`, `Q3_K_M`, `Q3_K_L`, `Q4_0`, `Q4_1`, `Q4_K_S`, `Q4_K_M`, `Q5_0`, `Q5_1`, `Q5_K_S`, `Q5_K_M`, `Q6_K`, `Q8_0`, `Q8_K`
- **I-Quants**: `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ2_M`, `IQ3_XXS`, `IQ3_S`, `IQ3_M`, `IQ4_NL`, `IQ4_XS`
- **Microscaling / FP / Int / 4-bit**: `MXFP4`, `MXFP6`, `MXFP8`, `NVFP4`, `FP8`, `F16`, `BF16`, `F32`, `INT4`, `INT8`, `NF4`, `GPTQ`, `AWQ`
- **Accelerated Backends**: `OpenBLAS`, `MKL`, `Accelerate`, `oneDNN`, `XNNPACK`, `KleidiAI`, `T-MAC`

---

## Noqeri Modules (`gpu/` & `tokenizer/`)

- [gpu/](gpu/README.md) — Noqeri-native GPU host bridge, Spark compute kernels, `b158` packer, and transformer config validator (`gpu/project.nqon`).
- [tokenizer/](tokenizer/project.nqon) — Noqeri-native UTF-8 byte & special-token tokenizer (`tokenizer/src/tokenizer.noqeri`), matching NQNX's `utf8-byte-256` vocabulary with zero external dependencies.

---

## Build & Test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Artifacts produced in `build/`:
- `libnanaa.so` / `libnanaa.a` — C ABI & NQNX-compatible native library (`nqnx_gemm`, `nqnx_softmax`, `nanaa_*`)
- `bin/nanaa` — CLI (`compress`, `inspect`, `run`, `generate`, `parse-nqonl`, `parse-nqsv`)
- `bin/nanaa_test` — C++ unit & integration test suite

### CLI Examples

```sh
# Compress an existing NQNX model or external transformer directory to native T5 ternary weights
./build/bin/nanaa compress model.nqnx model_t5.nqnx
./build/bin/nanaa compress model_dir/ model_t5_dir/

# Run inference on a packed NQNX model or generate tokens from a packed transformer
./build/bin/nanaa run model_t5.nqnx --input 1.0,2.0,3.0
./build/bin/nanaa generate model_t5_dir/ --tokens 1,2 --steps 4

# Validate NQONL and NQSV files
./build/bin/nanaa parse-nqonl model_b158_dir/model.nqonl
./build/bin/nanaa parse-nqsv dataset.nqsv
```
