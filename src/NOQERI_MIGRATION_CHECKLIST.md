# NANAA `src/` → Noqeri Migration Checklist & Architecture Map

This checklist documents every file, responsibility, and exported symbol in `NANAA/src/` before and during the swap to Noqeri-compiled (`noqeri emit-c`) C11 modules.

## 1. Inventory of Existing `NANAA/src/` Files

| File | Responsibility | Target Noqeri Module | Status |
|---|---|---|---|
| `nanaa_sha256.hpp` | Verbatim Noqeri/NQNX FNV-1a-64 (`1469598103934665603`) + SHA-256 | `src/noqeri/sha256.noqeri` | [x] Documented |
| `nanaa_noqeri_stack.hpp` | `LeashArena`, `NirComputeNode`, `etch_select_arch`, `swarm_parallel_for`, `LoomAssetDescriptor` | `src/noqeri/stack.noqeri` | [x] Documented |
| `nanaa_formats.hpp` / `.cpp` | `NQON`, `NQONL`, `NQSV`, `NQNX` G1 encode/decode, `f32`/`f16`/`bf16`/`i8`/`i4`/`b158` pack/unpack, file I/O | `src/noqeri/formats.noqeri` + `src/noqeri/host_abi.c` | [x] Documented |
| `nanaa_kernels.cpp` | 7 CPU architectures (`CISC`, `RISC`, `VLIW`, `EPIC`, `SIMD`, `Stack`, `Accumulator`) + 52 kernel formats (`B158`, `I2_S`, `TL1`, `TL2`, `TQ1_0`, `TQ2_0`, `Q2_K`–`Q8_K`, `IQ1_S`–`IQ4_XS`, `MXFP4/6/8`, `NVFP4`, `FP8`, `F16`, `BF16`, `F32`, `INT4`, `INT8`, `NF4`, `GPTQ`, `AWQ`, `OpenBLAS`, `MKL`, `Accelerate`, `oneDNN`, `XNNPACK`, `KleidiAI`, `T-MAC`) | `src/noqeri/kernels.noqeri` | [x] Documented |
| `nanaa_core.cpp` | `nanaa_quantize_b158`, `nanaa_dequantize_b158`, `nanaa_ternary_matvec_f64`, `nanaa_ternary_gemm_f64`, `nqnx_gemm`, `nqnx_softmax`, `nanaa_compress_*`, `nanaa_run_nqnx_file`, `nanaa_generate_transformer` | `src/noqeri/nanaa_core.noqeri` + `src/noqeri/host_abi.c` | [x] Documented |
| `nanaa_cli.cpp` | CLI (`compress`, `inspect`, `run`, `generate`, `parse-nqonl`, `parse-nqsv`) | `src/nanaa_cli.cpp` / `scripts/build-noqeri.sh` | [x] Documented |
| `ggml-bitnet-lut.cpp` / `ggml-bitnet-mad.cpp` | Legacy optional `llama.cpp` ggml BitNet kernels | Preserved for optional `NANAA_BUILD_LLAMA=ON` | [x] Documented |

## 2. Exported C ABI Parity Checklist

- [x] `nanaa_b158_storage_bytes(count)`
- [x] `nanaa_quantize_b158(src, count, dst_packed, dst_capacity, out_scale)`
- [x] `nanaa_dequantize_b158(src_packed, src_bytes, count, scale, dst, dst_capacity)`
- [x] `nanaa_ternary_matvec_f64(w_packed, w_bytes, rows, cols, scale, x, out, out_capacity)`
- [x] `nanaa_ternary_gemm_f64(w_packed, w_bytes, rows, cols, scale, x, batch, out, out_capacity)`
- [x] `nanaa_ternary_matvec_arch_f64(arch, w_packed, w_bytes, rows, cols, scale, x, out, out_capacity)`
- [x] `nanaa_dot_f64(a, b, n, arch)` across all 7 architectures (`CISC`, `RISC`, `VLIW`, `EPIC`, `SIMD`, `Stack`, `Accumulator`)
- [x] `nanaa_set_cpu_arch` / `nanaa_get_cpu_arch` / `nanaa_cpu_arch_name` / `nanaa_cpu_arch_from_name`
- [x] `nanaa_kernel_info` / `nanaa_kernel_name` / `nanaa_kernel_from_name` / `nanaa_kernel_storage_bytes`
- [x] `nanaa_kernel_quantize` / `nanaa_kernel_dequantize` / `nanaa_kernel_matvec` across all 52 formats
- [x] `nqnx_gemm` & `nqnx_softmax`
- [x] `nanaa_compress_nqnx_file` / `nanaa_compress_external_dir`
- [x] `nanaa_run_nqnx_file` / `nanaa_generate_transformer`

## 3. Verification Gates

- [x] `noqeri emit-c` compiles `src/noqeri/nanaa_entry.noqeri` cleanly (`538 ms` total for `emit-c` + C11 vs `15,834 ms` C++ clean build)
- [x] `libnanaa_noqeri.so` built via `scripts/build-noqeri.sh` passes `nanaa_test` and `noqeri_parity_test` (bit-exact with C++)
- [x] `.nqnx` recompilation (`nanaa-noqeri compress` vs `nanaa compress`) produces byte-exact identical `.nqnx` output (`cmp -s`) and `NQNX Decoder` with `libnanaa_noqeri.so` matches `cpu` exactly
