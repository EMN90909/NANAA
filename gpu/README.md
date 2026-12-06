# NANAA GPU & Spark Compute (Noqeri-Native)

`NANAA/gpu` provides the Noqeri-native GPU and compute host bridge for NANAA's BitNet 1.58-bit (`b158`) and multi-format inference kernels.

## Architecture (Noqeri Tech Stack)

- **Leash**: caller-owned, 64-byte aligned arena memory lifetimes.
- **NIR**: validated `SparkDispatch` and compute kernel descriptors before dispatch.
- **Etch**: target ISA specialization (`CISC`, `RISC`, `VLIW`, `EPIC`, `SIMD`, `Stack`, `Accumulator`).
- **Swarm**: bounded parallel-for dispatch and host bridge (`libnanaa.so`).
- **Spark**: WGSL compute kernel descriptors (`src/spark_kernels.noqeri`) and explicit GPU target contracts.
- **Loom**: deterministic binary embedding and release linking.

## Modules

- [project.nqon](project.nqon) — Noqeri package manifest (`nanaa_gpu`).
- [src/nanaa_gpu.noqeri](src/nanaa_gpu.noqeri) — `SparkDispatch` validation and `libnanaa` FFI host bridge.
- [src/spark_kernels.noqeri](src/spark_kernels.noqeri) — Spark-lowerable `nq_kernel_*` scalar/elementwise functions.
- [src/pack_weight.noqeri](src/pack_weight.noqeri) — pure Noqeri `b158` 2-bit ternary packing/unpacking.
- [src/model.noqeri](src/model.noqeri) — transformer configuration and KV-cache budget validation.
- `bitnet_kernels/` — optional legacy CUDA W2A8 kernel sources.