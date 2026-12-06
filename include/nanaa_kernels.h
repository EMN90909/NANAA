#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* CPU Execution Architectures */
typedef enum {
    NANAA_ARCH_AUTO = 0,
    NANAA_ARCH_CISC = 1,
    NANAA_ARCH_RISC = 2,
    NANAA_ARCH_VLIW = 3,
    NANAA_ARCH_EPIC = 4,
    NANAA_ARCH_SIMD = 5,
    NANAA_ARCH_STACK = 6,
    NANAA_ARCH_ACCUMULATOR = 7
} nanaa_cpu_arch_t;

/* Quantization & Backend Kernel Formats */
typedef enum {
    NANAA_KERNEL_B158 = 0,
    NANAA_KERNEL_I2_S,
    NANAA_KERNEL_TL1,
    NANAA_KERNEL_TL2,
    NANAA_KERNEL_TQ1_0,
    NANAA_KERNEL_TQ2_0,
    NANAA_KERNEL_Q2_K,
    NANAA_KERNEL_Q3_K_S,
    NANAA_KERNEL_Q3_K_M,
    NANAA_KERNEL_Q3_K_L,
    NANAA_KERNEL_Q4_0,
    NANAA_KERNEL_Q4_1,
    NANAA_KERNEL_Q4_K_S,
    NANAA_KERNEL_Q4_K_M,
    NANAA_KERNEL_Q5_0,
    NANAA_KERNEL_Q5_1,
    NANAA_KERNEL_Q5_K_S,
    NANAA_KERNEL_Q5_K_M,
    NANAA_KERNEL_Q6_K,
    NANAA_KERNEL_Q8_0,
    NANAA_KERNEL_Q8_K,
    NANAA_KERNEL_IQ1_S,
    NANAA_KERNEL_IQ1_M,
    NANAA_KERNEL_IQ2_XXS,
    NANAA_KERNEL_IQ2_XS,
    NANAA_KERNEL_IQ2_S,
    NANAA_KERNEL_IQ2_M,
    NANAA_KERNEL_IQ3_XXS,
    NANAA_KERNEL_IQ3_S,
    NANAA_KERNEL_IQ3_M,
    NANAA_KERNEL_IQ4_NL,
    NANAA_KERNEL_IQ4_XS,
    NANAA_KERNEL_MXFP4,
    NANAA_KERNEL_MXFP6,
    NANAA_KERNEL_MXFP8,
    NANAA_KERNEL_NVFP4,
    NANAA_KERNEL_FP8,
    NANAA_KERNEL_F16,
    NANAA_KERNEL_BF16,
    NANAA_KERNEL_F32,
    NANAA_KERNEL_INT4,
    NANAA_KERNEL_INT8,
    NANAA_KERNEL_NF4,
    NANAA_KERNEL_GPTQ,
    NANAA_KERNEL_AWQ,
    NANAA_KERNEL_OPENBLAS,
    NANAA_KERNEL_MKL,
    NANAA_KERNEL_ACCELERATE,
    NANAA_KERNEL_ONEDNN,
    NANAA_KERNEL_XNNPACK,
    NANAA_KERNEL_KLEIDIAI,
    NANAA_KERNEL_TMAC,
    NANAA_KERNEL_COUNT
} nanaa_kernel_kind_t;

typedef struct {
    nanaa_kernel_kind_t kind;
    const char* name;
    size_t block_size;
    size_t type_bytes;
    double bits_per_weight;
    int is_backend;
    int is_ternary;
} nanaa_kernel_info_t;

/* Architecture selection & introspection */
void nanaa_set_cpu_arch(nanaa_cpu_arch_t arch);
nanaa_cpu_arch_t nanaa_get_cpu_arch(void);
const char* nanaa_cpu_arch_name(nanaa_cpu_arch_t arch);
int nanaa_cpu_arch_from_name(const char* name, nanaa_cpu_arch_t* out_arch);

/* Kernel registry & introspection */
int nanaa_kernel_info(nanaa_kernel_kind_t kind, nanaa_kernel_info_t* out_info);
const char* nanaa_kernel_name(nanaa_kernel_kind_t kind);
int nanaa_kernel_from_name(const char* name, nanaa_kernel_kind_t* out_kind);
size_t nanaa_kernel_storage_bytes(nanaa_kernel_kind_t kind, size_t count);

/* Quantize / Dequantize / MatVec across all supported formats and CPU architectures */
intptr_t nanaa_kernel_quantize(
    nanaa_kernel_kind_t kind,
    const float* src,
    size_t count,
    uint8_t* dst_packed,
    size_t dst_capacity,
    size_t* out_bytes);

intptr_t nanaa_kernel_dequantize(
    nanaa_kernel_kind_t kind,
    const uint8_t* src_packed,
    size_t src_bytes,
    size_t count,
    float* dst,
    size_t dst_capacity);

intptr_t nanaa_kernel_matvec(
    nanaa_kernel_kind_t kind,
    nanaa_cpu_arch_t arch,
    const uint8_t* w_packed,
    size_t w_bytes,
    size_t rows,
    size_t cols,
    const double* x,
    double* out,
    size_t out_capacity);

/* Ternary b158 MatVec dispatched on a specific CPU execution architecture */
intptr_t nanaa_ternary_matvec_arch_f64(
    nanaa_cpu_arch_t arch,
    const uint8_t* w_packed,
    size_t w_bytes,
    size_t rows,
    size_t cols,
    double scale,
    const double* x,
    double* out,
    size_t out_capacity);

/* Architecture-dispatched FP64 dot product */
double nanaa_dot_f64(const double* a, const double* b, size_t n, nanaa_cpu_arch_t arch);

#ifdef __cplusplus
}
#endif
