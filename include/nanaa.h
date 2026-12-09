#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes for NANAA C ABI */
#define NANAA_OK            0
#define NANAA_ERR_INVALID  -1
#define NANAA_ERR_NONFINITE -2
#define NANAA_ERR_ALLOC    -3
#define NANAA_ERR_IO       -4
#define NANAA_ERR_FORMAT   -5

/* Packed BitNet 1.58-bit (b158) ternary storage:
 * 4 weights per byte, LSB-first 2-bit codes:
 *   0b00 (0) ->  0
 *   0b01 (1) -> +1
 *   0b11 (3) -> -1
 *   0b10 (2) -> reserved/noncanonical (rejected on decode)
 * Unused high bits in the final byte must be zero.
 */
size_t nanaa_b158_storage_bytes(size_t count);

intptr_t nanaa_quantize_b158(
    const float* src,
    size_t count,
    uint8_t* dst_packed,
    size_t dst_capacity,
    double* out_scale);

intptr_t nanaa_dequantize_b158(
    const uint8_t* src_packed,
    size_t src_bytes,
    size_t count,
    double scale,
    float* dst,
    size_t dst_capacity);

/* Canonical T5 ternary packing: five trits per byte, base-3 digits
 * (w + 1), giving 8/5 = 1.6 bits per weight. Values 243..255 and
 * non-zero logical padding are rejected. */
size_t nanaa_t5_storage_bytes(size_t count);
intptr_t nanaa_validate_t5(const uint8_t* packed, size_t src_bytes, size_t count);
intptr_t nanaa_quantize_t5(
    const float* src, size_t count, uint8_t* dst_packed,
    size_t dst_capacity, double* out_scale);
intptr_t nanaa_dequantize_t5(
    const uint8_t* src_packed, size_t src_bytes, size_t count,
    double scale, float* dst, size_t dst_capacity);
intptr_t nanaa_ternary_matvec_t5_f64(
    const uint8_t* w_packed, size_t w_bytes, size_t rows, size_t cols,
    double scale, const double* x, double* out, size_t out_capacity);
intptr_t nanaa_ternary_gemm_t5_f64(
    const uint8_t* w_packed, size_t w_bytes, size_t rows, size_t cols,
    double scale, const double* x, size_t batch, double* out, size_t out_capacity);

/* Ternary matrix-vector multiply: out[r] = scale * sum_c(q[r, c] * x[c])
 * Uses pure addition/subtraction (no weight multiplications).
 * w_packed has rows * cols ternary weights packed row-major (or padded per tensor). */
intptr_t nanaa_ternary_matvec_f64(
    const uint8_t* w_packed,
    size_t w_bytes,
    size_t rows,
    size_t cols,
    double scale,
    const double* x,
    double* out,
    size_t out_capacity);

/* Ternary matrix-matrix multiply: out[b, r] = scale * sum_c(x[b, c] * w[r, c])
 * x is [batch, cols], w_packed is [rows, cols], out is [batch, rows]. */
intptr_t nanaa_ternary_gemm_f64(
    const uint8_t* w_packed,
    size_t w_bytes,
    size_t rows,
    size_t cols,
    double scale,
    const double* x,
    size_t batch,
    double* out,
    size_t out_capacity);

/* NQNX-compatible C ABI entry points so NANAA can serve directly as NQNX's native backend */
struct NqnxGemm {
    const double* left;
    size_t rows;
    size_t inner;
    const double* right;
    size_t cols;
    double* out;
    size_t capacity;
};
intptr_t nqnx_gemm(const struct NqnxGemm* request);

struct NqnxSoftmax {
    const double* input;
    size_t rows;
    size_t cols;
    double* out;
    size_t capacity;
    uint32_t causal;
};
intptr_t nqnx_softmax(const struct NqnxSoftmax* request);

/* High-level Noqeri AI format operations */
intptr_t nanaa_compress_nqnx_file(const char* input_path, const char* output_path);
intptr_t nanaa_compress_external_dir(const char* input_dir, const char* output_dir, int keep_norms_f32);

intptr_t nanaa_run_nqnx_file(
    const char* model_path,
    const double* input_data,
    size_t input_len,
    double* output_data,
    size_t output_capacity,
    size_t* out_len);

intptr_t nanaa_generate_transformer(
    const char* model_dir,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    size_t new_tokens,
    int32_t* out_tokens,
    size_t out_capacity);

/* Direct zero-intermediate decoding into caller-owned NANAA buffers (NQSVB/NQSVBE & NQONLB/NQONLE) */
typedef struct {
    int64_t* i64_out;
    double* f64_out;
    float* f32_out;
    uint8_t* bool_out;
    uint8_t* validity_bits;
    uint32_t* dict_codes_out;
    char* str_arena;
    size_t str_arena_cap;
    size_t str_arena_used;
    uint32_t* str_offsets;
    uint32_t* str_lens;
} NanaaColOut;

intptr_t nanaa_parse_nqsvbe_to_buffers(
    const uint8_t* buf,
    size_t len,
    NanaaColOut* cols_out,
    size_t max_cols,
    size_t* out_nrows,
    size_t* out_ncols,
    uint32_t* out_format_ver);

intptr_t nanaa_parse_nqonle_to_tokens(
    const uint8_t* buf,
    size_t len,
    int64_t* out_tokens,
    size_t max_tokens,
    size_t* out_token_count,
    uint64_t* out_sample_offsets,
    size_t max_samples,
    size_t* out_sample_count,
    size_t* out_record_count,
    uint32_t* out_profile);

#ifdef __cplusplus
}
#endif

