/* SPDX-License-Identifier: MIT
 * Pure C11 host ABI for NANAA, bridging Noqeri-emitted C11 core (nanaa_core.noqeri)
 * to include/nanaa.h and include/nanaa_kernels.h. Zero C++ dependencies. */
#include "nanaa.h"
#include "nanaa_kernels.h"

#include <ctype.h>
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

/* Symbols emitted by `noqeri emit-c src/nanaa_core.noqeri` */
extern uint64_t nq_fnv1a_64(uint64_t data_slice);
extern uint64_t nq_b158_validate_buffer(uint64_t packed_slice, uint64_t count);
extern uint64_t nq_nqnx_validate_header(uint64_t buf_slice);
extern uint64_t nq_nqonl_validate_line(uint64_t line_slice);
extern uint64_t nq_nqsvb_validate_header(uint64_t buf_slice);
extern uint64_t nq_nqsvbe_validate_header(uint64_t buf_slice);
extern uint64_t nq_nqonle_validate_header(uint64_t buf_slice);
extern uint64_t nq_nqsv_count_rows(uint64_t buf_slice);
extern uint64_t nq_dot_arch_f64(uint64_t a_slice, uint64_t b_slice, uint64_t arch);
extern uint64_t nq_ternary_matvec_arch_f64(
    uint64_t arch, uint64_t w_slice, uint64_t rows, uint64_t cols,
    uint64_t scale_bits, uint64_t x_slice, uint64_t out_slice);
extern uint64_t nq_nqnx_gemm(
    uint64_t left_slice, uint64_t rows, uint64_t inner,
    uint64_t right_slice, uint64_t cols, uint64_t out_slice);
extern uint64_t nq_etch_default_arch(void);

static inline uint64_t mk_slice(uint64_t d[2], const void* p, size_t n) {
    d[0] = (uint64_t)(uintptr_t)p;
    d[1] = (uint64_t)n;
    return (uint64_t)(uintptr_t)d;
}

static inline uint64_t f64_to_u64(double v) {
    uint64_t u = 0;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static inline double u64_to_f64(uint64_t u) {
    double v = 0.0;
    memcpy(&v, &u, sizeof(v));
    return v;
}

/* Exposed for host_formats.c and noqeri_parity_test.cpp */
uint64_t nanaa_noqeri_fnv1a_64(const uint8_t* data, size_t len) {
    uint64_t d[2];
    return nq_fnv1a_64(mk_slice(d, data, len));
}

int nanaa_noqeri_validate_nqnx_header(const uint8_t* buf, size_t len) {
    uint64_t d[2];
    return (int)(int64_t)nq_nqnx_validate_header(mk_slice(d, buf, len));
}

int nanaa_noqeri_validate_b158(const uint8_t* packed, size_t bytes, size_t count) {
    uint64_t d[2];
    return (int)(int64_t)nq_b158_validate_buffer(mk_slice(d, packed, bytes), (uint64_t)count);
}

int nanaa_noqeri_validate_nqonl_line(const uint8_t* line, size_t len) {
    uint64_t d[2];
    return (int)(int64_t)nq_nqonl_validate_line(mk_slice(d, line, len));
}

int nanaa_noqeri_validate_nqsvb(const uint8_t* buf, size_t len) {
    uint64_t d[2];
    return (int)(int64_t)nq_nqsvb_validate_header(mk_slice(d, buf, len));
}

int nanaa_noqeri_validate_nqsvbe(const uint8_t* buf, size_t len) {
    uint64_t d[2];
    return (int)(int64_t)nq_nqsvbe_validate_header(mk_slice(d, buf, len));
}

int nanaa_noqeri_validate_nqonle(const uint8_t* buf, size_t len) {
    uint64_t d[2];
    return (int)(int64_t)nq_nqonle_validate_header(mk_slice(d, buf, len));
}

intptr_t nanaa_noqeri_count_nqsv_rows(const uint8_t* buf, size_t len) {
    uint64_t d[2];
    return (intptr_t)(int64_t)nq_nqsv_count_rows(mk_slice(d, buf, len));
}

double nanaa_noqeri_dot_f64(const double* a, const double* b, size_t n, int arch) {
    uint64_t da[2], db[2];
    return u64_to_f64(nq_dot_arch_f64(mk_slice(da, a, n), mk_slice(db, b, n), (uint64_t)(int64_t)arch));
}

intptr_t nanaa_noqeri_ternary_matvec_f64(
    int arch, const uint8_t* w_packed, size_t w_bytes,
    size_t rows, size_t cols, double scale, const double* x, double* out, size_t out_cap) {
    uint64_t dw[2], dx[2], dout[2];
    return (intptr_t)(int64_t)nq_ternary_matvec_arch_f64(
        (uint64_t)(int64_t)arch, mk_slice(dw, w_packed, w_bytes),
        (uint64_t)rows, (uint64_t)cols, f64_to_u64(scale),
        mk_slice(dx, x, cols), mk_slice(dout, out, out_cap));
}

intptr_t nanaa_noqeri_nqnx_gemm(
    const double* left, size_t rows, size_t inner,
    const double* right, size_t cols, double* out, size_t out_cap) {
    uint64_t dl[2], dr[2], dout[2];
    return (intptr_t)(int64_t)nq_nqnx_gemm(
        mk_slice(dl, left, rows * inner), (uint64_t)rows, (uint64_t)inner,
        mk_slice(dr, right, inner * cols), (uint64_t)cols, mk_slice(dout, out, out_cap));
}

/* --- Public C ABI: b158 quantization & ternary GEMM --- */
size_t nanaa_b158_storage_bytes(size_t count) {
    return (count + 3) / 4;
}

intptr_t nanaa_quantize_b158(
    const float* src, size_t count, uint8_t* dst_packed, size_t dst_capacity, double* out_scale) {
    if (!out_scale || (count > 0 && (!src || !dst_packed))) return NANAA_ERR_INVALID;
    size_t needed = nanaa_b158_storage_bytes(count);
    if (dst_capacity < needed) return NANAA_ERR_INVALID;

    double sum_abs = 0.0;
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(src[i])) return NANAA_ERR_NONFINITE;
        sum_abs += fabs((double)src[i]);
    }
    double gamma = (count > 0 && sum_abs > 0.0) ? (sum_abs / (double)count) : 1.0;
    *out_scale = gamma;
    if (needed > 0) memset(dst_packed, 0, needed);
    for (size_t i = 0; i < count; ++i) {
        long q = lround((double)src[i] / gamma);
        uint8_t code = (q >= 1) ? 1U : (q <= -1) ? 3U : 0U;
        dst_packed[i >> 2] |= (uint8_t)(code << ((i & 3U) * 2U));
    }
    return NANAA_OK;
}

intptr_t nanaa_dequantize_b158(
    const uint8_t* src_packed, size_t src_bytes, size_t count, double scale, float* dst, size_t dst_capacity) {
    if (dst_capacity < count || (count > 0 && (!src_packed || !dst))) return NANAA_ERR_INVALID;
    if (!isfinite(scale) || scale <= 0.0) return NANAA_ERR_INVALID;
    if (nanaa_noqeri_validate_b158(src_packed, src_bytes, count) != 0) return NANAA_ERR_INVALID;
    for (size_t i = 0; i < count; ++i) {
        uint8_t code = (src_packed[i >> 2] >> ((i & 3U) * 2U)) & 3U;
        double q = (code == 1U) ? 1.0 : (code == 3U) ? -1.0 : 0.0;
        dst[i] = (float)(q * scale);
    }
    return NANAA_OK;
}

size_t nanaa_t5_storage_bytes(size_t count) { return count / 5 + (count % 5U != 0U); }

static uint8_t t5_digit(uint8_t packed, unsigned digit) {
    while (digit--) packed = (uint8_t)(packed / 3U);
    return (uint8_t)(packed % 3U);
}

intptr_t nanaa_validate_t5(const uint8_t* packed, size_t src_bytes, size_t count) {
    if (count > 0 && !packed) return NANAA_ERR_INVALID;
    size_t need = nanaa_t5_storage_bytes(count);
    if (src_bytes != need) return NANAA_ERR_INVALID;
    for (size_t i = 0; i < need; ++i) {
        if (packed[i] >= 243U) return NANAA_ERR_INVALID;
        size_t base = i * 5;
        size_t logical = count > base ? count - base : 0;
        if (logical > 5) logical = 5;
        for (unsigned d = (unsigned)logical; d < 5; ++d)
            if (t5_digit(packed[i], d) != 1U) return NANAA_ERR_INVALID;
    }
    return NANAA_OK;
}

intptr_t nanaa_quantize_t5(
    const float* src, size_t count, uint8_t* dst_packed,
    size_t dst_capacity, double* out_scale) {
    if (!out_scale || (count > 0 && (!src || !dst_packed))) return NANAA_ERR_INVALID;
    size_t need = nanaa_t5_storage_bytes(count);
    if (dst_capacity < need) return NANAA_ERR_INVALID;
    double sum_abs = 0.0;
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(src[i])) return NANAA_ERR_NONFINITE;
        sum_abs += fabs((double)src[i]);
    }
    double gamma = (count > 0 && sum_abs > 0.0) ? sum_abs / (double)count : 1.0;
    *out_scale = gamma;
    if (need) memset(dst_packed, 0, need);
    for (size_t i = 0; i < count; ++i) {
        long q = lround((double)src[i] / gamma);
        uint8_t digit = (q >= 1) ? 2U : (q <= -1) ? 0U : 1U;
        size_t byte = i / 5, shift = i % 5;
        uint32_t place = 1U;
        for (size_t d = 0; d < shift; ++d) place *= 3U;
        dst_packed[byte] = (uint8_t)(dst_packed[byte] + digit * place);
    }
    if (count % 5U != 0U) {
        size_t byte = count / 5U;
        size_t first_pad = count % 5U;
        uint32_t place = 1U;
        for (size_t d = 0; d < first_pad; ++d) place *= 3U;
        for (size_t d = first_pad; d < 5U; ++d) {
            dst_packed[byte] = (uint8_t)(dst_packed[byte] + place);
            place *= 3U;
        }
    }
    return NANAA_OK;
}

intptr_t nanaa_dequantize_t5(
    const uint8_t* src_packed, size_t src_bytes, size_t count,
    double scale, float* dst, size_t dst_capacity) {
    if (dst_capacity < count || (count > 0 && (!src_packed || !dst))) return NANAA_ERR_INVALID;
    if (!isfinite(scale) || scale <= 0.0) return NANAA_ERR_INVALID;
    if (nanaa_validate_t5(src_packed, src_bytes, count) != NANAA_OK) return NANAA_ERR_INVALID;
    for (size_t i = 0; i < count; ++i) {
        uint8_t d = t5_digit(src_packed[i / 5], (unsigned)(i % 5));
        dst[i] = (float)(((int)d - 1) * scale);
    }
    return NANAA_OK;
}

intptr_t nanaa_ternary_matvec_t5_f64(
    const uint8_t* w_packed, size_t w_bytes, size_t rows, size_t cols,
    double scale, const double* x, double* out, size_t out_capacity) {
    if (!w_packed || !x || !out || rows == 0 || cols == 0 || out_capacity < rows ||
        !isfinite(scale) || scale <= 0.0) return NANAA_ERR_INVALID;
    if (rows > SIZE_MAX / cols) return NANAA_ERR_INVALID;
    size_t count = rows * cols;
    if (nanaa_validate_t5(w_packed, w_bytes, count) != NANAA_OK)
        return NANAA_ERR_INVALID;
    for (size_t c = 0; c < cols; ++c) if (!isfinite(x[c])) return NANAA_ERR_NONFINITE;
    for (size_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            uint8_t d = t5_digit(w_packed[(r * cols + c) / 5], (unsigned)((r * cols + c) % 5));
            if (d == 2U) acc += x[c];
            else if (d == 0U) acc -= x[c];
        }
        out[r] = acc * scale;
    }
    return NANAA_OK;
}

intptr_t nanaa_ternary_gemm_t5_f64(
    const uint8_t* w_packed, size_t w_bytes, size_t rows, size_t cols,
    double scale, const double* x, size_t batch, double* out, size_t out_capacity) {
    if (!x || !out || batch == 0 || rows > SIZE_MAX / batch || out_capacity < batch * rows) return NANAA_ERR_INVALID;
    for (size_t b = 0; b < batch; ++b) {
        intptr_t rc = nanaa_ternary_matvec_t5_f64(
            w_packed, w_bytes, rows, cols, scale,
            x + b * cols, out + b * rows, rows);
        if (rc != NANAA_OK) return rc;
    }
    return NANAA_OK;
}

static nanaa_cpu_arch_t g_active_arch = NANAA_ARCH_AUTO;

void nanaa_set_cpu_arch(nanaa_cpu_arch_t arch) { g_active_arch = arch; }
nanaa_cpu_arch_t nanaa_get_cpu_arch(void) {
    if (g_active_arch == NANAA_ARCH_AUTO) return (nanaa_cpu_arch_t)(int)nq_etch_default_arch();
    return g_active_arch;
}

const char* nanaa_cpu_arch_name(nanaa_cpu_arch_t arch) {
    switch (arch) {
        case NANAA_ARCH_AUTO: return "auto";
        case NANAA_ARCH_CISC: return "cisc";
        case NANAA_ARCH_RISC: return "risc";
        case NANAA_ARCH_VLIW: return "vliw";
        case NANAA_ARCH_EPIC: return "epic";
        case NANAA_ARCH_SIMD: return "simd";
        case NANAA_ARCH_STACK: return "stack";
        case NANAA_ARCH_ACCUMULATOR: return "accumulator";
        default: return "unknown";
    }
}

static int strcasecmp_ascii(const char* a, const char* b) {
    while (*a && *b) {
        int ca = tolower((unsigned char)*a++);
        int cb = tolower((unsigned char)*b++);
        if (ca != cb) return ca - cb;
    }
    return tolower((unsigned char)*a) - tolower((unsigned char)*b);
}

int nanaa_cpu_arch_from_name(const char* name, nanaa_cpu_arch_t* out_arch) {
    if (!name || !out_arch) return -1;
    if (strcasecmp_ascii(name, "auto") == 0) { *out_arch = NANAA_ARCH_AUTO; return 0; }
    if (strcasecmp_ascii(name, "cisc") == 0) { *out_arch = NANAA_ARCH_CISC; return 0; }
    if (strcasecmp_ascii(name, "risc") == 0) { *out_arch = NANAA_ARCH_RISC; return 0; }
    if (strcasecmp_ascii(name, "vliw") == 0) { *out_arch = NANAA_ARCH_VLIW; return 0; }
    if (strcasecmp_ascii(name, "epic") == 0) { *out_arch = NANAA_ARCH_EPIC; return 0; }
    if (strcasecmp_ascii(name, "simd") == 0 || strcasecmp_ascii(name, "vector") == 0) { *out_arch = NANAA_ARCH_SIMD; return 0; }
    if (strcasecmp_ascii(name, "stack") == 0 || strcasecmp_ascii(name, "stack-based") == 0) { *out_arch = NANAA_ARCH_STACK; return 0; }
    if (strcasecmp_ascii(name, "accumulator") == 0) { *out_arch = NANAA_ARCH_ACCUMULATOR; return 0; }
    return -1;
}

double nanaa_dot_f64(const double* a, const double* b, size_t n, nanaa_cpu_arch_t arch) {
    if (arch == NANAA_ARCH_AUTO) arch = nanaa_get_cpu_arch();
    return nanaa_noqeri_dot_f64(a, b, n, (int)arch);
}

intptr_t nanaa_ternary_matvec_arch_f64(
    nanaa_cpu_arch_t arch, const uint8_t* w_packed, size_t w_bytes,
    size_t rows, size_t cols, double scale, const double* x, double* out, size_t out_capacity) {
    if (rows == 0 || cols == 0 || out_capacity < rows || !w_packed || !x || !out) return NANAA_ERR_INVALID;
    if (!isfinite(scale) || scale <= 0.0) return NANAA_ERR_NONFINITE;
    for (size_t c = 0; c < cols; ++c) if (!isfinite(x[c])) return NANAA_ERR_NONFINITE;
    if (arch == NANAA_ARCH_AUTO) arch = nanaa_get_cpu_arch();
    return nanaa_noqeri_ternary_matvec_f64((int)arch, w_packed, w_bytes, rows, cols, scale, x, out, out_capacity);
}

intptr_t nanaa_ternary_matvec_f64(
    const uint8_t* w_packed, size_t w_bytes, size_t rows, size_t cols,
    double scale, const double* x, double* out, size_t out_capacity) {
    return nanaa_ternary_matvec_arch_f64(
        nanaa_get_cpu_arch(), w_packed, w_bytes, rows, cols, scale, x, out, out_capacity);
}

intptr_t nanaa_ternary_gemm_f64(
    const uint8_t* w_packed, size_t w_bytes, size_t rows, size_t cols,
    double scale, const double* x, size_t batch, double* out, size_t out_capacity) {
    if (batch == 0 || rows == 0 || cols == 0 || out_capacity < batch * rows || !x || !out) return NANAA_ERR_INVALID;
    for (size_t b = 0; b < batch; ++b) {
        intptr_t rc = nanaa_ternary_matvec_f64(w_packed, w_bytes, rows, cols, scale, x + b * cols, out + b * rows, rows);
        if (rc != NANAA_OK) return rc;
    }
    return NANAA_OK;
}

intptr_t nqnx_gemm(const struct NqnxGemm* r) {
    const size_t cap = 1000000;
    if (!r || !r->rows || !r->inner || !r->cols ||
        r->rows > cap / r->inner || r->inner > cap / r->cols || r->rows > cap / r->cols ||
        r->rows * r->cols > 20000000 / r->inner || !r->left || !r->right || !r->out ||
        r->capacity < r->rows * r->cols) return NANAA_ERR_INVALID;
    for (size_t i = 0; i < r->rows * r->inner; ++i) if (!isfinite(r->left[i])) return NANAA_ERR_INVALID;
    for (size_t i = 0; i < r->inner * r->cols; ++i) if (!isfinite(r->right[i])) return NANAA_ERR_INVALID;
    return nanaa_noqeri_nqnx_gemm(r->left, r->rows, r->inner, r->right, r->cols, r->out, r->capacity);
}

intptr_t nqnx_softmax(const struct NqnxSoftmax* r) {
    const size_t cap = 1000000;
    if (!r || !r->rows || !r->cols || r->rows > cap / r->cols || !r->input || !r->out ||
        r->capacity < r->rows * r->cols || r->causal > 1) return NANAA_ERR_INVALID;
    for (size_t i = 0; i < r->rows * r->cols; ++i) if (!isfinite(r->input[i])) return NANAA_ERR_INVALID;
    double* o = (double*)calloc(r->rows * r->cols, sizeof(double));
    if (!o) return NANAA_ERR_ALLOC;
    for (size_t i = 0; i < r->rows; ++i) {
        size_t n = r->causal ? (r->cols < i + 1 ? r->cols : i + 1) : r->cols;
        const double* p = r->input + i * r->cols;
        double mx = p[0];
        for (size_t k = 1; k < n; ++k) if (p[k] > mx) mx = p[k];
        double sum = 0.0;
        for (size_t k = 0; k < n; ++k) { o[i * r->cols + k] = exp(p[k] - mx); sum += o[i * r->cols + k]; }
        for (size_t k = 0; k < n; ++k) o[i * r->cols + k] /= sum;
    }
    memcpy(r->out, o, r->rows * r->cols * sizeof(double));
    free(o);
    return NANAA_OK;
}

/* --- 52-Kernel Registry & Quantization --- */
static uint16_t f32_to_f16_bits(float v) {
    uint32_t u = 0; memcpy(&u, &v, 4);
    uint32_t sign = (u >> 16) & 0x8000U;
    float a = fabsf(v); if (a > 65504.0f) a = 65504.0f;
    if (a == 0.0f) return (uint16_t)sign;
    if (a < ldexpf(1.0f, -14)) return (uint16_t)(sign | (uint32_t)llrint((double)ldexpf(a, 24)));
    int e = 0; float m = frexpf(a, &e);
    int exp16 = (e - 1) + 15;
    uint32_t mant = (uint32_t)llrint((double)((m * 2.0f - 1.0f) * 1024.0f));
    if (mant == 1024) { mant = 0; ++exp16; }
    if (exp16 >= 31) return (uint16_t)(sign | 0x7bffU);
    return (uint16_t)(sign | ((uint32_t)exp16 << 10) | mant);
}

static float f16_bits_to_f32(uint16_t h) {
    uint32_t s = (h & 0x8000U) ? 1U : 0U;
    uint32_t e = (h >> 10) & 0x1fU;
    uint32_t m = h & 0x3ffU;
    float val = (e == 0) ? ldexpf((float)m, -24)
              : (e == 31) ? (m ? NAN : INFINITY)
                          : ldexpf((float)(1024 + m), (int)e - 25);
    return s ? -val : val;
}

static uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0; memcpy(&u, &v, 4);
    uint32_t b = (u + 0x7fffU + ((u >> 16) & 1U)) >> 16;
    if ((b & 0x7fffU) == 0x7f80U) b = (b & 0x8000U) | 0x7f7fU;
    return (uint16_t)b;
}

static float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f; memcpy(&f, &u, 4); return f;
}

static uint8_t f32_to_fp8_e4m3(float v) {
    if (!isfinite(v)) return 0x7eU;
    uint8_t sign = (v < 0.0f) ? 0x80U : 0x00U;
    float a = fabsf(v); if (a > 448.0f) a = 448.0f;
    if (a < ldexpf(1.0f, -9)) return sign;
    int e = 0; float m = frexpf(a, &e);
    int exp = (e - 1) + 7;
    if (exp <= 0) {
        int mant = (int)llrint((double)ldexpf(a, 9));
        if (mant < 0) mant = 0; if (mant > 7) mant = 7;
        return (uint8_t)(sign | (uint8_t)mant);
    }
    int mant = (int)llrint((double)((m * 2.0f - 1.0f) * 8.0f));
    if (mant == 8) { mant = 0; ++exp; }
    if (exp >= 15) return (uint8_t)(sign | (15U << 3) | 6U);
    return (uint8_t)(sign | ((uint8_t)exp << 3) | (uint8_t)mant);
}

static float fp8_e4m3_to_f32(uint8_t b) {
    float s = (b & 0x80U) ? -1.0f : 1.0f;
    int e = (b >> 3) & 0x0f; int m = b & 0x07;
    if (e == 0) return s * ldexpf((float)m, -9);
    if (e == 15 && m == 7) return NAN;
    return s * ldexpf((float)(8 + m), e - 10);
}

static const float FP4_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
static const float NF4_LUT[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};
static const int8_t IQ4_NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static uint8_t f32_to_fp4_e2m1(float v) {
    uint8_t sign = (v < 0.0f) ? 8U : 0U;
    float a = fabsf(v); uint8_t best = 0; float bd = fabsf(a - FP4_E2M1_LUT[0]);
    for (uint8_t i = 1; i < 8; ++i) { float d = fabsf(a - FP4_E2M1_LUT[i]); if (d < bd) { bd = d; best = i; } }
    return (uint8_t)(sign | best);
}

static uint8_t f32_to_e8m0(float absmax) {
    if (absmax <= 0.0f) return 127;
    int e = 0; frexpf(absmax, &e);
    int biased = (e - 1) + 127;
    if (biased < 0) biased = 0; if (biased > 254) biased = 254;
    return (uint8_t)biased;
}

static float e8m0_to_f32(uint8_t e8m0) { return ldexpf(1.0f, (int)e8m0 - 127); }

static const nanaa_kernel_info_t KERNEL_TABLE[NANAA_KERNEL_COUNT] = {
    {NANAA_KERNEL_B158,       "B158",       128, 36,  1.58, 0, 1},
    {NANAA_KERNEL_I2_S,       "I2_S",       128, 36,  2.00, 0, 1},
    {NANAA_KERNEL_TL1,        "TL1",        64,  18,  2.00, 0, 1},
    {NANAA_KERNEL_TL2,        "TL2",        128, 34,  1.67, 0, 1},
    {NANAA_KERNEL_TQ1_0,      "TQ1_0",      256, 54,  1.69, 0, 1},
    {NANAA_KERNEL_TQ2_0,      "TQ2_0",      256, 66,  2.06, 0, 1},
    {NANAA_KERNEL_Q2_K,       "Q2_K",       256, 84,  2.63, 0, 0},
    {NANAA_KERNEL_Q3_K_S,     "Q3_K_S",     256, 110, 3.44, 0, 0},
    {NANAA_KERNEL_Q3_K_M,     "Q3_K_M",     256, 110, 3.44, 0, 0},
    {NANAA_KERNEL_Q3_K_L,     "Q3_K_L",     256, 110, 3.44, 0, 0},
    {NANAA_KERNEL_Q4_0,       "Q4_0",       32,  18,  4.50, 0, 0},
    {NANAA_KERNEL_Q4_1,       "Q4_1",       32,  20,  5.00, 0, 0},
    {NANAA_KERNEL_Q4_K_S,     "Q4_K_S",     256, 144, 4.50, 0, 0},
    {NANAA_KERNEL_Q4_K_M,     "Q4_K_M",     256, 144, 4.50, 0, 0},
    {NANAA_KERNEL_Q5_0,       "Q5_0",       32,  22,  5.50, 0, 0},
    {NANAA_KERNEL_Q5_1,       "Q5_1",       32,  24,  6.00, 0, 0},
    {NANAA_KERNEL_Q5_K_S,     "Q5_K_S",     256, 176, 5.50, 0, 0},
    {NANAA_KERNEL_Q5_K_M,     "Q5_K_M",     256, 176, 5.50, 0, 0},
    {NANAA_KERNEL_Q6_K,       "Q6_K",       256, 210, 6.56, 0, 0},
    {NANAA_KERNEL_Q8_0,       "Q8_0",       32,  34,  8.50, 0, 0},
    {NANAA_KERNEL_Q8_K,       "Q8_K",       256, 292, 9.13, 0, 0},
    {NANAA_KERNEL_IQ1_S,      "IQ1_S",      256, 50,  1.56, 0, 0},
    {NANAA_KERNEL_IQ1_M,      "IQ1_M",      256, 56,  1.75, 0, 0},
    {NANAA_KERNEL_IQ2_XXS,    "IQ2_XXS",    256, 66,  2.06, 0, 0},
    {NANAA_KERNEL_IQ2_XS,     "IQ2_XS",     256, 74,  2.31, 0, 0},
    {NANAA_KERNEL_IQ2_S,      "IQ2_S",      256, 82,  2.56, 0, 0},
    {NANAA_KERNEL_IQ2_M,      "IQ2_M",      256, 88,  2.75, 0, 0},
    {NANAA_KERNEL_IQ3_XXS,    "IQ3_XXS",    256, 98,  3.06, 0, 0},
    {NANAA_KERNEL_IQ3_S,      "IQ3_S",      256, 110, 3.44, 0, 0},
    {NANAA_KERNEL_IQ3_M,      "IQ3_M",      256, 118, 3.69, 0, 0},
    {NANAA_KERNEL_IQ4_NL,     "IQ4_NL",     32,  18,  4.50, 0, 0},
    {NANAA_KERNEL_IQ4_XS,     "IQ4_XS",     256, 136, 4.25, 0, 0},
    {NANAA_KERNEL_MXFP4,      "MXFP4",      32,  17,  4.25, 0, 0},
    {NANAA_KERNEL_MXFP6,      "MXFP6",      32,  25,  6.25, 0, 0},
    {NANAA_KERNEL_MXFP8,      "MXFP8",      32,  33,  8.25, 0, 0},
    {NANAA_KERNEL_NVFP4,      "NVFP4",      16,  9,   4.50, 0, 0},
    {NANAA_KERNEL_FP8,        "FP8",        1,   1,   8.00, 0, 0},
    {NANAA_KERNEL_F16,        "F16",        1,   2,   16.0, 0, 0},
    {NANAA_KERNEL_BF16,       "BF16",       1,   2,   16.0, 0, 0},
    {NANAA_KERNEL_F32,        "F32",        1,   4,   32.0, 0, 0},
    {NANAA_KERNEL_INT4,       "INT4",       32,  18,  4.50, 0, 0},
    {NANAA_KERNEL_INT8,       "INT8",       32,  34,  8.50, 0, 0},
    {NANAA_KERNEL_NF4,        "NF4",        64,  36,  4.50, 0, 0},
    {NANAA_KERNEL_GPTQ,       "GPTQ",       128, 68,  4.25, 0, 0},
    {NANAA_KERNEL_AWQ,        "AWQ",        128, 68,  4.25, 0, 0},
    {NANAA_KERNEL_OPENBLAS,   "OpenBLAS",   1,   4,   32.0, 1, 0},
    {NANAA_KERNEL_MKL,        "MKL",        1,   4,   32.0, 1, 0},
    {NANAA_KERNEL_ACCELERATE, "Accelerate", 1,   4,   32.0, 1, 0},
    {NANAA_KERNEL_ONEDNN,     "oneDNN",     1,   4,   32.0, 1, 0},
    {NANAA_KERNEL_XNNPACK,    "XNNPACK",    1,   4,   32.0, 1, 0},
    {NANAA_KERNEL_KLEIDIAI,   "KleidiAI",   1,   4,   32.0, 1, 0},
    {NANAA_KERNEL_TMAC,       "T-MAC",      32,  18,  4.50, 1, 0}
};

static int nominal_bits(nanaa_kernel_kind_t k) {
    switch (k) {
        case NANAA_KERNEL_Q2_K: case NANAA_KERNEL_IQ2_XXS: case NANAA_KERNEL_IQ2_XS:
        case NANAA_KERNEL_IQ2_S: case NANAA_KERNEL_IQ2_M: return 2;
        case NANAA_KERNEL_Q3_K_S: case NANAA_KERNEL_Q3_K_M: case NANAA_KERNEL_Q3_K_L:
        case NANAA_KERNEL_IQ3_XXS: case NANAA_KERNEL_IQ3_S: case NANAA_KERNEL_IQ3_M: return 3;
        case NANAA_KERNEL_Q4_0: case NANAA_KERNEL_Q4_1: case NANAA_KERNEL_Q4_K_S:
        case NANAA_KERNEL_Q4_K_M: case NANAA_KERNEL_IQ4_XS: case NANAA_KERNEL_INT4:
        case NANAA_KERNEL_GPTQ: case NANAA_KERNEL_AWQ: case NANAA_KERNEL_TMAC: return 4;
        case NANAA_KERNEL_Q5_0: case NANAA_KERNEL_Q5_1: case NANAA_KERNEL_Q5_K_S:
        case NANAA_KERNEL_Q5_K_M: return 5;
        case NANAA_KERNEL_Q6_K: return 6;
        case NANAA_KERNEL_Q8_0: case NANAA_KERNEL_Q8_K: case NANAA_KERNEL_INT8: return 8;
        default: return 2;
    }
}

int nanaa_kernel_info(nanaa_kernel_kind_t kind, nanaa_kernel_info_t* out_info) {
    if (kind < 0 || kind >= NANAA_KERNEL_COUNT || !out_info) return -1;
    *out_info = KERNEL_TABLE[kind];
    return 0;
}

const char* nanaa_kernel_name(nanaa_kernel_kind_t kind) {
    if (kind < 0 || kind >= NANAA_KERNEL_COUNT) return "unknown";
    return KERNEL_TABLE[kind].name;
}

int nanaa_kernel_from_name(const char* name, nanaa_kernel_kind_t* out_kind) {
    if (!name || !out_kind) return -1;
    for (int i = 0; i < NANAA_KERNEL_COUNT; ++i) {
        if (strcasecmp_ascii(name, KERNEL_TABLE[i].name) == 0) { *out_kind = KERNEL_TABLE[i].kind; return 0; }
    }
    return -1;
}

size_t nanaa_kernel_storage_bytes(nanaa_kernel_kind_t kind, size_t count) {
    if (kind < 0 || kind >= NANAA_KERNEL_COUNT) return 0;
    if (kind == NANAA_KERNEL_B158) return (count + 3) / 4;
    if (kind == NANAA_KERNEL_F32 || (KERNEL_TABLE[kind].is_backend && kind != NANAA_KERNEL_TMAC)) return count * 4;
    if (kind == NANAA_KERNEL_TMAC) return ((count + 31) / 32) * 18;
    if (kind == NANAA_KERNEL_F16 || kind == NANAA_KERNEL_BF16) return count * 2;
    if (kind == NANAA_KERNEL_FP8) return count;
    if (kind == NANAA_KERNEL_I2_S || kind == NANAA_KERNEL_TL1 || kind == NANAA_KERNEL_TL2 ||
        kind == NANAA_KERNEL_TQ1_0 || kind == NANAA_KERNEL_TQ2_0) {
        size_t bs = KERNEL_TABLE[kind].block_size;
        return ((count + bs - 1) / bs) * (2 + (bs + 3) / 4);
    }
    if (kind == NANAA_KERNEL_MXFP4) return ((count + 31) / 32) * 17;
    if (kind == NANAA_KERNEL_MXFP6) return ((count + 31) / 32) * 25;
    if (kind == NANAA_KERNEL_MXFP8) return ((count + 31) / 32) * 33;
    if (kind == NANAA_KERNEL_NVFP4) return ((count + 15) / 16) * 9;
    if (kind == NANAA_KERNEL_NF4) return ((count + 63) / 64) * 36;
    if (kind == NANAA_KERNEL_IQ4_NL) return ((count + 31) / 32) * 18;
    if (kind == NANAA_KERNEL_Q4_1 || kind == NANAA_KERNEL_Q5_1) {
        int bits = (kind == NANAA_KERNEL_Q4_1) ? 4 : 5;
        return ((count + 31) / 32) * (4 + (32 * bits + 7) / 8);
    }
    size_t bs = KERNEL_TABLE[kind].block_size;
    int bits = nominal_bits(kind);
    return ((count + bs - 1) / bs) * (2 + (bs * (size_t)bits + 7) / 8);
}

static void quant_sym(const float* src, size_t count, size_t bs, int bits, uint8_t* dst, size_t dst_bytes) {
    memset(dst, 0, dst_bytes);
    size_t nb = (count + bs - 1) / bs;
    int qmax = (1 << (bits - 1)) - 1;
    size_t stride = 2 + (bs * (size_t)bits + 7) / 8;
    uint32_t mask = (1U << bits) - 1U;
    for (size_t b = 0; b < nb; ++b) {
        size_t s = b * bs, e = (s + bs < count) ? (s + bs) : count;
        float mx = 0.0f; for (size_t i = s; i < e; ++i) { float a = fabsf(src[i]); if (a > mx) mx = a; }
        float sc = (mx > 0.0f) ? (mx / (float)qmax) : 1.0f;
        uint16_t hs = f32_to_f16_bits(sc);
        uint8_t* blk = dst + b * stride;
        blk[0] = (uint8_t)(hs & 0xffU); blk[1] = (uint8_t)(hs >> 8);
        uint8_t* p = blk + 2;
        for (size_t i = s; i < e; ++i) {
            size_t j = i - s;
            long q = lround((double)src[i] / sc);
            if (q < -qmax) q = -qmax; if (q > qmax) q = qmax;
            uint32_t u = (uint32_t)(q + qmax) & mask;
            size_t bp = j * (size_t)bits, by = bp >> 3, bo = bp & 7U;
            p[by] |= (uint8_t)((u << bo) & 0xffU);
            if (bo + (size_t)bits > 8U) p[by + 1] |= (uint8_t)((u >> (8U - bo)) & 0xffU);
        }
    }
}

static void dequant_sym(const uint8_t* src, size_t count, size_t bs, int bits, float* dst) {
    size_t nb = (count + bs - 1) / bs;
    int qmax = (1 << (bits - 1)) - 1;
    size_t stride = 2 + (bs * (size_t)bits + 7) / 8;
    uint32_t mask = (1U << bits) - 1U;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * stride;
        float sc = f16_bits_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        const uint8_t* p = blk + 2;
        size_t s = b * bs, e = (s + bs < count) ? (s + bs) : count;
        for (size_t i = s; i < e; ++i) {
            size_t j = i - s, bp = j * (size_t)bits, by = bp >> 3, bo = bp & 7U;
            uint32_t u = (p[by] >> bo);
            if (bo + (size_t)bits > 8U) u |= ((uint32_t)p[by + 1] << (8U - bo));
            u &= mask;
            dst[i] = (float)((int)u - qmax) * sc;
        }
    }
}

static void quant_asym(const float* src, size_t count, size_t bs, int bits, uint8_t* dst, size_t dst_bytes) {
    memset(dst, 0, dst_bytes);
    size_t nb = (count + bs - 1) / bs;
    int qmax = (1 << bits) - 1;
    size_t stride = 4 + (bs * (size_t)bits + 7) / 8;
    uint32_t mask = (uint32_t)qmax;
    for (size_t b = 0; b < nb; ++b) {
        size_t s = b * bs, e = (s + bs < count) ? (s + bs) : count;
        float mn = src[s], mx = src[s];
        for (size_t i = s + 1; i < e; ++i) { if (src[i] < mn) mn = src[i]; if (src[i] > mx) mx = src[i]; }
        float sc = (mx > mn) ? ((mx - mn) / (float)qmax) : 1.0f;
        uint16_t hs = f32_to_f16_bits(sc), hm = f32_to_f16_bits(mn);
        uint8_t* blk = dst + b * stride;
        blk[0] = (uint8_t)(hs & 0xffU); blk[1] = (uint8_t)(hs >> 8);
        blk[2] = (uint8_t)(hm & 0xffU); blk[3] = (uint8_t)(hm >> 8);
        uint8_t* p = blk + 4;
        for (size_t i = s; i < e; ++i) {
            size_t j = i - s;
            long q = lround((double)(src[i] - mn) / sc);
            if (q < 0) q = 0; if (q > qmax) q = qmax;
            uint32_t u = (uint32_t)q & mask;
            size_t bp = j * (size_t)bits, by = bp >> 3, bo = bp & 7U;
            p[by] |= (uint8_t)((u << bo) & 0xffU);
            if (bo + (size_t)bits > 8U) p[by + 1] |= (uint8_t)((u >> (8U - bo)) & 0xffU);
        }
    }
}

static void dequant_asym(const uint8_t* src, size_t count, size_t bs, int bits, float* dst) {
    size_t nb = (count + bs - 1) / bs;
    uint32_t mask = (1U << bits) - 1U;
    size_t stride = 4 + (bs * (size_t)bits + 7) / 8;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * stride;
        float sc = f16_bits_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        float mn = f16_bits_to_f32((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        const uint8_t* p = blk + 4;
        size_t s = b * bs, e = (s + bs < count) ? (s + bs) : count;
        for (size_t i = s; i < e; ++i) {
            size_t j = i - s, bp = j * (size_t)bits, by = bp >> 3, bo = bp & 7U;
            uint32_t u = (p[by] >> bo);
            if (bo + (size_t)bits > 8U) u |= ((uint32_t)p[by + 1] << (8U - bo));
            dst[i] = mn + (float)(u & mask) * sc;
        }
    }
}

intptr_t nanaa_kernel_quantize(
    nanaa_kernel_kind_t kind, const float* src, size_t count,
    uint8_t* dst_packed, size_t dst_capacity, size_t* out_bytes) {
    if (kind < 0 || kind >= NANAA_KERNEL_COUNT || !out_bytes || (count > 0 && (!src || !dst_packed))) return NANAA_ERR_INVALID;
    size_t needed = nanaa_kernel_storage_bytes(kind, count);
    *out_bytes = needed;
    if (dst_capacity < needed) return NANAA_ERR_INVALID;
    if (count == 0) return NANAA_OK;
    for (size_t i = 0; i < count; ++i) if (!isfinite(src[i])) return NANAA_ERR_NONFINITE;

    if (kind == NANAA_KERNEL_B158) { double sc = 1.0; return nanaa_quantize_b158(src, count, dst_packed, dst_capacity, &sc); }
    if (kind == NANAA_KERNEL_F32 || (KERNEL_TABLE[kind].is_backend && kind != NANAA_KERNEL_TMAC)) {
        memcpy(dst_packed, src, count * 4); return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_F16) {
        for (size_t i = 0; i < count; ++i) { uint16_t h = f32_to_f16_bits(src[i]); dst_packed[i*2] = (uint8_t)(h&0xffU); dst_packed[i*2+1] = (uint8_t)(h>>8); }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_BF16) {
        for (size_t i = 0; i < count; ++i) { uint16_t b = f32_to_bf16_bits(src[i]); dst_packed[i*2] = (uint8_t)(b&0xffU); dst_packed[i*2+1] = (uint8_t)(b>>8); }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_FP8) { for (size_t i = 0; i < count; ++i) dst_packed[i] = f32_to_fp8_e4m3(src[i]); return NANAA_OK; }
    if (kind == NANAA_KERNEL_I2_S || kind == NANAA_KERNEL_TL1 || kind == NANAA_KERNEL_TL2 ||
        kind == NANAA_KERNEL_TQ1_0 || kind == NANAA_KERNEL_TQ2_0) {
        memset(dst_packed, 0, needed);
        size_t bs = KERNEL_TABLE[kind].block_size, stride = 2 + (bs + 3) / 4, nb = (count + bs - 1) / bs;
        for (size_t b = 0; b < nb; ++b) {
            size_t s = b * bs, e = (s + bs < count) ? (s + bs) : count;
            double sum = 0.0; for (size_t i = s; i < e; ++i) sum += fabs((double)src[i]);
            float gamma = (sum > 0.0) ? (float)(sum / (double)(e - s)) : 1.0f;
            uint16_t hs = f32_to_f16_bits(gamma);
            uint8_t* blk = dst_packed + b * stride;
            blk[0] = (uint8_t)(hs & 0xffU); blk[1] = (uint8_t)(hs >> 8);
            uint8_t* p = blk + 2;
            for (size_t i = s; i < e; ++i) {
                size_t j = i - s; long q = lround((double)src[i] / gamma);
                uint8_t code = (q >= 1) ? 1U : (q <= -1) ? 3U : 0U;
                p[j >> 2] |= (uint8_t)(code << ((j & 3U) * 2U));
            }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_MXFP4) {
        memset(dst_packed, 0, needed);
        size_t nb = (count + 31) / 32;
        for (size_t b = 0; b < nb; ++b) {
            size_t s = b * 32, e = (s + 32 < count) ? (s + 32) : count;
            float mx = 0.0f; for (size_t i = s; i < e; ++i) if (fabsf(src[i]) > mx) mx = fabsf(src[i]);
            uint8_t e8 = f32_to_e8m0(mx / 6.0f); float sc = e8m0_to_f32(e8);
            uint8_t* blk = dst_packed + b * 17; blk[0] = e8;
            for (size_t i = s; i < e; ++i) { size_t j = i - s; blk[1 + (j >> 1)] |= (uint8_t)((f32_to_fp4_e2m1(src[i]/sc) & 0x0fU) << ((j & 1U)*4U)); }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_MXFP8) {
        memset(dst_packed, 0, needed);
        size_t nb = (count + 31) / 32;
        for (size_t b = 0; b < nb; ++b) {
            size_t s = b * 32, e = (s + 32 < count) ? (s + 32) : count;
            float mx = 0.0f; for (size_t i = s; i < e; ++i) if (fabsf(src[i]) > mx) mx = fabsf(src[i]);
            uint8_t e8 = f32_to_e8m0(mx / 448.0f); float sc = e8m0_to_f32(e8);
            uint8_t* blk = dst_packed + b * 33; blk[0] = e8;
            for (size_t i = s; i < e; ++i) blk[1 + (i - s)] = f32_to_fp8_e4m3(src[i] / sc);
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_NVFP4) {
        memset(dst_packed, 0, needed);
        size_t nb = (count + 15) / 16;
        for (size_t b = 0; b < nb; ++b) {
            size_t s = b * 16, e = (s + 16 < count) ? (s + 16) : count;
            float mx = 0.0f; for (size_t i = s; i < e; ++i) if (fabsf(src[i]) > mx) mx = fabsf(src[i]);
            uint8_t s8 = f32_to_fp8_e4m3(mx > 0.0f ? (mx / 6.0f) : 1.0f); float sc = fp8_e4m3_to_f32(s8); if (sc <= 0.0f) sc = 1.0f;
            uint8_t* blk = dst_packed + b * 9; blk[0] = s8;
            for (size_t i = s; i < e; ++i) { size_t j = i - s; blk[1 + (j >> 1)] |= (uint8_t)((f32_to_fp4_e2m1(src[i]/sc) & 0x0fU) << ((j & 1U)*4U)); }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_NF4) {
        memset(dst_packed, 0, needed);
        size_t nb = (count + 63) / 64;
        for (size_t b = 0; b < nb; ++b) {
            size_t s = b * 64, e = (s + 64 < count) ? (s + 64) : count;
            float mx = 0.0f; for (size_t i = s; i < e; ++i) if (fabsf(src[i]) > mx) mx = fabsf(src[i]);
            float sc = (mx > 0.0f) ? mx : 1.0f;
            uint8_t* blk = dst_packed + b * 36; memcpy(blk, &sc, 4);
            for (size_t i = s; i < e; ++i) {
                float norm = src[i] / sc; uint8_t best = 0; float bd = fabsf(norm - NF4_LUT[0]);
                for (uint8_t k = 1; k < 16; ++k) { float d = fabsf(norm - NF4_LUT[k]); if (d < bd) { bd = d; best = k; } }
                size_t j = i - s; blk[4 + (j >> 1)] |= (uint8_t)(best << ((j & 1U) * 4U));
            }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_IQ4_NL) {
        memset(dst_packed, 0, needed);
        size_t nb = (count + 31) / 32;
        for (size_t b = 0; b < nb; ++b) {
            size_t s = b * 32, e = (s + 32 < count) ? (s + 32) : count;
            float mx = 0.0f; for (size_t i = s; i < e; ++i) if (fabsf(src[i]) > mx) mx = fabsf(src[i]);
            float sc = (mx > 0.0f) ? (mx / 127.0f) : 1.0f; uint16_t hs = f32_to_f16_bits(sc);
            uint8_t* blk = dst_packed + b * 18; blk[0] = (uint8_t)(hs & 0xffU); blk[1] = (uint8_t)(hs >> 8);
            for (size_t i = s; i < e; ++i) {
                float target = src[i] / sc; uint8_t best = 0; float bd = fabsf(target - (float)IQ4_NL_LUT[0]);
                for (uint8_t k = 1; k < 16; ++k) { float d = fabsf(target - (float)IQ4_NL_LUT[k]); if (d < bd) { bd = d; best = k; } }
                size_t j = i - s; blk[2 + (j >> 1)] |= (uint8_t)(best << ((j & 1U) * 4U));
            }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_Q4_1 || kind == NANAA_KERNEL_Q5_1) {
        quant_asym(src, count, 32, (kind == NANAA_KERNEL_Q4_1) ? 4 : 5, dst_packed, needed);
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_MXFP6) { quant_sym(src, count, 32, 6, dst_packed, needed); return NANAA_OK; }
    quant_sym(src, count, KERNEL_TABLE[kind].block_size, nominal_bits(kind), dst_packed, needed);
    return NANAA_OK;
}

intptr_t nanaa_kernel_dequantize(
    nanaa_kernel_kind_t kind, const uint8_t* src_packed, size_t src_bytes,
    size_t count, float* dst, size_t dst_capacity) {
    if (kind < 0 || kind >= NANAA_KERNEL_COUNT || dst_capacity < count || (count > 0 && (!src_packed || !dst))) return NANAA_ERR_INVALID;
    if (src_bytes != nanaa_kernel_storage_bytes(kind, count)) return NANAA_ERR_INVALID;
    if (count == 0) return NANAA_OK;

    if (kind == NANAA_KERNEL_B158) return nanaa_dequantize_b158(src_packed, src_bytes, count, 1.0, dst, dst_capacity);
    if (kind == NANAA_KERNEL_F32 || (KERNEL_TABLE[kind].is_backend && kind != NANAA_KERNEL_TMAC)) {
        memcpy(dst, src_packed, count * 4); return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_F16) { for (size_t i = 0; i < count; ++i) dst[i] = f16_bits_to_f32((uint16_t)src_packed[i*2] | ((uint16_t)src_packed[i*2+1]<<8)); return NANAA_OK; }
    if (kind == NANAA_KERNEL_BF16) { for (size_t i = 0; i < count; ++i) dst[i] = bf16_bits_to_f32((uint16_t)src_packed[i*2] | ((uint16_t)src_packed[i*2+1]<<8)); return NANAA_OK; }
    if (kind == NANAA_KERNEL_FP8) { for (size_t i = 0; i < count; ++i) dst[i] = fp8_e4m3_to_f32(src_packed[i]); return NANAA_OK; }
    if (kind == NANAA_KERNEL_I2_S || kind == NANAA_KERNEL_TL1 || kind == NANAA_KERNEL_TL2 ||
        kind == NANAA_KERNEL_TQ1_0 || kind == NANAA_KERNEL_TQ2_0) {
        size_t bs = KERNEL_TABLE[kind].block_size, stride = 2 + (bs + 3) / 4, nb = (count + bs - 1) / bs;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src_packed + b * stride;
            float gamma = f16_bits_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            const uint8_t* p = blk + 2;
            size_t s = b * bs, e = (s + bs < count) ? (s + bs) : count;
            for (size_t i = s; i < e; ++i) {
                size_t j = i - s; uint8_t code = (p[j >> 2] >> ((j & 3U) * 2U)) & 3U;
                dst[i] = ((code == 1U) ? 1.0f : (code == 3U) ? -1.0f : 0.0f) * gamma;
            }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_MXFP4) {
        size_t nb = (count + 31) / 32;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src_packed + b * 17; float sc = e8m0_to_f32(blk[0]);
            size_t s = b * 32, e = (s + 32 < count) ? (s + 32) : count;
            for (size_t i = s; i < e; ++i) { size_t j = i - s; dst[i] = FP4_E2M1_LUT[(blk[1 + (j >> 1)] >> ((j & 1U) * 4U)) & 0x0fU] * sc; }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_MXFP8) {
        size_t nb = (count + 31) / 32;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src_packed + b * 33; float sc = e8m0_to_f32(blk[0]);
            size_t s = b * 32, e = (s + 32 < count) ? (s + 32) : count;
            for (size_t i = s; i < e; ++i) dst[i] = fp8_e4m3_to_f32(blk[1 + (i - s)]) * sc;
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_NVFP4) {
        size_t nb = (count + 15) / 16;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src_packed + b * 9; float sc = fp8_e4m3_to_f32(blk[0]);
            size_t s = b * 16, e = (s + 16 < count) ? (s + 16) : count;
            for (size_t i = s; i < e; ++i) { size_t j = i - s; dst[i] = FP4_E2M1_LUT[(blk[1 + (j >> 1)] >> ((j & 1U) * 4U)) & 0x0fU] * sc; }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_NF4) {
        size_t nb = (count + 63) / 64;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src_packed + b * 36; float sc = 1.0f; memcpy(&sc, blk, 4);
            size_t s = b * 64, e = (s + 64 < count) ? (s + 64) : count;
            for (size_t i = s; i < e; ++i) { size_t j = i - s; dst[i] = NF4_LUT[(blk[4 + (j >> 1)] >> ((j & 1U) * 4U)) & 0x0fU] * sc; }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_IQ4_NL) {
        size_t nb = (count + 31) / 32;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src_packed + b * 18;
            float sc = f16_bits_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            size_t s = b * 32, e = (s + 32 < count) ? (s + 32) : count;
            for (size_t i = s; i < e; ++i) { size_t j = i - s; dst[i] = (float)IQ4_NL_LUT[(blk[2 + (j >> 1)] >> ((j & 1U) * 4U)) & 0x0fU] * sc; }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_Q4_1 || kind == NANAA_KERNEL_Q5_1) {
        dequant_asym(src_packed, count, 32, (kind == NANAA_KERNEL_Q4_1) ? 4 : 5, dst);
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_MXFP6) { dequant_sym(src_packed, count, 32, 6, dst); return NANAA_OK; }
    dequant_sym(src_packed, count, KERNEL_TABLE[kind].block_size, nominal_bits(kind), dst);
    return NANAA_OK;
}

intptr_t nanaa_kernel_matvec(
    nanaa_kernel_kind_t kind, nanaa_cpu_arch_t arch, const uint8_t* w_packed, size_t w_bytes,
    size_t rows, size_t cols, const double* x, double* out, size_t out_capacity) {
    if (kind < 0 || kind >= NANAA_KERNEL_COUNT || rows == 0 || cols == 0 || out_capacity < rows || !w_packed || !x || !out) {
        return NANAA_ERR_INVALID;
    }
    if (w_bytes != nanaa_kernel_storage_bytes(kind, rows * cols)) return NANAA_ERR_INVALID;
    if (arch == NANAA_ARCH_AUTO) arch = nanaa_get_cpu_arch();
    if (kind == NANAA_KERNEL_B158) {
        return nanaa_ternary_matvec_arch_f64(arch, w_packed, w_bytes, rows, cols, 1.0, x, out, out_capacity);
    }

    float* wf = (float*)malloc(rows * cols * sizeof(float));
    double* row_d = (double*)malloc(cols * sizeof(double));
    if (!wf || !row_d) { free(wf); free(row_d); return NANAA_ERR_ALLOC; }
    intptr_t rc = nanaa_kernel_dequantize(kind, w_packed, w_bytes, rows * cols, wf, rows * cols);
    if (rc == NANAA_OK) {
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) row_d[c] = (double)wf[r * cols + c];
            out[r] = nanaa_dot_f64(row_d, x, cols, arch);
        }
    }
    free(wf); free(row_d);
    return rc;
}
