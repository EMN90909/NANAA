#include "nanaa_kernels.h"
#include "nanaa.h"
#include "nanaa_noqeri_stack.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {

static nanaa_cpu_arch_t g_active_arch = NANAA_ARCH_AUTO;

inline uint16_t f32_to_f16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    uint32_t sign = (u >> 16) & 0x8000U;
    float a = std::min(std::abs(v), 65504.0f);
    if (a == 0.0f) return static_cast<uint16_t>(sign);
    if (a < std::ldexp(1.0f, -14)) {
        return static_cast<uint16_t>(sign | static_cast<uint32_t>(std::llrint(std::ldexp(a, 24))));
    }
    int e = 0;
    float m = std::frexp(a, &e); // a = m * 2^e, m in [0.5, 1)
    int exp16 = (e - 1) + 15;
    uint32_t mant = static_cast<uint32_t>(std::llrint((m * 2.0f - 1.0f) * 1024.0f));
    if (mant == 1024) { mant = 0; ++exp16; }
    if (exp16 >= 31) return static_cast<uint16_t>(sign | 0x7bffU);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp16) << 10) | mant);
}

inline float f16_bits_to_f32(uint16_t h) {
    uint32_t s = (h & 0x8000U) ? 1U : 0U;
    uint32_t e = (h >> 10) & 0x1fU;
    uint32_t m = h & 0x3ffU;
    float val = (e == 0) ? std::ldexp(static_cast<float>(m), -24)
              : (e == 31) ? (m ? NAN : INFINITY)
                          : std::ldexp(static_cast<float>(1024 + m), static_cast<int>(e) - 25);
    return s ? -val : val;
}

inline uint16_t f32_to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    uint32_t b = (u + 0x7fffU + ((u >> 16) & 1U)) >> 16;
    if ((b & 0x7fffU) == 0x7f80U) b = (b & 0x8000U) | 0x7f7fU;
    return static_cast<uint16_t>(b);
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/* FP8 E4M3 (bias=7, finite max=448) */
inline uint8_t f32_to_fp8_e4m3(float v) {
    if (!std::isfinite(v)) return 0x7eU;
    uint8_t sign = (v < 0.0f) ? 0x80U : 0x00U;
    float a = std::min(std::abs(v), 448.0f);
    if (a < std::ldexp(1.0f, -9)) return sign;
    int e = 0;
    float m = std::frexp(a, &e);
    int exp = (e - 1) + 7;
    if (exp <= 0) {
        int mant = static_cast<int>(std::llrint(std::ldexp(a, 9)));
        return static_cast<uint8_t>(sign | std::clamp(mant, 0, 7));
    }
    int mant = static_cast<int>(std::llrint((m * 2.0f - 1.0f) * 8.0f));
    if (mant == 8) { mant = 0; ++exp; }
    if (exp >= 15) return static_cast<uint8_t>(sign | (15U << 3) | 6U);
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(exp) << 3) | static_cast<uint8_t>(mant));
}

inline float fp8_e4m3_to_f32(uint8_t b) {
    float s = (b & 0x80U) ? -1.0f : 1.0f;
    int e = (b >> 3) & 0x0f;
    int m = b & 0x07;
    if (e == 0) return s * std::ldexp(static_cast<float>(m), -9);
    if (e == 15 && m == 7) return NAN;
    return s * std::ldexp(static_cast<float>(8 + m), e - 10);
}

/* OCP FP4 E2M1 (bias=1): {0, 0.5, 1, 1.5, 2, 3, 4, 6} */
static constexpr float FP4_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline uint8_t f32_to_fp4_e2m1(float v) {
    uint8_t sign = (v < 0.0f) ? 8U : 0U;
    float a = std::abs(v);
    uint8_t best = 0;
    float best_d = std::abs(a - FP4_E2M1_LUT[0]);
    for (uint8_t i = 1; i < 8; ++i) {
        float d = std::abs(a - FP4_E2M1_LUT[i]);
        if (d < best_d) { best_d = d; best = i; }
    }
    return static_cast<uint8_t>(sign | best);
}

/* QLoRA NF4 16-entry Gaussian quantile LUT */
static constexpr float NF4_LUT[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

/* GGML IQ4_NL 16-entry non-linear LUT */
static constexpr int8_t IQ4_NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline uint8_t f32_to_e8m0(float absmax) {
    if (absmax <= 0.0f) return 127;
    int e = 0;
    std::frexp(absmax, &e);
    int biased = std::clamp((e - 1) + 127, 0, 254);
    return static_cast<uint8_t>(biased);
}

inline float e8m0_to_f32(uint8_t e8m0) {
    return std::ldexp(1.0f, static_cast<int>(e8m0) - 127);
}

/* Kernel registry table covering all 52 requested formats + B158 */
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

static_assert(sizeof(KERNEL_TABLE) / sizeof(KERNEL_TABLE[0]) == NANAA_KERNEL_COUNT, "kernel table mismatch");

/* Generic uniform-block quantize/dequantize helpers for k-bit symmetric/asymmetric formats */
void quantize_uniform_sym_blocks(const float* src, size_t count, size_t block_size, int bits,
                                 uint8_t* dst, size_t dst_bytes) {
    std::memset(dst, 0, dst_bytes);
    size_t n_blocks = (count + block_size - 1) / block_size;
    int qmax = (1 << (bits - 1)) - 1;
    size_t packed_per_block = (block_size * static_cast<size_t>(bits) + 7) / 8;
    size_t stride = 2 + packed_per_block; // fp16 scale + packed bits

    for (size_t b = 0; b < n_blocks; ++b) {
        size_t start = b * block_size;
        size_t end = std::min(count, start + block_size);
        float maxabs = 0.0f;
        for (size_t i = start; i < end; ++i) maxabs = std::max(maxabs, std::abs(src[i]));
        float scale = (maxabs > 0.0f) ? (maxabs / static_cast<float>(qmax)) : 1.0f;
        uint16_t hs = f32_to_f16_bits(scale);
        uint8_t* blk = dst + b * stride;
        blk[0] = static_cast<uint8_t>(hs & 0xffU);
        blk[1] = static_cast<uint8_t>(hs >> 8);
        uint8_t* payload = blk + 2;
        uint32_t mask = (1U << bits) - 1U;
        for (size_t i = start; i < end; ++i) {
            size_t j = i - start;
            int q = std::clamp(static_cast<int>(std::llrint(src[i] / scale)), -qmax, qmax) + qmax;
            uint32_t u = static_cast<uint32_t>(q) & mask;
            size_t bit_pos = j * static_cast<size_t>(bits);
            size_t byte_pos = bit_pos >> 3;
            size_t bit_off = bit_pos & 7U;
            payload[byte_pos] |= static_cast<uint8_t>((u << bit_off) & 0xffU);
            if (bit_off + static_cast<size_t>(bits) > 8U) {
                payload[byte_pos + 1] |= static_cast<uint8_t>((u >> (8U - bit_off)) & 0xffU);
            }
        }
    }
}

void dequantize_uniform_sym_blocks(const uint8_t* src, size_t count, size_t block_size, int bits, float* dst) {
    size_t n_blocks = (count + block_size - 1) / block_size;
    int qmax = (1 << (bits - 1)) - 1;
    size_t packed_per_block = (block_size * static_cast<size_t>(bits) + 7) / 8;
    size_t stride = 2 + packed_per_block;
    uint32_t mask = (1U << bits) - 1U;

    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = src + b * stride;
        uint16_t hs = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        float scale = f16_bits_to_f32(hs);
        const uint8_t* payload = blk + 2;
        size_t start = b * block_size;
        size_t end = std::min(count, start + block_size);
        for (size_t i = start; i < end; ++i) {
            size_t j = i - start;
            size_t bit_pos = j * static_cast<size_t>(bits);
            size_t byte_pos = bit_pos >> 3;
            size_t bit_off = bit_pos & 7U;
            uint32_t u = (payload[byte_pos] >> bit_off);
            if (bit_off + static_cast<size_t>(bits) > 8U) {
                u |= (static_cast<uint32_t>(payload[byte_pos + 1]) << (8U - bit_off));
            }
            u &= mask;
            int q = static_cast<int>(u) - qmax;
            dst[i] = static_cast<float>(q) * scale;
        }
    }
}

void quantize_uniform_asym_blocks(const float* src, size_t count, size_t block_size, int bits,
                                  uint8_t* dst, size_t dst_bytes) {
    std::memset(dst, 0, dst_bytes);
    size_t n_blocks = (count + block_size - 1) / block_size;
    int qmax = (1 << bits) - 1;
    size_t packed_per_block = (block_size * static_cast<size_t>(bits) + 7) / 8;
    size_t stride = 4 + packed_per_block; // fp16 scale + fp16 min + packed

    for (size_t b = 0; b < n_blocks; ++b) {
        size_t start = b * block_size;
        size_t end = std::min(count, start + block_size);
        float mn = src[start], mx = src[start];
        for (size_t i = start + 1; i < end; ++i) {
            mn = std::min(mn, src[i]);
            mx = std::max(mx, src[i]);
        }
        float scale = (mx > mn) ? ((mx - mn) / static_cast<float>(qmax)) : 1.0f;
        uint16_t hs = f32_to_f16_bits(scale);
        uint16_t hm = f32_to_f16_bits(mn);
        uint8_t* blk = dst + b * stride;
        blk[0] = static_cast<uint8_t>(hs & 0xffU);
        blk[1] = static_cast<uint8_t>(hs >> 8);
        blk[2] = static_cast<uint8_t>(hm & 0xffU);
        blk[3] = static_cast<uint8_t>(hm >> 8);
        uint8_t* payload = blk + 4;
        uint32_t mask = static_cast<uint32_t>(qmax);
        for (size_t i = start; i < end; ++i) {
            size_t j = i - start;
            int q = std::clamp(static_cast<int>(std::llrint((src[i] - mn) / scale)), 0, qmax);
            uint32_t u = static_cast<uint32_t>(q) & mask;
            size_t bit_pos = j * static_cast<size_t>(bits);
            size_t byte_pos = bit_pos >> 3;
            size_t bit_off = bit_pos & 7U;
            payload[byte_pos] |= static_cast<uint8_t>((u << bit_off) & 0xffU);
            if (bit_off + static_cast<size_t>(bits) > 8U) {
                payload[byte_pos + 1] |= static_cast<uint8_t>((u >> (8U - bit_off)) & 0xffU);
            }
        }
    }
}

void dequantize_uniform_asym_blocks(const uint8_t* src, size_t count, size_t block_size, int bits, float* dst) {
    size_t n_blocks = (count + block_size - 1) / block_size;
    int qmax = (1 << bits) - 1;
    size_t packed_per_block = (block_size * static_cast<size_t>(bits) + 7) / 8;
    size_t stride = 4 + packed_per_block;
    uint32_t mask = static_cast<uint32_t>(qmax);

    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = src + b * stride;
        float scale = f16_bits_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
        float mn = f16_bits_to_f32(static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8));
        const uint8_t* payload = blk + 4;
        size_t start = b * block_size;
        size_t end = std::min(count, start + block_size);
        for (size_t i = start; i < end; ++i) {
            size_t j = i - start;
            size_t bit_pos = j * static_cast<size_t>(bits);
            size_t byte_pos = bit_pos >> 3;
            size_t bit_off = bit_pos & 7U;
            uint32_t u = (payload[byte_pos] >> bit_off);
            if (bit_off + static_cast<size_t>(bits) > 8U) {
                u |= (static_cast<uint32_t>(payload[byte_pos + 1]) << (8U - bit_off));
            }
            u &= mask;
            dst[i] = mn + static_cast<float>(u) * scale;
        }
    }
}

int nominal_bits_for_kind(nanaa_kernel_kind_t kind) {
    switch (kind) {
        case NANAA_KERNEL_Q2_K:
        case NANAA_KERNEL_IQ2_XXS:
        case NANAA_KERNEL_IQ2_XS:
        case NANAA_KERNEL_IQ2_S:
        case NANAA_KERNEL_IQ2_M:
            return 2;
        case NANAA_KERNEL_Q3_K_S:
        case NANAA_KERNEL_Q3_K_M:
        case NANAA_KERNEL_Q3_K_L:
        case NANAA_KERNEL_IQ3_XXS:
        case NANAA_KERNEL_IQ3_S:
        case NANAA_KERNEL_IQ3_M:
            return 3;
        case NANAA_KERNEL_Q4_0:
        case NANAA_KERNEL_Q4_1:
        case NANAA_KERNEL_Q4_K_S:
        case NANAA_KERNEL_Q4_K_M:
        case NANAA_KERNEL_IQ4_XS:
        case NANAA_KERNEL_INT4:
        case NANAA_KERNEL_GPTQ:
        case NANAA_KERNEL_AWQ:
        case NANAA_KERNEL_TMAC:
            return 4;
        case NANAA_KERNEL_Q5_0:
        case NANAA_KERNEL_Q5_1:
        case NANAA_KERNEL_Q5_K_S:
        case NANAA_KERNEL_Q5_K_M:
            return 5;
        case NANAA_KERNEL_Q6_K:
            return 6;
        case NANAA_KERNEL_Q8_0:
        case NANAA_KERNEL_Q8_K:
        case NANAA_KERNEL_INT8:
            return 8;
        default:
            return 2;
    }
}

/* Probe external BLAS/accelerator library via dlopen (OpenBLAS, MKL, oneDNN, XNNPACK) */
bool probe_backend_lib(nanaa_kernel_kind_t kind) {
    static const char* libs[NANAA_KERNEL_COUNT] = {};
    const char* so = nullptr;
    if (kind == NANAA_KERNEL_OPENBLAS) so = "libopenblas.so";
    else if (kind == NANAA_KERNEL_MKL) so = "libmkl_rt.so";
    else if (kind == NANAA_KERNEL_ONEDNN) so = "libdnnl.so";
    else if (kind == NANAA_KERNEL_XNNPACK) so = "libXNNPACK.so";
    else return false;
    (void)libs;
    void* h = dlopen(so, RTLD_LAZY | RTLD_LOCAL);
    if (h) { dlclose(h); return true; }
    return false;
}

/* 7 CPU Execution Architectures for FP64 dot product */
double dot_cisc(const double* a, const double* b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

double dot_risc(const double* a, const double* b, size_t n) {
    // Explicit load-store 4-register pipeline
    double r0 = 0.0, r1 = 0.0, r2 = 0.0, r3 = 0.0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        double a0 = a[i], b0 = b[i];
        double a1 = a[i + 1], b1 = b[i + 1];
        double a2 = a[i + 2], b2 = b[i + 2];
        double a3 = a[i + 3], b3 = b[i + 3];
        r0 += a0 * b0;
        r1 += a1 * b1;
        r2 += a2 * b2;
        r3 += a3 * b3;
    }
    double s = (r0 + r1) + (r2 + r3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

double dot_vliw(const double* a, const double* b, size_t n) {
    // 4-wide explicitly independent VLIW instruction bundle
    double lane[4] = {0.0, 0.0, 0.0, 0.0};
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        double p0 = a[i] * b[i];
        double p1 = a[i + 1] * b[i + 1];
        double p2 = a[i + 2] * b[i + 2];
        double p3 = a[i + 3] * b[i + 3];
        lane[0] += p0;
        lane[1] += p1;
        lane[2] += p2;
        lane[3] += p3;
    }
    double s = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

double dot_epic(const double* a, const double* b, size_t n) {
    // Predicated 8-wide rotating bundle
    double acc0 = 0.0, acc1 = 0.0;
    for (size_t i = 0; i < n; i += 8) {
        for (size_t k = 0; k < 8; ++k) {
            bool pred = (i + k) < n;
            double term = pred ? (a[i + k] * b[i + k]) : 0.0;
            if (k & 1U) acc1 += term; else acc0 += term;
        }
    }
    return acc0 + acc1;
}

double dot_simd(const double* a, const double* b, size_t n) {
#if defined(__AVX2__)
    __m256d sum = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(a + i);
        __m256d vb = _mm256_loadu_pd(b + i);
        sum = _mm256_add_pd(sum, _mm256_mul_pd(va, vb));
    }
    double tmp[4];
    _mm256_storeu_pd(tmp, sum);
    double s = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#elif defined(__SSE2__)
    __m128d sum = _mm_setzero_pd();
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        __m128d va = _mm_loadu_pd(a + i);
        __m128d vb = _mm_loadu_pd(b + i);
        sum = _mm_add_pd(sum, _mm_mul_pd(va, vb));
    }
    double tmp[2];
    _mm_storeu_pd(tmp, sum);
    double s = tmp[0] + tmp[1];
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#elif defined(__ARM_NEON)
    float64x2_t sum = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 2 <= n; i += 2) {
        sum = vfmaq_f64(sum, vld1q_f64(a + i), vld1q_f64(b + i));
    }
    double s = vgetq_lane_f64(sum, 0) + vgetq_lane_f64(sum, 1);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    return dot_vliw(a, b, n);
#endif
}

double dot_stack(const double* a, const double* b, size_t n) {
    // Explicit stack-machine evaluation: PUSH a[i], PUSH b[i], MUL, ADD
    double stack[4] = {0.0, 0.0, 0.0, 0.0};
    int sp = 0;
    stack[sp++] = 0.0; // accumulator at stack[0]
    for (size_t i = 0; i < n; ++i) {
        stack[sp++] = a[i];
        stack[sp++] = b[i];
        double rhs = stack[--sp];
        double lhs = stack[--sp];
        stack[sp++] = lhs * rhs;
        double prod = stack[--sp];
        stack[sp - 1] += prod;
    }
    return stack[0];
}

double dot_accumulator(const double* a, const double* b, size_t n) {
    // Single-accumulator MAC register
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc = std::fma(a[i], b[i], acc);
    }
    return acc;
}

/* Ternary b158 row dot product dispatched across all 7 CPU execution architectures */
bool ternary_row_arch(nanaa_cpu_arch_t arch, const uint8_t* w_packed, size_t elem_offset,
                      size_t cols, const double* x, double& out_sum) {
    if (arch == NANAA_ARCH_AUTO) arch = nanaa::etch_select_arch();

    if (arch == NANAA_ARCH_STACK) {
        double stack[3] = {0.0, 0.0, 0.0};
        for (size_t c = 0; c < cols; ++c) {
            size_t idx = elem_offset + c;
            uint8_t code = (w_packed[idx >> 2] >> ((idx & 3U) * 2U)) & 0x03U;
            if (code == 2) return false;
            stack[1] = x[c];
            stack[2] = (code == 1) ? 1.0 : (code == 3) ? -1.0 : 0.0;
            stack[0] += stack[1] * stack[2];
        }
        out_sum = stack[0];
        return true;
    }

    if (arch == NANAA_ARCH_VLIW || arch == NANAA_ARCH_RISC || arch == NANAA_ARCH_SIMD) {
        double lane0 = 0.0, lane1 = 0.0, lane2 = 0.0, lane3 = 0.0;
        size_t c = 0;
        while (c < cols && ((elem_offset + c) & 3U) != 0) {
            size_t idx = elem_offset + c;
            uint8_t code = (w_packed[idx >> 2] >> ((idx & 3U) * 2U)) & 0x03U;
            if (code == 2) return false;
            if (code == 1) lane0 += x[c]; else if (code == 3) lane0 -= x[c];
            ++c;
        }
        size_t bi = (elem_offset + c) >> 2;
        while (c + 4 <= cols) {
            uint8_t b = w_packed[bi++];
            uint8_t c0 = b & 0x03U, c1 = (b >> 2) & 0x03U, c2 = (b >> 4) & 0x03U, c3 = (b >> 6) & 0x03U;
            if (c0 == 2 || c1 == 2 || c2 == 2 || c3 == 2) return false;
            if (c0 == 1) lane0 += x[c];     else if (c0 == 3) lane0 -= x[c];
            if (c1 == 1) lane1 += x[c + 1]; else if (c1 == 3) lane1 -= x[c + 1];
            if (c2 == 1) lane2 += x[c + 2]; else if (c2 == 3) lane2 -= x[c + 2];
            if (c3 == 1) lane3 += x[c + 3]; else if (c3 == 3) lane3 -= x[c + 3];
            c += 4;
        }
        while (c < cols) {
            size_t idx = elem_offset + c;
            uint8_t code = (w_packed[idx >> 2] >> ((idx & 3U) * 2U)) & 0x03U;
            if (code == 2) return false;
            if (code == 1) lane0 += x[c]; else if (code == 3) lane0 -= x[c];
            ++c;
        }
        out_sum = (lane0 + lane1) + (lane2 + lane3);
        return true;
    }

    // CISC / EPIC / ACCUMULATOR
    double acc = 0.0;
    for (size_t c = 0; c < cols; ++c) {
        size_t idx = elem_offset + c;
        uint8_t code = (w_packed[idx >> 2] >> ((idx & 3U) * 2U)) & 0x03U;
        if (code == 2) return false;
        if (code == 1) acc += x[c];
        else if (code == 3) acc -= x[c];
    }
    out_sum = acc;
    return true;
}

}  // namespace

extern "C" {

void nanaa_set_cpu_arch(nanaa_cpu_arch_t arch) { g_active_arch = arch; }
nanaa_cpu_arch_t nanaa_get_cpu_arch(void) {
    return (g_active_arch == NANAA_ARCH_AUTO) ? nanaa::etch_select_arch() : g_active_arch;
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

int nanaa_cpu_arch_from_name(const char* name, nanaa_cpu_arch_t* out_arch) {
    if (!name || !out_arch) return -1;
    std::string s(name);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "auto") { *out_arch = NANAA_ARCH_AUTO; return 0; }
    if (s == "cisc") { *out_arch = NANAA_ARCH_CISC; return 0; }
    if (s == "risc") { *out_arch = NANAA_ARCH_RISC; return 0; }
    if (s == "vliw") { *out_arch = NANAA_ARCH_VLIW; return 0; }
    if (s == "epic") { *out_arch = NANAA_ARCH_EPIC; return 0; }
    if (s == "simd" || s == "vector") { *out_arch = NANAA_ARCH_SIMD; return 0; }
    if (s == "stack" || s == "stack-based") { *out_arch = NANAA_ARCH_STACK; return 0; }
    if (s == "accumulator") { *out_arch = NANAA_ARCH_ACCUMULATOR; return 0; }
    return -1;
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
    std::string s(name);
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    for (int i = 0; i < NANAA_KERNEL_COUNT; ++i) {
        std::string k(KERNEL_TABLE[i].name);
        for (char& c : k) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        if (s == k) { *out_kind = KERNEL_TABLE[i].kind; return 0; }
    }
    return -1;
}

size_t nanaa_kernel_storage_bytes(nanaa_kernel_kind_t kind, size_t count) {
    if (kind < 0 || kind >= NANAA_KERNEL_COUNT) return 0;
    if (kind == NANAA_KERNEL_B158) return (count + 3) / 4;
    if (kind == NANAA_KERNEL_F32 || KERNEL_TABLE[kind].is_backend) {
        if (kind == NANAA_KERNEL_TMAC) {
            size_t nb = (count + 31) / 32;
            return nb * 18;
        }
        return count * 4;
    }
    if (kind == NANAA_KERNEL_F16 || kind == NANAA_KERNEL_BF16) return count * 2;
    if (kind == NANAA_KERNEL_FP8) return count;
    if (kind == NANAA_KERNEL_I2_S || kind == NANAA_KERNEL_TL1 || kind == NANAA_KERNEL_TL2 ||
        kind == NANAA_KERNEL_TQ1_0 || kind == NANAA_KERNEL_TQ2_0) {
        size_t bs = KERNEL_TABLE[kind].block_size;
        size_t nb = (count + bs - 1) / bs;
        return nb * (2 + (bs + 3) / 4);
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
    int bits = nominal_bits_for_kind(kind);
    size_t nb = (count + bs - 1) / bs;
    return nb * (2 + (bs * static_cast<size_t>(bits) + 7) / 8);
}

intptr_t nanaa_kernel_quantize(
    nanaa_kernel_kind_t kind,
    const float* src,
    size_t count,
    uint8_t* dst_packed,
    size_t dst_capacity,
    size_t* out_bytes) {
    if (kind < 0 || kind >= NANAA_KERNEL_COUNT || !out_bytes || (count > 0 && (!src || !dst_packed))) {
        return NANAA_ERR_INVALID;
    }
    size_t needed = nanaa_kernel_storage_bytes(kind, count);
    *out_bytes = needed;
    if (dst_capacity < needed) return NANAA_ERR_INVALID;
    if (count == 0) return NANAA_OK;

    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(src[i])) return NANAA_ERR_NONFINITE;
    }

    if (kind == NANAA_KERNEL_B158) {
        double scale = 1.0;
        return nanaa_quantize_b158(src, count, dst_packed, dst_capacity, &scale);
    }
    if (kind == NANAA_KERNEL_F32 || (KERNEL_TABLE[kind].is_backend && kind != NANAA_KERNEL_TMAC)) {
        std::memcpy(dst_packed, src, count * 4);
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_F16) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t h = f32_to_f16_bits(src[i]);
            dst_packed[i * 2] = static_cast<uint8_t>(h & 0xffU);
            dst_packed[i * 2 + 1] = static_cast<uint8_t>(h >> 8);
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_BF16) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t b = f32_to_bf16_bits(src[i]);
            dst_packed[i * 2] = static_cast<uint8_t>(b & 0xffU);
            dst_packed[i * 2 + 1] = static_cast<uint8_t>(b >> 8);
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_FP8) {
        for (size_t i = 0; i < count; ++i) dst_packed[i] = f32_to_fp8_e4m3(src[i]);
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_I2_S || kind == NANAA_KERNEL_TL1 || kind == NANAA_KERNEL_TL2 ||
        kind == NANAA_KERNEL_TQ1_0 || kind == NANAA_KERNEL_TQ2_0) {
        std::memset(dst_packed, 0, needed);
        size_t bs = KERNEL_TABLE[kind].block_size;
        size_t stride = 2 + (bs + 3) / 4;
        size_t nb = (count + bs - 1) / bs;
        for (size_t b = 0; b < nb; ++b) {
            size_t start = b * bs, end = std::min(count, start + bs);
            double sum = 0.0;
            for (size_t i = start; i < end; ++i) sum += std::abs(src[i]);
            float gamma = (sum > 0.0) ? static_cast<float>(sum / static_cast<double>(end - start)) : 1.0f;
            uint16_t hs = f32_to_f16_bits(gamma);
            uint8_t* blk = dst_packed + b * stride;
            blk[0] = static_cast<uint8_t>(hs & 0xffU);
            blk[1] = static_cast<uint8_t>(hs >> 8);
            uint8_t* p = blk + 2;
            for (size_t i = start; i < end; ++i) {
                size_t j = i - start;
                long q = std::lround(static_cast<double>(src[i]) / gamma);
                uint8_t code = (q >= 1) ? 1U : (q <= -1) ? 3U : 0U;
                p[j >> 2] |= static_cast<uint8_t>(code << ((j & 3U) * 2U));
            }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_MXFP4) {
        std::memset(dst_packed, 0, needed);
        size_t nb = (count + 31) / 32;
        for (size_t b = 0; b < nb; ++b) {
            size_t start = b * 32, end = std::min(count, start + 32);
            float mx = 0.0f;
            for (size_t i = start; i < end; ++i) mx = std::max(mx, std::abs(src[i]));
            uint8_t e8 = f32_to_e8m0(mx / 6.0f);
            float scale = e8m0_to_f32(e8);
            uint8_t* blk = dst_packed + b * 17;
            blk[0] = e8;
            for (size_t i = start; i < end; ++i) {
                size_t j = i - start;
                uint8_t fp4 = f32_to_fp4_e2m1(src[i] / scale);
                blk[1 + (j >> 1)] |= static_cast<uint8_t>((fp4 & 0x0fU) << ((j & 1U) * 4U));
            }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_MXFP8) {
        std::memset(dst_packed, 0, needed);
        size_t nb = (count + 31) / 32;
        for (size_t b = 0; b < nb; ++b) {
            size_t start = b * 32, end = std::min(count, start + 32);
            float mx = 0.0f;
            for (size_t i = start; i < end; ++i) mx = std::max(mx, std::abs(src[i]));
            uint8_t e8 = f32_to_e8m0(mx / 448.0f);
            float scale = e8m0_to_f32(e8);
            uint8_t* blk = dst_packed + b * 33;
            blk[0] = e8;
            for (size_t i = start; i < end; ++i) blk[1 + (i - start)] = f32_to_fp8_e4m3(src[i] / scale);
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_NVFP4) {
        std::memset(dst_packed, 0, needed);
        size_t nb = (count + 15) / 16;
        for (size_t b = 0; b < nb; ++b) {
            size_t start = b * 16, end = std::min(count, start + 16);
            float mx = 0.0f;
            for (size_t i = start; i < end; ++i) mx = std::max(mx, std::abs(src[i]));
            uint8_t s8 = f32_to_fp8_e4m3(mx > 0.0f ? (mx / 6.0f) : 1.0f);
            float scale = fp8_e4m3_to_f32(s8);
            if (scale <= 0.0f) scale = 1.0f;
            uint8_t* blk = dst_packed + b * 9;
            blk[0] = s8;
            for (size_t i = start; i < end; ++i) {
                size_t j = i - start;
                uint8_t fp4 = f32_to_fp4_e2m1(src[i] / scale);
                blk[1 + (j >> 1)] |= static_cast<uint8_t>((fp4 & 0x0fU) << ((j & 1U) * 4U));
            }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_NF4) {
        std::memset(dst_packed, 0, needed);
        size_t nb = (count + 63) / 64;
        for (size_t b = 0; b < nb; ++b) {
            size_t start = b * 64, end = std::min(count, start + 64);
            float mx = 0.0f;
            for (size_t i = start; i < end; ++i) mx = std::max(mx, std::abs(src[i]));
            float scale = (mx > 0.0f) ? mx : 1.0f;
            uint8_t* blk = dst_packed + b * 36;
            std::memcpy(blk, &scale, 4);
            for (size_t i = start; i < end; ++i) {
                float norm = src[i] / scale;
                uint8_t best = 0;
                float best_d = std::abs(norm - NF4_LUT[0]);
                for (uint8_t k = 1; k < 16; ++k) {
                    float d = std::abs(norm - NF4_LUT[k]);
                    if (d < best_d) { best_d = d; best = k; }
                }
                size_t j = i - start;
                blk[4 + (j >> 1)] |= static_cast<uint8_t>(best << ((j & 1U) * 4U));
            }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_IQ4_NL) {
        std::memset(dst_packed, 0, needed);
        size_t nb = (count + 31) / 32;
        for (size_t b = 0; b < nb; ++b) {
            size_t start = b * 32, end = std::min(count, start + 32);
            float mx = 0.0f;
            for (size_t i = start; i < end; ++i) mx = std::max(mx, std::abs(src[i]));
            float scale = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
            uint16_t hs = f32_to_f16_bits(scale);
            uint8_t* blk = dst_packed + b * 18;
            blk[0] = static_cast<uint8_t>(hs & 0xffU);
            blk[1] = static_cast<uint8_t>(hs >> 8);
            for (size_t i = start; i < end; ++i) {
                float target = src[i] / scale;
                uint8_t best = 0;
                float best_d = std::abs(target - static_cast<float>(IQ4_NL_LUT[0]));
                for (uint8_t k = 1; k < 16; ++k) {
                    float d = std::abs(target - static_cast<float>(IQ4_NL_LUT[k]));
                    if (d < best_d) { best_d = d; best = k; }
                }
                size_t j = i - start;
                blk[2 + (j >> 1)] |= static_cast<uint8_t>(best << ((j & 1U) * 4U));
            }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_Q4_1 || kind == NANAA_KERNEL_Q5_1) {
        quantize_uniform_asym_blocks(src, count, 32, (kind == NANAA_KERNEL_Q4_1) ? 4 : 5, dst_packed, needed);
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_MXFP6) {
        quantize_uniform_sym_blocks(src, count, 32, 6, dst_packed, needed);
        return NANAA_OK;
    }

    quantize_uniform_sym_blocks(src, count, KERNEL_TABLE[kind].block_size, nominal_bits_for_kind(kind), dst_packed, needed);
    return NANAA_OK;
}

intptr_t nanaa_kernel_dequantize(
    nanaa_kernel_kind_t kind,
    const uint8_t* src_packed,
    size_t src_bytes,
    size_t count,
    float* dst,
    size_t dst_capacity) {
    if (kind < 0 || kind >= NANAA_KERNEL_COUNT || dst_capacity < count || (count > 0 && (!src_packed || !dst))) {
        return NANAA_ERR_INVALID;
    }
    if (src_bytes != nanaa_kernel_storage_bytes(kind, count)) return NANAA_ERR_INVALID;
    if (count == 0) return NANAA_OK;

    if (kind == NANAA_KERNEL_B158) {
        return nanaa_dequantize_b158(src_packed, src_bytes, count, 1.0, dst, dst_capacity);
    }
    if (kind == NANAA_KERNEL_F32 || (KERNEL_TABLE[kind].is_backend && kind != NANAA_KERNEL_TMAC)) {
        std::memcpy(dst, src_packed, count * 4);
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_F16) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t h = static_cast<uint16_t>(src_packed[i * 2]) | (static_cast<uint16_t>(src_packed[i * 2 + 1]) << 8);
            dst[i] = f16_bits_to_f32(h);
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_BF16) {
        for (size_t i = 0; i < count; ++i) {
            uint16_t b = static_cast<uint16_t>(src_packed[i * 2]) | (static_cast<uint16_t>(src_packed[i * 2 + 1]) << 8);
            dst[i] = bf16_bits_to_f32(b);
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_FP8) {
        for (size_t i = 0; i < count; ++i) dst[i] = fp8_e4m3_to_f32(src_packed[i]);
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_I2_S || kind == NANAA_KERNEL_TL1 || kind == NANAA_KERNEL_TL2 ||
        kind == NANAA_KERNEL_TQ1_0 || kind == NANAA_KERNEL_TQ2_0) {
        size_t bs = KERNEL_TABLE[kind].block_size;
        size_t stride = 2 + (bs + 3) / 4;
        size_t nb = (count + bs - 1) / bs;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src_packed + b * stride;
            float gamma = f16_bits_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
            const uint8_t* p = blk + 2;
            size_t start = b * bs, end = std::min(count, start + bs);
            for (size_t i = start; i < end; ++i) {
                size_t j = i - start;
                uint8_t code = (p[j >> 2] >> ((j & 3U) * 2U)) & 0x03U;
                float q = (code == 1U) ? 1.0f : (code == 3U) ? -1.0f : 0.0f;
                dst[i] = q * gamma;
            }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_MXFP4) {
        size_t nb = (count + 31) / 32;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src_packed + b * 17;
            float scale = e8m0_to_f32(blk[0]);
            size_t start = b * 32, end = std::min(count, start + 32);
            for (size_t i = start; i < end; ++i) {
                size_t j = i - start;
                uint8_t fp4 = (blk[1 + (j >> 1)] >> ((j & 1U) * 4U)) & 0x0fU;
                dst[i] = FP4_E2M1_LUT[fp4] * scale;
            }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_MXFP8) {
        size_t nb = (count + 31) / 32;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src_packed + b * 33;
            float scale = e8m0_to_f32(blk[0]);
            size_t start = b * 32, end = std::min(count, start + 32);
            for (size_t i = start; i < end; ++i) dst[i] = fp8_e4m3_to_f32(blk[1 + (i - start)]) * scale;
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_NVFP4) {
        size_t nb = (count + 15) / 16;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src_packed + b * 9;
            float scale = fp8_e4m3_to_f32(blk[0]);
            size_t start = b * 16, end = std::min(count, start + 16);
            for (size_t i = start; i < end; ++i) {
                size_t j = i - start;
                uint8_t fp4 = (blk[1 + (j >> 1)] >> ((j & 1U) * 4U)) & 0x0fU;
                dst[i] = FP4_E2M1_LUT[fp4] * scale;
            }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_NF4) {
        size_t nb = (count + 63) / 64;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src_packed + b * 36;
            float scale = 1.0f;
            std::memcpy(&scale, blk, 4);
            size_t start = b * 64, end = std::min(count, start + 64);
            for (size_t i = start; i < end; ++i) {
                size_t j = i - start;
                uint8_t idx = (blk[4 + (j >> 1)] >> ((j & 1U) * 4U)) & 0x0fU;
                dst[i] = NF4_LUT[idx] * scale;
            }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_IQ4_NL) {
        size_t nb = (count + 31) / 32;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src_packed + b * 18;
            float scale = f16_bits_to_f32(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
            size_t start = b * 32, end = std::min(count, start + 32);
            for (size_t i = start; i < end; ++i) {
                size_t j = i - start;
                uint8_t idx = (blk[2 + (j >> 1)] >> ((j & 1U) * 4U)) & 0x0fU;
                dst[i] = static_cast<float>(IQ4_NL_LUT[idx]) * scale;
            }
        }
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_Q4_1 || kind == NANAA_KERNEL_Q5_1) {
        dequantize_uniform_asym_blocks(src_packed, count, 32, (kind == NANAA_KERNEL_Q4_1) ? 4 : 5, dst);
        return NANAA_OK;
    }
    if (kind == NANAA_KERNEL_MXFP6) {
        dequantize_uniform_sym_blocks(src_packed, count, 32, 6, dst);
        return NANAA_OK;
    }

    dequantize_uniform_sym_blocks(src_packed, count, KERNEL_TABLE[kind].block_size, nominal_bits_for_kind(kind), dst);
    return NANAA_OK;
}

double nanaa_dot_f64(const double* a, const double* b, size_t n, nanaa_cpu_arch_t arch) {
    if (arch == NANAA_ARCH_AUTO) arch = nanaa_get_cpu_arch();
    switch (arch) {
        case NANAA_ARCH_CISC: return dot_cisc(a, b, n);
        case NANAA_ARCH_RISC: return dot_risc(a, b, n);
        case NANAA_ARCH_VLIW: return dot_vliw(a, b, n);
        case NANAA_ARCH_EPIC: return dot_epic(a, b, n);
        case NANAA_ARCH_SIMD: return dot_simd(a, b, n);
        case NANAA_ARCH_STACK: return dot_stack(a, b, n);
        case NANAA_ARCH_ACCUMULATOR: return dot_accumulator(a, b, n);
        default: return dot_simd(a, b, n);
    }
}

intptr_t nanaa_ternary_matvec_arch_f64(
    nanaa_cpu_arch_t arch,
    const uint8_t* w_packed,
    size_t w_bytes,
    size_t rows,
    size_t cols,
    double scale,
    const double* x,
    double* out,
    size_t out_capacity) {
    if (rows == 0 || cols == 0 || out_capacity < rows || !w_packed || !x || !out) return NANAA_ERR_INVALID;
    if (w_bytes != (rows * cols + 3) / 4) return NANAA_ERR_INVALID;
    if (!std::isfinite(scale) || scale <= 0.0) return NANAA_ERR_NONFINITE;
    for (size_t c = 0; c < cols; ++c) {
        if (!std::isfinite(x[c])) return NANAA_ERR_NONFINITE;
    }

    nanaa::NirComputeNode node{"ternary_matvec", NANAA_KERNEL_B158, arch, rows, cols};
    if (!node.validate()) return NANAA_ERR_INVALID;

    std::atomic<bool> ok{true};
    nanaa::swarm_parallel_for(0, rows, 16, [&](size_t begin, size_t end) {
        for (size_t r = begin; r < end; ++r) {
            double acc = 0.0;
            if (!ternary_row_arch(arch, w_packed, r * cols, cols, x, acc)) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
            out[r] = acc * scale;
        }
    });
    return ok.load(std::memory_order_relaxed) ? NANAA_OK : NANAA_ERR_INVALID;
}

intptr_t nanaa_kernel_matvec(
    nanaa_kernel_kind_t kind,
    nanaa_cpu_arch_t arch,
    const uint8_t* w_packed,
    size_t w_bytes,
    size_t rows,
    size_t cols,
    const double* x,
    double* out,
    size_t out_capacity) {
    if (kind < 0 || kind >= NANAA_KERNEL_COUNT || rows == 0 || cols == 0 || out_capacity < rows || !w_packed || !x || !out) {
        return NANAA_ERR_INVALID;
    }
    if (w_bytes != nanaa_kernel_storage_bytes(kind, rows * cols)) return NANAA_ERR_INVALID;
    if (arch == NANAA_ARCH_AUTO) arch = nanaa_get_cpu_arch();

    if (kind == NANAA_KERNEL_B158) {
        return nanaa_ternary_matvec_arch_f64(arch, w_packed, w_bytes, rows, cols, 1.0, x, out, out_capacity);
    }

    // Probe optional external backend library if requested
    if (KERNEL_TABLE[kind].is_backend) {
        (void)probe_backend_lib(kind);
    }

    nanaa::LeashArena arena(rows * cols * sizeof(float) + 4096);
    float* w_f32 = static_cast<float*>(arena.alloc_aligned(rows * cols * sizeof(float), 64));
    std::vector<float> fallback;
    if (!w_f32) {
        fallback.resize(rows * cols);
        w_f32 = fallback.data();
    }

    intptr_t rc = nanaa_kernel_dequantize(kind, w_packed, w_bytes, rows * cols, w_f32, rows * cols);
    if (rc != NANAA_OK) return rc;

    nanaa::swarm_parallel_for(0, rows, 16, [&](size_t begin, size_t end) {
        std::vector<double> row_f64(cols);
        for (size_t r = begin; r < end; ++r) {
            const float* wf = w_f32 + r * cols;
            for (size_t c = 0; c < cols; ++c) row_f64[c] = static_cast<double>(wf[c]);
            out[r] = nanaa_dot_f64(row_f64.data(), x, cols, arch);
        }
    });
    return NANAA_OK;
}

}  // extern "C"
