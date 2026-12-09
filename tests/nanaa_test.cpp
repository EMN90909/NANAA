#include "nanaa.h"
#include "nanaa_kernels.h"

#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

static void test_b158_quantize_and_matvec() {
    std::vector<float> weights = {
        1.2f, -0.9f, 0.0f, 1.5f, -1.1f,
        -0.8f, 0.0f, 0.95f, -1.3f, 0.1f
    };
    size_t packed_len = nanaa_b158_storage_bytes(weights.size());
    assert(packed_len == 3);

    std::vector<uint8_t> packed(packed_len, 0);
    double scale = 0.0;
    assert(nanaa_quantize_b158(weights.data(), weights.size(), packed.data(), packed.size(), &scale) == NANAA_OK);
    assert(scale > 0.0);

    std::vector<float> deq(weights.size());
    assert(nanaa_dequantize_b158(packed.data(), packed.size(), weights.size(), scale, deq.data(), deq.size()) == NANAA_OK);

    std::vector<uint8_t> bad_code = packed;
    bad_code[0] = 0x02;
    assert(nanaa_dequantize_b158(bad_code.data(), bad_code.size(), weights.size(), scale, deq.data(), deq.size()) != NANAA_OK);

    std::vector<uint8_t> bad_pad = packed;
    bad_pad.back() |= 0x80;
    assert(nanaa_dequantize_b158(bad_pad.data(), bad_pad.size(), weights.size(), scale, deq.data(), deq.size()) != NANAA_OK);

    std::vector<double> x = {1.0, -2.0, 0.5, 3.0, -1.5};
    std::vector<double> out(2, 0.0);
    assert(nanaa_ternary_matvec_f64(packed.data(), packed.size(), 2, 5, scale, x.data(), out.data(), out.size()) == NANAA_OK);

    for (size_t r = 0; r < 2; ++r) {
        double ref = 0.0;
        for (size_t c = 0; c < 5; ++c) ref += static_cast<double>(deq[r * 5 + c]) * x[c];
        assert(std::abs(out[r] - ref) < 1e-6);
    }

    std::vector<double> xb = {1.0, -2.0, 0.5, 3.0, -1.5, -0.5, 1.0, 2.0, -1.0, 0.25};
    std::vector<double> out_b(4, 0.0);
    assert(nanaa_ternary_gemm_f64(packed.data(), packed.size(), 2, 5, scale, xb.data(), 2, out_b.data(), out_b.size()) == NANAA_OK);
    assert(std::abs(out_b[0] - out[0]) < 1e-6);
    assert(std::abs(out_b[1] - out[1]) < 1e-6);
}

static void test_t5_quantize_and_direct_matvec() {
    std::vector<float> weights = {-2.0f, -0.5f, 0.0f, 0.5f, 2.0f, 1.0f, -1.0f, 0.0f, 0.25f, -0.25f, 1.5f};
    const size_t bytes = nanaa_t5_storage_bytes(weights.size());
    assert(bytes == 3);
    std::vector<uint8_t> packed(bytes, 0);
    double scale = 0.0;
    assert(nanaa_quantize_t5(weights.data(), weights.size(), packed.data(), packed.size(), &scale) == NANAA_OK);
    assert(nanaa_validate_t5(packed.data(), packed.size(), weights.size()) == NANAA_OK);
    std::vector<float> deq(weights.size());
    assert(nanaa_dequantize_t5(packed.data(), packed.size(), weights.size(), scale, deq.data(), deq.size()) == NANAA_OK);
    std::vector<double> x(weights.size(), 1.0), out(1);
    assert(nanaa_ternary_matvec_t5_f64(packed.data(), packed.size(), 1, weights.size(), scale, x.data(), out.data(), 1) == NANAA_OK);
    double expected = 0.0;
    for (float v : deq) expected += v;
    assert(std::fabs(out[0] - expected) < 1e-9);
    packed.back() = 243;
    assert(nanaa_validate_t5(packed.data(), packed.size(), weights.size()) != NANAA_OK);
}

static void test_nqnx_abi() {
    double a[4] = {1.0, 2.0, 3.0, 4.0};
    double b[4] = {2.0, 0.0, 1.0, 2.0};
    double c[4] = {0};
    NqnxGemm req{a, 2, 2, b, 2, c, 4};
    assert(nqnx_gemm(&req) == NANAA_OK);
    assert(c[0] == 4.0 && c[1] == 4.0 && c[2] == 10.0 && c[3] == 8.0);

    double s_in[4] = {1.0, 2.0, 1.0, 2.0};
    double s_out[4] = {0};
    NqnxSoftmax sreq{s_in, 2, 2, s_out, 4, 1};
    assert(nqnx_softmax(&sreq) == NANAA_OK);
    assert(std::abs(s_out[0] - 1.0) < 1e-9 && s_out[1] == 0.0);
    assert(std::abs(s_out[2] + s_out[3] - 1.0) < 1e-9);
}

static void test_cpu_architectures() {
    std::vector<float> w = {1.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 1.0f, -1.0f,
                            -1.0f, 1.0f, 1.0f, 0.0f, 0.0f, -1.0f, 1.0f, 1.0f};
    std::vector<uint8_t> packed(nanaa_b158_storage_bytes(w.size()));
    double scale = 1.0;
    assert(nanaa_quantize_b158(w.data(), w.size(), packed.data(), packed.size(), &scale) == NANAA_OK);

    std::vector<double> x = {0.5, -1.0, 2.0, 1.5, -0.5, 3.0, -2.0, 1.0};
    double ref_out[2] = {0.0, 0.0};
    assert(nanaa_ternary_matvec_arch_f64(NANAA_ARCH_CISC, packed.data(), packed.size(), 2, 8, scale, x.data(), ref_out, 2) == NANAA_OK);

    const char* arch_names[] = {"cisc", "risc", "vliw", "epic", "simd", "stack", "accumulator"};
    for (const char* name : arch_names) {
        nanaa_cpu_arch_t arch;
        assert(nanaa_cpu_arch_from_name(name, &arch) == 0);
        double out[2] = {0.0, 0.0};
        assert(nanaa_ternary_matvec_arch_f64(arch, packed.data(), packed.size(), 2, 8, scale, x.data(), out, 2) == NANAA_OK);
        assert(std::abs(out[0] - ref_out[0]) < 1e-9);
        assert(std::abs(out[1] - ref_out[1]) < 1e-9);

        double d = nanaa_dot_f64(x.data(), x.data(), x.size(), arch);
        assert(std::abs(d - 21.75) < 1e-9);
    }
}

static void test_all_52_kernels() {
    const char* names[] = {
        "B158", "I2_S", "TL1", "TL2", "TQ1_0", "TQ2_0",
        "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L",
        "Q4_0", "Q4_1", "Q4_K_S", "Q4_K_M",
        "Q5_0", "Q5_1", "Q5_K_S", "Q5_K_M",
        "Q6_K", "Q8_0", "Q8_K",
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
        "IQ3_XXS", "IQ3_S", "IQ3_M", "IQ4_NL", "IQ4_XS",
        "MXFP4", "MXFP6", "MXFP8", "NVFP4", "FP8", "F16", "BF16", "F32",
        "INT4", "INT8", "NF4", "GPTQ", "AWQ",
        "OpenBLAS", "MKL", "Accelerate", "oneDNN", "XNNPACK", "KleidiAI", "T-MAC"
    };
    static_assert(sizeof(names) / sizeof(names[0]) == NANAA_KERNEL_COUNT, "all 52 kernels covered");

    std::vector<float> w(64);
    std::vector<double> x(32, 0.5);
    for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.37));

    for (const char* name : names) {
        nanaa_kernel_kind_t kind;
        assert(nanaa_kernel_from_name(name, &kind) == 0);
        nanaa_kernel_info_t info{};
        assert(nanaa_kernel_info(kind, &info) == 0);

        size_t cap = nanaa_kernel_storage_bytes(kind, w.size());
        assert(cap > 0);
        std::vector<uint8_t> packed(cap);
        size_t out_bytes = 0;
        assert(nanaa_kernel_quantize(kind, w.data(), w.size(), packed.data(), packed.size(), &out_bytes) == NANAA_OK);
        assert(out_bytes == cap);

        std::vector<float> deq(w.size());
        assert(nanaa_kernel_dequantize(kind, packed.data(), out_bytes, w.size(), deq.data(), deq.size()) == NANAA_OK);
        for (float v : deq) assert(std::isfinite(v));

        double mv_out[2] = {0.0, 0.0};
        assert(nanaa_kernel_matvec(kind, NANAA_ARCH_SIMD, packed.data(), out_bytes, 2, 32, x.data(), mv_out, 2) == NANAA_OK);
        assert(std::isfinite(mv_out[0]) && std::isfinite(mv_out[1]));
    }
}

int main() {
    test_b158_quantize_and_matvec();
    test_t5_quantize_and_direct_matvec();
    test_nqnx_abi();
    test_cpu_architectures();
    test_all_52_kernels();
    std::cout << "All NANAA Noqeri-native BitNet 1.58-bit, 7-ISA & 52-kernel tests passed!\n";
    return 0;
}
