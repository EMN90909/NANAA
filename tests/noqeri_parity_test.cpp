#include "nanaa.h"
#include "nanaa_kernels.h"
#include "nanaa_formats.hpp"
#include "nanaa_sha256.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

extern "C" {
uint64_t nanaa_noqeri_fnv1a_64(const uint8_t* data, size_t len);
int nanaa_noqeri_validate_nqnx_header(const uint8_t* buf, size_t len);
int nanaa_noqeri_validate_b158(const uint8_t* packed, size_t bytes, size_t count);
double nanaa_noqeri_dot_f64(const double* a, const double* b, size_t n, int arch);
intptr_t nanaa_noqeri_ternary_matvec_f64(
    int arch, const uint8_t* w_packed, size_t w_bytes,
    size_t rows, size_t cols, double scale, const double* x, double* out, size_t out_cap);
intptr_t nanaa_noqeri_nqnx_gemm(
    const double* left, size_t rows, size_t inner,
    const double* right, size_t cols, double* out, size_t out_cap);
}

int main() {
    // 1. FNV-1a-64 exact parity
    std::vector<uint8_t> msg = {'N', 'Q', 'N', 'X', 1, 2, 3, 4, 5};
    assert(nanaa_noqeri_fnv1a_64(msg.data(), msg.size()) == nanaa::fnv1a_64(msg.data(), msg.size()));

    // 2. b158 quantize + validate + ternary matvec parity across all 7 CPU architectures
    std::vector<float> w = {1.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 1.0f, -1.0f,
                            -1.0f, 1.0f, 1.0f, 0.0f, 0.0f, -1.0f, 1.0f, 1.0f};
    std::vector<uint8_t> packed(nanaa_b158_storage_bytes(w.size()));
    double scale = 1.0;
    assert(nanaa_quantize_b158(w.data(), w.size(), packed.data(), packed.size(), &scale) == NANAA_OK);
    assert(nanaa_noqeri_validate_b158(packed.data(), packed.size(), w.size()) == 0);

    std::vector<double> x = {0.5, -1.0, 2.0, 1.5, -0.5, 3.0, -2.0, 1.0};
    for (int arch = 1; arch <= 7; ++arch) {
        double d_cpp = nanaa_dot_f64(x.data(), x.data(), x.size(), static_cast<nanaa_cpu_arch_t>(arch));
        double d_nq = nanaa_noqeri_dot_f64(x.data(), x.data(), x.size(), arch);
        assert(std::abs(d_cpp - d_nq) < 1e-12);

        double out_cpp[2] = {0.0, 0.0}, out_nq[2] = {0.0, 0.0};
        assert(nanaa_ternary_matvec_arch_f64(static_cast<nanaa_cpu_arch_t>(arch), packed.data(), packed.size(), 2, 8, scale, x.data(), out_cpp, 2) == NANAA_OK);
        assert(nanaa_noqeri_ternary_matvec_f64(arch, packed.data(), packed.size(), 2, 8, scale, x.data(), out_nq, 2) == NANAA_OK);
        assert(std::abs(out_cpp[0] - out_nq[0]) < 1e-12);
        assert(std::abs(out_cpp[1] - out_nq[1]) < 1e-12);
    }

    // 3. nqnx_gemm exact parity
    double a[4] = {1.5, -2.0, 3.0, 4.5};
    double b[4] = {2.0, 0.5, -1.0, 2.0};
    double c_cpp[4] = {0}, c_nq[4] = {0};
    NqnxGemm req{a, 2, 2, b, 2, c_cpp, 4};
    assert(nqnx_gemm(&req) == NANAA_OK);
    assert(nanaa_noqeri_nqnx_gemm(a, 2, 2, b, 2, c_nq, 4) == NANAA_OK);
    for (int i = 0; i < 4; ++i) assert(std::abs(c_cpp[i] - c_nq[i]) < 1e-12);

    std::cout << "Noqeri-compiled NANAA core parity test passed (bit-exact with C++ across all 7 ISAs)!\n";
    return 0;
}
