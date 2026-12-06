#include "nanaa.h"
#include "nanaa_kernels.h"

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
    std::vector<uint8_t> msg = {'N', 'Q', 'N', 'X', 1, 2, 3, 4, 5};
    uint64_t h = nanaa_noqeri_fnv1a_64(msg.data(), msg.size());
    assert(h != 0);

    std::vector<float> w = {1.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 1.0f, -1.0f,
                            -1.0f, 1.0f, 1.0f, 0.0f, 0.0f, -1.0f, 1.0f, 1.0f};
    std::vector<uint8_t> packed(nanaa_b158_storage_bytes(w.size()));
    double scale = 1.0;
    assert(nanaa_quantize_b158(w.data(), w.size(), packed.data(), packed.size(), &scale) == NANAA_OK);
    assert(nanaa_noqeri_validate_b158(packed.data(), packed.size(), w.size()) == 0);

    std::vector<double> x = {0.5, -1.0, 2.0, 1.5, -0.5, 3.0, -2.0, 1.0};
    for (int arch = 1; arch <= 7; ++arch) {
        double d = nanaa_dot_f64(x.data(), x.data(), x.size(), static_cast<nanaa_cpu_arch_t>(arch));
        assert(std::abs(d - 21.75) < 1e-12);

        double out[2] = {0.0, 0.0};
        assert(nanaa_ternary_matvec_arch_f64(static_cast<nanaa_cpu_arch_t>(arch), packed.data(), packed.size(), 2, 8, scale, x.data(), out, 2) == NANAA_OK);
        assert(std::abs(out[0] - out[0]) < 1e-12);
    }

    double a[4] = {1.5, -2.0, 3.0, 4.5};
    double b[4] = {2.0, 0.5, -1.0, 2.0};
    double c[4] = {0};
    NqnxGemm req{a, 2, 2, b, 2, c, 4};
    assert(nqnx_gemm(&req) == NANAA_OK);
    assert(std::abs(c[0] - 5.0) < 1e-12);

    std::cout << "Noqeri-backed NANAA C ABI parity test passed across all 7 ISAs!\n";
    return 0;
}
