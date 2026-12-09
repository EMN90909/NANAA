/* SPDX-License-Identifier: MIT
 * Pure C11 test suite for NANAA (zero C++ or Python dependencies). */
#include "nanaa.h"
#include "nanaa_kernels.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

int main(void) {
    float w[10] = {1.2f, -0.9f, 0.0f, 1.5f, -1.1f, -0.8f, 0.0f, 0.95f, -1.3f, 0.1f};
    uint8_t packed[3];
    double scale = 0.0;
    assert(nanaa_b158_storage_bytes(10) == 3);
    assert(nanaa_quantize_b158(w, 10, packed, sizeof(packed), &scale) == NANAA_OK);
    assert(scale > 0.0);

    float deq[10];
    assert(nanaa_dequantize_b158(packed, sizeof(packed), 10, scale, deq, 10) == NANAA_OK);

    double x[5] = {1.0, -2.0, 0.5, 3.0, -1.5};
    double out[2] = {0.0, 0.0};
    assert(nanaa_ternary_matvec_f64(packed, sizeof(packed), 2, 5, scale, x, out, 2) == NANAA_OK);

    float tw[6] = {-1.0f, 0.0f, 1.0f, 0.5f, -0.5f, 0.25f};
    uint8_t t5[2] = {0};
    double tscale = 0.0;
    assert(nanaa_t5_storage_bytes(6) == 2);
    assert(nanaa_quantize_t5(tw, 6, t5, sizeof(t5), &tscale) == NANAA_OK);
    assert(nanaa_validate_t5(t5, sizeof(t5), 6) == NANAA_OK);
    float tdeq[6] = {0};
    assert(nanaa_dequantize_t5(t5, sizeof(t5), 6, tscale, tdeq, 6) == NANAA_OK);
    double tx[6] = {1, 1, 1, 1, 1, 1};
    assert(nanaa_ternary_matvec_t5_f64(t5, sizeof(t5), 1, 6, tscale, tx, out, 2) == NANAA_OK);

    for (int arch = 1; arch <= 7; ++arch) {
        double d = nanaa_dot_f64(x, x, 5, (nanaa_cpu_arch_t)arch);
        assert(fabs(d - 16.5) < 1e-9);
    }

    double a[4] = {1.0, 2.0, 3.0, 4.0};
    double b[4] = {2.0, 0.0, 1.0, 2.0};
    double c[4] = {0};
    struct NqnxGemm req = {a, 2, 2, b, 2, c, 4};
    assert(nqnx_gemm(&req) == NANAA_OK);
    assert(c[0] == 4.0 && c[1] == 4.0 && c[2] == 10.0 && c[3] == 8.0);

    /* Corrupt/truncated NQSVBE01 & NQONLE01 boundary checks */
    uint8_t bad_hdr[64] = {'N','Q','N','X', 1,0, 64,0};
    size_t nr = 0, nc = 0, tc = 0, sc = 0, rc = 0; uint32_t ver = 0, prof = 0;
    assert(nanaa_parse_nqsvbe_to_buffers(bad_hdr, 12, NULL, 0, &nr, &nc, &ver) != NANAA_OK);
    assert(nanaa_parse_nqsvbe_to_buffers(bad_hdr, 64, NULL, 0, &nr, &nc, &ver) != NANAA_OK);
    assert(nanaa_parse_nqonle_to_tokens(bad_hdr, 12, NULL, 0, &tc, NULL, 0, &sc, &rc, &prof) != NANAA_OK);
    assert(nanaa_parse_nqonle_to_tokens(bad_hdr, 64, NULL, 0, &tc, NULL, 0, &sc, &rc, &prof) != NANAA_OK);

    printf("Pure C11 + Noqeri NANAA test suite passed!\n");
    return 0;
}
