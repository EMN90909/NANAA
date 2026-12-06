/* SPDX-License-Identifier: MIT
 * C11 host ABI bridge for Noqeri-emitted NANAA core (src/noqeri/nanaa_entry.noqeri). */
#include "nanaa.h"
#include "nanaa_kernels.h"
#include <stdint.h>
#include <string.h>

extern uint64_t nq_fnv1a_64(uint64_t data_slice);
extern uint64_t nq_b158_validate_buffer(uint64_t packed_slice, uint64_t count);
extern uint64_t nq_nqnx_validate_header(uint64_t buf_slice);
extern uint64_t nq_dot_arch_f64(uint64_t a_slice, uint64_t b_slice, uint64_t arch);
extern uint64_t nq_ternary_matvec_arch_f64(
    uint64_t arch, uint64_t w_slice, uint64_t rows, uint64_t cols,
    uint64_t scale_bits, uint64_t x_slice, uint64_t out_slice);
extern uint64_t nq_nqnx_gemm(
    uint64_t left_slice, uint64_t rows, uint64_t inner,
    uint64_t right_slice, uint64_t cols, uint64_t out_slice);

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

double nanaa_noqeri_dot_f64(const double* a, const double* b, size_t n, int arch) {
    uint64_t da[2], db[2];
    return u64_to_f64(nq_dot_arch_f64(mk_slice(da, a, n), mk_slice(db, b, n), (uint64_t)(int64_t)arch));
}

intptr_t nanaa_noqeri_ternary_matvec_f64(
    int arch, const uint8_t* w_packed, size_t w_bytes,
    size_t rows, size_t cols, double scale, const double* x, double* out, size_t out_cap) {
    uint64_t dw[2], dx[2], dout[2];
    return (intptr_t)(int64_t)nq_ternary_matvec_arch_f64(
        (uint64_t)(int64_t)arch,
        mk_slice(dw, w_packed, w_bytes),
        (uint64_t)rows,
        (uint64_t)cols,
        f64_to_u64(scale),
        mk_slice(dx, x, cols),
        mk_slice(dout, out, out_cap));
}

intptr_t nanaa_noqeri_nqnx_gemm(
    const double* left, size_t rows, size_t inner,
    const double* right, size_t cols, double* out, size_t out_cap) {
    uint64_t dl[2], dr[2], dout[2];
    return (intptr_t)(int64_t)nq_nqnx_gemm(
        mk_slice(dl, left, rows * inner), (uint64_t)rows, (uint64_t)inner,
        mk_slice(dr, right, inner * cols), (uint64_t)cols,
        mk_slice(dout, out, out_cap));
}
