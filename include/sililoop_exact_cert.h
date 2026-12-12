/* SPDX-License-Identifier: Apache-2.0 */
#ifndef SILILOOP_EXACT_CERT_H
#define SILILOOP_EXACT_CERT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compare explicitly with SL_YES. A negative status certifies nothing. */
enum { SL_INVALID = -2, SL_OVERFLOW = -1, SL_NO = 0, SL_YES = 1 };
enum { SL_MAX_DIM = 32 };

/* All matrices are dense and row-major. The caller supplies the indicated
 * buffer lengths. The integer backend requires signed __int128 and checked
 * arithmetic builtins. Intermediate overflow calls for arbitrary precision.
 *
 * A = a / a_den, P = p / p_den, delta = delta_num / delta_den.
 * Test P - A^T P A >= delta P in the semidefinite order. Require positive
 * denominators, delta > 0, symmetric positive definite P, 1 <= n <= SL_MAX_DIM.
 */
int sl_stein(size_t n, const int64_t *a, int64_t a_den, const int64_t *p,
             int64_t p_den, int64_t delta_num, int64_t delta_den);

/* Distances and levels are numerators over one common positive denominator.
 * Test all ultrametric axioms on the n by n distance matrix, n > 0. */
int sl_ultrametric(size_t n, const int64_t *d);

/* Also certify the specified tree representation. The n paths of depth > 0
 * have distinct byte strings as labels. A distinct pair with common prefix
 * length t has distance levels[t], with positive, nonincreasing levels. */
int sl_baire(size_t n, size_t depth, const uint8_t *paths, const int64_t *levels,
             const int64_t *d);

/* Projection stage only. Supply a finite nonnegative threshold, e.g. the
 * limit computed by the existing RMS reduction. Require |omega| <= 1,
 * finite inputs, n > 0 and a disjoint output buffer. Under ordinary FP32
 * round-to-nearest, round each subtraction, multiplication and addition.
 * Return SL_YES on success. Discard output on SL_INVALID, including when
 * a result is nonfinite. Define SL_DISABLE_AVX512 to force scalar dispatch.
 */
int sl_has_avx512(void);
int sl_project_scalar(const float *prev, const float *cur, float *out,
                      size_t n, float omega, float limit);
int sl_project(const float *prev, const float *cur, float *out,
               size_t n, float omega, float limit);

#ifdef __cplusplus
}
#endif

#endif
