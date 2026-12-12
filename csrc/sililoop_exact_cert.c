/* SPDX-License-Identifier: Apache-2.0 */
#include "sililoop_exact_cert.h"

#include <float.h>
#include <math.h>

#if !defined(SL_DISABLE_AVX512) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define SL_DISPATCH 1
#else
#define SL_DISPATCH 0
#endif

typedef __int128 wide;
typedef wide square[SL_MAX_DIM][SL_MAX_DIM];

/* Fraction-free symmetric elimination. Only the upper triangle is live.
 * Each active entry is the corresponding Schur complement entry times
 * the previous positive principal minor. A zero pivot in a PSD matrix
 * forces the remaining row to vanish. Skipping that row leaves the
 * previous minor unchanged. */
static int ldlt(square m, size_t n, int strict) {
    wide previous = 1;
    for (size_t k = 0; k < n; ++k) {
        const wide pivot = m[k][k];
        if (pivot < 0) return SL_NO;
        if (pivot == 0) {
            if (strict) return SL_NO;
            for (size_t j = k + 1; j < n; ++j) {
                if (m[k][j] != 0) return SL_NO;
            }
            continue;
        }
        for (size_t i = k + 1; i < n; ++i) {
            for (size_t j = i; j < n; ++j) {
                wide left, right, numerator;
                if (__builtin_mul_overflow(pivot, m[i][j], &left) ||
                    __builtin_mul_overflow(m[k][i], m[k][j], &right) ||
                    __builtin_sub_overflow(left, right, &numerator)) {
                    return SL_OVERFLOW;
                }
                /* Exact division by the determinantal identity. */
                m[i][j] = numerator / previous;
            }
        }
        previous = pivot;
    }
    return SL_YES;
}

int sl_stein(size_t n, const int64_t *a, int64_t a_den, const int64_t *p,
             int64_t p_den, int64_t delta_num, int64_t delta_den) {
    if (!a || !p || n == 0 || n > SL_MAX_DIM || a_den <= 0 || p_den <= 0 ||
        delta_num <= 0 || delta_den <= 0) return SL_INVALID;

    square m, pa;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i; j < n; ++j) {
            if (p[i*n+j] != p[j*n+i]) return SL_INVALID;
            m[i][j] = p[i*n+j];
        }
    }
    const int pd = ldlt(m, n, 1);
    if (pd == SL_OVERFLOW) return SL_OVERFLOW;
    if (pd != SL_YES) return SL_INVALID;
    if (delta_num > delta_den) return SL_NO;

    /* Multiply the residual by p_den * a_den^2 * delta_den > 0.
     * Every product of two int64_t inputs fits in a signed wide. */
    wide scale;
    if (__builtin_mul_overflow((wide)a_den * a_den, delta_den - delta_num, &scale))
        return SL_OVERFLOW;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            wide sum = 0;
            for (size_t k = 0; k < n; ++k) {
                const wide term = (wide)p[i*n+k] * a[k*n+j];
                if (__builtin_add_overflow(sum, term, &sum)) return SL_OVERFLOW;
            }
            pa[i][j] = sum;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i; j < n; ++j) {
            wide sum = 0, term, lhs, rhs;
            for (size_t k = 0; k < n; ++k) {
                if (__builtin_mul_overflow(a[k*n+i], pa[k][j], &term) ||
                    __builtin_add_overflow(sum, term, &sum)) return SL_OVERFLOW;
            }
            if (__builtin_mul_overflow(scale, p[i*n+j], &lhs) ||
                __builtin_mul_overflow(delta_den, sum, &rhs) ||
                __builtin_sub_overflow(lhs, rhs, &m[i][j])) return SL_OVERFLOW;
        }
    }
    return ldlt(m, n, 0);
}

static int valid_distances(size_t n, const int64_t *d) {
    return d && n > 0 && n <= SIZE_MAX / sizeof(*d) / n;
}

int sl_ultrametric(size_t n, const int64_t *d) {
    if (!valid_distances(n, d)) return SL_INVALID;
    for (size_t i = 0; i < n; ++i) {
        if (d[i*n+i] != 0) return SL_NO;
        for (size_t j = i + 1; j < n; ++j) {
            const int64_t edge = d[i*n+j];
            if (edge <= 0 || edge != d[j*n+i]) return SL_NO;
            for (size_t k = 0; k < n; ++k) {
                if (edge > d[i*n+k] && edge > d[k*n+j]) return SL_NO;
            }
        }
    }
    return SL_YES;
}

int sl_baire(size_t n, size_t depth, const uint8_t *paths, const int64_t *levels,
             const int64_t *d) {
    if (!valid_distances(n, d) || !paths || !levels || depth == 0 ||
        depth > SIZE_MAX / sizeof(*levels) || depth > SIZE_MAX / n) return SL_INVALID;
    for (size_t t = 0; t < depth; ++t) {
        if (levels[t] <= 0 || (t && levels[t] > levels[t-1])) return SL_NO;
    }
    /* Agreement on a prefix of length t is transitive. Matching these
     * levels therefore certifies every strong triangle in O(n^2 depth). */
    for (size_t i = 0; i < n; ++i) {
        if (d[i*n+i] != 0) return SL_NO;
        for (size_t j = i + 1; j < n; ++j) {
            size_t t = 0;
            while (t < depth && paths[i*depth+t] == paths[j*depth+t]) ++t;
            if (t == depth || d[i*n+j] != levels[t] || d[j*n+i] != levels[t])
                return SL_NO;
        }
    }
    return SL_YES;
}

int sl_has_avx512(void) {
#if SL_DISPATCH
    return __builtin_cpu_supports("avx512f") != 0;
#else
    return 0;
#endif
}

/* Preserve the reference's separate FP32 operations even with FMA enabled. */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

static int valid_projection(const float *prev, const float *cur, float *out,
                            size_t n, float omega, float limit) {
    return prev && cur && out && n > 0 && n <= SIZE_MAX / sizeof(*out) &&
           fabsf(omega) <= 1.0f && limit >= 0.0f && isfinite(limit);
}

int sl_project_scalar(const float *prev, const float *cur, float *out,
                      size_t n, float omega, float limit) {
    if (!valid_projection(prev, cur, out, n, omega, limit)) return SL_INVALID;
    for (size_t i = 0; i < n; ++i) {
        const float a = prev[i], b = cur[i];
        if (!isfinite(a) || !isfinite(b)) return SL_INVALID;
        if (omega == 0.0f || fabsf(b) > limit) {
            out[i] = b;
        } else {
            const float delta = b - a;
            const float step = omega * delta;
            const float result = b + step;
            if (!isfinite(result)) return SL_INVALID;
            out[i] = result;
        }
    }
    return SL_YES;
}

#if SL_DISPATCH
__attribute__((target("avx512f")))
static int project_avx512(const float *prev, const float *cur, float *out,
                         size_t n, float omega, float limit) {
    const __m512 gain = _mm512_set1_ps(omega);
    const __m512 threshold = _mm512_set1_ps(limit);
    const __m512 largest = _mm512_set1_ps(FLT_MAX);
    size_t i = 0;
    for (; n - i >= 16; i += 16) {
        const __m512 a = _mm512_loadu_ps(prev + i);
        const __m512 b = _mm512_loadu_ps(cur + i);
        const __m512 abs_b = _mm512_abs_ps(b);
        if (_mm512_cmp_ps_mask(_mm512_abs_ps(a), largest, _CMP_NLE_UQ) ||
            _mm512_cmp_ps_mask(abs_b, largest, _CMP_NLE_UQ)) return SL_INVALID;
        const __mmask16 keep = _mm512_cmp_ps_mask(abs_b, threshold, _CMP_LE_OQ);
        const __m512 delta = _mm512_maskz_sub_ps(keep, b, a);
        const __m512 step = _mm512_mul_ps(gain, delta);
        const __m512 result = _mm512_mask_add_ps(b, keep, b, step);
        if (_mm512_cmp_ps_mask(_mm512_abs_ps(result), largest, _CMP_NLE_UQ))
            return SL_INVALID;
        _mm512_storeu_ps(out + i, result);
    }
    if (i == n) return SL_YES;
    return sl_project_scalar(prev+i, cur+i, out+i, n-i, omega, limit);
}
#endif

int sl_project(const float *prev, const float *cur, float *out,
               size_t n, float omega, float limit) {
#if SL_DISPATCH
    if (n >= 16 && omega != 0.0f && sl_has_avx512()) {
        if (!valid_projection(prev, cur, out, n, omega, limit)) return SL_INVALID;
        return project_avx512(prev, cur, out, n, omega, limit);
    }
#endif
    return sl_project_scalar(prev, cur, out, n, omega, limit);
}
