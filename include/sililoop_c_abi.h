/* SPDX-License-Identifier: Apache-2.0
 * sililoop_c_abi.h - C11 / C++20 Header-Only Primitives for Loop Dynamics,
 *                    Canonical 0-ULP Trees, Outlier-Guarded LoopCD-Hidden,
 *                    Norm-Gated Halting (K in {1..5}), Monna 2^7=128 & ClassLRU CRF(128).
 */

#ifndef SILILOOP_C_ABI_H
#define SILILOOP_C_ABI_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SILILOOP_PHI_INV            0.6180339887498949
#define SILILOOP_RHO_MAX            0.618034
#define SILILOOP_STEP_RATIO_MAX     1.5f
#define SILILOOP_EXIT_COS_MIN       0.75f
#define SILILOOP_MIN_PASSES         1u
#define SILILOOP_MAX_PASSES         5u
#define SILILOOP_OUTLIER_RMS_THRESH 8.0f
#define SILILOOP_RMS_EPS            1.0e-6f
#define SILILOOP_CRF_HALF_LIFE      128u
#define SILILOOP_MONNA_N            128u
#define SILILOOP_MONNA_BALLS        16u
#define SILILOOP_WOODBURY_RANK      8u

typedef enum SililoopStatus {
    SILILOOP_OK = 0,
    SILILOOP_ERR_NULL_PTR = -201,
    SILILOOP_ERR_BAD_DIMS = -202,
    SILILOOP_ERR_NONFINITE = -203,
    SILILOOP_ERR_LOOP_K_INVALID = -204,
    SILILOOP_ERR_RHO_GE_LIMIT = -205,
    SILILOOP_ERR_STEP_DIVERGENCE = -206,
    SILILOOP_ERR_SUBSPACE_LEAK = -207,
    SILILOOP_ERR_KIRCHHOFF_VIOLATION = -208,
    SILILOOP_ERR_KV_GROWTH_FORBIDDEN = -209,
    SILILOOP_ERR_BAD_CACHE_STATE = -210
} SililoopStatus;

typedef struct SililoopHaltMetrics {
    double   rho_hat;
    float    step_ratio;
    float    sr_clean;
    float    exit_cos;
    uint32_t outlier_count;
    uint32_t top_outlier_idx;
    float    peak_outlier_ratio;
    uint8_t  should_halt;
    uint8_t  reserved[3];
} SililoopHaltMetrics;

static inline uint32_t sililoop_f32_bits(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

/* Fixed-shape 7-stage pairwise binary reduction tree over 128 lanes (0-ULP exact). */
static inline float sililoop_tree_reduce_128_f32(float tile[128]) {
    size_t half;
    for (half = 64u; half >= 1u; half >>= 1u) {
        size_t t;
        for (t = 0u; t < half; ++t) {
            tile[t] = tile[t] + tile[t + half];
        }
    }
    return tile[0];
}

static inline SililoopStatus sililoop_canonical_sum_block128_f32(
    const float* data,
    size_t n,
    float* out_sum
) {
    float outer[128];
    float tile[128];
    size_t n_blocks;
    size_t b;
    if (out_sum == NULL) return SILILOOP_ERR_NULL_PTR;
    if (n == 0u) {
        *out_sum = 0.0f;
        return SILILOOP_OK;
    }
    if (data == NULL) return SILILOOP_ERR_NULL_PTR;
    n_blocks = (n + 127u) / 128u;
    if (n_blocks > 128u) return SILILOOP_ERR_BAD_DIMS;
    memset(outer, 0, sizeof(outer));
    for (b = 0u; b < n_blocks; ++b) {
        size_t base = b * 128u;
        size_t lim = (base + 128u <= n) ? 128u : (n - base);
        size_t t;
        memset(tile, 0, sizeof(tile));
        for (t = 0u; t < lim; ++t) {
            if (!isfinite(data[base + t])) return SILILOOP_ERR_NONFINITE;
            tile[t] = data[base + t];
        }
        outer[b] = sililoop_tree_reduce_128_f32(tile);
    }
    *out_sum = sililoop_tree_reduce_128_f32(outer);
    return SILILOOP_OK;
}

/* Monna 2^7 = 128 2-adic bit-reversal bijection & 16-ball dyadic partition. */
static inline uint32_t sililoop_monna7_u32(uint32_t e) {
    uint32_t r = 0u;
    uint32_t b;
    for (b = 0u; b < 7u; ++b) {
        if (((e >> b) & 1u) != 0u) {
            r |= (1u << (6u - b));
        }
    }
    return r;
}

static inline uint32_t sililoop_monna_ball_idx(uint32_t e) {
    return sililoop_monna7_u32(e & 127u) >> 3u;
}

/* ClassLRU(CRF=128) exponential decay factor and 8-tier lookup curve. */
static inline double sililoop_crf_decay_rate(uint32_t half_life) {
    uint32_t hl = (half_life > 0u) ? half_life : SILILOOP_CRF_HALF_LIFE;
    return exp(-0.6931471805599453 / (double)hl);
}

static inline double sililoop_crf_8tier_mult(uint32_t age_steps) {
    static const double kTiers[8] = {
        1.0,
        0.7071067811865476,
        0.5,
        0.3535533905932738,
        0.25,
        0.1767766952966369,
        0.125,
        0.08838834764831845
    };
    uint32_t tier = age_steps >> 6;
    if (tier > 7u) tier = 7u;
    return kTiers[tier];
}

/* LoopCD-Hidden pre-coda extrapolation with outlier-channel FP32 guard (dim <= 16384). */
static inline SililoopStatus sililoop_loopcd_hidden_f32(
    const float* h_prev,
    const float* h_cur,
    float* h_out,
    size_t dim,
    float omega,
    float outlier_rms_thresh
) {
    float sq_buf[16384];
    float ss = 0.0f;
    float rms = 0.0f;
    float lim = 1.0e30f;
    size_t i;
    SililoopStatus st;

    if (h_prev == NULL || h_cur == NULL || h_out == NULL) return SILILOOP_ERR_NULL_PTR;
    if (dim == 0u || dim > 16384u) return SILILOOP_ERR_BAD_DIMS;
    for (i = 0u; i < dim; ++i) {
        if (!isfinite(h_prev[i]) || !isfinite(h_cur[i])) return SILILOOP_ERR_NONFINITE;
        sq_buf[i] = h_cur[i] * h_cur[i];
    }
    if (omega == 0.0f) {
        if (h_out != h_cur) memcpy(h_out, h_cur, dim * sizeof(float));
        return SILILOOP_OK;
    }
    st = sililoop_canonical_sum_block128_f32(sq_buf, dim, &ss);
    if (st != SILILOOP_OK) return st;
    rms = sqrtf(ss / (float)dim + SILILOOP_RMS_EPS);
    if (outlier_rms_thresh > 0.0f) {
        lim = outlier_rms_thresh * rms;
    }
    for (i = 0u; i < dim; ++i) {
        float c = h_cur[i];
        float d = (fabsf(c) > lim) ? 0.0f : (c - h_prev[i]);
        h_out[i] = c + omega * d;
    }
    return SILILOOP_OK;
}

/* Norm-gated adaptive halting (K in {1..5}) with outlier-cleaned step ratio & Riccati rho guard. */
static inline SililoopStatus sililoop_evaluate_adaptive_halt(
    const float* prev_exit,
    const float* cur_exit,
    const float* prev_delta,
    size_t dim,
    uint32_t pass_idx,
    float tau_res_k1,
    float tau_res_k2,
    float tau_cos_k1,
    float tau_cos_k2,
    float outlier_rms_thresh,
    uint32_t k_min,
    uint32_t k_max,
    SililoopHaltMetrics* out_m
) {
    float sq_prev[16384], sq_cur[16384], sq_diff[16384], dot_pc[16384], sq_pd[16384];
    float sq_p_cln[16384], sq_d_cln[16384];
    float ss_prev = 0.0f, ss_cur = 0.0f, ss_diff = 0.0f, dot_val = 0.0f, ss_pd = 0.0f;
    float ss_p_cln = 0.0f, ss_d_cln = 0.0f;
    float rms_cur, lim, n_prev, n_cur, n_diff, n_p_cln, n_d_cln, sr_eff, tau_r, tau_c;
    uint32_t out_cnt = 0u, top_idx = 0u;
    float peak_ratio = 0.0f;
    size_t i;
    SililoopStatus st;

    if (out_m == NULL || prev_exit == NULL || cur_exit == NULL) return SILILOOP_ERR_NULL_PTR;
    memset(out_m, 0, sizeof(*out_m));
    if (dim == 0u || dim > 16384u) return SILILOOP_ERR_BAD_DIMS;
    if (pass_idx < SILILOOP_MIN_PASSES || pass_idx > SILILOOP_MAX_PASSES ||
        k_min < SILILOOP_MIN_PASSES || k_max > SILILOOP_MAX_PASSES || k_min > k_max) {
        return SILILOOP_ERR_LOOP_K_INVALID;
    }
    if (pass_idx >= 3u && prev_delta == NULL) return SILILOOP_ERR_BAD_DIMS;

    for (i = 0u; i < dim; ++i) {
        float a = prev_exit[i];
        float b = cur_exit[i];
        float d = b - a;
        if (!isfinite(a) || !isfinite(b)) return SILILOOP_ERR_NONFINITE;
        sq_prev[i] = a * a;
        sq_cur[i] = b * b;
        sq_diff[i] = d * d;
        dot_pc[i] = a * b;
        if (prev_delta != NULL) {
            if (!isfinite(prev_delta[i])) return SILILOOP_ERR_NONFINITE;
            sq_pd[i] = prev_delta[i] * prev_delta[i];
        }
    }

    st = sililoop_canonical_sum_block128_f32(sq_cur, dim, &ss_cur);
    if (st != SILILOOP_OK) return st;
    rms_cur = sqrtf(ss_cur / (float)dim + SILILOOP_RMS_EPS);
    lim = (outlier_rms_thresh > 0.0f) ? (outlier_rms_thresh * rms_cur) : 1.0e30f;

    for (i = 0u; i < dim; ++i) {
        float a = prev_exit[i];
        float b = cur_exit[i];
        float ratio = (rms_cur > 0.0f) ? (fabsf(b) / rms_cur) : 0.0f;
        if (ratio > peak_ratio) {
            peak_ratio = ratio;
            top_idx = (uint32_t)i;
        }
        if (fabsf(b) <= lim) {
            float d = b - a;
            sq_p_cln[i] = a * a;
            sq_d_cln[i] = d * d;
        } else {
            sq_p_cln[i] = 0.0f;
            sq_d_cln[i] = 0.0f;
            ++out_cnt;
        }
    }

    if (sililoop_canonical_sum_block128_f32(sq_prev, dim, &ss_prev) != SILILOOP_OK ||
        sililoop_canonical_sum_block128_f32(sq_diff, dim, &ss_diff) != SILILOOP_OK ||
        sililoop_canonical_sum_block128_f32(dot_pc, dim, &dot_val) != SILILOOP_OK ||
        sililoop_canonical_sum_block128_f32(sq_p_cln, dim, &ss_p_cln) != SILILOOP_OK ||
        sililoop_canonical_sum_block128_f32(sq_d_cln, dim, &ss_d_cln) != SILILOOP_OK) {
        return SILILOOP_ERR_NONFINITE;
    }

    n_prev = sqrtf(ss_prev);
    n_cur = sqrtf(ss_cur);
    n_diff = sqrtf(ss_diff);
    n_p_cln = sqrtf(ss_p_cln);
    n_d_cln = sqrtf(ss_d_cln);

    out_m->step_ratio = n_diff / (n_prev + 1.0e-6f);
    out_m->sr_clean = n_d_cln / (n_p_cln + 1.0e-6f);
    out_m->outlier_count = out_cnt;
    out_m->top_outlier_idx = top_idx;
    out_m->peak_outlier_ratio = peak_ratio;

    if (n_prev > 0.0f && n_cur > 0.0f) {
        double raw = (double)dot_val / ((double)n_prev * (double)n_cur);
        if (raw > 1.0) raw = 1.0;
        if (raw < -1.0) raw = -1.0;
        out_m->exit_cos = (float)raw;
    } else if (n_prev == 0.0f && n_cur == 0.0f) {
        out_m->exit_cos = 1.0f;
    } else {
        out_m->exit_cos = 0.0f;
    }

    out_m->rho_hat = 0.0;
    if (prev_delta != NULL) {
        float n_pd;
        if (sililoop_canonical_sum_block128_f32(sq_pd, dim, &ss_pd) != SILILOOP_OK) {
            return SILILOOP_ERR_NONFINITE;
        }
        n_pd = sqrtf(ss_pd);
        if (n_pd > 1.0e-12f) {
            out_m->rho_hat = (double)n_diff / (double)n_pd;
        } else if (n_diff <= 1.0e-12f) {
            out_m->rho_hat = 0.0;
        } else {
            return SILILOOP_ERR_RHO_GE_LIMIT;
        }
        if (!isfinite(out_m->rho_hat) || out_m->rho_hat >= SILILOOP_RHO_MAX) {
            return SILILOOP_ERR_RHO_GE_LIMIT;
        }
    }

    if (!isfinite(out_m->exit_cos) || !isfinite(out_m->step_ratio) ||
        out_m->step_ratio >= SILILOOP_STEP_RATIO_MAX || out_m->exit_cos < SILILOOP_EXIT_COS_MIN) {
        return SILILOOP_ERR_STEP_DIVERGENCE;
    }

    tau_r = (pass_idx <= 1u) ? tau_res_k1 : tau_res_k2;
    tau_c = (pass_idx <= 1u) ? tau_cos_k1 : tau_cos_k2;
    sr_eff = (outlier_rms_thresh > 0.0f) ? out_m->sr_clean : out_m->step_ratio;
    if (pass_idx >= k_max) {
        out_m->should_halt = 1u;
    } else if (pass_idx >= k_min && sr_eff < tau_r && out_m->exit_cos >= tau_c) {
        out_m->should_halt = 1u;
    }
    return SILILOOP_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* SILILOOP_C_ABI_H */
