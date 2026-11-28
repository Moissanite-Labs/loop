/* SPDX-License-Identifier: Apache-2.0 */
#include "sililoop_c_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    int fails = 0;

    /* 1. Monna 2^7 = 128 bijection & 16 balls x 8 experts */
    uint8_t seen[128];
    uint32_t ball_cnt[16];
    memset(seen, 0, sizeof(seen));
    memset(ball_cnt, 0, sizeof(ball_cnt));
    for (uint32_t e = 0u; e < 128u; ++e) {
        uint32_t m = sililoop_monna7_u32(e);
        if (m >= 128u || seen[m] != 0u) ++fails;
        seen[m] = 1u;
        ball_cnt[sililoop_monna_ball_idx(e)] += 1u;
    }
    for (uint32_t b = 0u; b < 16u; ++b) {
        if (ball_cnt[b] != 8u) ++fails;
    }

    /* 2. ClassLRU CRF(128) decay & 8-tier curve */
    double d = sililoop_crf_decay_rate(128u);
    if (fabs(pow(d, 128.0) - 0.5) > 1.0e-12) ++fails;
    if (fabs(sililoop_crf_8tier_mult(128u) - 0.5) > 1.0e-12) ++fails;

    /* 3. LoopCD-Hidden + d_2027 outlier guard */
    float hp[2304], hc[2304], ho[2304];
    for (size_t i = 0u; i < 2304u; ++i) {
        hp[i] = 1.0f;
        hc[i] = 2.0f;
    }
    hc[2027] = 120.0f;
    if (sililoop_loopcd_hidden_f32(hp, hc, ho, 2304u, 0.3f, 8.0f) != SILILOOP_OK) ++fails;
    if (fabsf(ho[0] - 2.3f) > 1.0e-5f) ++fails;
    if (fabsf(ho[2027] - 120.0f) > 1.0e-5f) ++fails;

    /* 4. Norm-gated adaptive halting (K in {1..5}) + negative controls */
    float p_ex[256], c_ex[256], pd[256];
    for (size_t i = 0u; i < 256u; ++i) {
        p_ex[i] = 1.0f;
        c_ex[i] = 1.01f;
        pd[i] = 0.05f;
    }
    SililoopHaltMetrics hm;
    if (sililoop_evaluate_adaptive_halt(
            p_ex, c_ex, pd, 256u, 3u,
            0.85f, 1.15f, 0.35f, 0.35f, 8.0f, 1u, 5u, &hm) != SILILOOP_OK) {
        ++fails;
    }
    if (hm.should_halt != 1u || hm.rho_hat >= SILILOOP_RHO_MAX) ++fails;

    /* Refusal for rho >= 0.618034 and K=6 */
    float pd_small[256];
    for (size_t i = 0u; i < 256u; ++i) pd_small[i] = 0.01f;
    if (sililoop_evaluate_adaptive_halt(
            p_ex, c_ex, pd_small, 256u, 3u,
            0.85f, 1.15f, 0.35f, 0.35f, 8.0f, 1u, 5u, &hm) != SILILOOP_ERR_RHO_GE_LIMIT) {
        ++fails;
    }
    if (sililoop_evaluate_adaptive_halt(
            p_ex, c_ex, pd, 256u, 6u,
            0.85f, 1.15f, 0.35f, 0.35f, 8.0f, 1u, 5u, &hm) != SILILOOP_ERR_LOOP_K_INVALID) {
        ++fails;
    }

    printf("{\"target\":\"sililoop_c11_test\",\"fails\":%d,\"ho2027\":%.3f}\n",
           fails, (double)ho[2027]);
    return fails == 0 ? 0 : 1;
}
