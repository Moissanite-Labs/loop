/* Wall time for the projection alone. Alternate order to reduce frequency bias. */
#define _POSIX_C_SOURCE 200809L
#include "sililoop_exact_cert.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 16384, REPS = 1024, PAIRS = 21 };
static float prev[N], cur[N], scalar[N], dispatch[N];

static double elapsed(int vector) {
    struct timespec a, b;
    if (clock_gettime(CLOCK_MONOTONIC, &a)) exit(2);
    for (int r = 0; r < REPS; ++r) {
        int status = vector ? sl_project(prev, cur, dispatch, N, 0.375f, 8.0f)
                            : sl_project_scalar(prev, cur, scalar, N, 0.375f, 8.0f);
        if (status != SL_YES) exit(2);
    }
    if (clock_gettime(CLOCK_MONOTONIC, &b)) exit(2);
    return (b.tv_sec - a.tv_sec) * 1000.0 + (b.tv_nsec - a.tv_nsec) * 1e-6;
}

static int compare(const void *p, const void *q) {
    double a = *(const double *)p, b = *(const double *)q;
    return (a > b) - (a < b);
}

int main(void) {
    for (int i = 0; i < N; ++i) {
        prev[i] = (float)(i % 19 - 9) / 8;
        cur[i] = i % 97 == 0 ? -120.0f : (float)(i % 31 - 15) / 8;
    }
    double ms[2][PAIRS];
    for (int pair = -1; pair < PAIRS; ++pair) {
        for (int j = 0; j < 2; ++j) {
            int path = (pair + 1 + j) % 2;
            double t = elapsed(path);
            if (pair >= 0) ms[path][pair] = t;
        }
        if (memcmp(scalar, dispatch, sizeof scalar) != 0) return 1;
    }
    printf("lanes=%d calls=%d pairs=%d avx512f=%d\n", N, REPS, PAIRS, sl_has_avx512());
    for (int i = 0; i < 2; ++i) {
        qsort(ms[i], PAIRS, sizeof(double), compare);
        double t = ms[i][PAIRS / 2];
        printf("%s median_ms=%.6f logical_GB/s=%.4f\n",
               i ? "dispatch" : "scalar", t, 3.0 * sizeof(float) * N * REPS / (1e6 * t));
    }
    printf("speedup=%.4fx\n", ms[0][PAIRS / 2] / ms[1][PAIRS / 2]);
    return 0;
}
