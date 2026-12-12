/* Binary test bridge. Each case carries the inputs only, in native byte order. */
#include "sililoop_exact_cert.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

#define READ(p, n) do { if (fread((p), sizeof *(p), (n), stdin) != (n)) return 2; } while (0)
#define WRITE(p, n) do { if (fwrite((p), sizeof *(p), (n), stdout) != (n)) return 2; } while (0)

static int invalid_inputs(void) {
    int64_t x = 1;
    uint8_t path = 0;
    float a = 0, b = 1, c, bad = NAN;
    return sl_stein(0, &x, 1, &x, 1, 1, 2) == SL_INVALID &&
           sl_stein(SL_MAX_DIM + 1, &x, 1, &x, 1, 1, 2) == SL_INVALID &&
           sl_stein(1, NULL, 1, &x, 1, 1, 2) == SL_INVALID &&
           sl_stein(1, &x, 1, NULL, 1, 1, 2) == SL_INVALID &&
           sl_ultrametric(0, &x) == SL_INVALID &&
           sl_ultrametric(SIZE_MAX, &x) == SL_INVALID &&
           sl_ultrametric(1, NULL) == SL_INVALID &&
           sl_baire(1, 0, &path, &x, &x) == SL_INVALID &&
           sl_baire(2, SIZE_MAX, &path, &x, &x) == SL_INVALID &&
           sl_baire(1, 1, NULL, &x, &x) == SL_INVALID &&
           sl_baire(1, 1, &path, NULL, &x) == SL_INVALID &&
           sl_baire(1, 1, &path, &x, NULL) == SL_INVALID &&
           sl_project(&a, &b, &c, 0, 1, 1) == SL_INVALID &&
           sl_project(&a, &b, &c, SIZE_MAX, 1, 1) == SL_INVALID &&
           sl_project(&a, &b, NULL, 1, 1, 1) == SL_INVALID &&
           sl_project(&a, &bad, &c, 1, 0, 1) == SL_INVALID &&
           sl_project(&bad, &b, &c, 1, 1, 0) == SL_INVALID;
}

int main(void) {
    if (!invalid_inputs()) return 1;
    int32_t feature = sl_has_avx512();
    WRITE(&feature, 1);
    int tag;
    while ((tag = getchar()) != EOF) {
        uint32_t n;
        int32_t status;
        READ(&n, 1);
        if (n == 0 || n > 16384) return 2;
        if (tag == 'F' || tag == 'V') {
            float prev[16384], cur[16384], out[16384], params[2];
            READ(params, 2);
            READ(prev, n);
            READ(cur, n);
            status = (tag == 'V' ? sl_project : sl_project_scalar)(
                prev, cur, out, n, params[0], params[1]);
            WRITE(&status, 1);
            if (status == SL_YES) WRITE(out, n);
            continue;
        }
        if (n > 128) return 2;
        int64_t d[128 * 128];
        READ(d, n * n);
        if (tag == 'S') {
            int64_t p[SL_MAX_DIM * SL_MAX_DIM], q[4];
            if (n > SL_MAX_DIM) return 2;
            READ(p, n * n);
            READ(q, 4);
            status = sl_stein(n, d, q[0], p, q[1], q[2], q[3]);
        } else if (tag == 'D') {
            status = sl_ultrametric(n, d);
        } else if (tag == 'B') {
            uint8_t paths[128 * 32];
            int64_t levels[32];
            uint32_t depth;
            READ(&depth, 1);
            if (depth == 0 || depth > 32) return 2;
            READ(paths, n * depth);
            READ(levels, depth);
            status = sl_baire(n, depth, paths, levels, d);
        } else {
            return 2;
        }
        WRITE(&status, 1);
    }
    return ferror(stdin) || fflush(stdout) ? 2 : 0;
}
