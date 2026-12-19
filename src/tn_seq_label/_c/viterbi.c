/* Viterbi decoding. */
#include "kernels.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* Replace scores by log-probabilities of at least floor. */
static void normalise(double *x, ptrdiff_t n, double floor)
{
    double max = x[0], sum = 0.0;
    for (ptrdiff_t k = 1; k < n; k++)
        if (x[k] > max)
            max = x[k];
    if (max == -INFINITY) { /* no possible label */
        for (ptrdiff_t k = 0; k < n; k++)
            x[k] = floor;
        return;
    }
    for (ptrdiff_t k = 0; k < n; k++) {
        x[k] -= max;
        sum += exp(x[k]);
    }
    const double log_sum = log(sum);
    for (ptrdiff_t k = 0; k < n; k++) {
        x[k] -= log_sum;
        if (x[k] < floor)
            x[k] = floor;
    }
}

int tn_viterbi(const double *emis, const double *trans, const double *start,
               const double *end, const double *log_floor, ptrdiff_t n_steps,
               ptrdiff_t n_labels, ptrdiff_t *path, double *score)
{
    const ptrdiff_t T = n_steps, L = n_labels;
    /* No array can be this large, but a wrong size must not pass unnoticed */
    if ((size_t)L > SIZE_MAX / sizeof(ptrdiff_t) / (size_t)T)
        return -1;
    /* calloc checks its size, and avoids a false warning about uninitialised memory */
    double *memory = calloc((size_t)L, (log_floor ? 3 : 2) * sizeof(double));
    ptrdiff_t *back = malloc((size_t)T * (size_t)L * sizeof(ptrdiff_t));
    if (!memory || !back) {
        free(memory);
        free(back);
        return -1;
    }
    double *delta = memory, *best = memory + L;
    double *row = log_floor ? memory + 2 * L : NULL;

    for (ptrdiff_t k = 0; k < L; k++)
        delta[k] = start[k] + emis[k];
    if (log_floor)
        normalise(delta, L, *log_floor);

    for (ptrdiff_t t = 1; t < T; t++) {
        const double *e = emis + t * L;
        ptrdiff_t *from = back + t * L;
        for (ptrdiff_t i = 0; i < L; i++) {
            const double *step = trans + i * L, d = delta[i];
            if (log_floor) {
                for (ptrdiff_t j = 0; j < L; j++)
                    row[j] = e[j] + step[j];
                normalise(row, L, *log_floor);
                step = row;
            }
            for (ptrdiff_t j = 0; j < L; j++) {
                const double value = d + step[j];
                if (i == 0 || value > best[j]) {
                    best[j] = value;
                    from[j] = i;
                }
            }
        }
        for (ptrdiff_t j = 0; j < L; j++)
            delta[j] = log_floor ? best[j] : best[j] + e[j];
    }

    ptrdiff_t k = 0;
    double top = delta[0] + end[0];
    for (ptrdiff_t j = 1; j < L; j++) {
        const double value = delta[j] + end[j];
        if (value > top) {
            top = value;
            k = j;
        }
    }
    *score = top;
    for (ptrdiff_t t = T - 1; t > 0; t--) {
        path[t] = k;
        k = back[t * L + k];
    }
    path[0] = k;
    free(memory);
    free(back);
    return 0;
}
