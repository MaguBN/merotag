/* Forward-backward for linear-chain models.

   Each sequence is computed with probabilities scaled at every step. If its
   scores are too far apart for that, or not finite, it is computed with
   logarithms, which is slower. */
#include "kernels.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* exp(-MAX_SPREAD) is well above the smallest normal double (about exp(-708)) */
#define MAX_SPREAD 600.0

typedef struct {
    ptrdiff_t n_steps, n_labels;
    const double *trans, *start, *end;
    double trans_max, start_max, end_max;
    double spread;        /* largest score difference caused by the parameters */
    double *exp_trans;    /* exp(trans - trans_max) */
    double *exp_trans_t;  /* its transpose */
    double *exp_start, *exp_end;
    double *alpha, *beta, *prob; /* (n_steps, n_labels) */
    double *scale;               /* (n_steps) */
    double *row;                 /* (n_labels) */
} Work;

/* Store the maximum of x and return max - min, or INFINITY if x is not finite. */
static double range(const double *x, ptrdiff_t n, double *max)
{
    double low = INFINITY, high = -INFINITY;
    for (ptrdiff_t k = 0; k < n; k++) {
        if (!isfinite(x[k]))
            return INFINITY;
        if (x[k] < low)
            low = x[k];
        if (x[k] > high)
            high = x[k];
    }
    *max = high;
    return high - low;
}

static void prepare(Work *w)
{
    const ptrdiff_t L = w->n_labels;
    w->spread = 3.0 * range(w->trans, L * L, &w->trans_max)
                + range(w->start, L, &w->start_max)
                + range(w->end, L, &w->end_max);
    if (!(w->spread < MAX_SPREAD))
        return;
    for (ptrdiff_t i = 0; i < L; i++) {
        for (ptrdiff_t j = 0; j < L; j++) {
            const double p = exp(w->trans[i * L + j] - w->trans_max);
            w->exp_trans[i * L + j] = p;
            w->exp_trans_t[j * L + i] = p;
        }
        w->exp_start[i] = exp(w->start[i] - w->start_max);
        w->exp_end[i] = exp(w->end[i] - w->end_max);
    }
}

/* Fill prob and the sum of the row maxima. Return 0 if scaling is not safe. */
static int exp_emissions(Work *w, const double *emis, const unsigned char *mask,
                         double *total)
{
    const ptrdiff_t L = w->n_labels;
    const double limit = 0.5 * (MAX_SPREAD - w->spread);
    *total = 0.0;
    for (ptrdiff_t t = 0; t < w->n_steps; t++) {
        const double *e = emis + t * L;
        const unsigned char *allowed = mask ? mask + t * L : NULL;
        double *p = w->prob + t * L;
        double low = INFINITY, high = -INFINITY;
        for (ptrdiff_t k = 0; k < L; k++) {
            if (allowed && !allowed[k])
                continue;
            if (!isfinite(e[k]))
                return 0;
            if (e[k] < low)
                low = e[k];
            if (e[k] > high)
                high = e[k];
        }
        if (low > high || !(high - low < limit))
            return 0;
        for (ptrdiff_t k = 0; k < L; k++)
            p[k] = allowed && !allowed[k] ? 0.0 : exp(e[k] - high);
        *total += high;
    }
    return 1;
}

/* out = x @ matrix */
static void multiply(const double *x, const double *matrix, ptrdiff_t L, double *out)
{
    memset(out, 0, (size_t)L * sizeof(double));
    for (ptrdiff_t i = 0; i < L; i++) {
        const double xi = x[i], *m = matrix + i * L;
        for (ptrdiff_t j = 0; j < L; j++)
            out[j] += xi * m[j];
    }
}

static double scaled(Work *w, double emis_total, double *node, double *edge)
{
    const ptrdiff_t T = w->n_steps, L = w->n_labels;
    double log_z = emis_total + w->start_max + w->end_max
                   + (double)(T - 1) * w->trans_max;

    for (ptrdiff_t t = 0; t < T; t++) {
        const double *p = w->prob + t * L;
        double *a = w->alpha + t * L, sum = 0.0;
        if (t == 0)
            memcpy(a, w->exp_start, (size_t)L * sizeof(double));
        else
            multiply(a - L, w->exp_trans, L, a);
        for (ptrdiff_t k = 0; k < L; k++) {
            a[k] *= p[k];
            sum += a[k];
        }
        for (ptrdiff_t k = 0; k < L; k++)
            a[k] /= sum;
        w->scale[t] = sum;
        log_z += log(sum);
    }

    const double *last = w->alpha + (T - 1) * L;
    double final = 0.0;
    for (ptrdiff_t k = 0; k < L; k++)
        final += last[k] * w->exp_end[k];
    log_z += log(final);
    for (ptrdiff_t k = 0; k < L; k++)
        w->beta[(T - 1) * L + k] = w->exp_end[k] / final;

    memset(edge, 0, (size_t)(L * L) * sizeof(double));
    for (ptrdiff_t t = T - 1; t > 0; t--) {
        const double *p = w->prob + t * L, *a = w->alpha + (t - 1) * L;
        double *b = w->beta + t * L, *v = w->row;
        for (ptrdiff_t k = 0; k < L; k++)
            v[k] = p[k] * b[k] / w->scale[t];
        multiply(v, w->exp_trans_t, L, b - L);
        for (ptrdiff_t i = 0; i < L; i++) {
            const double ai = a[i];
            double *row = edge + i * L;
            for (ptrdiff_t j = 0; j < L; j++)
                row[j] += ai * v[j];
        }
    }
    for (ptrdiff_t k = 0; k < L * L; k++)
        edge[k] *= w->exp_trans[k];
    for (ptrdiff_t k = 0; k < T * L; k++)
        node[k] = w->alpha[k] * w->beta[k];
    return log_z;
}

/* log(sum(exp(x))), where all values may be -inf. */
static double log_sum_exp(const double *x, ptrdiff_t n)
{
    double max = -INFINITY, sum = 0.0;
    for (ptrdiff_t k = 0; k < n; k++)
        if (x[k] > max)
            max = x[k];
    if (!isfinite(max))
        max = 0.0;
    for (ptrdiff_t k = 0; k < n; k++)
        sum += exp(x[k] - max);
    return log(sum) + max;
}

static double logarithmic(Work *w, const double *emis, const unsigned char *mask,
                          double *node, double *edge)
{
    const ptrdiff_t T = w->n_steps, L = w->n_labels;
    double *e = w->prob, *x = w->row; /* prob holds the allowed emission scores */
    for (ptrdiff_t k = 0; k < T * L; k++)
        e[k] = mask && !mask[k] ? -INFINITY : emis[k];

    for (ptrdiff_t k = 0; k < L; k++) {
        w->alpha[k] = w->start[k] + e[k];
        w->beta[(T - 1) * L + k] = w->end[k];
    }
    for (ptrdiff_t t = 1; t < T; t++) {
        const double *prev = w->alpha + (t - 1) * L;
        for (ptrdiff_t j = 0; j < L; j++) {
            for (ptrdiff_t i = 0; i < L; i++)
                x[i] = prev[i] + w->trans[i * L + j];
            w->alpha[t * L + j] = log_sum_exp(x, L) + e[t * L + j];
        }
    }
    for (ptrdiff_t t = T - 2; t >= 0; t--) {
        const double *next = w->beta + (t + 1) * L, *en = e + (t + 1) * L;
        for (ptrdiff_t i = 0; i < L; i++) {
            for (ptrdiff_t j = 0; j < L; j++)
                x[j] = w->trans[i * L + j] + (en[j] + next[j]);
            w->beta[t * L + i] = log_sum_exp(x, L);
        }
    }
    for (ptrdiff_t k = 0; k < L; k++)
        x[k] = w->alpha[(T - 1) * L + k] + w->end[k];
    const double log_z = log_sum_exp(x, L);

    for (ptrdiff_t k = 0; k < T * L; k++)
        node[k] = exp(w->alpha[k] + w->beta[k] - log_z);
    memset(edge, 0, (size_t)(L * L) * sizeof(double));
    for (ptrdiff_t t = 1; t < T; t++) {
        const double *a = w->alpha + (t - 1) * L, *b = w->beta + t * L;
        for (ptrdiff_t i = 0; i < L; i++)
            for (ptrdiff_t j = 0; j < L; j++)
                edge[i * L + j] +=
                    exp(a[i] + w->trans[i * L + j] + (e[t * L + j] + b[j]) - log_z);
    }
    return log_z;
}

int tn_forward_backward(const double *emis, const double *trans,
                        const double *start, const double *end,
                        const unsigned char *mask, ptrdiff_t n_batch,
                        ptrdiff_t n_steps, ptrdiff_t n_labels, double *log_z,
                        double *node, double *edge)
{
    const size_t T = (size_t)n_steps, L = (size_t)n_labels;
    double *memory = malloc((2 * L * L + 3 * T * L + T + 3 * L) * sizeof(double));
    if (!memory)
        return -1;
    Work w = {.n_steps = n_steps, .n_labels = n_labels,
              .trans = trans, .start = start, .end = end};
    w.exp_trans = memory;
    w.exp_trans_t = w.exp_trans + L * L;
    w.alpha = w.exp_trans_t + L * L;
    w.beta = w.alpha + T * L;
    w.prob = w.beta + T * L;
    w.scale = w.prob + T * L;
    w.exp_start = w.scale + T;
    w.exp_end = w.exp_start + L;
    w.row = w.exp_end + L;

    prepare(&w);
    for (ptrdiff_t n = 0; n < n_batch; n++) {
        const double *e = emis + n * n_steps * n_labels;
        const unsigned char *m = mask ? mask + n * n_steps * n_labels : NULL;
        double *node_n = node + n * n_steps * n_labels;
        double *edge_n = edge + n * n_labels * n_labels;
        double total;
        if (w.spread < MAX_SPREAD && exp_emissions(&w, e, m, &total))
            log_z[n] = scaled(&w, total, node_n, edge_n);
        else
            log_z[n] = logarithmic(&w, e, m, node_n, edge_n);
    }
    free(memory);
    return 0;
}
