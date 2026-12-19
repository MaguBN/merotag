/* Forward-backward for linear-chain models.

   Each sequence is computed with probabilities scaled at every step. If its
   scores are too far apart for that, or not finite, it is computed with
   logarithms, which is slower and has a rounding error proportional to the size
   of the scores.

   When scaling is safe: let R be the difference between the highest and the
   lowest score, for trans, start, end, and the allowed labels of each emission
   row. The largest exponential of each is 1 and the smallest is exp(-R). With
   alpha normalised to sum 1 at every step, and sum(alpha * beta) = 1:
   - the sum at each step is between exp(-R_trans) (exp(-R_start) at the first)
     and L;
   - alpha >= exp(-(R_trans + R_emis)) / L, with R_start at the first step;
   - beta is between exp(-R_trans) and exp(R_trans), with R_end at the last step;
   - the smallest value is a term of edge, at least
     exp(-(3 R_trans + 2 R_emis + R_start + R_end)) / L^2.
   The code limits this sum to MAX_SPREAD. exp(-600) is about 1e-261 and the
   smallest normal double about 1e-308, so nothing underflows. Every value is
   also below exp(600), so nothing overflows. All terms are positive, so there is
   no cancellation. */
#include "kernels.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAX_SPREAD 600.0

typedef struct {
    ptrdiff_t n_steps, n_labels;
    const double *trans, *start, *end;
    double trans_max, start_max, end_max;
    double spread;       /* 3 R_trans + R_start + R_end */
    double *exp_trans;   /* (n_labels, n_labels): exp(trans - trans_max) */
    double *exp_trans_t; /* its transpose */
    double *exp_start, *exp_end;
    double *emis;        /* (n_steps, n_labels): exponentials, or allowed scores */
    double *scale;       /* (n_steps) */
    double *beta, *next, *terms; /* (n_labels) */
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

/* Fill w->emis and the sum of the row maxima. Return 0 if scaling is not safe. */
static int exp_emissions(Work *w, const double *emis, const unsigned char *mask,
                         double *total)
{
    const ptrdiff_t L = w->n_labels;
    const double limit = 0.5 * (MAX_SPREAD - w->spread);
    *total = 0.0;
    for (ptrdiff_t t = 0; t < w->n_steps; t++) {
        const double *e = emis + t * L;
        const unsigned char *allowed = mask ? mask + t * L : NULL;
        double *p = w->emis + t * L;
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
        if (low > high || !(high - low < limit)) /* low > high: no allowed label */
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

/* node holds alpha until the backward pass multiplies it by beta. */
static double scaled(Work *w, double emis_total, double *node, double *edge)
{
    const ptrdiff_t T = w->n_steps, L = w->n_labels;
    double *beta = w->beta, *v = w->next;
    double log_z = emis_total + w->start_max + w->end_max
                   + (double)(T - 1) * w->trans_max;

    for (ptrdiff_t t = 0; t < T; t++) {
        const double *p = w->emis + t * L;
        double *a = node + t * L, sum = 0.0;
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

    const double *last = node + (T - 1) * L;
    double final = 0.0;
    for (ptrdiff_t k = 0; k < L; k++)
        final += last[k] * w->exp_end[k];
    log_z += log(final);
    for (ptrdiff_t k = 0; k < L; k++)
        beta[k] = w->exp_end[k] / final;

    memset(edge, 0, (size_t)L * (size_t)L * sizeof(double));
    for (ptrdiff_t t = T - 1; t >= 0; t--) {
        double *a = node + t * L;
        for (ptrdiff_t k = 0; k < L; k++)
            a[k] *= beta[k];
        if (t == 0)
            break;
        const double *p = w->emis + t * L, *prev = a - L;
        for (ptrdiff_t k = 0; k < L; k++)
            v[k] = p[k] * beta[k] / w->scale[t];
        for (ptrdiff_t i = 0; i < L; i++) {
            const double ai = prev[i];
            double *row = edge + i * L;
            for (ptrdiff_t j = 0; j < L; j++)
                row[j] += ai * v[j];
        }
        multiply(v, w->exp_trans_t, L, beta);
    }
    for (ptrdiff_t k = 0; k < L * L; k++)
        edge[k] *= w->exp_trans[k];
    return log_z;
}

/* log(sum(exp(x))), where all values may be -INFINITY. */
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

/* node holds the logarithm of alpha until the backward pass replaces it. */
static double logarithmic(Work *w, const double *emis, const unsigned char *mask,
                          double *node, double *edge)
{
    const ptrdiff_t T = w->n_steps, L = w->n_labels;
    double *e = w->emis, *beta = w->beta, *v = w->next, *x = w->terms;
    for (ptrdiff_t k = 0; k < T * L; k++)
        e[k] = mask && !mask[k] ? -INFINITY : emis[k];

    for (ptrdiff_t k = 0; k < L; k++) {
        node[k] = w->start[k] + e[k];
        beta[k] = w->end[k];
    }
    for (ptrdiff_t t = 1; t < T; t++) {
        const double *prev = node + (t - 1) * L;
        for (ptrdiff_t j = 0; j < L; j++) {
            for (ptrdiff_t i = 0; i < L; i++)
                x[i] = prev[i] + w->trans[i * L + j];
            node[t * L + j] = log_sum_exp(x, L) + e[t * L + j];
        }
    }
    for (ptrdiff_t k = 0; k < L; k++)
        x[k] = node[(T - 1) * L + k] + w->end[k];
    const double log_z = log_sum_exp(x, L);

    memset(edge, 0, (size_t)L * (size_t)L * sizeof(double));
    for (ptrdiff_t t = T - 1; t >= 0; t--) {
        double *a = node + t * L;
        for (ptrdiff_t k = 0; k < L; k++)
            a[k] = exp(a[k] + beta[k] - log_z);
        if (t == 0)
            break;
        const double *prev = a - L;
        for (ptrdiff_t j = 0; j < L; j++)
            v[j] = e[t * L + j] + beta[j];
        for (ptrdiff_t i = 0; i < L; i++) {
            for (ptrdiff_t j = 0; j < L; j++) {
                x[j] = w->trans[i * L + j] + v[j];
                edge[i * L + j] += exp(prev[i] + w->trans[i * L + j] + v[j] - log_z);
            }
            beta[i] = log_sum_exp(x, L);
        }
    }
    return log_z;
}

/* Add rows * columns to count. Return 0 if that many doubles exceed size_t. */
static int add(size_t *count, size_t rows, size_t columns)
{
    if (rows > (SIZE_MAX / sizeof(double) - *count) / columns)
        return 0;
    *count += rows * columns;
    return 1;
}

int tn_forward_backward(const double *emis, const double *trans,
                        const double *start, const double *end,
                        const unsigned char *mask, ptrdiff_t n_batch,
                        ptrdiff_t n_steps, ptrdiff_t n_labels, double *log_z,
                        double *node, double *edge)
{
    if (n_batch == 0)
        return 0;
    /* Products of sizes below are within the arrays, so they cannot overflow */
    const size_t T = (size_t)n_steps, L = (size_t)n_labels;
    size_t count = 0;
    if (!add(&count, L, L) || !add(&count, L, L) || !add(&count, T, L)
        || !add(&count, T, 1) || !add(&count, L, 5))
        return -1;
    double *memory = malloc(count * sizeof(double));
    if (!memory)
        return -1;
    Work w = {.n_steps = n_steps, .n_labels = n_labels,
              .trans = trans, .start = start, .end = end};
    w.exp_trans = memory;
    w.exp_trans_t = w.exp_trans + L * L;
    w.emis = w.exp_trans_t + L * L;
    w.scale = w.emis + T * L;
    w.exp_start = w.scale + T;
    w.exp_end = w.exp_start + L;
    w.beta = w.exp_end + L;
    w.next = w.beta + L;
    w.terms = w.next + L;

    prepare(&w);
    for (ptrdiff_t n = 0; n < n_batch; n++) {
        const double *e = emis + n * n_steps * n_labels;
        const unsigned char *m = mask ? mask + n * n_steps * n_labels : NULL;
        double *node_n = node + n * n_steps * n_labels;
        double *edge_n = edge + n * n_labels * n_labels;
        double total;
        int done = 0;
        if (w.spread < MAX_SPREAD && exp_emissions(&w, e, m, &total)) {
            log_z[n] = scaled(&w, total, node_n, edge_n);
            /* Finite only if every scale factor is positive and finite and the
               sum of the scores did not overflow */
            done = isfinite(log_z[n]);
        }
        if (!done)
            log_z[n] = logarithmic(&w, e, m, node_n, edge_n);
    }
    free(memory);
    return 0;
}
