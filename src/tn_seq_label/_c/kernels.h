/* Numerical kernels shared by the models. Matrices are stored by rows. */
#ifndef TN_SEQ_LABEL_KERNELS_H
#define TN_SEQ_LABEL_KERNELS_H

#include <stddef.h>

/* Forward-backward for n_batch sequences with n_steps steps and n_labels labels.

   emis: (n_batch, n_steps, n_labels), trans: (n_labels, n_labels),
   start and end: (n_labels), mask: same shape as emis, or NULL.
   Writes log_z: (n_batch), node: same shape as emis, and
   edge: (n_batch, n_labels, n_labels), summed over the steps.
   Returns 0, or -1 if memory is not available. */
int tn_forward_backward(const double *emis, const double *trans,
                        const double *start, const double *end,
                        const unsigned char *mask, ptrdiff_t n_batch,
                        ptrdiff_t n_steps, ptrdiff_t n_labels, double *log_z,
                        double *node, double *edge);

/* Best label sequence. The first label wins a tie.

   emis: (n_steps, n_labels), trans: (n_labels, n_labels),
   start and end: (n_labels). If log_floor is not NULL, the scores of each step
   are normalised over the next label and limited to at least *log_floor.
   Writes path: (n_steps) and score.
   Returns 0, or -1 if memory is not available. */
int tn_viterbi(const double *emis, const double *trans, const double *start,
               const double *end, const double *log_floor, ptrdiff_t n_steps,
               ptrdiff_t n_labels, ptrdiff_t *path, double *score);

#endif
