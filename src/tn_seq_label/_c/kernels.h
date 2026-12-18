/* Numerical kernels shared by the models.

   Scores are unnormalised log-potentials: the score of a label sequence y is
   start[y0] + emis[0][y0] + sum of trans[y(t-1)][y(t)] + emis[t][y(t)]
   + end[y(T-1)]. A score of -INFINITY forbids a label or a transition.

   The caller must guarantee, for every function:
   - n_steps >= 1, n_labels >= 1 and n_batch >= 0;
   - matrices are contiguous, stored by rows and aligned for their type;
   - outputs do not overlap the inputs or each other;
   - no other thread writes to the arrays during the call.
   module.c checks all of these except the last one. A concurrent write gives
   wrong results but no invalid memory access, because no index is read from
   the arrays. The functions keep no global state, so they can run in parallel.

   They return 0, or -1 if memory is not available. */
#ifndef TN_SEQ_LABEL_KERNELS_H
#define TN_SEQ_LABEL_KERNELS_H

#include <stddef.h>

/* Forward-backward for n_batch sequences with n_steps steps and n_labels labels.

   Inputs: emis (n_batch, n_steps, n_labels), trans (n_labels, n_labels), start
   and end (n_labels), and mask, NULL or with the shape of emis. Labels with
   mask 0 are not allowed and their emission scores are not read.
   Outputs: log_z (n_batch), node with the shape of emis, and edge (n_batch,
   n_labels, n_labels), summed over the n_steps - 1 transitions.

   If no label sequence is possible, log_z is -INFINITY and the marginals are
   not defined: node is NaN, and edge is NaN, or 0 if n_steps is 1. NaN scores
   give NaN results. The marginals are also NaN if log_z is +INFINITY. */
int tn_forward_backward(const double *emis, const double *trans,
                        const double *start, const double *end,
                        const unsigned char *mask, ptrdiff_t n_batch,
                        ptrdiff_t n_steps, ptrdiff_t n_labels, double *log_z,
                        double *node, double *edge);

/* Label sequence with the highest score.

   Inputs: emis (n_steps, n_labels), trans (n_labels, n_labels), start and end
   (n_labels). Scores must not be NaN or +INFINITY. If sums of scores exceed the
   range of double, the path and the score have no meaning.
   Outputs: path (n_steps) and its score.

   If log_floor is not NULL, the scores are normalised locally, as in a MEMM:
   start + emis[0], and trans[i] + emis[t] for each previous label i, become
   log-probabilities over the next label. Those below *log_floor are then raised
   to it, without a second normalisation. Scores that are all -INFINITY become
   *log_floor. *log_floor must be at most 0; -INFINITY means no limit.

   Each decision takes the lowest label index in a tie: the last label, and then
   the previous label of each step. The path is not always the first one in
   lexicographic order. If no label sequence is possible, the score is -INFINITY
   and the path has no meaning. */
int tn_viterbi(const double *emis, const double *trans, const double *start,
               const double *end, const double *log_floor, ptrdiff_t n_steps,
               ptrdiff_t n_labels, ptrdiff_t *path, double *score);

#endif
