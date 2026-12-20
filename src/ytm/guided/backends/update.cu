#ifdef IS_NEOVIM_CLANGD_ENV
#include "../../_core/backends/common.h"
#include "../../_core/backends/cuda.h"
#include "../../_core/backends/feedback.h"
#include "../../_core/backends/feedback.h"
#include "../../_core/backends/rng.h"
#include "act.h"

#define FB_NONE 0
#define FB_T1A 1
#define FB_T1B 2
#define FB_T2 3

#define DELTA_L_METHOD_EXACT 0
#define DELTA_L_METHOD_FIRST_ORDER 1
#define DELTA_L_METHOD DELTA_L_METHOD_EXACT

INLINE_FN void compute_act(const float* RESTRICT votes, float* RESTRICT y_hat, float* RESTRICT z_max_out, float* RESTRICT log_total_out) {}
INLINE_FN void compute_loss(const float* RESTRICT votes, const float* RESTRICT y, const float* RESTRICT y_hat, float z_max, float log_total,
                            float* RESTRICT loss_sums, float* RESTRICT loss_sums_per_class, float* RESTRICT grad, float* RESTRICT loss) {}
INLINE_FN float clause_delta_l(ull clause, int ck, const float* RESTRICT votes, const float* RESTRICT ys,
                               const float* RESTRICT y_hats, const float* RESTRICT loss_sums, const float* RESTRICT loss_sums_per_class,
                               float loss, const float* RESTRICT clause_weights) { return 0.0f; }
#endif

/*
 * Compute activated outputs for a batch of samples.
 *
 * Arguments:
 *   votes      Unnormalized class votes, shape (n_samples, CLASSES).
 *   n_samples  Number of samples in the batch.
 *   y_hat      Output activated values, shape (n_samples, CLASSES).
 */
extern "C" __global__ void votes_activation_batch(const float* __restrict__ votes, int n_samples,
                                                  float* __restrict__ y_hat) {
    GRID_STRIDE_LOOP(t, (ull)n_samples * LANE_COUNT) {
        ull e = t / LANE_COUNT;
        compute_act(&votes[e * CLASSES], &y_hat[e * CLASSES], NULL, NULL);
    }
}

/*
 * Compute activation, loss, loss sums, and dL/dz for one sample.
 *
 * Optional outputs may be NULL as supported by compute_loss().
 *
 * Arguments:
 *   votes                Unnormalized class votes, shape (CLASSES).
 *   y                    Targets, shape (CLASSES).
 *   y_hat                Output activated values, shape (CLASSES).
 *   loss_sums            Output sums named by loss_sum_c.
 *   loss_sums_per_class  Per-class values for each sum in loss_sum_c.
 *   grad                 Output gradient dL/dz for each class.
 *   loss                 Output scalar loss for the sample.
 */
extern "C" __global__ void act_loss_grad(const float* __restrict__ votes, const float* __restrict__ y,
                                         float* __restrict__ y_hat, float* __restrict__ loss_sums,
                                         float* __restrict__ loss_sums_per_class, float* __restrict__ grad,
                                         float* __restrict__ loss) {
    if (threadIdx.x < LANE_COUNT && blockIdx.x == 0) {
        float z_max, log_total;
        compute_act(votes, y_hat, &z_max, &log_total);
        compute_loss(votes, y, y_hat, z_max, log_total, loss_sums, loss_sums_per_class, grad, loss);
    }
}

/*
 * Compute delta_L for flipping every clause output.
 *
 * delta_L = L(before) - L(after). A positive value means the flipped output
 * reduces the loss.
 *
 * With DELTA_L_METHOD_EXACT, clause_delta_l() evaluates the flipped loss using
 * cached per-class loss sums. With DELTA_L_METHOD_FIRST_ORDER, the change is
 *
 *   delta_L[j] = s_j * sum_c grad_c * w_cj / NORM
 *
 * where s_j = +1 when the clause fires and -1 otherwise.
 *
 * Arguments:
 *   votes                Unnormalized class votes, shape (CLASSES).
 *   y                    Targets, shape (CLASSES).
 *   y_hat                Activated values, shape (CLASSES).
 *   loss_sums            Cached sums named by loss_sum_c.
 *   loss_sums_per_class  Cached per-class values for each sum in loss_sum_c.
 *   loss                 Pointer to the current sample loss.
 *   grad                 Gradient dL/dz for each class.
 *   clause_weights       Signed clause weights, indexed by weight_offset().
 *   clause_output        Current output of each clause: 1 for firing, 0 otherwise.
 *   delta_l              Output loss change for each clause.
 */
extern "C" __global__ void compute_delta_l(const float* __restrict__ votes, const float* __restrict__ y,
                                           const float* __restrict__ y_hat, const float* __restrict__ loss_sums,
                                           const float* __restrict__ loss_sums_per_class, const float* __restrict__ loss,
                                           const float* __restrict__ grad, const float* __restrict__ clause_weights,
                                           const int8_t* __restrict__ clause_output, float* __restrict__ delta_l) {
    GRID_STRIDE_LOOP(t, (ull)TOTAL_CLAUSES * LANE_COUNT) {
        ull clause = t / LANE_COUNT;
        int ck = clause_output[clause];
#if DELTA_L_METHOD == DELTA_L_METHOD_FIRST_ORDER
        float s = 0.0f;
        ull class_id;
        LANE_CLASS_LOOP(class_id, clause) { s += grad[class_id] * clause_weights[weight_offset(class_id, clause)]; }
        s = lane_sum(s);
        float dl = (ck ? s : -s) / NORM;
#else
        float dl = clause_delta_l(clause, ck, votes, y, y_hat, loss_sums, loss_sums_per_class, *loss, clause_weights);
#endif
        if (lane_id() == 0)
            delta_l[clause] = dl;
    }
}

/*
 * Select feedback for one clause using delta_L and an update probability.
 *
 * For a firing clause (ck = 1):
 *   - delta_L < 0 selects T1A when literal space remains, otherwise T1B.
 *   - delta_L > 0 selects T2.
 *
 * For a non-firing clause (ck = 0), delta_L > 0 selects T1B. All other cases
 * select FB_NONE.
 *
 * Arguments:
 *   seed      Per-sample RNG seed.
 *   rng_id    Clause-specific id mixed into the RNG seed.
 *   uprob     Probability of applying feedback to this clause.
 *   delta_L   L(before) - L(after) for flipping the clause.
 *   ck        Current clause output: 1 for firing, 0 otherwise.
 *   has_space True when the clause can include another literal.
 *
 * Returns the selected FB_* value.
 */
__device__ inline uint8_t select_fb_delta_l(const ull seed, ull rng_id, float uprob, float delta_L, int ck,
                                            bool has_space) {
    ull rng_k = rng_hash(seed, rng_id, 0xFEEDFACEULL);
    uint rng_counter = 0;

    uint8_t fb = FB_NONE;
    if (bernoulli(rng_k, &rng_counter, uprob)) {
        // T1a -> ck = 1, and deltaL < 0, meaning turning ck=0 increased the loss
        // T1b -> ck = 0, and deltaL > 0, meaning turning ck=1 decreased the loss
        // T2 -> ck = 1, and deltaL > 0, meaning turning ck=0 decreased the loss
        // None -> ck = 0, and deltaL < 0, meaning turning ck = 1 increased the loss.
        bool t1a = (ck == 1 && delta_L < 0 && has_space);
        bool t1b = ((ck == 0 && delta_L > 0) || (ck == 1 && delta_L < 0 && !has_space));
        bool t2 = (ck == 1 && delta_L > 0);
        fb = t1a ? FB_T1A : (t1b ? FB_T1B : (t2 ? FB_T2 : FB_NONE));
    }
    return fb;
}

/*
 * Select feedback for all clauses from their delta_L values.
 *
 * Dropped clauses are skipped. Every other clause receives feedback with
 * probability
 *
 *   update_prob = 1 - exp(-lambda_ * NORM * abs(delta_L)).
 *
 * NORM * delta_L is the loss change in vote units, so lambda_ does not depend
 * on the number of clauses.
 *
 * select_fb_delta_l() chooses the feedback type. append_fb_lists() stores the
 * resulting counts in the T1B and combined T1A/T2 lists. List counters must be
 * zero before this call.
 *
 * Arguments:
 *   rng_keys         Per-sample RNG keys. Entry `e` is used.
 *   e                Index of the current sample.
 *   delta_l          Loss change for flipping each clause.
 *   clause_len       Included-literal count of each clause.
 *   clause_output    Current output of each clause: 1 for firing, 0 otherwise.
 *   clause_drop_mask Nonzero entries suppress feedback for that clause.
 *   lambda_          Feedback rate controlling the update probability.
 *   t1b_n            Output T1B list length.
 *   t1b_cid          Output clause ids for T1B list entries.
 *   t1b_cnt          Output T1B count for each list entry.
 *   t1a_t2_n         Output combined T1A/T2 list length.
 *   t1a_t2_cid       Output clause ids for combined T1A/T2 entries.
 *   t1a_cnt          Output T1A count for each combined entry.
 *   t2_cnt           Output T2 count for each combined entry.
 */
extern "C" __global__ void
decide_feedback_delta_l(const ull* __restrict__ rng_keys, const int e, const float* __restrict__ delta_l,
                        const NLITS_T* __restrict__ clause_len, const int8_t* __restrict__ clause_output,
                        const int8_t* __restrict__ clause_drop_mask, const float lambda_, uint* __restrict__ t1b_n,
                        uint* __restrict__ t1b_cid, NCLASSES_T* __restrict__ t1b_cnt, uint* __restrict__ t1a_t2_n,
                        uint* __restrict__ t1a_t2_cid, NCLASSES_T* __restrict__ t1a_cnt,
                        NCLASSES_T* __restrict__ t2_cnt) {
    const ull seed = rng_keys[e];
    GRID_STRIDE_LOOP(clause_id, (ull)TOTAL_CLAUSES) {
        if (clause_drop_mask[clause_id] == 1)
            continue;

        int ck = clause_output[clause_id];
        bool has_space = (clause_len[clause_id] < (NLITS_T)MAX_INCLUDED_LITERALS);
        float delta_L = delta_l[clause_id];
        float update_prob = 1.0f - expf(-lambda_ * NORM * fabsf(delta_L));
        uint8_t fb = select_fb_delta_l(seed, clause_id, update_prob, delta_L, ck, has_space);
        append_fb_lists(clause_id, fb == FB_T1A, fb == FB_T1B, fb == FB_T2, t1b_n, t1b_cid, t1b_cnt, t1a_t2_n, t1a_t2_cid, t1a_cnt, t2_cnt);
    }
}

/*
 * Update weights using gradients.
 *
 *   w = w - lr * grad[class_id].
 *
 * When polarity changes are disabled, the original sign is preserved and the
 * magnitude stays at least 0.0001, preventing an exact zero or sign loss.
 *
 * Arguments:
 *   grad              Gradient dL/dz for each class.
 *   lr                Learning rate for this update.
 *   clause_output     Current output of each clause: 1 for firing, 0 otherwise.
 *   clause_drop_mask  Nonzero entries prevent weight updates for that clause.
 *   clause_weights    Weights to update in place, indexed by weight_offset().
 */
extern "C" __global__ void update_weights(const float* __restrict__ grad, const float lr,
                                          const int8_t* __restrict__ clause_output,
                                          const int8_t* __restrict__ clause_drop_mask,
                                          float* __restrict__ clause_weights) {
    GRID_STRIDE_LOOP(t, (ull)TOTAL_CLAUSES * LANE_COUNT) {
        ull clause = t / LANE_COUNT;
        if (clause_drop_mask[clause] == 1 || !clause_output[clause])
            continue;

        ull class_id;
        LANE_CLASS_LOOP(class_id, clause) {
            ull idx = weight_offset(class_id, clause);
            float new_w = clause_weights[idx] - lr * grad[class_id];
            if (ALLOW_POLARITY_CHANGE)
                clause_weights[idx] = clip(new_w, -MAX_WEIGHT, MAX_WEIGHT);
            else
                clause_weights[idx] =
                    (clause_weights[idx] >= 0) ? clip(new_w, 0.0001f, MAX_WEIGHT) : clip(new_w, -MAX_WEIGHT, -0.0001f);
        }
    }
}
