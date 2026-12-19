#ifdef IS_NEOVIM_CLANGD_ENV
#include "../../_core/backends/common.h"
#include "../../_core/backends/cuda.h"
#include "../../_core/backends/feedback.h"
#include "../../_core/backends/feedback.h"
#include "../../_core/backends/rng.h"

#define T_MIN -100.0f
#define T_MAX 100.0f
#define FB_NONE 0
#define FB_T1A 1
#define FB_T1B 2
#define FB_T2 3
#endif

/*
 * Select negative classes based in hyper parameter `q`.
 *
 * Used for non-coalesced models, to pre select the negative classes.
 *
 * Arguments:
 *   rng_keys      Per-sample RNG keys. Entry `e` is used.
 *   label_probs        Porbability of class recieving negative feeback based on `q`.
 *                      Precalculated. shape (n_samples, CLASSES).
 *   e             Index of the current sample.
 *   class_active  Output class flags, shape (CLASSES). 1 means active.
 */
extern "C" __global__ void sample_classes(const ull* __restrict__ rng_keys, const float* __restrict__ label_probs, const int e,
                                          uint8_t* __restrict__ class_active) {
    const ull seed = rng_keys[e];
    const float* label_probs_e = &label_probs[(ull)e * CLASSES];
    GRID_STRIDE_LOOP(class_id, CLASSES) {
        uint rng_counter = 0;
        class_active[class_id] =
            bernoulli(rng_hash(seed, class_id, 0xC1A55C1AULL), &rng_counter, label_probs_e[class_id]);
    }
}

/*
 * Compute the signed class-update probabilities for sample `e`.
 *
 * Votes are clipped to [T_MIN, T_MAX]. For each class:
 *
 *   prob[c] = (encoded_Y[e, c] - clip(votes[c])) / (T_MAX - T_MIN)
 *
 * The sign selects the feedback direction. The absolute value is used as the
 * update sampling probability in decide_feedback().
 *
 * Arguments:
 *   votes      Class sums for the current sample, shape (CLASSES).
 *   encoded_Y  Encoded targets, shape (n_samples, CLASSES).
 *   e          Index of the current sample.
 *   prob       Output signed update probabilities, shape (CLASSES).
 */
extern "C" __global__ void calc_update_prob(const float* __restrict__ votes, const float* __restrict__ encoded_Y,
                                            const int e, float* __restrict__ prob) {
    const float* encoded_Y_e = &encoded_Y[(ull)e * CLASSES];
    GRID_STRIDE_LOOP(class_id, CLASSES) {
        float v = clip(votes[class_id], T_MIN, T_MAX);
        prob[class_id] = (encoded_Y_e[class_id] - v) / (T_MAX - T_MIN);
    }
}

/*
 * Decide feedback for each clause.
 *
 * It calculates the amount of each feedback type a clause will recieve across
 * all the classes. Dropped clauses recieve no feedback (``FB_NONE``). Dropped
 * clauses receive FB_NONE. Clauses can recieve Type 1a (reinforce), Type 1b
 * (Erase) or Type 2 (Reject) feedbacks based on its polarity for the class and
 * the class label.
 *
 * Type 1b needs to be counted seperatedly. But Type 1a and Type 2 can be
 * safely combined, since they operate on disjoint set of literals.
 *
 * ``label_probs`` is only used to sample negative class for coalesced model.
 * For non-coalesced, it is alredy done in ``sample_classes`` function.
 *
 * This functions assumes the counters for counting the feedbacks are zero.
 *
 * Arguments:
 *   rng_keys           Per-sample RNG keys, indexed by `e`.
 *   clause_output_arr  Clause activations for this sample, shape (TOTAL_CLAUSES).
 *   clause_len         Included-literal count of each clause.
 *   clause_drop_mask   Mask to ignore dropped clauses.
 *   prob               Signed update probabilities, shape (CLASSES).
 *   label_probs        Porbability of class recieving negative feeback based on `q`.
 *                      Precalculated. shape (n_samples, CLASSES).
 *   class_active       Is a class active, i.e., it should be considered for feedback, shape (CLASSES).
 *   e                  Index of the current sample.
 *   clause_weights     Clause weights.
 *   feedback_type      Output FB_* value for each clause/class pair.
 *   t1b_n              Output T1B list length.
 *   t1b_cid            Output clause ids for T1B list entries.
 *   t1b_cnt            Output T1B class count for each list entry.
 *   t1a_t2_n           Output combined T1A/T2 list length.
 *   t1a_t2_cid         Output clause ids for combined T1A/T2 entries.
 *   t1a_cnt            Output T1A class count for each combined entry.
 *   t2_cnt             Output T2 class count for each combined entry.
 */
extern "C" __global__ void
decide_feedback(const ull* __restrict__ rng_keys, const int8_t* __restrict__ clause_output_arr, const NLITS_T* __restrict__ clause_len,
                const int8_t* __restrict__ clause_drop_mask, const float* __restrict__ prob,
                const float* __restrict__ label_probs, const uint8_t* __restrict__ class_active, const int e,
                const float* __restrict__ clause_weights, uint8_t* __restrict__ feedback_type, uint* __restrict__ t1b_n,
                uint* __restrict__ t1b_cid, NCLASSES_T* __restrict__ t1b_cnt, uint* __restrict__ t1a_t2_n,
                uint* __restrict__ t1a_t2_cid, NCLASSES_T* __restrict__ t1a_cnt, NCLASSES_T* __restrict__ t2_cnt) {
    const ull seed = rng_keys[e];
    const float* label_probs_e = &label_probs[(ull)e * CLASSES];
    GRID_STRIDE_LOOP(clause, (ull)TOTAL_CLAUSES) {
        int clause_output = clause_output_arr[clause];
        bool has_space = (clause_len[clause] < (NLITS_T)MAX_INCLUDED_LITERALS);
        bool dropped = (clause_drop_mask[clause] == 1);
        NCLASSES_T n1a = 0, n1b = 0, n2 = 0;

        ull rng_k = rng_hash(seed, clause, 0xFEEDFACEULL);
        uint rng_counter = 0;

        ull class_id;
        LOOP_CLASS_ID(class_id, clause) {
            uint8_t fb = FB_NONE;

            if (!dropped) {
                int target = (prob[class_id] > 0.0f) - (prob[class_id] < 0.0f);

                bool sampled, update;
                if (COALESCED) {
                    sampled = update = false;
                    if (class_active[class_id]) {
                        int2 d = bernoulli2(rng_k, &rng_counter, label_probs_e[class_id], fabsf(prob[class_id]));
                        sampled = d.x;
                        update = d.y;
                    }
                } else {
                    // For non-coalesced, the negative class is decided before hand.
                    sampled = class_active[class_id];
                    update = sampled && target != 0 && bernoulli(rng_k, &rng_counter, fabsf(prob[class_id]));
                }
                if (sampled && target != 0 && update) {
                    float weight = clause_weights[weight_offset(class_id, clause)];
                    int sign = (weight >= 0) - (weight < 0);

                    if ((target * sign) > 0)
                        fb = (clause_output && has_space) ? FB_T1A : FB_T1B;
                    else if (clause_output)
                        fb = FB_T2;
                }
            }
            feedback_type[fbtype_offset(class_id, clause)] = fb;
            n1a += (fb == FB_T1A);
            n1b += (fb == FB_T1B);
            n2 += (fb == FB_T2);
        }
        append_fb_lists(clause, n1a, n1b, n2, t1b_n, t1b_cid, t1b_cnt, t1a_t2_n, t1a_t2_cid, t1a_cnt, t2_cnt);
    }
}

/*
 * Update clause weights. Only Type1a and Type 2 feedback can update weights.
 *
 * The update is given such that the weight can never be between (-1, 1).
 * For example, if weight = 1, then weight - 1 results in -1.
 * and, if weight = -1, then weight + 1 results in +1
 *
 * Arguments:
 *   feedback_type  Selected FB_* value for each clause/class pair.
 *   t1a_t2_n       Number of valid entries in the T1A/T2 list.
 *   t1a_t2_cid     Clause ids for those list entries.
 *   clause_weights Weights to update in place, indexed by weight_offset().
 */
extern "C" __global__ void update_weights(const uint8_t* __restrict__ feedback_type, const uint* __restrict__ t1a_t2_n,
                                          const uint* __restrict__ t1a_t2_cid, float* __restrict__ clause_weights) {
    const uint n = *t1a_t2_n;

    // Coalesced models distribute classes across lanes; non-coalesced models use only the lane owning the class.
    GRID_STRIDE_LOOP(t, (ull)n * LANE_COUNT) {
        ull clause = t1a_t2_cid[t / LANE_COUNT];

        ull class_id;
        LANE_CLASS_LOOP(class_id, clause) {
            uint8_t fb = feedback_type[fbtype_offset(class_id, clause)];
            if (fb == FB_T1B)
                continue;

            float* weight = &clause_weights[weight_offset(class_id, clause)];
            int sign = (*weight >= 0) - (*weight < 0);

            if (fb == FB_T1A && TYPE1A_FB) {
                float nw = *weight + sign * 1.0f;
                if (fabsf(nw) < MAX_WEIGHT)
                    *weight = nw;
            } else if (fb == FB_T2 && TYPE2_FB) {
                float nw = *weight - sign * 1.0f;
                if (!NEGATIVE_CLAUSES) {
                    *weight = clip(nw, 1.0f, MAX_WEIGHT); // If negative polarity clauses are turned off.
                } else {
                    // Keep nonzero weights out of (-1, 1)
                    if (fabsf(nw) < 1.0f)
                        nw = ALLOW_POLARITY_CHANGE ? -sign * 1.0f : sign * 1.0f;
                    *weight = nw;
                }
            }
        }
    }
}
