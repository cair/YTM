#ifdef IS_NEOVIM_CLANGD_ENV
#include "../../_core/backends/common.h"
#include "../../_core/backends/cpu.h"
#include "../../_core/backends/sensitivity.h"
#include "act.h"
#endif

/*
 * Compute the activated outputs and loss for one sample.
 *
 * Arguments:
 *   votes  Class votes for the sample, shape (CLASSES).
 *   y      Targets for the sample, shape (CLASSES).
 *   y_hat  Output workspace for activated values, shape (CLASSES).
 */
INLINE_FN float sample_loss(const float* RESTRICT votes, const float* RESTRICT y, float* RESTRICT y_hat) {
    float z_max, log_total;
    float loss = 0.0f;

    compute_act(votes, y_hat, &z_max, &log_total);
    lane_sync();
    compute_loss(votes, y, y_hat, z_max, log_total, NULL, NULL, NULL, &loss);
    lane_sync();

    return loss;
}

/*
 * Compute loss changes for every candidate value of one input feature.
 *
 * Arguments:
 *   fid                  Raw input feature index.
 *   value_now            Current value of that feature.
 *   n_feat_values        Number of candidate values, including the current one.
 *   votes                Original class votes for the sample, shape (CLASSES).
 *   y                    Targets for the sample, shape (CLASSES).
 *   base_loss            Loss before changing the feature.
 *   n_misses             Clause mismatch counts for the current sample.
 *   first_miss_id        First mismatching literal id for each clause, or -1.
 *   feat_clause_ids      Clause ids grouped by feature.
 *   feat_clause_offsets  Start and end offsets of each feature's clause group.
 *   feat_clause_ranges   Included literal bounds for each feature/clause entry.
 *   clause_weights       Signed clause weights, indexed by weight_offset().
 *   new_votes            Scratch class-vote buffer, shape (CLASSES).
 *   y_hat                Scratch activated-output buffer, shape (CLASSES).
 *   out                  Output loss deltas, shape (n_feat_values).
 */
INLINE_FN void feat_loss_deltas(int fid, int value_now, int n_feat_values, const float* RESTRICT votes,
                                const float* RESTRICT y, float base_loss, const NFEAT_T* RESTRICT n_misses,
                                const int32_t* RESTRICT first_miss_id, const uint32_t* RESTRICT feat_clause_ids,
                                const uint64_t* RESTRICT feat_clause_offsets,
                                const FBOUND_T* RESTRICT feat_clause_ranges, const float* RESTRICT clause_weights,
                                float* RESTRICT new_votes, float* RESTRICT y_hat, float* RESTRICT out) {
    for (int value = 0; value < n_feat_values; value++) {
        float delta = 0.0f;

        if (value != value_now) {
            LANE_LOOP(c) { new_votes[c] = votes[c]; }
            lane_sync();

            add_flips(fid, value, n_misses, first_miss_id, feat_clause_ids, feat_clause_offsets, feat_clause_ranges,
                      clause_weights, new_votes);
            delta = sample_loss(new_votes, y, y_hat) - base_loss;
        }

        if (lane_id() == 0)
            out[value] = delta;
    }
}
