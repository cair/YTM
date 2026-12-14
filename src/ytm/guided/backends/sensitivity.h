#ifdef IS_NEOVIM_CLANGD_ENV
#include "../../_core/backends/common.h"
#include "../../_core/backends/cpu.h"
#include "../../_core/backends/sensitivity.h"
#include "act.h"
#endif

INLINE_FN float sample_loss(const float* RESTRICT votes, const float* RESTRICT y, float* RESTRICT y_hat) {
    float z_max, log_total;
    float loss = 0.0f;

    compute_act(votes, y_hat, &z_max, &log_total);
    lane_sync();
    compute_loss(votes, y, y_hat, z_max, log_total, NULL, NULL, NULL, &loss);
    lane_sync();

    return loss;
}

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
