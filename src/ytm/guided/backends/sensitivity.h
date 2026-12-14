#ifdef IS_NEOVIM_CLANGD_ENV
#include "../../_core/backends/common.h"
#include "../../_core/backends/cpu.h"
#include "../../_core/backends/pack_clauses.h"
#include "act.h"
#endif

typedef struct {
    const FBOUND_T* RESTRICT X;
    const float* RESTRICT ys;
    const float* RESTRICT votes;
    const NFEAT_T* RESTRICT n_misses;
    const int32_t* RESTRICT first_miss_id;
    const uint32_t* RESTRICT feat_clause_ids;
    const uint64_t* RESTRICT feat_clause_offsets;
    const float* RESTRICT clause_weights;
    const FBOUND_T* RESTRICT therm_bits;
    const FBOUND_T* RESTRICT clause_feat_bounds;
    const NFEAT_T* RESTRICT clause_feat_ids;
    const NFEAT_T* RESTRICT clause_n_feats;
    const uint64_t* RESTRICT clause_pos_bits;
} SensitivityInputs;

INLINE_FN float sample_loss(const float* RESTRICT votes, const float* RESTRICT y, float* RESTRICT y_hat) {
    float z_max, log_total;
    float loss = 0.0f;

    compute_act(votes, y_hat, &z_max, &log_total);
    lane_sync();
    compute_loss(votes, y, y_hat, z_max, log_total, NULL, NULL, NULL, &loss);
    lane_sync();

    return loss;
}

INLINE_FN int clause_flip(const SensitivityInputs* in, ull sample, ull clause, int fid, int value) {
    const ull idx = sample * (ull)TOTAL_CLAUSES + clause;
    const int n_misses = (int)in->n_misses[idx];

    if (n_misses > 1 || (n_misses == 1 && in->first_miss_id[idx] != fid))
        return 0;

    int lo, hi;
    clause_feat_range(clause, fid, in->clause_feat_bounds, in->clause_feat_ids, in->clause_n_feats,
                          in->clause_pos_bits, &lo, &hi);
    const bool inside = value >= lo && value <= hi;

    if (n_misses == 0)
        return inside ? 0 : -1;

    return inside ? 1 : 0;
}

INLINE_FN void changed_votes(const SensitivityInputs* in, ull sample, int fid, int value, float* RESTRICT new_votes) {
    const float* votes = &in->votes[sample * CLASSES];

    LANE_LOOP(c) { new_votes[c] = votes[c]; }
    lane_sync();

    for (ull i = in->feat_clause_offsets[fid]; i < in->feat_clause_offsets[fid + 1]; i++) {
        const ull clause = in->feat_clause_ids[i];
        const int change = clause_flip(in, sample, clause, fid, value);

        if (change == 0)
            continue;

        ull class_id;
        LANE_CLASS_LOOP(class_id, clause) {
            new_votes[class_id] += (float)change * in->clause_weights[weight_offset(class_id, clause)];
        }
    }

    lane_sync();
}

INLINE_FN void feat_loss_deltas(const SensitivityInputs* in, ull sample, int fid, int n_values, float base_loss,
                                    float* RESTRICT new_votes, float* RESTRICT y_hat, float* RESTRICT out) {
    const int value_now = (int)in->X[sample_offset(sample) + fid];
    const int n_feat_values = (int)in->therm_bits[fid] + 1;
    const float* y = &in->ys[sample * CLASSES];

    for (int value = 0; value < n_feat_values; value++) {
        float change = 0.0f;

        if (value != value_now) {
            changed_votes(in, sample, fid, value, new_votes);
            change = sample_loss(new_votes, y, y_hat) - base_loss;
        }

        if (lane_id() == 0)
            out[value] = change;
    }
}
