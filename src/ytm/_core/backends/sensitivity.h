#ifdef IS_NEOVIM_CLANGD_ENV
#include "common.h"
#include "cpu.h"
#endif

INLINE_FN int clause_flip(int n_misses, int first_miss_id, int fid, int value, int lo, int hi) {
    if (n_misses > 1 || (n_misses == 1 && first_miss_id != fid))
        return 0;

    const bool inside = value >= lo && value <= hi;

    if (n_misses == 0)
        return inside ? 0 : -1;

    return inside ? 1 : 0;
}

INLINE_FN void add_flips(int fid, int value, const NFEAT_T* RESTRICT n_misses, const int32_t* RESTRICT first_miss_id,
                         const uint32_t* RESTRICT feat_clause_ids, const uint64_t* RESTRICT feat_clause_offsets,
                         const FBOUND_T* RESTRICT feat_clause_ranges, const float* RESTRICT clause_weights,
                         float* RESTRICT votes) {
    for (ull i = feat_clause_offsets[fid]; i < feat_clause_offsets[fid + 1]; i++) {
        const ull clause = feat_clause_ids[i];
        const int flip = clause_flip((int)n_misses[clause], (int)first_miss_id[clause], fid, value,
                                     (int)feat_clause_ranges[2 * i], (int)feat_clause_ranges[2 * i + 1]);

        if (flip == 0)
            continue;

        ull class_id;
        LANE_CLASS_LOOP(class_id, clause) {
            votes[class_id] += (float)flip * clause_weights[weight_offset(class_id, clause)];
        }
    }

    lane_sync();
}

INLINE_FN void feat_vote_deltas(int fid, int n_feat_values, const NFEAT_T* RESTRICT n_misses,
                                const int32_t* RESTRICT first_miss_id, const uint32_t* RESTRICT feat_clause_ids,
                                const uint64_t* RESTRICT feat_clause_offsets,
                                const FBOUND_T* RESTRICT feat_clause_ranges, const float* RESTRICT clause_weights,
                                float* RESTRICT out) {
    for (int value = 0; value < n_feat_values; value++) {
        float* deltas = &out[(ull)value * CLASSES];

        LANE_LOOP(c) { deltas[c] = 0.0f; }
        lane_sync();

        add_flips(fid, value, n_misses, first_miss_id, feat_clause_ids, feat_clause_offsets, feat_clause_ranges,
                  clause_weights, deltas);
    }
}
