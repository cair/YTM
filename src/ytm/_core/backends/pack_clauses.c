#ifdef IS_NEOVIM_CLANGD_ENV
#include "common.h"
#include "pack_clauses.h"
#endif

// Position bounds of one clause. Stops at the first contradiction unless `full`.
static inline PositionResult scan_position_literals(const TA_STATE_T* restrict ta_state, int full) {
    int pos0 = 0, pos1 = N_PATCHES_Y - 1;
    int pos2 = 0, pos3 = N_PATCHES_X - 1;
    uint includes = 0;
    bool valid = true;

    for (int lit = 0; lit < N_POSITION_FEATS_Y; ++lit) {
        update_pos_bounds(ta_state, lit, 0, &pos0, &pos1, &includes);
        if (pos0 > pos1) {
            valid = false;
            if (!full)
                return (PositionResult){pos0, pos1, pos2, pos3, includes, false};
        }
    }

    for (int lit = 0; lit < N_POSITION_FEATS_X; ++lit) {
        update_pos_bounds(ta_state, lit, N_POSITION_FEATS_Y, &pos2, &pos3, &includes);
        if (pos2 > pos3) {
            valid = false;
            if (!full)
                return (PositionResult){pos0, pos1, pos2, pos3, includes, false};
        }
    }

    return (PositionResult){pos0, pos1, pos2, pos3, includes, valid};
}

// Feature bounds of one clause, written to the compact feat_ids and feat_bounds lists in fid order. Stops at the
// first contradiction unless `dont_skip`.
static inline FeatureResult scan_feature_literals(const TA_STATE_T* restrict ta_state, const FBOUND_T* restrict therm_bits,
                                                  const NLITS_T* restrict literal_offsets, NFEAT_T* restrict feat_ids,
                                                  FBOUND_T* restrict feat_bounds, int dont_skip) {
    uint n_includes = 0;
    int write_offset = 0;
    bool all_valid = true;

    for (int fid = 0; fid < N_RAW_PATCH_FEATS; ++fid) {
        FeatScan fs = calc_single_feat_bounds(ta_state, therm_bits, literal_offsets, fid);

        n_includes += fs.includes;
        if (fs.is_bounded) {
            feat_ids[write_offset] = (NFEAT_T)fid;
            feat_bounds[write_offset * 2 + 0] = fs.lb;
            feat_bounds[write_offset * 2 + 1] = fs.ub;
            write_offset++;
        }

        if (fs.lb > fs.ub) {
            all_valid = false;
            if (!dont_skip)
                break;
        }
    }

    return (FeatureResult){write_offset, n_includes, all_valid};
}

// Included and negated feature bits of one clause, all binary features only. Stops at the first contradiction
// unless `dont_skip`.
static inline FeatureResult scan_feature_bits(const TA_STATE_T* restrict ta_state, uint64_t* restrict pos_bits,
                                              uint64_t* restrict neg_bits, int dont_skip) {
    uint n_includes = 0;
    int n_bounded = 0;
    bool all_valid = true;

    for (int k = 0; k < N_BIN_FEAT_CHUNKS; k++) {
        const int base = k * BIN_FEAT_CHUNK_SZ;
        const int n = N_RAW_PATCH_FEATS - base < BIN_FEAT_CHUNK_SZ ? N_RAW_PATCH_FEATS - base : BIN_FEAT_CHUNK_SZ;
        uint64_t pos = 0, neg = 0;

        for (int b = 0; b < n; b++) {
            pos |= (uint64_t)is_included(ta_state[N_POSITION_FEATS + base + b]) << b;
            if (NEGATED_LITERALS)
                neg |= (uint64_t)is_included(ta_state[N_POSITION_FEATS + N_LITERALS / 2 + base + b]) << b;
        }

        pos_bits[k] = pos;
        neg_bits[k] = neg;
        n_includes += (uint)(__builtin_popcountll(pos) + __builtin_popcountll(neg));
        n_bounded += __builtin_popcountll(pos | neg);

        if (pos & neg) {
            all_valid = false;
            if (!dont_skip)
                break;
        }
    }

    return (FeatureResult){n_bounded, n_includes, all_valid};
}

/*
 * Pack the TA states of every stale clause into its compact form for evaluation, then mark it synced.
 *
 * Without `dont_skip`, a clause scan stops at its first contradiction: the clause can never fire, so its bounds are
 * not needed. A position contradiction then also gives clause_len 0.
 *
 * Arguments:
 *   global_ta_states        TA states of all clauses
 *   therm_bits              thermometer bits of each feature
 *   literal_offsets         first literal of each patch feature
 *   clause_position_bounds  output, per clause [y_lo, y_hi, x_lo, x_hi] of allowed patches
 *   clause_feat_bounds      output, per clause [lo, hi] of each bounded feature
 *   clause_feat_ids         output, per clause ids of its bounded features
 *   clause_n_feats          output, number of bounded features per clause
 *   has_contra              output, 1 for clauses with a contradiction
 *   clause_len              output, number of included literals per clause
 *   clause_pos_bits         output, per clause included feature bits, all binary features only
 *   clause_neg_bits         output, per clause included negated feature bits, all binary features only
 *   is_clause_synced        0 for clauses to pack, set to 1
 *   dont_skip               scan every literal, even after a contradiction
 */
void pack_clauses(const TA_STATE_T* restrict global_ta_states, const FBOUND_T* restrict therm_bits,
                  const NLITS_T* restrict literal_offsets, PBOUND_T* restrict clause_position_bounds,
                  FBOUND_T* restrict clause_feat_bounds, NFEAT_T* restrict clause_feat_ids, NFEAT_T* restrict clause_n_feats,
                  int8_t* restrict has_contra, NLITS_T* restrict clause_len, uint64_t* restrict clause_pos_bits,
                  uint64_t* restrict clause_neg_bits, int8_t* restrict is_clause_synced, int dont_skip) {
#pragma omp parallel for schedule(dynamic) num_threads(ytm_n_threads)
    for (ull clause = 0; clause < (ull)TOTAL_CLAUSES; clause++) {
        if (is_clause_synced[clause])
            continue;

        const TA_STATE_T* ta_state = &global_ta_states[ta_offset(clause, 0)];

        PositionResult pr = {0, N_PATCHES_Y - 1, 0, N_PATCHES_X - 1, 0, true};
        if (POSITION_LITERALS)
            pr = scan_position_literals(ta_state, dont_skip);

        if (N_PATCHES > 1) {
            PBOUND_T* pos = &clause_position_bounds[pos_bounds_offset(clause, 0)];
            pos[0] = pr.pos0;
            pos[1] = pr.pos1;
            pos[2] = pr.pos2;
            pos[3] = pr.pos3;
        }

        if (!pr.valid && !dont_skip) {
            has_contra[clause] = 1;
            clause_len[clause] = 0;
            is_clause_synced[clause] = 1;
            continue;
        }

        FeatureResult fr;
        if (ALL_BINARY_FEATS) {
            fr = scan_feature_bits(ta_state, &clause_pos_bits[clause * N_BIN_FEAT_CHUNKS], &clause_neg_bits[clause * N_BIN_FEAT_CHUNKS],
                                   dont_skip);
        } else {
            NFEAT_T* cfids = &clause_feat_ids[feat_ids_offset(clause, 0)];
            FBOUND_T* cfb = &clause_feat_bounds[feat_bounds_offset(clause, 0, 0)];
            fr = scan_feature_literals(ta_state, therm_bits, literal_offsets, cfids, cfb, dont_skip);
            clause_n_feats[clause] = (NFEAT_T)fr.n_bounded_feats;
        }

        has_contra[clause] = !(pr.valid && fr.all_valid);
        clause_len[clause] = (NLITS_T)(pr.includes + fr.includes);
        is_clause_synced[clause] = 1;
    }
}

// Number of non-contradictory clauses that contain each feature, into feat_n_clauses (N_RAW_PATCH_FEATS,).
void count_feat_clauses(const NFEAT_T* restrict clause_feat_ids, const NFEAT_T* restrict clause_n_feats,
                        const uint64_t* restrict clause_pos_bits, const uint64_t* restrict clause_neg_bits,
                        const int8_t* restrict has_contra, uint64_t* restrict feat_n_clauses) {
#pragma omp parallel for schedule(dynamic) num_threads(ytm_n_threads)
    for (int fid = 0; fid < N_RAW_PATCH_FEATS; fid++) {
        uint64_t n_found = 0;

        for (ull clause = 0; clause < (ull)TOTAL_CLAUSES; clause++) {
            if (has_contra[clause])
                continue;

            n_found += clause_contains_feature(clause, fid, clause_feat_ids, clause_n_feats, clause_pos_bits,
                                               clause_neg_bits);
        }

        feat_n_clauses[fid] = n_found;
    }
}

/*
 * Feature to clause index: for each feature, the non-contradictory clauses containing it, in clause order, with the
 * range each allows on the feature. Feature `fid` fills slots [feat_clause_offsets[fid], feat_clause_offsets[fid + 1]),
 * the offsets from count_feat_clauses().
 */
void fill_feat_clauses(const NFEAT_T* restrict clause_feat_ids, const NFEAT_T* restrict clause_n_feats,
                       const uint64_t* restrict clause_pos_bits, const uint64_t* restrict clause_neg_bits,
                       const int8_t* restrict has_contra, const FBOUND_T* restrict clause_feat_bounds,
                       const uint64_t* restrict feat_clause_offsets, uint32_t* restrict feat_clause_ids,
                       FBOUND_T* restrict feat_clause_ranges) {
#pragma omp parallel for schedule(dynamic) num_threads(ytm_n_threads)
    for (int fid = 0; fid < N_RAW_PATCH_FEATS; fid++) {
        uint64_t slot = feat_clause_offsets[fid];

        for (ull clause = 0; clause < (ull)TOTAL_CLAUSES; clause++) {
            if (has_contra[clause])
                continue;

            const bool contains = clause_contains_feature(clause, fid, clause_feat_ids, clause_n_feats,
                                                          clause_pos_bits, clause_neg_bits);

            if (contains) {
                int lo, hi;
                clause_feat_range(clause, fid, clause_feat_bounds, clause_feat_ids, clause_n_feats, clause_pos_bits,
                                  &lo, &hi);

                feat_clause_ids[slot] = (uint32_t)clause;
                feat_clause_ranges[2 * slot] = (FBOUND_T)lo;
                feat_clause_ranges[2 * slot + 1] = (FBOUND_T)hi;
                slot++;
            }
        }
    }
}
