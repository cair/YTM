#ifdef IS_NEOVIM_CLANGD_ENV
#include "common.h"
#endif

#pragma once

typedef struct {
    int pos0, pos1, pos2, pos3;
    uint includes;
    bool valid;
} PositionResult;

typedef struct {
    int n_bounded_feats;
    uint includes;
    bool all_valid;
} FeatureResult;

typedef struct {
    FBOUND_T lb, ub;
    uint includes;
    bool is_bounded;
} FeatScan;

// One position literal and its negation, narrowing [lo, hi] inward.
INLINE_FN void update_pos_bounds(const TA_STATE_T* RESTRICT ta_state, int lit, int lit_off, int* RESTRICT lo,
                                 int* RESTRICT hi, uint* RESTRICT includes) {
    if (is_included(ta_state[lit_off + lit])) {
        if (lit + 1 > *lo)
            *lo = lit + 1;
        (*includes)++;
    }
    if (NEGATED_LITERALS && is_included(ta_state[lit_off + lit + N_LITERALS / 2])) {
        if (lit < *hi)
            *hi = lit;
        (*includes)++;
    }
}

// Every thermometer literal of one raw patch feature, collapsed to the interval [lb, ub].
INLINE_FN FeatScan calc_single_feat_bounds(const TA_STATE_T* RESTRICT ta_state, const FBOUND_T* RESTRICT therm_bits,
                                           const NLITS_T* RESTRICT literal_offsets, int fid) {
    FeatScan r;

    if (ALL_BINARY_FEATS) {
        // One bit per feature.
        int lstart = N_POSITION_FEATS + fid;

        bool inc = is_included(ta_state[lstart]);
        r.lb = inc;
        r.includes = inc;
        r.ub = 1;
        if (NEGATED_LITERALS) {
            bool neg = is_included(ta_state[lstart + N_LITERALS / 2]);
            r.ub = !neg;
            r.includes += neg;
        }
        r.is_bounded = (r.includes > 0);
        return r;
    }

    FBOUND_T n_bits = therm_bits[fid];
    int lstart = N_POSITION_FEATS + literal_offsets[fid];
    r.lb = 0;
    r.ub = n_bits;
    r.includes = 0;
    r.is_bounded = false;

    for (FBOUND_T bit = 0; bit < n_bits; ++bit) {
        if (is_included(ta_state[lstart + bit])) {
            if (bit + 1 > r.lb)
                r.lb = bit + 1;
            r.includes++;
            r.is_bounded = true;
        }
        if (NEGATED_LITERALS && is_included(ta_state[lstart + bit + N_LITERALS / 2])) {
            if (bit < r.ub)
                r.ub = bit;
            r.includes++;
            r.is_bounded = true;
        }
    }
    return r;
}

INLINE_FN int clause_feat_slot(ull clause, int fid, const NFEAT_T* RESTRICT clause_feat_ids,
                                  const NFEAT_T* RESTRICT clause_n_feats) {
    const NFEAT_T* feat_ids = &clause_feat_ids[feat_ids_offset(clause, 0)];
    const int n_feats = (int)clause_n_feats[clause];
    int lo = 0;
    int hi = n_feats;

    while (lo < hi) {
        const int mid = (lo + hi) / 2;

        if ((int)feat_ids[mid] < fid)
            lo = mid + 1;
        else
            hi = mid;
    }

    return (lo < n_feats && (int)feat_ids[lo] == fid) ? lo : -1;
}

INLINE_FN bool clause_contains_feature(ull clause, int fid, const NFEAT_T* RESTRICT clause_feat_ids,
                                       const NFEAT_T* RESTRICT clause_n_feats, const uint64_t* RESTRICT clause_pos_bits,
                                       const uint64_t* RESTRICT clause_neg_bits) {
    if (ALL_BINARY_FEATS) {
        const ull chunk = clause * N_BIN_FEAT_CHUNKS + fid / BIN_FEAT_CHUNK_SZ;
        const uint64_t used = clause_pos_bits[chunk] | clause_neg_bits[chunk];

        return (used >> (fid % BIN_FEAT_CHUNK_SZ)) & 1;
    }

    return clause_feat_slot(clause, fid, clause_feat_ids, clause_n_feats) >= 0;
}

INLINE_FN void clause_feat_range(ull clause, int fid, const FBOUND_T* RESTRICT clause_feat_bounds,
                                     const NFEAT_T* RESTRICT clause_feat_ids, const NFEAT_T* RESTRICT clause_n_feats,
                                     const uint64_t* RESTRICT clause_pos_bits, int* RESTRICT lo, int* RESTRICT hi) {
    if (ALL_BINARY_FEATS) {
        const ull chunk = clause * N_BIN_FEAT_CHUNKS + fid / BIN_FEAT_CHUNK_SZ;
        const int value = (int)((clause_pos_bits[chunk] >> (fid % BIN_FEAT_CHUNK_SZ)) & 1);

        *lo = value;
        *hi = value;
        return;
    }

    const int slot = clause_feat_slot(clause, fid, clause_feat_ids, clause_n_feats);

    *lo = (int)clause_feat_bounds[feat_bounds_offset(clause, slot, 0)];
    *hi = (int)clause_feat_bounds[feat_bounds_offset(clause, slot, 1)];
}
