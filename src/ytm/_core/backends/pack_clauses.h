#ifdef IS_NEOVIM_CLANGD_ENV
#include "common.h"
#endif

#pragma once

// Position bounds of a clause.
typedef struct {
    int pos0, pos1, pos2, pos3; // [y_lo, y_hi, x_lo, x_hi] of the patches the clause can match
    uint includes;              // included position literals
    bool valid;                 // lo <= hi on both axes
} PositionResult;

// Feature bounds of a clause.
typedef struct {
    int n_bounded_feats; // features with an included literal, written to the compact lists
    uint includes;       // included feature literals. CUDA thermometer scan: this lane's count only
    bool all_valid;      // no feature has a contradiction
} FeatureResult;

// Bounds of one feature of a clause.
typedef struct {
    FBOUND_T lb, ub; // allowed values [lb, ub]. lb > ub is a contradiction
    uint includes;   // included literals of the feature
    bool is_bounded; // at least one literal included
} FeatScan;

// One position literal and its negation, narrowing [lo, hi] inward. Literal `lit` means position > lit, its negation
// means position <= lit.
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

// Every thermometer literal of one raw patch feature, collapsed to the interval [lb, ub]. Bit `b` means value > b,
// its negation means value <= b.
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

// Slot of feature `fid` in the clause's compact feature list, -1 when absent. Binary search, the ids are sorted.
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

// True when the clause includes a literal of feature `fid`.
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

// Range [lo, hi] the clause allows on feature `fid`. The clause must contain the feature.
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
