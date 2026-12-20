#pragma once

#ifdef IS_NEOVIM_CLANGD_ENV
#define TOTAL_CLAUSES 1000
#define INCLUDE_STATE 128
#define MAX_TA_STATE 255
#define BOOST_TP_INC 1
#define BOOST_TP_DEC 0
#define CLASSES 10
#define COALESCED 0
#define NEGATIVE_CLAUSES 1
#define S 10.0f
#define HEIGHT 28
#define WIDTH 28
#define DEPTH 1
#define PATCH_HEIGHT 10
#define PATCH_WIDTH 10
#define STRIDE_Y 1
#define STRIDE_X 1
#define N_PATCHES_Y 19
#define N_PATCHES_X 19
#define N_PATCHES 361
#define N_RAW_PATCH_FEATS 100
#define N_PATCH_FEATS 100
#define N_POSITION_FEATS 36
#define N_LITERALS 272
#define MAX_INCLUDED_LITERALS 272
#define NEGATED_LITERALS 1
#define POSITION_LITERALS 1
#define ALL_BINARY_FEATS 0
#define WEIGHTED 1
#define MAX_WEIGHT 1073741824.0f
#define ALLOW_POLARITY_CHANGE 1
#define TYPE1A_FB 1
#define TYPE1B_FB 1
#define TYPE2_FB 1
#define TRACK_PATCH_WEIGHTS 1

#define TA_STATE_T uint32_t
#define FBOUND_T uint32_t
#define PBOUND_T uint32_t
#define NFEAT_T uint32_t
#define NPATCHES_T uint32_t
#define NLITS_T uint32_t
#define NCLASSES_T uint32_t

#include "cpu.h"
#endif

// Defined Globals
#define P_DENSE_MIN 0.5f     // per literal probability from which feedback samples every literal, not geometric skips
#define T1B_MIN_TILE 256     // CUDA: fewest literals per warp tile in update_t1b
#define T1A_T2_MIN_TILE 256  // CUDA: fewest literals per warp tile in update_t1a_t2

#define S_INV (1.0f / (float)(S))
#define N_POSITION_FEATS_Y (N_PATCHES_Y - 1) // thermometer coded patch row, one literal per boundary
#define N_POSITION_FEATS_X (N_PATCHES_X - 1) // thermometer coded patch column

/*
 * Classes a clause votes for.
 *
 * Not coalesced: class c owns clauses [c * CLAUSES_PER_CLASS, (c + 1) * CLAUSES_PER_CLASS), and LOOP_CLASS_ID sets
 * class_id to the owner, so the following block runs once. Coalesced: every clause votes for every class, and
 * LOOP_CLASS_ID loops over all of them.
 */
#if COALESCED == 0
#define CLAUSES_PER_CLASS (TOTAL_CLAUSES / CLASSES)
#define LOOP_CLASS_ID(class_id, clause) class_id = (ull)clause / (CLAUSES_PER_CLASS);
#else
#define CLAUSES_PER_CLASS TOTAL_CLAUSES
#define LOOP_CLASS_ID(class_id, clause) for (class_id = 0; class_id < CLASSES; ++class_id)
#endif

// Classes split across the lanes of a warp. One lane on CPU.
#define LANE_LOOP(c) for (int c = lane_id(); c < CLASSES; c += LANE_COUNT)

// LOOP_CLASS_ID split across lanes. Not coalesced, only lane 0 runs the block, for the owner class.
#if COALESCED == 0
#define LANE_CLASS_LOOP(class_id, clause)                                                                              \
    for (class_id = (ull)clause / CLAUSES_PER_CLASS + lane_id(); class_id == (ull)clause / CLAUSES_PER_CLASS;           \
         class_id += LANE_COUNT)
#else
#define LANE_CLASS_LOOP(class_id, clause) for (class_id = lane_id(); class_id < (ull)CLASSES; class_id += LANE_COUNT)
#endif

INLINE_FN float clip(float val, float lo, float hi) { return (val < lo) ? lo : ((val > hi) ? hi : val); }

// Flat offsets into the kernel arrays.

// clause_weights, (CLAUSES_PER_CLASS, CLASSES). Not coalesced, the row is the clause index within its class.
INLINE_FN ull weight_offset(ull class_id, ull global_clause_id) {
    return (global_clause_id % (ull)CLAUSES_PER_CLASS) * (ull)CLASSES + class_id;
}

// Per class feedback types, same layout as clause_weights.
INLINE_FN ull fbtype_offset(ull class_id, ull global_clause_id) {
    return (global_clause_id % (ull)CLAUSES_PER_CLASS) * (ull)CLASSES + class_id;
}

// ta_states, (TOTAL_CLAUSES, N_LITERALS).
INLINE_FN ull ta_offset(ull global_clause_id, ull literal) {
    return global_clause_id * (ull)N_LITERALS + literal;
}

// clause_feat_ids, (TOTAL_CLAUSES, N_RAW_PATCH_FEATS).
INLINE_FN ull feat_ids_offset(ull global_clause_id, ull slot) {
    return global_clause_id * (ull)N_RAW_PATCH_FEATS + slot;
}

// clause_feat_bounds, (TOTAL_CLAUSES, N_RAW_PATCH_FEATS, 2). bound 0 is the lower, 1 the upper.
INLINE_FN ull feat_bounds_offset(ull global_clause_id, ull slot, ull bound) {
    return (global_clause_id * (ull)N_RAW_PATCH_FEATS + slot) * 2 + bound;
}

// clause_position_bounds, (TOTAL_CLAUSES, 4) of [y_lo, y_hi, x_lo, x_hi].
INLINE_FN ull pos_bounds_offset(ull global_clause_id, ull k) {
    return global_clause_id * 4 + k;
}

// patch_weights, (TOTAL_CLAUSES, N_PATCHES).
INLINE_FN ull patch_weights_offset(ull global_clause_id, ull patch) {
    return global_clause_id * (ull)N_PATCHES + patch;
}

// clause_outputs, (N, TOTAL_CLAUSES).
INLINE_FN ull clause_output_offset(ull sample, ull global_clause_id) {
    return sample * (ull)TOTAL_CLAUSES + global_clause_id;
}

// patch_output, (N, TOTAL_CLAUSES, N_PATCHES).
INLINE_FN ull patch_output_offset(ull sample, ull global_clause_id, ull patch) {
    return (sample * (ull)TOTAL_CLAUSES + global_clause_id) * (ull)N_PATCHES + patch;
}

// chunk_sums, (N, CLASSES, chunks).
INLINE_FN ull chunk_sums_offset(ull sample, ull class_id, ull chunk, ull chunks) {
    return (sample * (ull)CLASSES + class_id) * chunks + chunk;
}

// First feature of a sample in X, (N, HEIGHT, WIDTH, DEPTH).
INLINE_FN ull sample_offset(ull sample) {
    return sample * (ull)HEIGHT * WIDTH * DEPTH;
}

// A literal is included in the clause once its TA has crossed into the include half.
INLINE_FN bool is_included(uint ta_state) { return ta_state >= INCLUDE_STATE; }

// Index of raw patch feature `fid` of the patch at (patch_idx_y, patch_idx_x) in the flat image. Patch features are
// in (y, x, channel) order.
INLINE_FN int feature_offset(int fid, int patch_idx_y, int patch_idx_x) {
    if (PATCH_HEIGHT == HEIGHT && PATCH_WIDTH == WIDTH)
        return fid;
    int rel_y = fid / (PATCH_WIDTH * DEPTH);
    int rel_x = (fid / DEPTH) % PATCH_WIDTH;
    int z = fid % DEPTH;
    int abs_y = patch_idx_y * STRIDE_Y + rel_y;
    int abs_x = patch_idx_x * STRIDE_X + rel_x;
    return abs_y * (WIDTH * DEPTH) + abs_x * DEPTH + z;
}

// Value of raw patch feature `fid` in the patch at (patch_idx_y, patch_idx_x).
INLINE_FN FBOUND_T get_feature_value(const FBOUND_T* RESTRICT X, int patch_idx_y, int patch_idx_x, int fid) {
    return X[feature_offset(fid, patch_idx_y, patch_idx_x)];
}

// True when `val` is within slot `i` of a clause's feature bounds. A bounded binary feature allows one value.
INLINE_FN bool feat_in_bounds(FBOUND_T val, const FBOUND_T* RESTRICT feat_bounds, int i) {
    if (ALL_BINARY_FEATS)
        return val == feat_bounds[i * 2];
    return val >= feat_bounds[i * 2] && val <= feat_bounds[i * 2 + 1];
}

// True when feature `fid` is dropped, read from its first literal. A NULL mask drops nothing.
INLINE_FN bool feat_dropped(int fid, const uint8_t* RESTRICT lit_drop_mask, const NLITS_T* RESTRICT literal_offsets) {
    if (lit_drop_mask == NULL)
        return false;
    return lit_drop_mask[N_POSITION_FEATS + (ALL_BINARY_FEATS ? fid : (int)literal_offsets[fid])];
}

/*
 * True when the patch matches a clause (strict AND matching). Dropped features are skipped.
 *
 * Arguments:
 *   X                         features of the sample
 *   patch_idx_y, patch_idx_x  patch to match
 *   feat_ids                  the clause's bounded features
 *   feat_bounds               [lo, hi] of each bounded feature, parallel to feat_ids
 *   n_feats                   number of bounded features
 *   lit_drop_mask             1 for dropped literals, NULL to drop nothing
 *   literal_offsets           first literal of each patch feature
 */
INLINE_FN bool match_patch(const FBOUND_T* RESTRICT X, int patch_idx_y, int patch_idx_x,
                           const NFEAT_T* RESTRICT feat_ids, const FBOUND_T* RESTRICT feat_bounds, int n_feats,
                           const uint8_t* RESTRICT lit_drop_mask, const NLITS_T* RESTRICT literal_offsets) {
    for (int i = 0; i < n_feats; ++i) {
        int fid = (int)feat_ids[i];
        if (feat_dropped(fid, lit_drop_mask, literal_offsets))
            continue;
        if (!feat_in_bounds(get_feature_value(X, patch_idx_y, patch_idx_x, fid), feat_bounds, i))
            return false;
    }
    return true;
}

/*
 * Number of a clause's included literals that bit packed sample `x` violates, capped at `limit`.
 * `first_mismatch_id` gets the feature of the first violation, -1 when there is none. Single patch only.
 *
 * Arguments:
 *   x                  bit packed sample, (N_BIN_FEAT_CHUNKS,)
 *   pos                the clause's included feature bits, (N_BIN_FEAT_CHUNKS,)
 *   neg                the clause's included negated feature bits, (N_BIN_FEAT_CHUNKS,)
 *   limit              stop counting at this many violations
 *   first_mismatch_id  output, first violated feature, or -1
 */
INLINE_FN int count_mismatches_bits(const uint64_t* RESTRICT x, const uint64_t* RESTRICT pos,
                                    const uint64_t* RESTRICT neg, int limit, int* RESTRICT first_mismatch_id) {
    int n_misses = 0;
    *first_mismatch_id = -1;

    for (int k = 0; k < N_BIN_FEAT_CHUNKS; ++k) {
        const uint64_t misses = (pos[k] & ~x[k]) | (neg[k] & x[k]);
        if (misses == 0)
            continue;

        if (n_misses == 0)
            *first_mismatch_id = k * BIN_FEAT_CHUNK_SZ + ffs64(misses) - 1;

        n_misses += popc64(misses);
        if (n_misses >= limit)
            return limit;
    }

    return n_misses;
}

/*
 * Number of a clause's bounded features that sample `X` has outside their bounds, capped at `limit`.
 * `first_mismatch_id` gets the first such feature, -1 when there is none. Single patch only.
 *
 * Arguments:
 *   X                  features of the sample
 *   feat_ids           the clause's bounded features
 *   feat_bounds        [lo, hi] of each bounded feature, parallel to feat_ids
 *   n_feats            number of bounded features
 *   limit              stop counting at this many violations
 *   first_mismatch_id  output, first violated feature, or -1
 */
INLINE_FN int count_mismatches_features(const FBOUND_T* RESTRICT X, const NFEAT_T* RESTRICT feat_ids,
                                        const FBOUND_T* RESTRICT feat_bounds, int n_feats, int limit,
                                        int* RESTRICT first_mismatch_id) {
    int n_misses = 0;
    *first_mismatch_id = -1;

    for (int i = 0; i < n_feats; ++i) {
        const int fid = (int)feat_ids[i];
        const FBOUND_T value = get_feature_value(X, 0, 0, fid);
        if (feat_in_bounds(value, feat_bounds, i))
            continue;

        if (n_misses == 0)
            *first_mismatch_id = fid;

        n_misses++;
        if (n_misses >= limit)
            return limit;
    }

    return n_misses;
}
