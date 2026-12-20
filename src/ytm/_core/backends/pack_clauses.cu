#ifdef IS_NEOVIM_CLANGD_ENV
#include "common.h"
#include "cuda.h"
#include "pack_clauses.h"
#endif

// X or Y position literal scan, one literal per lane. The highest included literal sets `lo`, the lowest included
// negation sets `hi`. Stops at a contradiction when `stop`. Returns false on contradiction.
__device__ inline bool scan_position_axis(const warp_t& warp, const TA_STATE_T* __restrict__ ta_state, int off, int n,
                                          int* __restrict__ lo, int* __restrict__ hi, uint* __restrict__ includes,
                                          bool stop) {
    const int lane = (int)warp.thread_rank();

    for (int base = 0; base < n; base += WARP_SIZE) {
        const int lit = base + lane;                                    // One lane per literal
        const bool in = lit < n;                                        // check if lane is in the bounds.
        uint pos = warp.ballot(in && is_included(ta_state[off + lit])); // Sync lanes
        uint neg = NEGATED_LITERALS ? warp.ballot(in && is_included(ta_state[off + lit + N_LITERALS / 2])) : 0u;
        if (pos)
            *lo = base + WARP_SIZE - __clz(pos); // __clz(Count leading zero) gives the lower bound.
        if (neg && *hi == n)
            *hi = base + __ffs(neg) - 1;        // __ffs(Find first set) on the negations gives the upper bound.
        *includes += __popc(pos) + __popc(neg); // Count the total includes in the pos and neg using pop-count
        if (stop && *lo > *hi)                  // If the positions are contradictory, then stop
            return false;
    }
    return *lo <= *hi;
}

// Find the position bounds of a clause.
__device__ inline PositionResult scan_position_literals(const warp_t& warp, const TA_STATE_T* __restrict__ ta_state,
                                                        int dont_skip) {
    int pos0 = 0, pos1 = N_POSITION_FEATS_Y;
    int pos2 = 0, pos3 = N_POSITION_FEATS_X;
    uint includes = 0;
    // Scan Y portion of the position literals
    bool y_ok = scan_position_axis(warp, ta_state, 0, N_POSITION_FEATS_Y, &pos0, &pos1, &includes, !dont_skip);
    bool x_ok = false;
    if (dont_skip || y_ok)
        // Scan X portion of the position literals.
        x_ok = scan_position_axis(warp, ta_state, N_POSITION_FEATS_Y, N_POSITION_FEATS_X, &pos2, &pos3, &includes,
                                  !dont_skip);
    return {pos0, pos1, pos2, pos3, includes, y_ok && x_ok}; // Includes is the warp total, not per lane.
}

// Feature bounds of one clause, one feature per lane, written to the compact lists in fid order. `includes` of the
// result is this lane's count. Stops at the first contradiction unless `dont_skip`.
__device__ inline FeatureResult scan_feature_literals(const warp_t& warp, const TA_STATE_T* __restrict__ ta_state,
                                                      const FBOUND_T* __restrict__ therm_bits,
                                                      const NLITS_T* __restrict__ literal_offsets,
                                                      NFEAT_T* __restrict__ feat_ids,
                                                      FBOUND_T* __restrict__ feat_bounds, int dont_skip) {
    int lane = warp.thread_rank();
    uint n_includes = 0;
    int write_offset = 0;
    bool all_valid = true;

    // One feature per lane. Bounded features are compacted in fid order with a ballot.
    const uint lanes_before = (1u << lane) - 1u; // Bitmask setting bit 1 for all the lanes before this one.
    for (int base = 0; base < N_RAW_PATCH_FEATS; base += WARP_SIZE) {
        int fid = base + lane;
        bool in_range = (fid < N_RAW_PATCH_FEATS);

        FeatScan fs = {};
        if (in_range) {
            // Calculate bound for a single feature
            fs = calc_single_feat_bounds(ta_state, therm_bits, literal_offsets, fid);
            n_includes += fs.includes;
        }

        uint bounded = warp.ballot(fs.is_bounded); // Sync lanes, each bit set meaning that lane found a bounded feature.
        if (fs.is_bounded) {
            // Use lanes before and bounded to calculate which slot should be filled in the compacted lists.
            int slot = write_offset + __popc(bounded & lanes_before);
            feat_ids[slot] = (NFEAT_T)fid;
            feat_bounds[slot * 2 + 0] = fs.lb;
            feat_bounds[slot * 2 + 1] = fs.ub;
        }
        write_offset += __popc(bounded);

        all_valid = all_valid && warp.all(!(in_range && fs.lb > fs.ub));
        if (!all_valid && !dont_skip)
            break;
    }

    return {write_offset, n_includes, all_valid};
}

// Included and negated feature bits of one clause, each 64 bit chunk from two ballots. All binary features only.
// Stops at the first contradiction unless `dont_skip`.
__device__ inline FeatureResult scan_feature_bits(const warp_t& warp, const TA_STATE_T* __restrict__ ta_state,
                                                  uint64_t* __restrict__ pos_bits, uint64_t* __restrict__ neg_bits,
                                                  int dont_skip) {
    const int lane = (int)warp.thread_rank();
    uint n_includes = 0;
    int n_bounded = 0;
    bool all_valid = true;

    for (int k = 0; k < N_BIN_FEAT_CHUNKS; k++) {
        const int f0 = k * BIN_FEAT_CHUNK_SZ + lane;
        const int f1 = f0 + WARP_SIZE;
        const int off = N_POSITION_FEATS;
        const uint pos_lo = warp.ballot(f0 < N_RAW_PATCH_FEATS && is_included(ta_state[off + f0]));
        const uint pos_hi = warp.ballot(f1 < N_RAW_PATCH_FEATS && is_included(ta_state[off + f1]));
        uint neg_lo = 0u, neg_hi = 0u;
        if (NEGATED_LITERALS) {
            neg_lo = warp.ballot(f0 < N_RAW_PATCH_FEATS && is_included(ta_state[off + N_LITERALS / 2 + f0]));
            neg_hi = warp.ballot(f1 < N_RAW_PATCH_FEATS && is_included(ta_state[off + N_LITERALS / 2 + f1]));
        }
        const uint64_t pos = ((uint64_t)pos_hi << 32) | pos_lo;
        const uint64_t neg = ((uint64_t)neg_hi << 32) | neg_lo;

        if (lane == 0) {
            pos_bits[k] = pos;
            neg_bits[k] = neg;
        }
        n_includes += (uint)(__popcll(pos) + __popcll(neg));
        n_bounded += __popcll(pos | neg);

        if (pos & neg) {
            all_valid = false;
            if (!dont_skip)
                break;
        }
    }

    return {n_bounded, n_includes, all_valid};
}

// Pack every stale clause, one warp per clause, lane 0 writes the per clause results. Arguments and result as
// pack_clauses() in pack_clauses.c.
extern "C" __global__ void
pack_clauses(const TA_STATE_T* __restrict__ global_ta_states, const FBOUND_T* __restrict__ therm_bits,
             const NLITS_T* __restrict__ literal_offsets, PBOUND_T* __restrict__ clause_position_bounds,
             FBOUND_T* __restrict__ clause_feat_bounds, NFEAT_T* __restrict__ clause_feat_ids,
             NFEAT_T* __restrict__ clause_n_feats, int8_t* __restrict__ has_contra, NLITS_T* __restrict__ clause_len,
             uint64_t* __restrict__ clause_pos_bits, uint64_t* __restrict__ clause_neg_bits,
             int8_t* __restrict__ is_clause_synced, int dont_skip) {
    auto [warp, lane, warp_id, total_warps] = warp_grid();

    WARP_STRIDE_LOOP(clause, (ull)TOTAL_CLAUSES) {
        if (is_clause_synced[clause])
            continue;

        const TA_STATE_T* ta_state = &global_ta_states[ta_offset(clause, 0)];

        PositionResult pr = {0, N_PATCHES_Y - 1, 0, N_PATCHES_X - 1, 0, true};
        if (POSITION_LITERALS)
            pr = scan_position_literals(warp, ta_state, dont_skip);

        if (N_PATCHES > 1 && lane == 0) {
            PBOUND_T* pos = &clause_position_bounds[pos_bounds_offset(clause, 0)];
            pos[0] = pr.pos0;
            pos[1] = pr.pos1;
            pos[2] = pr.pos2;
            pos[3] = pr.pos3;
        }

        if (!pr.valid && !dont_skip) {
            if (lane == 0) {
                has_contra[clause] = 1;
                clause_len[clause] = 0;
                is_clause_synced[clause] = 1;
            }
            continue;
        }

        FeatureResult fr;
        uint total_inc;
        if (ALL_BINARY_FEATS) {
            fr = scan_feature_bits(warp, ta_state, &clause_pos_bits[clause * N_BIN_FEAT_CHUNKS],
                                   &clause_neg_bits[clause * N_BIN_FEAT_CHUNKS], dont_skip);
            total_inc = pr.includes + fr.includes;
        } else {
            NFEAT_T* cfids = &clause_feat_ids[feat_ids_offset(clause, 0)];
            FBOUND_T* cfb = &clause_feat_bounds[feat_bounds_offset(clause, 0, 0)];
            fr = scan_feature_literals(warp, ta_state, therm_bits, literal_offsets, cfids, cfb, dont_skip);
            total_inc = pr.includes + lane_sum((uint)fr.includes);
        }

        if (lane == 0) {
            if (!ALL_BINARY_FEATS)
                clause_n_feats[clause] = (NFEAT_T)fr.n_bounded_feats;
            has_contra[clause] = !(pr.valid && fr.all_valid);
            clause_len[clause] = (NLITS_T)total_inc;
            is_clause_synced[clause] = 1;
        }
    }
}

/*
 * First pass of the feature to clause index, one warp per (feature, clause tile).
 *
 * Arguments:
 *   clause_feat_ids, clause_n_feats, clause_pos_bits, clause_neg_bits, has_contra   packed clauses
 *   n_tiles, tile_len  clause tiles per feature and their length, a multiple of WARP_SIZE
 *   contains_bits      output, (N_RAW_PATCH_FEATS, ceil(TOTAL_CLAUSES / WARP_SIZE)), bit i of word g set when
 *                      clause g * WARP_SIZE + i contains the feature and has no contradiction
 *   tile_n_clauses     output, (N_RAW_PATCH_FEATS, n_tiles) such clauses per tile
 */
extern "C" __global__ void count_feat_clauses(const NFEAT_T* __restrict__ clause_feat_ids,
                                              const NFEAT_T* __restrict__ clause_n_feats,
                                              const uint64_t* __restrict__ clause_pos_bits,
                                              const uint64_t* __restrict__ clause_neg_bits,
                                              const int8_t* __restrict__ has_contra,
                                              const int n_tiles,
                                              const int tile_len,
                                              uint32_t* __restrict__ contains_bits,
                                              uint32_t* __restrict__ tile_n_clauses) {
    auto [warp, lane, warp_id, total_warps] = warp_grid();

    const ull n_groups = ((ull)TOTAL_CLAUSES + WARP_SIZE - 1) / WARP_SIZE;

    WARP_STRIDE_LOOP(item, (ull)N_RAW_PATCH_FEATS * n_tiles) {
        const int fid = (int)(item / n_tiles);
        const ull tile = item % n_tiles;
        const ull start = tile * tile_len;
        const ull end = min(start + tile_len, (ull)TOTAL_CLAUSES);

        uint n_found = 0;

        for (ull base = start; base < end; base += WARP_SIZE) {
            const ull clause = base + lane;

            bool contains = false;
            if (clause < end && !has_contra[clause])
                contains = clause_contains_feature(clause, fid, clause_feat_ids, clause_n_feats, clause_pos_bits,
                                                   clause_neg_bits);

            const uint found = warp.ballot(contains);
            if (lane == 0)
                contains_bits[(ull)fid * n_groups + base / WARP_SIZE] = found;

            n_found += __popc(found);
        }

        if (lane == 0)
            tile_n_clauses[item] = n_found;
    }
}

/*
 * Second pass of the feature to clause index, one warp per (feature, clause tile). Each tile writes its clauses, in
 * clause order, from slot tile_starts[tile], with the range each allows on the feature.
 *
 * Arguments:
 *   contains_bits, n_tiles, tile_len  from count_feat_clauses()
 *   tile_starts                       (N_RAW_PATCH_FEATS * n_tiles,) first slot of each tile
 *   clause_feat_bounds, clause_feat_ids, clause_n_feats, clause_pos_bits   packed clauses
 *   feat_clause_ids                   output, clause ids grouped by feature
 *   feat_clause_ranges                output, [lo, hi] each clause allows on the feature
 */
extern "C" __global__ void fill_feat_clauses(const uint32_t* __restrict__ contains_bits,
                                             const uint64_t* __restrict__ tile_starts,
                                             const int n_tiles,
                                             const int tile_len,
                                             const FBOUND_T* __restrict__ clause_feat_bounds,
                                             const NFEAT_T* __restrict__ clause_feat_ids,
                                             const NFEAT_T* __restrict__ clause_n_feats,
                                             const uint64_t* __restrict__ clause_pos_bits,
                                             uint32_t* __restrict__ feat_clause_ids,
                                             FBOUND_T* __restrict__ feat_clause_ranges) {
    auto [warp, lane, warp_id, total_warps] = warp_grid();

    const ull n_groups = ((ull)TOTAL_CLAUSES + WARP_SIZE - 1) / WARP_SIZE;
    const uint lanes_below = (1u << lane) - 1u;

    WARP_STRIDE_LOOP(item, (ull)N_RAW_PATCH_FEATS * n_tiles) {
        const int fid = (int)(item / n_tiles);
        const ull tile = item % n_tiles;
        const ull start = tile * tile_len;
        const ull end = min(start + tile_len, (ull)TOTAL_CLAUSES);

        ull slot = tile_starts[item];

        for (ull base = start; base < end; base += WARP_SIZE) {
            const uint found = contains_bits[(ull)fid * n_groups + base / WARP_SIZE];

            if (found & (1u << lane)) {
                const ull clause = base + lane;
                const ull i = slot + __popc(found & lanes_below);

                int lo, hi;
                clause_feat_range(clause, fid, clause_feat_bounds, clause_feat_ids, clause_n_feats, clause_pos_bits,
                                  &lo, &hi);

                feat_clause_ids[i] = (uint32_t)clause;
                feat_clause_ranges[2 * i] = (FBOUND_T)lo;
                feat_clause_ranges[2 * i + 1] = (FBOUND_T)hi;
            }

            slot += __popc(found);
        }
    }
}
