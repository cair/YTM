#ifdef IS_NEOVIM_CLANGD_ENV
#include "common.h"
#include "cuda.h"
#endif

// Output of a clause that needs no matching: 0 with a contradiction, 1 when empty, -1 when it must be matched.
__device__ inline int eval_trivial(ull clause, const int8_t* __restrict__ has_contra,
                                   const NLITS_T* __restrict__ clause_len) {
    if (has_contra[clause])
        return 0;
    if (clause_len[clause] == 0)
        return 1;
    return -1;
}

// True when bit packed sample `x` satisfies the clause's included bits `pos` and negated bits `neg`. Features set in
// `drop` are ignored, NULL drops nothing. One thread.
__device__ inline bool match_bits(const uint64_t* __restrict__ x, const uint64_t* __restrict__ pos,
                                  const uint64_t* __restrict__ neg, const uint64_t* __restrict__ drop) {
    for (int k = 0; k < N_BIN_FEAT_CHUNKS; k++)
        if (((pos[k] & ~x[k]) | (neg[k] & x[k])) & (drop ? ~drop[k] : ~0ULL))
            return false;
    return true;
}

// match_bits() with the chunks split across the lanes. All lanes must call it together, all get the result.
__device__ inline bool match_bits_warp(const warp_t& warp, const uint64_t* __restrict__ x, const uint64_t* __restrict__ pos,
                                       const uint64_t* __restrict__ neg, const uint64_t* __restrict__ drop) {
    const int lane = (int)warp.thread_rank();
    for (int base = 0; base < N_BIN_FEAT_CHUNKS; base += WARP_SIZE) {
        const int k = base + lane;
        uint64_t miss = 0;
        if (k < N_BIN_FEAT_CHUNKS)
            miss = ((pos[k] & ~x[k]) | (neg[k] & x[k])) & (drop ? ~drop[k] : ~0ULL);
        if (warp.any(miss != 0))
            return false;
    }
    return true;
}

// Warp parallel feature matching of a single patch, one bounded feature per lane. All lanes must call it together,
// all get the result: true when every feature is within its bounds. Dropped features are skipped.
__device__ inline bool match_features_warp(const warp_t& warp, const FBOUND_T* __restrict__ Xe,
                                           const FBOUND_T* __restrict__ feat_bounds,
                                           const NFEAT_T* __restrict__ feat_ids, int n_feats,
                                           const uint8_t* __restrict__ lit_drop_mask,
                                           const NLITS_T* __restrict__ literal_offsets) {
    const int lane = (int)warp.thread_rank();
    bool ok = true;
    for (int base = 0; base < n_feats; base += WARP_SIZE) {
        int i = base + lane;
        if (i < n_feats) {
            int fid = (int)feat_ids[i];
            if (!feat_dropped(fid, lit_drop_mask, literal_offsets) &&
                !feat_in_bounds(get_feature_value(Xe, 0, 0, fid), feat_bounds, i))
                ok = false;
        }
        if (warp.any(!ok))
            return false;
    }
    return true;
}

// Warp parallel patch matching, one patch per lane, for window patches [base, base + WARP_SIZE) of the clause's
// position bounds `pos`, in row order. Returns the warp ballot: bit i is 1 when patch base + i matched. All lanes must
// call it together.
__device__ inline uint match_patches_warp(const warp_t& warp, const FBOUND_T* __restrict__ Xe,
                                          const uint64_t* __restrict__ xe_bits, const PBOUND_T* __restrict__ pos,
                                          const FBOUND_T* __restrict__ feat_bounds, const NFEAT_T* __restrict__ feat_ids,
                                          int n_feats, const uint64_t* __restrict__ pos_bits,
                                          const uint64_t* __restrict__ neg_bits, int base,
                                          const uint64_t* __restrict__ drop_bits,
                                          const uint8_t* __restrict__ lit_drop_mask,
                                          const NLITS_T* __restrict__ literal_offsets) {
    const int n_x = pos[3] - pos[2] + 1;
    const int n_window = (pos[1] - pos[0] + 1) * n_x;
    const int i = base + (int)warp.thread_rank();
    bool match = false;
    if (i < n_window) {
        const int py = pos[0] + i / n_x;
        const int px = pos[2] + i % n_x;
        if (ALL_BINARY_FEATS)
            match = match_bits(&xe_bits[(ull)(py * N_PATCHES_X + px) * N_BIN_FEAT_CHUNKS], pos_bits, neg_bits, drop_bits);
        else
            match = match_patch(Xe, py, px, feat_ids, feat_bounds, n_feats, lit_drop_mask, literal_offsets);
    }
    return warp.ballot(match);
}

// Bit pack N samples into x_bits, (N, N_PATCHES, N_BIN_FEAT_CHUNKS). One warp per 64 bit chunk, two ballots of 32
// features each. All binary features only.
extern "C" __global__ void bit_pack_X(const FBOUND_T* __restrict__ X, const int N, uint64_t* __restrict__ x_bits) {
    auto [warp, lane, warp_id, total_warps] = warp_grid();

    WARP_STRIDE_LOOP(idx, (ull)N * N_PATCHES * N_BIN_FEAT_CHUNKS) {
        const ull e = idx / ((ull)N_PATCHES * N_BIN_FEAT_CHUNKS);
        const int patch = (int)((idx / N_BIN_FEAT_CHUNKS) % N_PATCHES);
        const int k = (int)(idx % N_BIN_FEAT_CHUNKS);
        const int py = patch / N_PATCHES_X;
        const int px = patch % N_PATCHES_X;
        const FBOUND_T* Xe = &X[sample_offset(e)];

        const int f0 = k * BIN_FEAT_CHUNK_SZ + lane;
        const int f1 = f0 + WARP_SIZE;
        const uint lo = warp.ballot(f0 < N_RAW_PATCH_FEATS && get_feature_value(Xe, py, px, f0) != 0);
        const uint hi = warp.ballot(f1 < N_RAW_PATCH_FEATS && get_feature_value(Xe, py, px, f1) != 0);
        if (lane == 0)
            x_bits[idx] = ((uint64_t)hi << 32) | lo;
    }
}

/*
 * Output of every clause on every patch, for N samples.
 *
 * One thread per (sample, clause, patch).
 *
 * Arguments:
 *   X                       features of the batch
 *   x_bits                  (N, N_PATCHES, N_BIN_FEAT_CHUNKS) bit packed X, all binary features only
 *   N                       number of samples in the batch
 *   clause_position_bounds  per clause [y_lo, y_hi, x_lo, x_hi] of allowed patches
 *   clause_feat_bounds      per clause [lo, hi] of each bounded feature
 *   clause_feat_ids         per clause ids of its bounded features
 *   clause_n_feats          number of bounded features per clause
 *   clause_pos_bits         per clause included feature bits, all binary features only
 *   clause_neg_bits         per clause included negated feature bits, all binary features only
 *   has_contra              1 for clauses with a contradiction
 *   clause_len              number of included literals per clause
 *   patch_output            output, (N, TOTAL_CLAUSES, N_PATCHES) clause outputs per patch
 */
extern "C" __global__ void
eval_patchwise(const FBOUND_T* __restrict__ X, const uint64_t* __restrict__ x_bits, const int N,
               const PBOUND_T* __restrict__ clause_position_bounds, const FBOUND_T* __restrict__ clause_feat_bounds,
               const NFEAT_T* __restrict__ clause_feat_ids, const NFEAT_T* __restrict__ clause_n_feats,
               const uint64_t* __restrict__ clause_pos_bits, const uint64_t* __restrict__ clause_neg_bits,
               const int8_t* __restrict__ has_contra, const NLITS_T* __restrict__ clause_len,
               int8_t* __restrict__ patch_output) {
    GRID_STRIDE_LOOP(idx, (ull)N * TOTAL_CLAUSES * N_PATCHES) {
        ull e = idx / ((ull)TOTAL_CLAUSES * N_PATCHES);
        ull clause_patch = idx % ((ull)TOTAL_CLAUSES * N_PATCHES);
        ull clause = clause_patch / (ull)N_PATCHES;
        int patch = clause_patch % N_PATCHES;

        int8_t* output = &patch_output[patch_output_offset(e, clause, patch)];

        // Trivial checks
        int trivial = eval_trivial(clause, has_contra, clause_len);
        if (trivial >= 0) {
            *output = (int8_t)trivial;
            continue;
        }

        int py = patch / N_PATCHES_X;
        int px = patch % N_PATCHES_X;

        if (N_PATCHES > 1) {
            const PBOUND_T* pos = &clause_position_bounds[pos_bounds_offset(clause, 0)];
            // Outside the clause's position bounds, no match.
            if (py < pos[0] || py > pos[1] || px < pos[2] || px > pos[3]) {
                *output = 0;
                continue;
            }
        }

        const FBOUND_T* Xe = &X[sample_offset(e)];
        const FBOUND_T* cfb = ALL_BINARY_FEATS ? NULL : &clause_feat_bounds[feat_bounds_offset(clause, 0, 0)];
        const NFEAT_T* bounded_fids = ALL_BINARY_FEATS ? NULL : &clause_feat_ids[feat_ids_offset(clause, 0)];
        int n_bounded_fids = ALL_BINARY_FEATS ? 0 : (int)clause_n_feats[clause];

        // match a patch
        if (ALL_BINARY_FEATS)
            *output = match_bits(&x_bits[(e * N_PATCHES + patch) * N_BIN_FEAT_CHUNKS], &clause_pos_bits[clause * N_BIN_FEAT_CHUNKS],
                                 &clause_neg_bits[clause * N_BIN_FEAT_CHUNKS], NULL);
        else
            *output = match_patch(Xe, py, px, bounded_fids, cfb, n_bounded_fids, NULL, NULL);
    }
}

/*
 * Clause outputs of N samples at inference, one warp per (sample, clause). With patches, the lanes check 32 patches
 * per step and stop at the first step with a match.
 *
 * Arguments:
 *   X                       features of the batch
 *   x_bits                  (N, N_PATCHES, N_BIN_FEAT_CHUNKS) bit packed X, all binary features only
 *   N                       number of samples in the batch
 *   clause_position_bounds  per clause [y_lo, y_hi, x_lo, x_hi] of allowed patches
 *   clause_feat_bounds      per clause [lo, hi] of each bounded feature
 *   clause_feat_ids         per clause ids of its bounded features
 *   clause_n_feats          number of bounded features per clause
 *   clause_pos_bits         per clause included feature bits, all binary features only
 *   clause_neg_bits         per clause included negated feature bits, all binary features only
 *   has_contra              1 for clauses with a contradiction
 *   clause_len              number of included literals per clause
 *   clause_outputs          output, (N, TOTAL_CLAUSES) clause outputs
 */
extern "C" __global__ void eval_infer(const FBOUND_T* __restrict__ X, const uint64_t* __restrict__ x_bits, const int N,
                                      const PBOUND_T* __restrict__ clause_position_bounds,
                                      const FBOUND_T* __restrict__ clause_feat_bounds,
                                      const NFEAT_T* __restrict__ clause_feat_ids,
                                      const NFEAT_T* __restrict__ clause_n_feats,
                                      const uint64_t* __restrict__ clause_pos_bits,
                                      const uint64_t* __restrict__ clause_neg_bits, const int8_t* __restrict__ has_contra,
                                      const NLITS_T* __restrict__ clause_len, int8_t* __restrict__ clause_outputs) {
    auto [warp, lane, warp_id, total_warps] = warp_grid();

    WARP_STRIDE_LOOP(idx, (ull)N * TOTAL_CLAUSES) {
        ull e = idx / (ull)TOTAL_CLAUSES;
        ull clause = idx % (ull)TOTAL_CLAUSES;

        // Trivial checks
        int out = eval_trivial(clause, has_contra, clause_len);
        if (out < 0) {
            const FBOUND_T* Xe = &X[sample_offset(e)];
            const FBOUND_T* feat_bounds = ALL_BINARY_FEATS ? NULL : &clause_feat_bounds[feat_bounds_offset(clause, 0, 0)];
            const NFEAT_T* feat_ids = ALL_BINARY_FEATS ? NULL : &clause_feat_ids[feat_ids_offset(clause, 0)];
            const int n_feats = ALL_BINARY_FEATS ? 0 : (int)clause_n_feats[clause];
            const uint64_t* xe_bits = ALL_BINARY_FEATS ? &x_bits[e * N_PATCHES * N_BIN_FEAT_CHUNKS] : NULL;
            const uint64_t* pos_bits = ALL_BINARY_FEATS ? &clause_pos_bits[clause * N_BIN_FEAT_CHUNKS] : NULL;
            const uint64_t* neg_bits = ALL_BINARY_FEATS ? &clause_neg_bits[clause * N_BIN_FEAT_CHUNKS] : NULL;

            if (N_PATCHES > 1) {
                // Conv
                const PBOUND_T* pos = &clause_position_bounds[pos_bounds_offset(clause, 0)];
                const int n_possible_patches = (pos[1] - pos[0] + 1) * (pos[3] - pos[2] + 1);
                out = 0;
                for (int base = 0; base < n_possible_patches && !out; base += WARP_SIZE) {
                    int warp_out = match_patches_warp(warp, Xe, xe_bits, pos, feat_bounds, feat_ids, n_feats, pos_bits,
                                                      neg_bits, base, NULL, NULL, NULL);
                    out = warp_out != 0; // out = 1 if any bit of warp_out is set.
                }
            } else {
                // Non conv
                if (ALL_BINARY_FEATS)
                    out = match_bits_warp(warp, xe_bits, pos_bits, neg_bits, NULL);
                else
                    out = match_features_warp(warp, Xe, feat_bounds, feat_ids, n_feats, NULL, NULL);
            }
        }

        if (lane == 0)
            clause_outputs[idx] = (int8_t)out;
    }
}

/*
 * Clause outputs of the current sample during fit, one warp per clause. Use reservoir sampling to select one matching
 * patch: each step of 32 patches replaces the pick with probability n_matches / count, then lane 0 picks one of the
 * step's matches uniformly.
 *
 * Dropped clauses, and clauses of inactive classes when not coalesced, output 0. With patches, an empty clause fires
 * on a random patch.
 *
 * Arguments:
 *   rng_keys                RNG key of each sample, entry `e` is used
 *   X                       features of the batch
 *   e                       index of the current sample
 *   clause_drop_mask        1 for clauses dropped this epoch
 *   class_active            1 for classes that get feedback on this sample
 *   lit_drop_mask           1 for literals that get no feedback
 *   feat_drop_bits          bit set for skipped features, all binary features only
 *   literal_offsets         first literal of each patch feature
 *   x_bits                  (N_PATCHES, N_BIN_FEAT_CHUNKS) bit packed current sample, all binary features only
 *   clause_position_bounds  per clause [y_lo, y_hi, x_lo, x_hi] of allowed patches
 *   clause_feat_bounds      per clause [lo, hi] of each bounded feature
 *   clause_feat_ids         per clause ids of its bounded features
 *   clause_n_feats          number of bounded features per clause
 *   clause_pos_bits         per clause included feature bits, all binary features only
 *   clause_neg_bits         per clause included negated feature bits, all binary features only
 *   has_contra              1 for clauses with a contradiction
 *   clause_len              number of included literals per clause
 *   clause_output           output, clause outputs
 *   selected_patch_ids      output, picked patch per firing clause (patches only)
 *   patch_weights           output, per clause and patch pick counts when TRACK_PATCH_WEIGHTS
 */
extern "C" __global__ void
eval_fit(const ull* __restrict__ rng_keys, const FBOUND_T* __restrict__ X, const int e, const int8_t* __restrict__ clause_drop_mask,
         const uint8_t* __restrict__ class_active, const uint8_t* __restrict__ lit_drop_mask,
         const uint64_t* __restrict__ feat_drop_bits, const NLITS_T* __restrict__ literal_offsets,
         const uint64_t* __restrict__ x_bits, const PBOUND_T* __restrict__ clause_position_bounds,
         const FBOUND_T* __restrict__ clause_feat_bounds, const NFEAT_T* __restrict__ clause_feat_ids,
         const NFEAT_T* __restrict__ clause_n_feats, const uint64_t* __restrict__ clause_pos_bits,
         const uint64_t* __restrict__ clause_neg_bits, const int8_t* __restrict__ has_contra,
         const NLITS_T* __restrict__ clause_len, int8_t* __restrict__ clause_output,
         NPATCHES_T* __restrict__ selected_patch_ids, int* __restrict__ patch_weights) {
    const ull seed = rng_keys[e];
    const FBOUND_T* Xe = &X[sample_offset(e)];
    auto [warp, lane, warp_id, total_warps] = warp_grid();

    WARP_STRIDE_LOOP(clause, (ull)TOTAL_CLAUSES) {
        // trivial checks
        bool skip = clause_drop_mask[clause] == 1 || (!COALESCED && !class_active[clause / CLAUSES_PER_CLASS]);
        int out = skip ? 0 : eval_trivial(clause, has_contra, clause_len);
        int selected_id = -1;

        const FBOUND_T* feat_bounds = ALL_BINARY_FEATS ? NULL : &clause_feat_bounds[feat_bounds_offset(clause, 0, 0)];
        const NFEAT_T* feat_ids = ALL_BINARY_FEATS ? NULL : &clause_feat_ids[feat_ids_offset(clause, 0)];
        const int n_feats = ALL_BINARY_FEATS ? 0 : (int)clause_n_feats[clause];
        const uint64_t* pos_bits = ALL_BINARY_FEATS ? &clause_pos_bits[clause * N_BIN_FEAT_CHUNKS] : NULL;
        const uint64_t* neg_bits = ALL_BINARY_FEATS ? &clause_neg_bits[clause * N_BIN_FEAT_CHUNKS] : NULL;

        if (N_PATCHES > 1) {
            ull rng_k = rng_hash(seed, clause, 0xDEADBEEFULL);
            uint rng_counter = 0;

            if (out == 1) {
                // Empty clause: any patch.
                selected_id = (int)rand_int(rng_k, &rng_counter, N_PATCHES);
            } else if (out < 0) {
                const PBOUND_T* pos = &clause_position_bounds[pos_bounds_offset(clause, 0)];
                const int n_x = pos[3] - pos[2] + 1;
                const int n_window = (pos[1] - pos[0] + 1) * n_x;

                // Reservoir sampling, lane 0 keeps the pick.
                int count = 0;
                for (int base = 0; base < n_window; base += WARP_SIZE) {
                    uint ballot = match_patches_warp(warp, Xe, x_bits, pos, feat_bounds, feat_ids, n_feats, pos_bits,
                                                     neg_bits, base, feat_drop_bits, lit_drop_mask, literal_offsets);
                    int n_matches = __popc(ballot);
                    count += n_matches;
                    if (lane == 0 && n_matches > 0 && (int)rand_int(rng_k, &rng_counter, (uint)count) < n_matches) {
                        // k-th set bit of the ballot.
                        int k = (int)rand_int(rng_k, &rng_counter, (uint)n_matches);
                        uint bits = ballot;
                        for (int j = 0; j < k; j++)
                            bits &= bits - 1;
                        int i = base + (__ffs(bits) - 1);
                        selected_id = (pos[0] + i / n_x) * N_PATCHES_X + pos[2] + i % n_x;
                    }
                }
                out = (selected_id >= 0); // valid on lane 0 only
            }
        } else {
            if (out < 0) {
                if (ALL_BINARY_FEATS)
                    out = match_bits_warp(warp, x_bits, pos_bits, neg_bits, feat_drop_bits);
                else
                    out = match_features_warp(warp, Xe, feat_bounds, feat_ids, n_feats, lit_drop_mask, literal_offsets);
            }
        }

        if (lane == 0) {
            clause_output[clause] = (int8_t)out;
            if (N_PATCHES > 1 && out == 1) {
                selected_patch_ids[clause] = (NPATCHES_T)selected_id;
                if (TRACK_PATCH_WEIGHTS)
                    patch_weights[patch_weights_offset(clause, selected_id)]++;
            }
        }
    }
}

/*
 * Class sums over chunks of clauses: chunk_sums[e, class, chunk] = weighted sum of firing clauses in the chunk.
 * One warp per (sample, block of WARP_SIZE classes, chunk), one class per lane, so the lanes read one contiguous
 * row of clause weights per clause.
 *
 * Arguments:
 *   clause_outputs  (N, TOTAL_CLAUSES) clause outputs
 *   clause_weights  clause weights per class
 *   class_active    1 for classes to sum, others get 0
 *   N               number of samples
 *   chunks          number of chunks per class
 *   chunk_sums      output, (N, CLASSES, chunks)
 */
extern "C" __global__ void vote_over_clause_chunks(const int8_t* __restrict__ clause_outputs,
                                                   const float* __restrict__ clause_weights,
                                                   const uint8_t* __restrict__ class_active, const int N,
                                                   const int chunks, float* __restrict__ chunk_sums) {
    auto [warp, lane, warp_id, total_warps] = warp_grid();
    const int chunk_len = (CLAUSES_PER_CLASS + chunks - 1) / chunks;
    const ull class_blocks = ((ull)CLASSES + WARP_SIZE - 1) / WARP_SIZE;

    WARP_STRIDE_LOOP(w, (ull)N * class_blocks * chunks) {
        ull e = w / (class_blocks * chunks);
        ull class_id = ((w / chunks) % class_blocks) * WARP_SIZE + lane;
        ull chunk = w % chunks;
        int clause_start = (int)chunk * chunk_len;
        int clause_end = min(clause_start + chunk_len, (int)CLAUSES_PER_CLASS);
        if (class_id >= (ull)CLASSES)
            continue;

        const ull first_clause = COALESCED ? 0 : class_id * (ull)CLAUSES_PER_CLASS; // first global clause of the class
        const int8_t* outputs = &clause_outputs[clause_output_offset(e, first_clause)];

        float s = 0.0f;
        if (class_active[class_id])
            for (int clause_id = clause_start; clause_id < clause_end; clause_id++)
                if (outputs[clause_id])
                    s += clause_weights[weight_offset(class_id, first_clause + clause_id)];
        chunk_sums[chunk_sums_offset(e, class_id, chunk, chunks)] = s;
    }
}

/*
 * Class sums from the chunk sums, added in chunk order so the result is deterministic.
 *
 * Arguments:
 *   chunk_sums  (N, CLASSES, chunks), from vote_over_clause_chunks
 *   N           number of samples
 *   chunks      number of chunks per class
 *   class_sums  output, (N, CLASSES)
 */
extern "C" __global__ void vote_combine_chunks(const float* __restrict__ chunk_sums, const int N, const int chunks,
                                               float* __restrict__ class_sums) {
    GRID_STRIDE_LOOP(idx, (ull)N * CLASSES) {
        ull e = idx / CLASSES, class_id = idx % CLASSES;
        float s = 0.0f;
        for (int chunk = 0; chunk < chunks; chunk++)
            s += chunk_sums[chunk_sums_offset(e, class_id, chunk, chunks)];
        class_sums[idx] = s;
    }
}

/*
 * Mismatch count of every clause on N samples, for vote and loss sensitivity. One thread per (sample, clause).
 * Single patch only.
 *
 * Arguments:
 *   X                         features of the batch
 *   x_bits                    (N, N_BIN_FEAT_CHUNKS) bit packed X, all binary features only
 *   N                         number of samples in the batch
 *   limit                     stop counting at this many mismatches
 *   clause_feat_bounds        per clause [lo, hi] of each bounded feature
 *   clause_feat_ids           per clause ids of its bounded features
 *   clause_n_feats            number of bounded features per clause
 *   clause_pos_bits           per clause included feature bits, all binary features only
 *   clause_neg_bits           per clause included negated feature bits, all binary features only
 *   has_contra                1 for clauses with a contradiction, which get `limit`
 *   n_misses_per_clause       output, (N, TOTAL_CLAUSES) mismatch counts, capped at limit
 *   first_miss_id_per_clause  output, (N, TOTAL_CLAUSES) first mismatching feature, or -1
 */
extern "C" __global__ void clause_mismatches(const FBOUND_T* __restrict__ X, const uint64_t* __restrict__ x_bits,
                                             const int N, const int limit,
                                             const FBOUND_T* __restrict__ clause_feat_bounds,
                                             const NFEAT_T* __restrict__ clause_feat_ids,
                                             const NFEAT_T* __restrict__ clause_n_feats,
                                             const uint64_t* __restrict__ clause_pos_bits,
                                             const uint64_t* __restrict__ clause_neg_bits,
                                             const int8_t* __restrict__ has_contra,
                                             NFEAT_T* __restrict__ n_misses_per_clause,
                                             int32_t* __restrict__ first_miss_id_per_clause) {
    GRID_STRIDE_LOOP(idx, (ull)N * TOTAL_CLAUSES) {
        const ull e = idx / (ull)TOTAL_CLAUSES;
        const ull clause = idx % (ull)TOTAL_CLAUSES;

        int n_misses = limit;
        int first_miss_id = -1;

        if (!has_contra[clause]) {
            if (ALL_BINARY_FEATS) {
                const uint64_t* xe_bits = &x_bits[e * N_BIN_FEAT_CHUNKS];
                const uint64_t* pos_bits = &clause_pos_bits[clause * N_BIN_FEAT_CHUNKS];
                const uint64_t* neg_bits = &clause_neg_bits[clause * N_BIN_FEAT_CHUNKS];

                n_misses = count_mismatches_bits(xe_bits, pos_bits, neg_bits, limit, &first_miss_id);
            } else {
                const FBOUND_T* Xe = &X[sample_offset(e)];
                const NFEAT_T* feat_ids = &clause_feat_ids[feat_ids_offset(clause, 0)];
                const FBOUND_T* feat_bounds = &clause_feat_bounds[feat_bounds_offset(clause, 0, 0)];
                const int n_feats = (int)clause_n_feats[clause];

                n_misses = count_mismatches_features(Xe, feat_ids, feat_bounds, n_feats, limit, &first_miss_id);
            }
        }

        n_misses_per_clause[idx] = (NFEAT_T)n_misses;
        first_miss_id_per_clause[idx] = first_miss_id;
    }
}
