#ifdef IS_NEOVIM_CLANGD_ENV
#include "sensitivity.h"
#endif

#include <stdlib.h>

/*
 * Compute loss changes for every sample, raw feature, and candidate value.
 *
 * Each sample's base loss is computed once and reused for every feature. For a
 * candidate value, the output is L(candidate) - L(base). The current feature
 * value has zero delta. Only valid values for each feature are written and other
 * entries are left unchanged, normally NaN as initialized by the caller.
 *
 * Base losses use static OpenMP scheduling. Sample/feature tasks use dynamic
 * scheduling because their clause counts and candidate counts vary. Scratch
 * buffers are allocated once per worker and freed before returning.
 *
 * Arguments:
 *   X                    Encoded inputs, indexed with sample_offset().
 *   ys                   Targets, shape (N, CLASSES).
 *   votes                Current class votes, shape (N, CLASSES).
 *   n_misses             Clause mismatch counts for each sample.
 *   first_miss_id        First mismatching feature id for each clause, or -1.
 *   feat_clause_ids      Clause ids grouped by feature.
 *   feat_clause_offsets  Start and end offsets of each feature's clause group.
 *   feat_clause_ranges   Feature-value bounds [lo, hi] for each clause entry.
 *   clause_weights       Signed clause weights, indexed by weight_offset().
 *   therm_bits           Number of thermometer bits for each raw feature.
 *   N                    Number of samples.
 *   n_values             Maximum number of candidate values for any feature.
 *   out                  Output deltas, shape (N, N_RAW_PATCH_FEATS, n_values).
 */
void loss_sensitivity(const FBOUND_T* restrict X, const float* restrict ys, const float* restrict votes,
                      const NFEAT_T* restrict n_misses, const int32_t* restrict first_miss_id,
                      const uint32_t* restrict feat_clause_ids, const uint64_t* restrict feat_clause_offsets,
                      const FBOUND_T* restrict feat_clause_ranges, const float* restrict clause_weights,
                      const FBOUND_T* restrict therm_bits, const int N, const int n_values, float* restrict out) {
    float* base_loss = malloc((size_t)N * sizeof(float));

#pragma omp parallel num_threads(ytm_n_threads)
    {
        float* new_votes = malloc(2 * (size_t)CLASSES * sizeof(float));
        float* y_hat = new_votes + CLASSES;

#pragma omp for schedule(static)
        for (int e = 0; e < N; e++)
            base_loss[e] = sample_loss(&votes[(ull)e * CLASSES], &ys[(ull)e * CLASSES], y_hat);

#pragma omp for schedule(dynamic)
        for (ull item = 0; item < (ull)N * N_RAW_PATCH_FEATS; item++) {
            const ull e = item / N_RAW_PATCH_FEATS;
            const int fid = (int)(item % N_RAW_PATCH_FEATS);
            const ull clauses = e * TOTAL_CLAUSES;

            feat_loss_deltas(fid, (int)X[sample_offset(e) + fid], (int)therm_bits[fid] + 1, &votes[e * CLASSES],
                             &ys[e * CLASSES], base_loss[e], &n_misses[clauses], &first_miss_id[clauses],
                             feat_clause_ids, feat_clause_offsets, feat_clause_ranges, clause_weights, new_votes,
                             y_hat, &out[item * n_values]);
        }

        free(new_votes);
    }

    free(base_loss);
}
