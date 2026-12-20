#ifdef IS_NEOVIM_CLANGD_ENV
#include "sensitivity.h"
#endif

/*
 * Vote changes of N samples when each feature is set to each of its values. Parallel over (sample, feature).
 * Only the values of each feature are written, the other entries are left as they are.
 *
 * Arguments:
 *   n_misses             (N, TOTAL_CLAUSES) mismatch counts, capped at 2
 *   first_miss_id        (N, TOTAL_CLAUSES) first mismatching feature, or -1
 *   feat_clause_ids      clause ids grouped by feature
 *   feat_clause_offsets  start and end of each feature's group
 *   feat_clause_ranges   [lo, hi] each clause allows on the feature, parallel to feat_clause_ids
 *   clause_weights       clause weights, indexed by weight_offset()
 *   therm_bits           thermometer bits of each feature
 *   N                    number of samples
 *   n_values             largest number of values of a feature
 *   out                  output, (N, N_RAW_PATCH_FEATS, n_values, CLASSES) vote changes
 */
void vote_sensitivity(const NFEAT_T* restrict n_misses, const int32_t* restrict first_miss_id,
                      const uint32_t* restrict feat_clause_ids, const uint64_t* restrict feat_clause_offsets,
                      const FBOUND_T* restrict feat_clause_ranges, const float* restrict clause_weights,
                      const FBOUND_T* restrict therm_bits, const int N, const int n_values, float* restrict out) {
#pragma omp parallel for schedule(dynamic) num_threads(ytm_n_threads)
    for (ull item = 0; item < (ull)N * N_RAW_PATCH_FEATS; item++) {
        const ull e = item / N_RAW_PATCH_FEATS;
        const int fid = (int)(item % N_RAW_PATCH_FEATS);
        const ull clauses = e * TOTAL_CLAUSES;

        feat_vote_deltas(fid, (int)therm_bits[fid] + 1, &n_misses[clauses], &first_miss_id[clauses], feat_clause_ids,
                         feat_clause_offsets, feat_clause_ranges, clause_weights, &out[item * n_values * CLASSES]);
    }
}
