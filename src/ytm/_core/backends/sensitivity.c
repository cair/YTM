#ifdef IS_NEOVIM_CLANGD_ENV
#include "sensitivity.h"
#endif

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
