#ifdef IS_NEOVIM_CLANGD_ENV
#include "sensitivity.h"
#endif

#include <stdlib.h>

void loss_sensitivity(const FBOUND_T* restrict X, const float* restrict ys, const float* restrict votes,
                      const NFEAT_T* restrict n_misses, const int32_t* restrict first_miss_id,
                      const uint32_t* restrict feat_clause_ids, const uint64_t* restrict feat_clause_offsets,
                      const float* restrict clause_weights, const FBOUND_T* restrict therm_bits,
                      const FBOUND_T* restrict clause_feat_bounds, const NFEAT_T* restrict clause_feat_ids,
                      const NFEAT_T* restrict clause_n_feats, const uint64_t* restrict clause_pos_bits, const int N,
                      const int n_values, float* restrict out) {
    const SensitivityInputs in = {X,
                                  ys,
                                  votes,
                                  n_misses,
                                  first_miss_id,
                                  feat_clause_ids,
                                  feat_clause_offsets,
                                  clause_weights,
                                  therm_bits,
                                  clause_feat_bounds,
                                  clause_feat_ids,
                                  clause_n_feats,
                                  clause_pos_bits};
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

            feat_loss_deltas(&in, e, fid, n_values, base_loss[e], new_votes, y_hat, &out[item * n_values]);
        }

        free(new_votes);
    }

    free(base_loss);
}
