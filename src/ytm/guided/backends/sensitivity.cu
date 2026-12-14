#ifdef IS_NEOVIM_CLANGD_ENV
#include "../../_core/backends/cuda.h"
#include "sensitivity.h"
#endif

extern "C" __global__ void base_losses(const float* __restrict__ votes, const float* __restrict__ ys, const int N,
                                         float* __restrict__ workspace, float* __restrict__ losses) {
    auto [warp, lane, warp_id, total_warps] = warp_grid();
    float* y_hat = &workspace[(warp_id * 2 + 1) * CLASSES];

    WARP_STRIDE_LOOP(e, N) {
        const float loss = sample_loss(&votes[e * CLASSES], &ys[e * CLASSES], y_hat);

        if (lane == 0)
            losses[e] = loss;
    }
}

extern "C" __global__ void loss_sensitivity(const FBOUND_T* __restrict__ X, const float* __restrict__ ys,
                                            const float* __restrict__ votes, const NFEAT_T* __restrict__ n_misses,
                                            const int32_t* __restrict__ first_miss_id,
                                            const uint32_t* __restrict__ feat_clause_ids,
                                            const uint64_t* __restrict__ feat_clause_offsets,
                                            const float* __restrict__ clause_weights,
                                            const FBOUND_T* __restrict__ therm_bits,
                                            const FBOUND_T* __restrict__ clause_feat_bounds,
                                            const NFEAT_T* __restrict__ clause_feat_ids,
                                            const NFEAT_T* __restrict__ clause_n_feats,
                                            const uint64_t* __restrict__ clause_pos_bits,
                                            const float* __restrict__ base_loss, const int N, const int n_values,
                                            float* __restrict__ workspace, float* __restrict__ out) {
    auto [warp, lane, warp_id, total_warps] = warp_grid();
    float* new_votes = &workspace[warp_id * 2 * CLASSES];
    float* y_hat = new_votes + CLASSES;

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

    WARP_STRIDE_LOOP(item, (ull)N * N_RAW_PATCH_FEATS) {
        const ull e = item / N_RAW_PATCH_FEATS;
        const int fid = (int)(item % N_RAW_PATCH_FEATS);

        feat_loss_deltas(&in, e, fid, n_values, base_loss[e], new_votes, y_hat, &out[item * n_values]);
    }
}
