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
                                            const FBOUND_T* __restrict__ feat_clause_ranges,
                                            const float* __restrict__ clause_weights,
                                            const FBOUND_T* __restrict__ therm_bits,
                                            const float* __restrict__ base_loss, const int N, const int n_values,
                                            float* __restrict__ workspace, float* __restrict__ out) {
    auto [warp, lane, warp_id, total_warps] = warp_grid();
    float* new_votes = &workspace[warp_id * 2 * CLASSES];
    float* y_hat = new_votes + CLASSES;

    WARP_STRIDE_LOOP(item, (ull)N * N_RAW_PATCH_FEATS) {
        const ull e = item / N_RAW_PATCH_FEATS;
        const int fid = (int)(item % N_RAW_PATCH_FEATS);
        const ull clauses = e * TOTAL_CLAUSES;

        feat_loss_deltas(fid, (int)X[sample_offset(e) + fid], (int)therm_bits[fid] + 1, &votes[e * CLASSES],
                         &ys[e * CLASSES], base_loss[e], &n_misses[clauses], &first_miss_id[clauses], feat_clause_ids,
                         feat_clause_offsets, feat_clause_ranges, clause_weights, new_votes, y_hat,
                         &out[item * n_values]);
    }
}
