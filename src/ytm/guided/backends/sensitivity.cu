#ifdef IS_NEOVIM_CLANGD_ENV
#include "../../_core/backends/cuda.h"
#include "sensitivity.h"
#endif

/*
 * Compute the base loss for each sample in the batch.
 *
 * One warp handles each sample. The second CLASSES-element buffer in each
 * warp's workspace holds activated outputs. Only lane 0 writes `losses`.
 *
 * Arguments:
 *   votes      Unnormalized class votes, shape (N, CLASSES).
 *   ys         Targets, shape (N, CLASSES).
 *   N          Number of samples.
 *   workspace  Per-warp scratch space for activation and reduction.
 *   losses     Output base losses, shape (N).
 */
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

/*
 * Compute loss changes for every sample, raw feature, and candidate value.
 *
 * Each sample's base loss is computed once and reused for every feature. For a
 * candidate value, the output is L(candidate) - L(base). The current feature
 * value has zero delta. Only valid values for each feature are written and other
 * entries are left unchanged, normally NaN as initialized by the caller.
 *
 * Each sample/feature task is handled by one warp. The workspace provides two
 * CLASSES-element scratch buffers per warp for new_votes and y_hat.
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
 *   base_loss            Precomputed base losses, shape (N).
 *   N                    Number of samples.
 *   n_values             Maximum number of candidate values for any feature.
 *   workspace            Per-warp scratch space for votes and activated outputs.
 *   out                  Output deltas, shape (N, N_RAW_PATCH_FEATS, n_values).
 */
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
