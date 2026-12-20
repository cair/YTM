#ifdef IS_NEOVIM_CLANGD_ENV
#include "cuda.h"
#include "sensitivity.h"
#endif

// Vote changes of N samples, one warp per (sample, feature), the lanes splitting the classes. Arguments and result as
// vote_sensitivity() in sensitivity.c.
extern "C" __global__ void vote_sensitivity(const NFEAT_T* __restrict__ n_misses,
                                            const int32_t* __restrict__ first_miss_id,
                                            const uint32_t* __restrict__ feat_clause_ids,
                                            const uint64_t* __restrict__ feat_clause_offsets,
                                            const FBOUND_T* __restrict__ feat_clause_ranges,
                                            const float* __restrict__ clause_weights,
                                            const FBOUND_T* __restrict__ therm_bits, const int N, const int n_values,
                                            float* __restrict__ out) {
    auto [warp, lane, warp_id, total_warps] = warp_grid();

    WARP_STRIDE_LOOP(item, (ull)N * N_RAW_PATCH_FEATS) {
        const ull e = item / N_RAW_PATCH_FEATS;
        const int fid = (int)(item % N_RAW_PATCH_FEATS);
        const ull clauses = e * TOTAL_CLAUSES;

        feat_vote_deltas(fid, (int)therm_bits[fid] + 1, &n_misses[clauses], &first_miss_id[clauses], feat_clause_ids,
                         feat_clause_offsets, feat_clause_ranges, clause_weights, &out[item * n_values * CLASSES]);
    }
}
