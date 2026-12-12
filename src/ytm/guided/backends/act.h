#ifdef IS_NEOVIM_CLANGD_ENV
#include "../../_core/backends/common.h"
#include "../../_core/backends/cpu.h"
#endif

#define NORM ((float)CLAUSES_PER_CLASS / (NEGATIVE_CLAUSES ? 2.0f : 1.0f))

INLINE_FN float softplusf(float x) { return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x))); }

INLINE_FN float flipped_z(int c, ull clause, int ck, const float* RESTRICT votes, const float* RESTRICT clause_weights) {
    if (!COALESCED && (ull)c != clause / (ull)CLAUSES_PER_CLASS)
        return votes[c] / NORM;

    float w = clause_weights[weight_offset((ull)c, clause)];
    return (votes[c] - (ck ? w : -w)) / NORM;
}
