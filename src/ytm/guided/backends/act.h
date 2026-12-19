#ifdef IS_NEOVIM_CLANGD_ENV
#include "../../_core/backends/common.h"
#include "../../_core/backends/cpu.h"
#define NORM 1.0f
#endif

/*
 * Compute softplus(x) = log(1 + exp(x)) without overflow.
 *
 * The equivalent form max(x, 0) + log1p(exp(-abs(x))) keeps the exponential
 * bounded for both large positive and large negative inputs.
 */
INLINE_FN float softplusf(float x) { return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x))); }

/*
 * Return normalized class votes after flipping one clause output.
 *
 * Arguments:
 *   c               Class index whose normalized votes are returned.
 *   clause          Global clause id being flipped.
 *   ck              Current clause output: 1 for on, 0 for off.
 *   votes          Current unnormalized class votes, shape (CLASSES).
 *   clause_weights Signed clause weights, indexed by weight_offset().
 */
INLINE_FN float flipped_z(int c, ull clause, int ck, const float* RESTRICT votes, const float* RESTRICT clause_weights) {
    if (!COALESCED && (ull)c != clause / (ull)CLAUSES_PER_CLASS)
        return votes[c] / NORM;

    float w = clause_weights[weight_offset((ull)c, clause)];
    return (votes[c] - (ck ? w : -w)) / NORM;
}
