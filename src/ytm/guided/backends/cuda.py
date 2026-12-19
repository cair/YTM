import cupy as cp
import numpy as np

from ..._core.backends.cuda import CUDADevice as CoreCUDADevice
from ..config import TMConfig
from .base import GuidedDevice
from .buffers import GuidedFitBuffers


class CUDADevice(GuidedDevice[cp.ndarray], CoreCUDADevice[GuidedFitBuffers, TMConfig]):
    def _fit_decide_fb(self, e: int) -> None:
        """Compute loss and delta-L for the sample, then select clause feedback."""
        buf = self.buf
        cfg = self.config
        buf.t1b_n.data.memset_async(0, buf.t1b_n.nbytes)
        buf.t1a_t2_n.data.memset_async(0, buf.t1a_t2_n.nbytes)

        self.cu.act_loss_grad(self._warp_size, (buf.votes, buf.Y[e], buf.y_hat, buf.loss_sums, buf.loss_sums_per_class, buf.grad, buf.loss))
        self.cu.compute_delta_l(
            cfg._total_clauses * self._warp_size,
            (
                buf.votes,
                buf.Y[e],
                buf.y_hat,
                buf.loss_sums,
                buf.loss_sums_per_class,
                buf.loss,
                buf.grad,
                self.clause_weights,
                buf.clause_output,
                buf.delta_l,
            ),
        )

        self.cu.decide_feedback_delta_l(
            cfg._total_clauses,
            (
                buf.rng_keys,
                np.int32(e),
                buf.delta_l,
                self.packed_clauses.clause_len,
                buf.clause_output,
                buf.clause_drop_mask,
                np.float32(buf.lambda_),
                buf.t1b_n,
                buf.t1b_cid,
                buf.t1b_cnt,
                buf.t1a_t2_n,
                buf.t1a_t2_cid,
                buf.t1a_cnt,
                buf.t2_cnt,
            ),
        )

    def _fit_update_weights(self) -> None:
        buf = self.buf
        self.cu.update_weights(
            self.config._total_clauses * self._warp_size,
            (buf.grad, np.float32(buf.lr), buf.clause_output, buf.clause_drop_mask, self.clause_weights),
        )

    def _infer_batch(self, Xb: cp.ndarray, bs: int) -> tuple[cp.ndarray, cp.ndarray]:
        """Return normalized votes and activated outputs for the batch."""
        votes = self._votes_batch(Xb, bs)
        y_prob = cp.empty_like(votes)
        self.cu.votes_activation_batch(bs * self._warp_size, (votes, np.int32(bs), y_prob))

        return votes / np.float32(self.config._norm), y_prob

    def _loss_sensitivity_batch(
        self,
        Xb: cp.ndarray,
        Yb: cp.ndarray,
        votes: cp.ndarray,
        n_misses: cp.ndarray,
        first_miss_id: cp.ndarray,
        feat_clause_ids: cp.ndarray,
        feat_clause_offsets: cp.ndarray,
        feat_clause_ranges: cp.ndarray,
        bs: int,
        out: cp.ndarray,
    ) -> None:
        cfg = self.config
        n_feats = cfg._n_raw_patch_feats

        kernels = (self.cu.base_losses, self.cu.loss_sensitivity)
        n_warps = max(kernel.max_grid_size for kernel in kernels) * self._block_size // self._warp_size
        workspace = cp.empty(n_warps * 2 * cfg.n_classes, dtype=np.float32)

        # Compute each sample's base loss once and reuse it for every feature value.
        base_loss = cp.empty(bs, dtype=np.float32)
        self.cu.base_losses(bs * self._warp_size, (votes, Yb, np.int32(bs), workspace, base_loss))

        self.cu.loss_sensitivity(
            bs * n_feats * self._warp_size,
            (
                Xb,
                Yb,
                votes,
                n_misses,
                first_miss_id,
                feat_clause_ids,
                feat_clause_offsets,
                feat_clause_ranges,
                self.clause_weights,
                self.therm_bits,
                base_loss,
                np.int32(bs),
                np.int32(out.shape[2]),
                workspace,
                out,
            ),
        )
