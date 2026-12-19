from ctypes import POINTER, c_float, c_int

import numpy as np

from ..._core.backends.cpu import CPUDevice as CoreCPUDevice
from ..._core.backends.cpu import float_p, int32_p, uint32_p, uint64_p
from ..config import TMConfig
from .base import GuidedDevice
from .buffers import GuidedFitBuffers


class CPUDevice(GuidedDevice[np.ndarray], CoreCPUDevice[GuidedFitBuffers, TMConfig]):
    def _fit_decide_fb(self, e: int) -> None:
        """Compute loss and delta-L for the sample, then select clause feedback."""
        buf = self.buf
        buf.t1b_n[0] = 0
        buf.t1a_t2_n[0] = 0
        p_Y_e = buf.Y[e].ctypes.data_as(float_p)

        self.lib.act_loss_grad(buf.p_votes, p_Y_e, buf.p_y_hat, buf.p_loss_sums, buf.p_loss_sums_per_class, buf.p_grad, buf.p_loss)
        self.lib.compute_delta_l(
            buf.p_votes,
            p_Y_e,
            buf.p_y_hat,
            buf.p_loss_sums,
            buf.p_loss_sums_per_class,
            buf.p_loss,
            buf.p_grad,
            self.p_clause_weights,
            buf.p_clause_output,
            buf.p_delta_l,
        )

        self.lib.decide_feedback_delta_l(
            buf.p_rng_keys,
            c_int(e),
            buf.p_delta_l,
            self.packed_clauses.p_clause_len,
            buf.p_clause_output,
            buf.p_clause_drop_mask,
            c_float(buf.lambda_),
            buf.p_t1b_n,
            buf.p_t1b_cid,
            buf.p_t1b_cnt,
            buf.p_t1a_t2_n,
            buf.p_t1a_t2_cid,
            buf.p_t1a_cnt,
            buf.p_t2_cnt,
        )

    def _fit_update_weights(self) -> None:
        buf = self.buf
        self.lib.update_weights(buf.p_grad, c_float(buf.lr), buf.p_clause_output, buf.p_clause_drop_mask, self.p_clause_weights)

    def _infer_batch(self, Xb: np.ndarray, bs: int) -> tuple[np.ndarray, np.ndarray]:
        """Return normalized votes and activated outputs for the batch."""
        votes = self._votes_batch(Xb, bs)
        y_prob = np.empty_like(votes)
        self.lib.votes_activation_batch(votes.ctypes.data_as(float_p), c_int(bs), y_prob.ctypes.data_as(float_p))

        return votes / np.float32(self.config._norm), y_prob

    def _loss_sensitivity_batch(
        self,
        Xb: np.ndarray,
        Yb: np.ndarray,
        votes: np.ndarray,
        n_misses: np.ndarray,
        first_miss_id: np.ndarray,
        feat_clause_ids: np.ndarray,
        feat_clause_offsets: np.ndarray,
        feat_clause_ranges: np.ndarray,
        bs: int,
        out: np.ndarray,
    ) -> None:
        cfg = self.config
        fbound_p = POINTER(np.ctypeslib.as_ctypes_type(cfg._fbound_dtype))
        nfeat_p = POINTER(np.ctypeslib.as_ctypes_type(cfg._nfeat_dtype))

        self.lib.loss_sensitivity(
            Xb.ctypes.data_as(fbound_p),
            Yb.ctypes.data_as(float_p),
            votes.ctypes.data_as(float_p),
            n_misses.ctypes.data_as(nfeat_p),
            first_miss_id.ctypes.data_as(int32_p),
            feat_clause_ids.ctypes.data_as(uint32_p),
            feat_clause_offsets.ctypes.data_as(uint64_p),
            feat_clause_ranges.ctypes.data_as(fbound_p),
            self.p_clause_weights,
            self.p_therm_bits,
            c_int(bs),
            c_int(out.shape[2]),
            out.ctypes.data_as(float_p),
        )
