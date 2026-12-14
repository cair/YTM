import pathlib
from ctypes import c_float, c_int

import numpy as np

from ..._core.backends.cpu import CPUDevice as CoreCPUDevice
from ..._core.backends.cpu import float_p
from ..config import TMConfig
from .buffers import GuidedFitBuffers


class CPUDevice(CoreCPUDevice[GuidedFitBuffers, TMConfig]):
    def _code_sections(self) -> dict[str, str]:
        sections = super()._code_sections()
        here = pathlib.Path(__file__).parent
        sections["act.h"] = (here / "act.h").read_text()
        sections |= self._generated_sections()
        sections["update.c"] = (here / "update.c").read_text()
        return sections

    def _generated_sections(self) -> dict[str, str]:
        act_loss = self.config.act_loss
        return {"act": act_loss.act_src_generator(), "loss": act_loss.loss_src_generator(), "delta_l": act_loss.delta_l_src_generator()}

    @staticmethod
    def _fit_buffers_cls() -> type[GuidedFitBuffers]:
        return GuidedFitBuffers

    def _fit_decide_fb(self, e: int) -> None:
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
        votes = self._votes_batch(Xb, bs)
        y_prob = np.empty_like(votes)
        self.lib.votes_activation_batch(votes.ctypes.data_as(float_p), c_int(bs), y_prob.ctypes.data_as(float_p))

        return votes / np.float32(self.config._norm), y_prob

    def loss_sensitivity(self, X: np.ndarray, Y: np.ndarray, force_repack: bool = False) -> np.ndarray:
        raise NotImplementedError
