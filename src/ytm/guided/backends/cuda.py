import pathlib

import cupy as cp
import numpy as np

from ..._core.backends.cuda import CUDADevice as CoreCUDADevice
from ..config import TMConfig
from .buffers import GuidedFitBuffers


class CUDADevice(CoreCUDADevice[GuidedFitBuffers, TMConfig]):
    def _code_sections(self) -> dict[str, str]:
        sections = super()._code_sections()
        here = pathlib.Path(__file__).parent
        sections["act.h"] = (here / "act.h").read_text()
        sections |= self._generated_sections()
        sections["update.cu"] = (here / "update.cu").read_text()
        return sections

    def _generated_sections(self) -> dict[str, str]:
        act_loss = self.config.act_loss
        return {"act": act_loss.act_src_generator(), "loss": act_loss.loss_src_generator(), "delta_l": act_loss.delta_l_src_generator()}

    @staticmethod
    def _fit_buffers_cls() -> type[GuidedFitBuffers]:
        return GuidedFitBuffers

    def _fit_decide_fb(self, e: int) -> None:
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
        votes = self._votes_batch(Xb, bs)
        y_prob = cp.empty_like(votes)
        self.cu.votes_activation_batch(bs * self._warp_size, (votes, np.int32(bs), y_prob))

        return votes / np.float32(self.config._norm), y_prob

    def loss_sensitivity(self, X: np.ndarray, Y: np.ndarray, force_repack: bool = False) -> np.ndarray:
        raise NotImplementedError
