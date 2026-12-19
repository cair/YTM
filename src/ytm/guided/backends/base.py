import abc
import pathlib

import numpy as np

from ..._core.backends.base import ArrayT, BaseDevice
from ..config import TMConfig
from .buffers import GuidedFitBuffers


class GuidedDevice(BaseDevice[GuidedFitBuffers, TMConfig, ArrayT]):
    """Shared backend implementation for loss-guided TM models."""

    def _code_sections(self) -> dict[str, str]:
        sections = super()._code_sections()
        here = pathlib.Path(__file__).parent
        update = f"update{self._src_suffix}"

        sections["act.h"] = (here / "act.h").read_text()
        sections |= self._generated_sections()
        sections[update] = (here / update).read_text()
        sections["guided/sensitivity.h"] = (here / "sensitivity.h").read_text()
        sections[f"guided/sensitivity{self._src_suffix}"] = (here / f"sensitivity{self._src_suffix}").read_text()
        return sections

    def _generated_sections(self) -> dict[str, str]:
        """Generate C sources for the configured activation and loss."""
        act_loss = self.config.act_loss
        return {
            "act": act_loss.act_src_generator(),
            "loss": act_loss.loss_src_generator(),
            "delta_l": act_loss.delta_l_src_generator(),
        }

    @staticmethod
    def _fit_buffers_cls() -> type[GuidedFitBuffers]:
        return GuidedFitBuffers

    def vote_sensitivity(self, X: np.ndarray, force_repack: bool = False) -> np.ndarray:
        return super().vote_sensitivity(X, force_repack) / np.float32(self.config._norm)

    def loss_sensitivity(self, X: np.ndarray, Y: np.ndarray, force_repack: bool = False) -> np.ndarray:
        cfg = self.config
        N = X.shape[0]
        n_feats = cfg._n_raw_patch_feats
        n_values = int((cfg._feat_maxs - cfg._feat_mins).max()) + 1

        out = np.empty((N, n_feats, n_values), dtype=np.float32)
        sample_bytes = (
            self._sample_bytes(X)
            + 2 * cfg.n_classes * 4
            + cfg._total_clauses * (np.dtype(cfg._nfeat_dtype).itemsize + 4)
            + n_feats * n_values * 4
        )

        with self._ctx():
            self._sync_kernels()
            self.pack_clauses(force_repack)
            index = self._feat_to_clause()

            for start, end in self._batches(N, "Loss sensitivity", sample_bytes):
                bs = end - start
                Xb = self.xp.asarray(X[start:end], dtype=cfg._fbound_dtype)
                Yb = self.xp.asarray(Y[start:end], dtype=np.float32)

                votes = self._votes_batch(Xb, bs)
                n_misses, first_miss_id = self._clause_mismatches(Xb, bs, limit=2)

                out_b = self.xp.full((bs, n_feats, n_values), np.nan, dtype=np.float32)
                self._loss_sensitivity_batch(Xb, Yb, votes, n_misses, first_miss_id, *index, bs, out_b)
                out[start:end] = self._to_host(out_b)

        return out

    @abc.abstractmethod
    def _loss_sensitivity_batch(
        self,
        Xb: ArrayT,
        Yb: ArrayT,
        votes: ArrayT,
        n_misses: ArrayT,
        first_miss_id: ArrayT,
        feat_clause_ids: ArrayT,
        feat_clause_offsets: ArrayT,
        feat_clause_ranges: ArrayT,
        bs: int,
        out: ArrayT,
    ) -> None:
        """Write the loss change of a batch of ``bs`` samples into ``out``, shape (bs, n_feats, n_values), for the
        values of each feature only. The other entries are left as they are."""
