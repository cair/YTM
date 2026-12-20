from typing import Any, Unpack, cast

import numpy as np

from .._core.inference import Inference
from .base import BaseTM
from .config import RegressionConfig, T_Config


class RegressionTM(BaseTM):
    """TM for regression :cite:p:`abeyrathna2019regression`: one real-valued target per sample.

    Targets in ``y_range`` are scaled to class sums in ``[0, T]``, and predictions are scaled back.
    Defaults differ from :class:`~ytm.tm.config.RegressionConfig`: ``negative_clauses=False``.

    Parameters
    ----------
    n_clauses : int
        Number of clauses.

    T : float
        Vote threshold. Class sums are clipped to ``[0, T]``.

    s : float
        Specificity, at least 1.0.

    dim : int or tuple of int
        Input shape: ``D``, ``(H, W)`` or ``(H, W, C)``.

    y_range : tuple of (float, float)
        Range ``(lo, hi)`` of the targets.

    **opt
        Other options of :class:`~ytm.tm.config.RegressionConfig`, and ``device`` and ``block_size``
        of :class:`~ytm._core.device_config.DeviceConfig`.
    """

    @staticmethod
    def _config_cls() -> type[RegressionConfig]:
        return RegressionConfig

    @staticmethod
    def _defaults() -> dict[str, Any]:
        return {"negative_clauses": False}

    def __init__(
        self,
        n_clauses: int,
        T: float,
        s: float,
        dim: int | tuple[int, ...],
        y_range: tuple[float, float],
        **opt: Unpack[T_Config],
    ):
        opt = self._defaults() | opt
        super().__init__(n_clauses, (0.0, float(T)), s, dim, 1, y_range=y_range, **opt)

    @property
    def config(self) -> RegressionConfig:
        return cast(RegressionConfig, self.dev.config)

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        shuffle: bool = True,
        clause_drop_p: float = 0.0,
    ):
        """Train for one epoch.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            Inputs, each feature within ``[feat_mins, feat_maxs]``.

        Y : array-like of float, shape (N,)
            Targets, each within ``y_range``.

        shuffle : bool, default=True
            Visit the samples in a random order.

        clause_drop_p : float, default=0.0
            Probability of dropping each clause for this epoch :cite:p:`sharma2023dropclause`.
        """
        assert X.shape[0] == Y.shape[0], "X and Y must have the same number of samples"
        encoded_Y = np.asarray(self._encode_Y(self.config.prepare_Y(Y)), dtype=np.float32, order="C")
        label_probs = np.asarray(self._label_sampler(encoded_Y, False), dtype=np.float32, order="C")
        self.fit_epoch(self.config.prepare_X(X), encoded_Y, clause_drop_p, shuffle, label_probs=label_probs)

    def _encode_Y(self, Y: np.ndarray) -> np.ndarray:
        """Scale targets from ``y_range`` to class-sum targets in ``[0, T]``."""
        lo, hi = self.config.y_range
        return ((Y - lo) / (hi - lo)).astype(np.float32) * self.config._T_max

    def predict_proba(self, X: np.ndarray, force_repack: bool = False) -> np.ndarray:
        """Prediction probabilities are not available for regression models.

        Raises
        ------
        NotImplementedError
            Always raised because regressors have no prediction probabilities.
        """
        raise NotImplementedError("Regressors have no prediction probabilities.")

    def infer(self, X: np.ndarray, force_repack: bool = False) -> Inference:
        """Class sums and predictions from one inference pass.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            ``N`` input samples.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        Inference
            - ``y_pred``: predicted target, the class sum scaled from ``[0, T]`` back to ``y_range``, shape (N,)
            - ``y_prob``: None, a regressor has no prediction probabilities
            - ``v``: as :meth:`decision_function`
        """
        v, _ = self.dev.infer(self.config.prepare_X(X), force_repack)

        # Class sums are clipped to [0, T] so that the predictions stay within y_range.
        lo, hi = self.config.y_range
        class_sums = np.clip(v[:, 0], self.config._T_min, self.config._T_max)

        return Inference(y_pred=(class_sums / self.config._T_max) * (hi - lo) + lo, y_prob=None, v=v)
