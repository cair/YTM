from typing import Any, Unpack

import numpy as np

from .._core.inference import Inference
from .backends.act_loss import MSE
from .base import BaseTM
from .config import RegressionTMConfig, T_Config, TMConfig


class RegressionTM(BaseTM):
    """Guided TM for regression: one real-valued target per sample.

    Defaults differ from :class:`~ytm.guided.config.TMConfig`: ``act_loss`` is
    :class:`~ytm.guided.backends.act_loss.MSE`.

    Parameters
    ----------
    n_clauses : int
        Number of clauses.

    s : float
        Specificity, at least 1.0.

    dim : int or tuple of int
        Input shape: ``D``, ``(H, W)`` or ``(H, W, C)``.

    **opt
        Other options of :class:`~ytm.guided.config.RegressionTMConfig`, and
        ``device`` and ``block_size`` of :class:`~ytm._core.device_config.DeviceConfig`.
    """

    @staticmethod
    def _defaults() -> dict[str, Any]:
        return {"act_loss": MSE()}

    @staticmethod
    def _config_cls() -> type[TMConfig]:
        return RegressionTMConfig

    def __init__(self, n_clauses: int, s: float, dim: int | tuple[int, ...], **opt: Unpack[T_Config]):
        opt = self._defaults() | opt
        super().__init__(n_clauses, s, dim, 1, **opt)

    def fit(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        shuffle: bool = True,
        clause_drop_p: float = 0.0,
        lr: float | None = None,
        lambda_: float | None = None,
        force_recompile: bool = False,
    ) -> float:
        """Train for one epoch.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            Inputs, each feature within ``[feat_mins, feat_maxs]``.

        Y : array-like of float, shape (N,)
            Targets.

        shuffle : bool, default=True
            Visit the samples in a random order.

        clause_drop_p : float, default=0.0
            Probability of dropping each clause for this epoch :cite:p:`sharma2023dropclause`.

        lr : float, default=None
            Learning rate for this epoch. None uses the config's ``lr``.

        lambda_ : float, default=None
            Feedback rate for this epoch. None uses the config's ``lambda_``.

        force_recompile : bool, default=False
            Recompile the kernels even if the generated code is unchanged.

        Returns
        -------
        float
            Mean loss per sample over the epoch.
        """
        assert X.shape[0] == Y.shape[0], "X and Y must have the same number of samples"
        cfg = self.config
        Y = cfg.prepare_Y(Y)
        lr = cfg.lr if lr is None else lr
        lambda_ = cfg.lambda_ if lambda_ is None else lambda_
        return self.fit_epoch(cfg.prepare_X(X), Y, clause_drop_p, shuffle, force_recompile, lr=lr, lambda_=lambda_)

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
            - ``y_pred``: predicted target, the output of the activation, shape (N,)
            - ``y_prob``: None, a regressor has no prediction probabilities
            - ``v``: as :meth:`decision_function`
        """
        v, y_prob = self.dev.infer(self.config.prepare_X(X), force_repack)

        # For a regressor, the output of the activation is the prediction itself.
        return Inference(y_pred=y_prob[:, 0], y_prob=None, v=v)
