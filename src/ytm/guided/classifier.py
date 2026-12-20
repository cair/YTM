from typing import Any, Unpack

import numpy as np

from .._core.inference import Inference
from .backends.act_loss import SigmoidBCE, SoftmaxCE
from .base import BaseTM
from .config import T_Config


class Classifier(BaseTM):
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

        Y : array-like
            Targets: class labels of shape (N,) in ``[0, n_classes)``, or targets in ``[0, 1]`` of shape
            (N, n_classes): one-hot, multi-hot or soft. For ``BinaryTM``, targets in ``[0, 1]`` of shape (N,).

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
        assert X.shape[0] == Y.shape[0], "X and Y must have the same number of samples."
        cfg = self.config
        Y = np.asarray(cfg.prepare_Y(Y), dtype=np.float32, order="C")
        lr = cfg.lr if lr is None else lr
        lambda_ = cfg.lambda_ if lambda_ is None else lambda_
        return self.fit_epoch(cfg.prepare_X(X), Y, clause_drop_p, shuffle, force_recompile, lr=lr, lambda_=lambda_)

    def _threshold(self, decision_threshold: float | None) -> float | None:
        """``decision_threshold`` if given, else the one of ``act_loss``."""
        return self.config.act_loss.decision_threshold if decision_threshold is None else decision_threshold

    def _check_prediction(self, out: Inference) -> np.ndarray:
        """``out.y_pred``. Raises when no decision threshold was set, so there are no predictions."""
        if out.y_pred is None:
            name = type(self.config.act_loss).__name__
            raise ValueError(
                f"Cannot make predictions: the decision threshold of {name} is None. Set one that suits the loss with "
                "`act_loss.set_decision_threshold(...)`, or pass `decision_threshold=` to this call. If no threshold is "
                "intended for this loss (for example `CumulativeLogitLoss`), use `decision_function` for the model "
                "output z, or `predict_proba` for the output probabilities and then do the prediction manually."
            )
        return out.y_pred


class MultiClassTM(Classifier):
    """Guided TM for multi-class classification: each sample has exactly one of ``n_classes`` classes.

    The default ``act_loss`` is :class:`~ytm.guided.backends.act_loss.SoftmaxCE`.

    Parameters
    ----------
    n_clauses : int
        Clauses per class. See :class:`~ytm.guided.config.TMConfig`.

    s : float
        Specificity, at least 1.0.

    dim : int or tuple of int
        Input shape: ``D``, ``(H, W)`` or ``(H, W, C)``.

    n_classes : int
        Number of classes.

    **opt
        Other options of :class:`~ytm.guided.config.TMConfig`, and ``device`` and ``block_size`` of
        :class:`~ytm._core.device_config.DeviceConfig`.
    """

    @staticmethod
    def _defaults() -> dict[str, Any]:
        return {"act_loss": SoftmaxCE()}

    def __init__(self, n_clauses: int, s: float, dim: int | tuple[int, ...], n_classes: int, **opt: Unpack[T_Config]):
        opt = self._defaults() | opt
        super().__init__(n_clauses, s, dim, n_classes, **opt)

    def infer(self, X: np.ndarray, force_repack: bool = False) -> Inference:
        """Class sums, prediction probabilities and predictions from one inference pass.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            ``N`` input samples.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        Inference
            - ``y_pred``: predicted class, the class with the highest prediction probability, shape (N,)
            - ``y_prob``: as :meth:`predict_proba`
            - ``v``: as :meth:`decision_function`
        """
        v, y_prob = self.dev.infer(self.config.prepare_X(X), force_repack)

        return Inference(y_pred=np.argmax(y_prob, axis=1), y_prob=y_prob, v=v)


class MultiOutputTM(Classifier):
    """Guided TM for multi-label classification: each sample can have any number of ``n_classes`` labels.

    The default ``act_loss`` is :class:`~ytm.guided.backends.act_loss.SigmoidBCE`.

    Parameters
    ----------
    n_clauses : int
        Clauses per class. See :class:`~ytm.guided.config.TMConfig`.

    s : float
        Specificity, at least 1.0.

    dim : int or tuple of int
        Input shape: ``D``, ``(H, W)`` or ``(H, W, C)``.

    n_classes : int
        Number of labels.

    **opt
        Other options of :class:`~ytm.guided.config.TMConfig`, and ``device`` and ``block_size`` of
        :class:`~ytm._core.device_config.DeviceConfig`.
    """

    @staticmethod
    def _defaults() -> dict[str, Any]:
        return {"act_loss": SigmoidBCE()}

    def __init__(self, n_clauses: int, s: float, dim: int | tuple[int, ...], n_classes: int, **opt: Unpack[T_Config]):
        opt = self._defaults() | opt
        super().__init__(n_clauses, s, dim, n_classes, **opt)

    def infer(self, X: np.ndarray, force_repack: bool = False, decision_threshold: float | None = None) -> Inference:
        """Class sums, prediction probabilities and predictions from one inference pass.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            ``N`` input samples.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        decision_threshold : float, default=None
            Threshold for this call. None uses ``act_loss.decision_threshold``.

        Returns
        -------
        Inference
            - ``y_pred``: predicted labels, 1 where the prediction probability is above ``decision_threshold``, shape (N, n_classes). None when no threshold is set
            - ``y_prob``: as :meth:`predict_proba`
            - ``v``: as :meth:`decision_function`
        """
        v, y_prob = self.dev.infer(self.config.prepare_X(X), force_repack)
        threshold = self._threshold(decision_threshold)
        y_pred = None if threshold is None else (y_prob > threshold).astype(np.uint32)

        return Inference(y_pred=y_pred, y_prob=y_prob, v=v)

    def predict(self, X: np.ndarray, force_repack: bool = False, decision_threshold: float | None = None) -> np.ndarray:
        """Predict the labels of each sample: 1 where the prediction probability is above ``decision_threshold``.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            ``N`` input samples.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        decision_threshold : float, default=None
            Threshold for this call. None uses ``act_loss.decision_threshold``.

        Returns
        -------
        ndarray of shape (N, n_classes)
            Predicted labels, 0 or 1 as uint32.

        Raises
        ------
        ValueError
            If no decision threshold is set.
        """
        return self._check_prediction(self.infer(X, force_repack, decision_threshold))


class BinaryTM(Classifier):
    """Guided TM for binary classification: one output, each sample is 0 or 1.

    Defaults differ from :class:`~ytm.guided.config.TMConfig`: ``act_loss`` is
    :class:`~ytm.guided.backends.act_loss.SigmoidBCE` and ``coalesced=False``.

    Parameters
    ----------
    n_clauses : int
        Number of clauses.

    s : float
        Specificity, at least 1.0.

    dim : int or tuple of int
        Input shape: ``D``, ``(H, W)`` or ``(H, W, C)``.

    **opt
        Other options of :class:`~ytm.guided.config.TMConfig`, and ``device`` and ``block_size`` of
        :class:`~ytm._core.device_config.DeviceConfig`.
    """

    @staticmethod
    def _defaults() -> dict[str, Any]:
        return {"act_loss": SigmoidBCE(), "coalesced": False}

    def __init__(self, n_clauses: int, s: float, dim: int | tuple[int, ...], **opt: Unpack[T_Config]):
        opt = self._defaults() | opt
        super().__init__(n_clauses, s, dim, 1, **opt)

    def infer(self, X: np.ndarray, force_repack: bool = False, decision_threshold: float | None = None) -> Inference:
        """Class sums, prediction probabilities and predictions from one inference pass.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            ``N`` input samples.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        decision_threshold : float, default=None
            Threshold for this call. None uses ``act_loss.decision_threshold``.

        Returns
        -------
        Inference
            - ``y_pred``: predicted output, 1 where the prediction probability is above ``decision_threshold``, shape (N,). None when no threshold is set
            - ``y_prob``: as :meth:`predict_proba`
            - ``v``: as :meth:`decision_function`
        """
        v, y_prob = self.dev.infer(self.config.prepare_X(X), force_repack)
        threshold = self._threshold(decision_threshold)
        y_pred = None if threshold is None else (y_prob[:, 0] > threshold).astype(np.uint32)

        return Inference(y_pred=y_pred, y_prob=y_prob, v=v)

    def predict(self, X: np.ndarray, force_repack: bool = False, decision_threshold: float | None = None) -> np.ndarray:
        """Predict each sample: 1 where the prediction probability is above ``decision_threshold``, else 0.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            ``N`` input samples.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        decision_threshold : float, default=None
            Threshold for this call. None uses ``act_loss.decision_threshold``.

        Returns
        -------
        ndarray of shape (N,)
            Predicted output, 0 or 1 as uint32.

        Raises
        ------
        ValueError
            If no decision threshold is set.
        """
        return self._check_prediction(self.infer(X, force_repack, decision_threshold))
