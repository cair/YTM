import warnings
from typing import cast

import numpy as np

from .._core.base import BaseTM as CoreBaseTM
from .._core.device_config import DeviceConfig, split_device_kwargs
from .config import TMConfig


class BaseTM(CoreBaseTM):
    """Base class of the discrete TM models :cite:p:`granmo2018tsetlin`."""

    @staticmethod
    def _config_cls() -> type[TMConfig]:
        return TMConfig

    @staticmethod
    def _device_cls(kind: str):
        if kind == "cpu":
            from .backends.cpu import CPUDevice

            return CPUDevice
        from .backends.cuda import CUDADevice

        return CUDADevice

    def __init__(
        self,
        n_clauses: int,
        T: float | tuple[float, float],
        s: float,
        dim: int | tuple[int, ...],
        n_classes: int,
        **opt,
    ):
        cfg_kw, dev_kw = split_device_kwargs(dict(opt))
        config = self._config_cls()(n_clauses=n_clauses, T=T, s=s, dim=dim, n_classes=n_classes, **cfg_kw)
        super().__init__(config, DeviceConfig(**dev_kw))

    @property
    def config(self) -> TMConfig:
        return cast(TMConfig, self.dev.config)

    def _encode_Y(self, Y: np.ndarray) -> np.ndarray:
        """Encode targets as float32 class-sum targets in the configured ``T`` range."""
        return np.where(Y == 1, self.config._T_max, self.config._T_min).astype(np.float32)

    def _label_sampler(self, encoded_Y: np.ndarray, label_sampling: bool) -> np.ndarray:
        """Return feedback probabilities: 1 for targets and ``q / (n_classes - 1)`` otherwise."""
        cfg = self.config
        if cfg.n_classes == 1:
            return np.ones_like(encoded_Y, dtype=np.float32)

        label_probs = np.full_like(encoded_Y, cfg.q / (cfg.n_classes - 1), dtype=np.float32)
        label_probs[encoded_Y == cfg._T_max] = 1.0
        return label_probs

    def score(self, X: np.ndarray, force_repack: bool = False, clip_class_sums: bool = False) -> np.ndarray:
        """Calculate class sums for the given X.

        .. deprecated:: 1.1.0
            ``score`` will be removed in a future release. Use ``decision_function``.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            Inputs, each feature within ``[feat_mins, feat_maxs]``.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        clip_class_sums : bool, default=False
            Clip the class sums to ``[T_min, T_max]``.

        Returns
        -------
        ndarray of shape (N, n_classes), float32
            Class sums.
        """
        warnings.warn(
            "`score` is deprecated and will be removed in a future release; use `decision_function`.",
            FutureWarning,
            stacklevel=2,
        )

        return self.decision_function(X, force_repack, clip=clip_class_sums)

    def calc_class_sums(self, X: np.ndarray, force_repack: bool = False, clip: bool = False) -> np.ndarray:
        """Class sums (``v``) of each class.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            ``N`` input samples.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        clip : bool, default=False
            Clip the class sums to ``[T_min, T_max]``.

        Returns
        -------
        ndarray of shape (N, n_classes), float32
            ``v`` of each class.
        """
        v = super().calc_class_sums(X, force_repack)

        if clip:
            v = np.clip(v, self.config._T_min, self.config._T_max)

        return v

    def decision_function(self, X: np.ndarray, force_repack: bool = False, clip: bool = False) -> np.ndarray:
        """Same as :meth:`calc_class_sums`, under the scikit-learn name."""
        return self.calc_class_sums(X, force_repack, clip=clip)

    def predict_proba(self, X: np.ndarray, force_repack: bool = False) -> np.ndarray:
        """Convert class sums to probability.

        ``y_prob = (clip(v, T_min, T_max) - T_min) / (T_max - T_min)``.

        .. seealso::
            `arXiv:2507.04175 <https://arxiv.org/abs/2507.04175>`_

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            ``N`` input samples.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        ndarray of shape (N, n_classes), float32
            Prediction probability of each class.
        """
        return super().predict_proba(X, force_repack)
