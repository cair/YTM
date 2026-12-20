from typing import Any, Unpack, cast

import numpy as np

from .._core.base import BaseTM as CoreBaseTM
from .._core.device_config import DeviceConfig, split_device_kwargs
from .config import T_Config, TMConfig


class BaseTM(CoreBaseTM):
    """Base class of the loss-guided TM models :cite:p:`shende2026lossguided`."""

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
        s: float,
        dim: int | tuple[int, ...],
        n_classes: int,
        **opt: Unpack[T_Config],
    ):
        cfg_kw, dev_kw = split_device_kwargs(dict(opt))
        config = self._config_cls()(n_clauses=n_clauses, s=s, dim=dim, n_classes=n_classes, **cfg_kw)
        super().__init__(config, DeviceConfig(**dev_kw))

    @property
    def config(self) -> TMConfig:
        return cast(TMConfig, self.dev.config)

    def pre_epoch(self) -> None:
        self._loss_sum: Any = 0.0

    def post_sample(self, e: int) -> None:
        self._loss_sum += self.dev.buf.loss[0].astype(np.float64)

    def post_epoch(self) -> float:
        return float(self._loss_sum) / self.dev.buf.N

    def loss_sensitivity(self, X: np.ndarray, Y: np.ndarray, force_repack: bool = False) -> np.ndarray:
        """Change in the loss of each sample when one input feature is set to each of its values, the other features
        unchanged.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)``
            Inputs.

        Y : array-like
            Targets, as for ``fit``.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        ndarray of shape (N, n_feats, V), float32
            Element ``[n, f, v]`` is ``L(sample n with feature f set to feat_mins[f] + v) - L(sample n)``, where ``L``
            is the loss of the model's ``act_loss``. ``V = max(feat_maxs - feat_mins) + 1`` is the largest number of
            values of a feature. Values outside the range of a feature are NaN, and the current value gives 0.

        Raises
        ------
        NotImplementedError
            If the model uses convolution. Loss sensitivity is not implemented
            for convolutional models.

        AssertionError
            If ``X`` and ``Y`` have different numbers of samples.
        """
        cfg = self.config
        if cfg._n_patches > 1:
            raise NotImplementedError("loss_sensitivity does not support convolution yet.")

        X = cfg.prepare_X(X)
        Y = cfg.prepare_Y(Y)
        assert len(X) == len(Y), "X and Y must have the same number of samples."

        return self.dev.loss_sensitivity(X, Y, force_repack)
