from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from ..._core.backends.buffers import FitBuffers
from ..config import TMConfig


@dataclass(kw_only=True)
class GuidedFitBuffers(FitBuffers):
    """Fit buffers of the guided TM.

    Extends :class:`~ytm._core.backends.buffers.FitBuffers`.

    Attributes
    ----------
    grad : array of shape (n_classes,), float32
        Loss gradient ``dL/dz`` w.r.t. the normalized votes ``z = votes / NORM`` for the current sample.

    y_hat : array of shape (n_classes,), float32
        Activated votes for the current sample.

    loss : array of shape (1,), float32
        Loss for the current sample.

    lr, lambda_ : float
        Learning rate and feedback rate for this epoch: the ``fit`` call's value, or the
        config's.

    loss_sums_per_class : array of shape (n_sums, n_classes), float32
        Value of each ``act_loss.loss_sum_c`` expression for each class of the current sample, in key order.
        ``n_sums`` is the number of keys in ``act_loss.loss_sum_c``. Kept so that ``delta_l`` does not recompute the
        values before the flip for every clause.

    loss_sums : array of shape (n_sums,), float32
        ``loss_sums_per_class.sum(axis=1)``: the sums the loss is computed from, ``loss = loss_expr(*loss_sums)``.

    delta_l : array of shape (total_clauses,), float32
        Change in loss if each clause's output were flipped, ``L(z) - L(z')`` (exact, or its first-order estimate).
    """

    grad: Any = field(init=False)  # (n_classes,) dL/dz for the current sample
    y_hat: Any = field(init=False)  # (n_classes,) activated votes for the current sample
    loss: Any = field(init=False)  # (1,) loss for the current sample
    lr: float = field(init=False, default=0.0)  # resolved once per epoch: the call's override, or config.lr
    lambda_: float = field(init=False, default=0.0)  # resolved once per epoch: the call's override, or config.lambda_
    loss_sums_per_class: Any = field(init=False)  # (n_sums, n_classes) value of each loss_sum_c expression per class
    loss_sums: Any = field(init=False)  # (n_sums,) loss_sums_per_class summed over the classes
    delta_l: Any = field(init=False)  # (total_clauses,) change in loss per clause flip

    def __post_init__(self) -> None:
        super().__post_init__()
        cfg, xp = cast(TMConfig, self.cfg), self.xp
        self.grad = xp.empty(cfg.n_classes, dtype=np.float32)
        self.y_hat = xp.empty(cfg.n_classes, dtype=np.float32)
        self.loss = xp.empty(1, dtype=np.float32)
        n_sums = len(cfg.act_loss.loss_sum_c)
        self.loss_sums_per_class = xp.empty((n_sums, cfg.n_classes), dtype=np.float32)
        self.loss_sums = xp.empty(n_sums, dtype=np.float32)
        self.delta_l = xp.empty(cfg._total_clauses, dtype=np.float32)
