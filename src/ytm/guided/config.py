import warnings
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Literal

import numpy as np

from .._core.config import BaseTMConfig, T_BaseTMConfig, enum_to_header
from .._core.device_config import T_DeviceConfig
from .backends.act_loss import ActLoss, SoftmaxCE


class DeltaLMethod(IntEnum):
    r"""Method used to calculate $\delta L$, the loss when a clause output is flipped."""
    EXACT = 0
    FIRST_ORDER = 1


@dataclass(kw_only=True, repr=False)
class TMConfig(BaseTMConfig):
    """Settings for the guided TM models. Also takes every parameter of :class:`~ytm._core.config.BaseTMConfig`.

    See Also
    --------
    ytm.guided.backends.act_loss : Available activation and loss pairs.
    """

    lr: float = 1.0
    """Learning rate of the clause weights: ``w -= lr * grad``. ``fit`` can override it per call."""

    lambda_: float = 1.0
    """Feedback rate. A clause gets feedback with probability ``1 - exp(-lambda_ * NORM * |delta_L|)``, ``delta_L``
    the change in loss when the clause output flips. ``NORM * delta_L`` is that change in vote units, so ``lambda_``
    does not depend on the number of clauses. ``fit`` can override it per call."""

    weight_init: Literal["random"] | float | str = "random"
    """Initial clause weight magnitude.

    - ``"random"``: uniform in ``[0, 1)``.
    - ``"random:N"``: uniform in ``[0, N)``, ``N`` a positive float.
    - A number >= 0 sets every weight to that magnitude.
    """

    act_loss: ActLoss = field(default_factory=SoftmaxCE)
    """Output activation and loss. Default ``SoftmaxCE()``."""

    delta_l_method: Literal["exact", "first-order"] = "exact"
    """Method for computing ``delta_L``, the change in loss when a clause output flips.

    - ``"exact"``: Exact calculation, by calculating votes when a clause output is flipped, followed by
      activation and loss calculation and taking difference. For some of the implemented losses, this has a closed
      form which is efficient. If not then, falls back to slower calculation which needs extra memory.

    - ``"first-order"``: first-order Taylor approximation of ``delta_L``,
      ``delta_L_j ~ s_j * sum_c grad_c * w_cj / NORM``, with ``s_j = +1`` if clause ``j`` fires, else ``-1``,
      ``grad = dL/dz`` and ``z = votes / NORM``. This is efficient to implement and general for all loss functions.
      But it is a approximation, which is only close to exact while one clause changes ``votes / NORM <<< 1``.
      The Taylor remainder grows as a single clause weight approaches ``NORM`` (``n_clauses / 2``, or ``n_clauses``
      without negative clauses). Depending on the model params, if this is the case, then use ``exact``.
    """

    fb_signal: str | None = None
    """Deprecated and ignored: ``delta_L`` always decides clause feedback. Will be removed in a future release."""

    def _derive_vars(self):
        super()._derive_vars()

        if isinstance(self.weight_init, str) and self.weight_init.startswith("random:"):
            try:
                n = float(self.weight_init[len("random:") :])
                if n <= 0:
                    raise ValueError
            except ValueError:
                raise ValueError(f"weight_init 'random:N' needs a positive float N, got {self.weight_init!r}") from None
        else:
            assert self.weight_init == "random" or (isinstance(self.weight_init, (int, float)) and self.weight_init >= 0), (
                f"weight_init must be 'random', 'random:N', or a positive number, got {self.weight_init!r}"
            )

        for name in ("activation_name", "activation_expr", "loss_name", "loss_sum_c", "loss_expr", "loss_grad_wrt_z"):
            assert getattr(self.act_loss, name, None), f"act_loss must set {name}"
        for name in ("weights", "pos_weights", "neg_weights"):
            w = getattr(self.act_loss, name, None)
            assert w is None or len(w) == self.n_classes, f"act_loss.{name} must have one entry per class ({self.n_classes}), got {len(w)}"
        methods = [m.lower().replace("_", "-") for m in DeltaLMethod.__members__]
        assert self.delta_l_method in methods, f"delta_l_method must be one of {methods}, got {self.delta_l_method!r}"
        if self.fb_signal is not None:
            removed = "`grad` is ignored," if self.fb_signal == "grad" else "`delta_l` is always used,"
            warnings.warn(
                f"`fb_signal` is deprecated and will be removed in a future release; {removed} continuing with `delta_l`",
                FutureWarning,
                stacklevel=2,
            )
            self.fb_signal = None

        self._delta_l_method = DeltaLMethod[self.delta_l_method.upper().replace("-", "_")]

        # Votes are divided by NORM before the activation: clauses per class, halved with negative clauses.
        clauses_per_class = self._total_clauses if self.coalesced else self._total_clauses // self.n_classes
        self._norm = clauses_per_class / (2.0 if self.negative_clauses else 1.0)

    def prepare_Y(self, Y: np.ndarray) -> np.ndarray:
        """Check targets and return one row of targets per sample.

        Class labels become one-hot. Existing one-hot, multi-hot, and soft
        targets are preserved.

        Parameters
        ----------
        Y : array-like
            Class labels of shape (N,), or target values of shape
            (N, n_classes). For one-class models, shape (N,) is also accepted.
            Target values must be in ``[0, 1]``.

        Returns
        -------
        ndarray of shape (N, n_classes)
            Prepared targets.

        Raises
        ------
        AssertionError
            If supplied target values are outside ``[0, 1]``.

        Warns
        -----
        UserWarning
            If ``act_loss.normalized`` is enabled and target rows do not sum to 1.
        """
        n_classes = self.n_classes
        Y = np.asarray(Y, order="C")
        if (Y.ndim == 2 and Y.shape[1] == n_classes) or n_classes == 1:
            Y = Y.reshape(-1, n_classes)
            assert np.all((Y >= 0) & (Y <= 1)), "Targets must be in [0, 1]."
            if self.act_loss.normalized and not np.allclose(Y.sum(axis=1), 1.0, atol=1e-4):
                warnings.warn("Targets do not sum to 1 per sample, but the activated outputs do.", UserWarning, stacklevel=2)
            return Y
        return super().prepare_Y(Y)

    def _build_header(self):
        super()._build_header()
        self._header += f"""
{enum_to_header("DELTA_L_METHOD", DeltaLMethod)}

#define DELTA_L_METHOD {self._delta_l_method.value}
#define NORM {self._norm}f
"""


class RegressionTMConfig(TMConfig):
    """Settings for guided regression TM models."""

    def prepare_Y(self, Y: np.ndarray) -> np.ndarray:
        """Validate and convert real-valued targets to a float32 column vector.

        Parameters
        ----------
        Y : ndarray of shape (N,)
            Real-valued targets.

        Returns
        -------
        ndarray of shape (N, 1), float32
            Targets reshaped into a column vector.

        Raises
        ------
        AssertionError
            If ``Y`` is not one-dimensional.
        """
        Y = np.asarray(Y)
        assert Y.ndim == 1, "Y must be 1D array (samples,)"
        return np.asarray(Y.reshape(-1, 1), dtype=np.float32, order="C")


class T_Config(T_BaseTMConfig, T_DeviceConfig, total=False):
    lr: float
    lambda_: float
    weight_init: Literal["random"] | float | str
    act_loss: ActLoss
    delta_l_method: Literal["exact", "first-order"]
    fb_signal: str | None
