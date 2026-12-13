from typing import NamedTuple

import numpy as np


class Inference(NamedTuple):
    """Outputs of one inference pass. Unpacks as ``y_pred, y_prob, v = tm.infer(X)``."""

    y_pred: np.ndarray
    """Predictions, as :meth:`~ytm._core.base.BaseTM.predict`."""

    y_prob: np.ndarray | None
    """Prediction probabilities, as :meth:`~ytm._core.base.BaseTM.predict_proba`. None for regressors."""

    v: np.ndarray
    """Class sums, as :meth:`~ytm._core.base.BaseTM.decision_function`."""
