from typing import NamedTuple

import numpy as np


class Inference(NamedTuple):
    """Outputs of one inference pass. Unpacks as ``y_pred, y_prob, v = tm.infer(X)``."""

    y_pred: np.ndarray | None
    """Predictions, as :meth:`~ytm._core.base.BaseTM.predict`. None when the model cannot make predictions for
    this call. Refer to  model's ``infer``."""

    y_prob: np.ndarray | None
    """Prediction probabilities, as :meth:`~ytm._core.base.BaseTM.predict_proba`. None for regressors."""

    v: np.ndarray
    """Class sums or model outputs, as :meth:`~ytm._core.base.BaseTM.decision_function`."""
