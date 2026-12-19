import numpy as np

from ..._core.reprs import init_repr


def _c_float(x: float) -> str:
    return f"{float(x)!r}f"


def _c_array(values: np.ndarray) -> str:
    return ", ".join(_c_float(v) for v in values)


class ActLoss:
    """Base class for an output activation paired with a loss.

    A subclass sets the attributes below as class attributes. Mandatory ones have no default.

    Attributes
    ----------
    activation_name : str
        Required. Name of the activation.

    activation_expr : str
        Required. C expression of the activation of one output, in terms of ``z`` (``votes / NORM``). When
        ``normalized`` is True it may also use ``z_max``, the largest ``z`` of the sample.

    loss_name : str
        Required. Name of the loss.

    loss_sum_c : dict of str to str
        Required. Sums over the classes of one sample. Each key names a sum where value is the C expression of one
        class's term using ``c``, ``y``, ``y_hat``, and ``z`` (plus ``z_max`` and ``log_total`` when ``normalized``
        is True, so ``log(y_hat) = z - z_max - log_total`` for softmax).

    loss_expr : str
        Required. C expression of the loss of one sample, in terms of the keys of ``loss_sum_c``.

    loss_grad_wrt_z : str
        Required. C expression of ``dL/dz_c``, using the names available to ``loss_sum_c`` and the sum names.

    preamble : str, default=""
        C code placed before the loss. For example, constants, per-class arrays, helper functions.

    decision_threshold : float or None, default=None
        Activated output above which ``predict`` outputs 1, for multi-label and binary models. ``None`` leaves the
        threshold unset. Change it with :meth:`set_decision_threshold`.

    normalized : bool, default=False
        If True, divide each activated output by the sum over all outputs so they sum to 1 (e.g., softmax).
    """

    activation_name: str
    activation_expr: str
    loss_name: str

    loss_sum_c: dict[str, str]
    loss_expr: str
    loss_grad_wrt_z: str
    preamble: str = ""

    decision_threshold: float | None = None
    normalized: bool = False

    def __repr__(self) -> str:
        return init_repr(self)

    def set_decision_threshold(self, value: float | None) -> None:
        """Set the activated output above which ``predict`` outputs 1.

        Parameters
        ----------
        value : float or None
            New threshold for binary and multi-label predictions. ``None``
            clears the threshold. Regression models ignore this setting.
        """
        self.decision_threshold = value

    def _preamble_src(self) -> str:
        """Return C preamble placed before the loss functions."""
        return self.preamble

    def act_src_generator(self) -> str:
        """Generate the C source of ``compute_act(votes, y_hat, z_max_out, log_total_out)`` from ``activation_expr``.

        - For each output, ``z = votes / NORM`` and ``y_hat = activation_expr``.
        - When ``normalized`` is True, ``z_max`` (largest ``z`` of the sample)
          is computed first, and each output is then divided by the sum over
          all outputs.
        - ``z_max`` and the log of that sum are written to ``z_max_out`` and
          ``log_total_out`` (0 when not ``normalized``), for the loss. Either
          pointer can be NULL.

        Returns
        -------
        str
            C source, added to the kernel code by the backends.
        """
        expr = self.activation_expr

        if self.normalized:
            body = rf"""
    float z_max = -INFINITY;
    LANE_LOOP(c) {{
        float z = votes[c] / NORM;
        if (z > z_max)
            z_max = z;
    }}
    z_max = lane_max(z_max);

    float total = 0.0f;
    LANE_LOOP(c) {{
        float z = votes[c] / NORM;
        float e = ({expr});
        y_hat[c] = e;
        total += e;
    }}
    total = lane_sum(total);

    LANE_LOOP(c)
        y_hat[c] /= total;

    if (z_max_out)
        *z_max_out = z_max;
    if (log_total_out)
        *log_total_out = logf(total);
"""
        else:
            body = rf"""
    LANE_LOOP(c) {{
        float z = votes[c] / NORM;
        y_hat[c] = ({expr});
    }}

    if (z_max_out)
        *z_max_out = 0.0f;
    if (log_total_out)
        *log_total_out = 0.0f;
"""

        return rf"""
INLINE_FN void compute_act(const float* RESTRICT votes, float* RESTRICT y_hat, float* RESTRICT z_max_out,
                           float* RESTRICT log_total_out) {{
{body}
}}
"""

    def loss_src_generator(self) -> str:
        """Generate the C source of the loss from the loss expressions.

        Generates, in order:

        - ``preamble``.
        - ``loss_sum_c_<name>(c, y, y_hat, z, z_max, log_total)`` for each key of ``loss_sum_c``: its expression for one class.
        - ``loss_from_sums(<sum names>)``: ``loss_expr`` as a function of the sums.
        - ``compute_loss(votes, ys, y_hats, z_max, log_total, loss_sums, loss_sums_per_class, grad, loss)``:

          - evaluates ``loss_sum_c`` for every class and sums over the classes.
          - writes the per-class values to ``loss_sums_per_class``, sums to ``loss_sums``, the loss to ``loss`` and, per class,
            ``loss_grad_wrt_z`` to ``grad``.
          - any of the four pointers can be NULL, then that output is skipped.
          - in numpy terms, ``loss_sums = loss_sums_per_class.sum(axis=1)`` and ``loss = loss_expr(*loss_sums)``.

        ``votes``, ``ys``, ``y_hats``, ``loss_sums``, ``loss_sums_per_class``, ``grad``, ``loss``, ``loss_from_sums``,
        ``loss_sum_c_<name>`` and ``<name>_c`` are reserved names.

        Returns
        -------
        str
            C source, added to the kernel code by the backends.
        """
        names = list(self.loss_sum_c)

        sum_c_functions = "\n".join(
            rf"INLINE_FN float loss_sum_c_{name}(int c, float y, float y_hat, float z, float z_max, float log_total) {{ return ({expr}); }}"
            for name, expr in self.loss_sum_c.items()
        )
        params = ", ".join(f"float {name}" for name in names)

        sum_inits = "\n".join(rf"    float {name} = 0.0f;" for name in names)
        sum_updates = "\n".join(
            rf"""        float {name}_c = loss_sum_c_{name}(c, y, y_hat, z, z_max, log_total);
        {name} += {name}_c;
        if (loss_sums_per_class)
            loss_sums_per_class[{k} * CLASSES + c] = {name}_c;"""
            for k, name in enumerate(names)
        )
        sum_reduces = "\n".join(rf"    {name} = lane_sum({name});" for name in names)
        sum_writes = "\n".join(rf"        loss_sums[{k}] = {name};" for k, name in enumerate(names))

        return rf"""
{self._preamble_src()}

{sum_c_functions}

INLINE_FN float loss_from_sums({params}) {{ return ({self.loss_expr}); }}

INLINE_FN void compute_loss(const float* RESTRICT votes, const float* RESTRICT ys, const float* RESTRICT y_hats, float z_max,
                            float log_total, float* RESTRICT loss_sums, float* RESTRICT loss_sums_per_class,
                            float* RESTRICT grad, float* RESTRICT loss) {{
{sum_inits}

    LANE_LOOP(c) {{
        float y = ys[c];
        float y_hat = y_hats[c];
        float z = votes[c] / NORM;
{sum_updates}
    }}

{sum_reduces}

    if (loss_sums && lane_id() == 0) {{
{sum_writes}
    }}

    if (loss && lane_id() == 0)
        *loss = loss_from_sums({", ".join(names)});

    if (grad) {{
        LANE_LOOP(c) {{
            float y = ys[c];
            float y_hat = y_hats[c];
            float z = votes[c] / NORM;
            grad[c] = ({self.loss_grad_wrt_z});
        }}
    }}
}}
"""

    def delta_l_src_generator(self) -> str:
        """Generate the C source of ``clause_delta_l``, the change in loss when one clause output flips.

        ``clause_delta_l(clause, ck, votes, ys, y_hats, loss_sums, loss_sums_per_class, loss, clause_weights)``
        returns ``loss - L(z')``, where ``z'`` are the normalized votes with the clause flipped. Only the sums of
        ``loss_sum_c`` change, so ``L(z') = loss_from_sums(loss_sums + ds)``, with ``ds`` the change of the per-class
        values. The values before the flip are read from ``loss_sums_per_class``, written once per sample by
        ``compute_loss``, so they are not recomputed for every clause.

        - Not ``normalized``: only the classes the clause votes for change.
        - ``normalized``: every output changes, through the sum over all outputs.

        On CUDA the lanes of a warp share the classes of one clause. Uses the functions of
        :meth:`loss_src_generator`.

        Returns
        -------
        str
            C source, added to the kernel code by the backends.
        """
        names = list(self.loss_sum_c)
        expr = self.activation_expr

        ds_updates = "\n".join(
            rf"        ds[{k}] += loss_sum_c_{name}(c, y, y_hat_new, z, z_max, log_total) - loss_sums_per_class[{k} * CLASSES + c];"
            for k, name in enumerate(names)
        )
        ds_reduces = "\n".join(rf"    ds[{k}] = lane_sum(ds[{k}]);" for k in range(len(names)))
        new_sums = ", ".join(f"loss_sums[{k}] + ds[{k}]" for k in range(len(names)))

        if self.normalized:
            body = rf"""
    float z_max = -INFINITY;
    LANE_LOOP(c) {{
        float z = flipped_z(c, clause, ck, votes, clause_weights);
        if (z > z_max)
            z_max = z;
    }}
    z_max = lane_max(z_max);

    float total = 0.0f;
    LANE_LOOP(c) {{
        float z = flipped_z(c, clause, ck, votes, clause_weights);
        total += ({expr});
    }}
    total = lane_sum(total);
    float log_total = logf(total);

    LANE_LOOP(c) {{
        float z = flipped_z(c, clause, ck, votes, clause_weights);
        float y = ys[c];
        float y_hat_new = ({expr}) / total;
{ds_updates}
    }}
"""
        else:
            body = rf"""
    float z_max = 0.0f;
    float log_total = 0.0f;
    ull class_id;
    LANE_CLASS_LOOP(class_id, clause) {{
        int c = (int)class_id;
        float z = flipped_z(c, clause, ck, votes, clause_weights);
        float y = ys[c];
        float y_hat_new = ({expr});
{ds_updates}
    }}
"""

        return rf"""
INLINE_FN float clause_delta_l(ull clause, int ck, const float* RESTRICT votes, const float* RESTRICT ys, const float* RESTRICT y_hats,
                               const float* RESTRICT loss_sums, const float* RESTRICT loss_sums_per_class, float loss,
                               const float* RESTRICT clause_weights) {{
    float ds[{len(names)}] = {{0.0f}};
{body}
{ds_reduces}

    return loss - loss_from_sums({new_sums});
}}
"""


class SoftmaxCE(ActLoss):
    r"""Softmax with cross-entropy, for single-label classification.

    Sets ``decision_threshold=0.5`` and ``normalized=True``.

    .. math::

        L = -\sum_c w_c y_c \log \hat{y}_c, \qquad
        \hat{y}_c = \frac{\exp(z_c - z_{\max})}{\sum_j \exp(z_j - z_{\max})}

    Parameters
    ----------
    weights : array-like of float, optional
        Per-class weights, one per class. ``None`` weights every class by 1.
    """

    activation_name = "softmax"
    activation_expr = "expf(z - z_max)"
    loss_name = "ce"
    decision_threshold = 0.5
    normalized = True

    def __init__(self, weights: list[float] | np.ndarray | None = None):
        self.weights = None if weights is None else np.asarray(weights, dtype=np.float32)

        if self.weights is None:
            self.loss_sum_c = {"ce": "-y * (z - z_max - log_total)"}
            self.loss_expr = "ce"
            self.loss_grad_wrt_z = "y_hat - y"
        else:
            self.preamble = rf"static const float _weights[CLASSES] = {{{_c_array(self.weights)}}};"
            self.loss_sum_c = {
                "ce": "_weights[c] * y * (z - z_max - log_total)",
                "W": "_weights[c] * y",
            }
            self.loss_expr = "-ce"
            self.loss_grad_wrt_z = "y_hat * W - _weights[c] * y"


class SigmoidBCE(ActLoss):
    r"""Sigmoid with binary cross-entropy per class, for binary and multi-label classification.

    Sets ``decision_threshold=0.5`` and ``normalized=False``.

    .. math::

        L = -\sum_c \left[w_c^+ y_c \log \hat{y}_c + w_c^- (1 - y_c) \log(1 - \hat{y}_c)\right], \qquad
        \hat{y}_c = \sigma(z_c)

    Parameters
    ----------
    pos_weights : array-like of float, optional
        Per-class weights of the positive term, one per class. ``None`` weights it by 1.
    neg_weights : array-like of float, optional
        Per-class weights of the negative term, one per class. ``None`` weights it by 1.
    """

    activation_name = "sigmoid"
    activation_expr = "1.0f / (1.0f + expf(-z))"
    loss_name = "bce"
    decision_threshold = 0.5

    def __init__(
        self,
        pos_weights: list[float] | np.ndarray | None = None,
        neg_weights: list[float] | np.ndarray | None = None,
    ):
        self.pos_weights = None if pos_weights is None else np.asarray(pos_weights, dtype=np.float32)
        self.neg_weights = None if neg_weights is None else np.asarray(neg_weights, dtype=np.float32)

        if self.pos_weights is not None and self.neg_weights is not None:
            assert self.pos_weights.shape == self.neg_weights.shape, (
                f"pos_weights and neg_weights must have the same length, got {len(self.pos_weights)} and {len(self.neg_weights)}"
            )

        if self.pos_weights is None and self.neg_weights is None:
            self.loss_sum_c = {"bce": "softplusf(z) - y * z"}
            self.loss_expr = "bce"
            self.loss_grad_wrt_z = "y_hat - y"
        else:
            pos_weights = np.ones_like(self.neg_weights) if self.pos_weights is None else self.pos_weights
            neg_weights = np.ones_like(self.pos_weights) if self.neg_weights is None else self.neg_weights

            self.preamble = rf"""
static const float _pos_weights[CLASSES] = {{{_c_array(pos_weights)}}};
static const float _neg_weights[CLASSES] = {{{_c_array(neg_weights)}}};
"""
            self.loss_sum_c = {
                "bce": "(_pos_weights[c] * y + _neg_weights[c] * (1.0f - y)) * softplusf(z) - _pos_weights[c] * y * z",
            }
            self.loss_expr = "bce"
            self.loss_grad_wrt_z = "_neg_weights[c] * (1.0f - y) * y_hat - _pos_weights[c] * y * (1.0f - y_hat)"


class MSE(ActLoss):
    r"""Identity with squared error, for regression.

    Sets ``decision_threshold=0.0`` and ``normalized=False``.

    .. math::

        L = \sum_c (y_c - \hat{y}_c)^2, \qquad \hat{y}_c = z_c
    """

    activation_name = "identity"
    activation_expr = "z"
    loss_name = "mse"
    decision_threshold = 0.0

    def __init__(self):
        self.loss_sum_c = {"se": "(y - y_hat) * (y - y_hat)"}
        self.loss_expr = "se"
        self.loss_grad_wrt_z = "2.0f * (y_hat - y)"


class MAE(ActLoss):
    r"""Identity with absolute error, for regression.

    Sets ``decision_threshold=0.0`` and ``normalized=False``.

    .. math::

        L = \sum_c |y_c - \hat{y}_c|, \qquad \hat{y}_c = z_c
    """

    activation_name = "identity"
    activation_expr = "z"
    loss_name = "mae"
    decision_threshold = 0.0

    def __init__(self):
        self.loss_sum_c = {"ae": "fabsf(y - y_hat)"}
        self.loss_expr = "ae"
        self.loss_grad_wrt_z = "((y_hat - y) > 0.0f) - ((y_hat - y) < 0.0f)"


class Huber(ActLoss):
    r"""Identity with Huber loss, for regression.

    Sets ``decision_threshold=0.0`` and ``normalized=False``. With :math:`\hat{y}_c = z_c` and
    :math:`e_c = y_c - \hat{y}_c`:

    .. math::

        L = \sum_c \begin{cases}
            \tfrac{1}{2} e_c^2, & |e_c| \le \delta, \\
            \delta (|e_c| - \tfrac{1}{2}\delta), & |e_c| > \delta.
        \end{cases}

    Parameters
    ----------
    delta : float, default=1.0
        Threshold where loss switches from squared to absolute, must be > 0.

    References
    ----------
    .. [1] P. J. Huber, "Robust Estimation of a Location Parameter," *Ann. Math. Statist.*, 35(1):73-101, 1964.
       `doi:10.1214/aoms/1177703732 <https://doi.org/10.1214/aoms/1177703732>`_
    """

    activation_name = "identity"
    activation_expr = "z"
    loss_name = "huber"
    decision_threshold = 0.0

    def __init__(self, delta: float = 1.0):
        assert delta > 0, f"delta must be > 0, got {delta}"

        self.delta = delta

        d = _c_float(delta)

        self.loss_sum_c = {
            "huber": rf"(fabsf(y - y_hat) <= {d} ? 0.5f * (y - y_hat) * (y - y_hat) : {d} * (fabsf(y - y_hat) - 0.5f * {d}))",
        }
        self.loss_expr = "huber"
        self.loss_grad_wrt_z = rf"fminf(fmaxf(y_hat - y, -{d}), {d})"


class ASL(ActLoss):
    r"""Sigmoid with asymmetric loss, for multi-label classification with many negatives.

    Sets ``decision_threshold=0.5`` and ``normalized=False``. With :math:`p_c = \operatorname{clip}(\sigma(z_c),
    \varepsilon, 1 - \varepsilon)` and shifted :math:`p_{m,c} = \operatorname{clip}(\max(p_c - m, 0), \varepsilon,
    1 - \varepsilon)` (:math:`m = \text{clip}`):

    .. math::

        L = -\sum_c \left[
            y_c (1 - p_c)^{\gamma_+} \log p_c
            + (1 - y_c) p_{m,c}^{\gamma_-} \log(1 - p_{m,c})
        \right]

    Parameters
    ----------
    gamma_pos : float, default=0.0
        Focusing exponent of the positive term, must be >= 0.
    gamma_neg : float, default=4.0
        Focusing exponent of the negative term, must be >= 0. Higher values down-weight easy negatives.
    clip : float, default=0.05
        Probability margin shifted off negatives, in ``[0, 1)``. ``0`` disables it.
    eps : float, default=1e-7
        Clamps probabilities to ``[eps, 1 - eps]``, must be > 0.

    References
    ----------
    .. [1] T. Ridnik et al., "Asymmetric Loss For Multi-Label Classification," *ICCV*, 2021. `arXiv:2009.14119 <https://arxiv.org/abs/2009.14119>`_
    """

    activation_name = "sigmoid"
    activation_expr = "1.0f / (1.0f + expf(-z))"
    loss_name = "asl"
    decision_threshold = 0.5

    def __init__(self, gamma_pos: float = 0.0, gamma_neg: float = 4.0, clip: float = 0.05, eps: float = 1e-7):
        assert gamma_pos >= 0 and gamma_neg >= 0, f"gamma_pos and gamma_neg must be >= 0, got {gamma_pos} and {gamma_neg}"
        assert 0 <= clip < 1, f"clip must be in [0, 1), got {clip}"
        assert eps > 0, f"eps must be > 0, got {eps}"

        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.clip = clip
        self.eps = eps

        gp, gn, cl, ep = _c_float(gamma_pos), _c_float(gamma_neg), _c_float(clip), _c_float(eps)

        clamp = rf"""
    float p = fminf(fmaxf(y_hat, {ep}), 1.0f - {ep});
    float pm = {cl} > 0.0f ? fminf(fmaxf(p - {cl}, 0.0f), 1.0f) : p;
    bool active_neg = {cl} > 0.0f ? ((p - {cl}) > 0.0f) : true;
    pm = fminf(fmaxf(pm, {ep}), 1.0f - {ep});
    float log_p = logf(p);
    float log_1mpm = logf(1.0f - pm);
"""

        self.preamble = rf"""
INLINE_FN float _asl_term(float y, float y_hat) {{
{clamp}
    (void)active_neg;

    float loss_pos = powf(1.0f - p, {gp}) * log_p;
    float loss_neg = powf(pm, {gn}) * log_1mpm;
    return y * loss_pos + (1.0f - y) * loss_neg;
}}

INLINE_FN float _asl_grad(float y, float y_hat) {{
{clamp}
    float grad_pos = powf(1.0f - p, {gp} + 1.0f) - {gp} * powf(1.0f - p, {gp}) * p * log_p;
    float grad_neg = ({gn} * powf(pm, {gn} - 1.0f) * log_1mpm - powf(pm, {gn}) / (1.0f - pm)) * p * (1.0f - p);
    grad_neg = active_neg ? grad_neg : 0.0f;
    return -(y * grad_pos + (1.0f - y) * grad_neg);
}}
"""
        self.loss_sum_c = {"asl": "_asl_term(y, y_hat)"}
        self.loss_expr = "-asl"
        self.loss_grad_wrt_z = "_asl_grad(y, y_hat)"


class SCE(ActLoss):
    r"""Softmax with symmetric cross-entropy, for noisy labels.

    Sets ``decision_threshold=0.5`` and ``normalized=True``. With softmax outputs :math:`\hat{y}_c`:

    .. math::

        L = -\alpha \sum_c y_c \log \hat{y}_c - \beta \sum_c \hat{y}_c \log(y_c + \varepsilon)

    Parameters
    ----------
    alpha : float, default=1.0
        Weight of the standard cross-entropy term, must be >= 0.
    beta : float, default=1.0
        Weight of the noise-robust reverse cross-entropy term, must be >= 0.
    eps : float, default=1e-4
        Added to targets inside the reverse term's log, must be > 0.

    References
    ----------
    .. [1] Y. Wang et al., "Symmetric Cross Entropy for Robust Learning with Noisy Labels," *ICCV*, 2019.
       `arXiv:1908.06112 <https://arxiv.org/abs/1908.06112>`_
    """

    activation_name = "softmax"
    activation_expr = "expf(z - z_max)"
    loss_name = "sce"
    decision_threshold = 0.5
    normalized = True

    def __init__(self, alpha: float = 1.0, beta: float = 1.0, eps: float = 1e-4):
        assert alpha >= 0 and beta >= 0, f"alpha and beta must be >= 0, got {alpha} and {beta}"
        assert eps > 0, f"eps must be > 0, got {eps}"

        self.alpha = alpha
        self.beta = beta
        self.eps = eps

        a, b, ep = _c_float(alpha), _c_float(beta), _c_float(eps)

        self.loss_sum_c = {
            "ce": "y * (z - z_max - log_total)",
            "rce": rf"y_hat * logf(y + {ep})",
        }
        self.loss_expr = rf"-{a} * ce - {b} * rce"
        self.loss_grad_wrt_z = rf"{a} * (y_hat - y) + {b} * y_hat * (rce - logf(y + {ep}))"


class Tversky(ActLoss):
    r"""Sigmoid with Tversky loss over the classes of a sample, for multi-label classification.

    Sets ``decision_threshold=0.5`` and ``normalized=False``. With :math:`\hat{y}_c = \sigma(z_c)`,
    :math:`\mathrm{TP} = \sum_c y_c \hat{y}_c`, :math:`\mathrm{FP} = \sum_c (1 - y_c) \hat{y}_c`, and
    :math:`\mathrm{FN} = \sum_c y_c (1 - \hat{y}_c)`:

    .. math::

        L = 1 - \frac{\mathrm{TP} + \varepsilon}
                     {\mathrm{TP} + \alpha\,\mathrm{FP} + \beta\,\mathrm{FN} + \varepsilon}

    ``alpha = beta = 0.5`` is soft Dice loss; ``alpha = beta = 1.0`` is soft Jaccard loss.

    Parameters
    ----------
    alpha : float, default=0.5
        Weight of false positives, must be >= 0. Larger ``alpha`` favors precision.
    beta : float, default=0.5
        Weight of false negatives, must be >= 0. Larger ``beta`` favors recall.
    eps : float, default=1e-7
        Added to numerator and denominator, must be > 0.

    References
    ----------
    .. [1] S. S. M. Salehi, D. Erdogmus, and A. Gholipour, "Tversky Loss Function for Image Segmentation Using 3D
       Fully Convolutional Deep Networks," *MLMI (MICCAI)*, 2017. `arXiv:1706.05721 <https://arxiv.org/abs/1706.05721>`_
    """

    activation_name = "sigmoid"
    activation_expr = "1.0f / (1.0f + expf(-z))"
    loss_name = "tversky"
    decision_threshold = 0.5

    def __init__(self, alpha: float = 0.5, beta: float = 0.5, eps: float = 1e-7):
        assert alpha >= 0 and beta >= 0, f"alpha and beta must be >= 0, got {alpha} and {beta}"
        assert eps > 0, f"eps must be > 0, got {eps}"

        self.alpha = alpha
        self.beta = beta
        self.eps = eps

        a, b, ep = _c_float(alpha), _c_float(beta), _c_float(eps)
        num = rf"(tp + {ep})"
        den = rf"(tp + {a} * fp + {b} * fn_ + {ep})"

        self.loss_sum_c = {
            "tp": "y * y_hat",
            "fp": "(1.0f - y) * y_hat",
            "fn_": "y * (1.0f - y_hat)",
        }
        self.loss_expr = rf"1.0f - {num} / {den}"
        self.loss_grad_wrt_z = rf"({num} * ({a} + y * (1.0f - {a} - {b})) - y * {den}) / ({den} * {den}) * y_hat * (1.0f - y_hat)"


class FocalBCE(ActLoss):
    r"""Sigmoid with focal binary cross-entropy per class, for imbalanced binary and multi-label classification.

    Sets ``decision_threshold=0.5`` and ``normalized=False``. With :math:`\hat{y}_c = \sigma(z_c)`:

    .. math::

        L = -\sum_c \left[
            \alpha y_c (1 - \hat{y}_c)^\gamma \log \hat{y}_c
            + (1 - \alpha)(1 - y_c) \hat{y}_c^\gamma \log(1 - \hat{y}_c)
        \right]

    Parameters
    ----------
    alpha : float, default=0.25
        Weight of the positive term, in ``[0, 1]``. The negative term gets ``1 - alpha``.
    gamma : float, default=2.0
        Focusing exponent, must be >= 0. Higher values focus on harder examples; ``0`` gives weighted BCE.

    References
    ----------
    .. [1] T.-Y. Lin et al., "Focal Loss for Dense Object Detection," *ICCV*, 2017. `arXiv:1708.02002 <https://arxiv.org/abs/1708.02002>`_
    """

    activation_name = "sigmoid"
    activation_expr = "1.0f / (1.0f + expf(-z))"
    loss_name = "focal_bce"
    decision_threshold = 0.5

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        assert 0 <= alpha <= 1, f"alpha must be in [0, 1], got {alpha}"
        assert gamma >= 0, f"gamma must be >= 0, got {gamma}"

        self.alpha = alpha
        self.gamma = gamma

        a, g = _c_float(alpha), _c_float(gamma)

        self.preamble = rf"""
INLINE_FN float _focal_bce(float y, float y_hat, float z) {{
    float sp = softplusf(z);

    return y * {a} * powf(1.0f - y_hat, {g}) * (sp - z) + (1.0f - y) * (1.0f - {a}) * powf(y_hat, {g}) * sp;
}}

INLINE_FN float _focal_bce_grad(float y, float y_hat, float z) {{
    float sp = softplusf(z);

    float grad_pos = powf(1.0f - y_hat, {g} + 1.0f) + {g} * powf(1.0f - y_hat, {g}) * y_hat * (sp - z);
    float grad_neg = {g} * powf(y_hat, {g}) * (1.0f - y_hat) * sp + powf(y_hat, {g} + 1.0f);
    return -(y * {a} * grad_pos - (1.0f - y) * (1.0f - {a}) * grad_neg);
}}
"""
        self.loss_sum_c = {"focal": "_focal_bce(y, y_hat, z)"}
        self.loss_expr = "focal"
        self.loss_grad_wrt_z = "_focal_bce_grad(y, y_hat, z)"


class FocalCE(ActLoss):
    r"""Softmax with focal cross-entropy, for imbalanced single-label classification.

    Sets ``decision_threshold=0.5`` and ``normalized=True``. With softmax outputs :math:`\hat{y}_c`:

    .. math::

        L = -\alpha \sum_c y_c \max(1 - \hat{y}_c, \varepsilon)^\gamma \log \hat{y}_c

    Parameters
    ----------
    alpha : float, default=1.0
        Overall weight, must be >= 0.
    gamma : float, default=2.0
        Focusing exponent, must be >= 0. Higher values focus on harder examples; ``0`` gives CE.
    eps : float, default=1e-7
        Floors ``1 - p`` and is added to ``p`` in the gradient denominator, must be > 0.

    References
    ----------
    .. [1] T.-Y. Lin et al., "Focal Loss for Dense Object Detection," *ICCV*, 2017. `arXiv:1708.02002 <https://arxiv.org/abs/1708.02002>`_
    """

    activation_name = "softmax"
    activation_expr = "expf(z - z_max)"
    loss_name = "focal_ce"
    decision_threshold = 0.5
    normalized = True

    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, eps: float = 1e-7):
        assert alpha >= 0, f"alpha must be >= 0, got {alpha}"
        assert gamma >= 0, f"gamma must be >= 0, got {gamma}"
        assert eps > 0, f"eps must be > 0, got {eps}"

        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps

        a, gm, ep = _c_float(alpha), _c_float(gamma), _c_float(eps)

        self.preamble = rf"""
INLINE_FN float _focal_ce_g(float y, float p, float log_p) {{
    float q = fmaxf(1.0f - p, {ep});
    return {a} * y * ({gm} * powf(q, {gm} - 1.0f) * log_p - powf(q, {gm}) / (p + {ep}));
}}
"""
        self.loss_sum_c = {
            "focal": rf"{a} * y * powf(fmaxf(1.0f - y_hat, {ep}), {gm}) * (z - z_max - log_total)",
            "gp": "_focal_ce_g(y, y_hat, z - z_max - log_total) * y_hat",
        }
        self.loss_expr = "-focal"
        self.loss_grad_wrt_z = "y_hat * (_focal_ce_g(y, y_hat, z - z_max - log_total) - gp)"


class CumulativeLogitLoss(ActLoss):
    r"""Sigmoid with the ordinal (cumulative logit) negative log-likelihood, for targets on ``n_levels + 1`` levels.

    Inherits ``decision_threshold=None`` and ``normalized=False``. For level :math:`k \in \{0, \dots, n\}` given by
    :math:`y = k / n` and thresholds :math:`c_0 = -\infty < c_1 < \dots < c_n < c_{n+1} = +\infty` with
    :math:`P(\text{level} \ge j) = \sigma(z - c_j)`:

    .. math::

        L = -\log\bigl(\sigma(z - c_k) - \sigma(z - c_{k+1})\bigr), \qquad
        \frac{\partial L}{\partial z} = \sigma(z - c_k) + \sigma(z - c_{k+1}) - 1

    The activated output :math:`\sigma(z)` is the probability of a level above threshold 0, not the expected level.

    Parameters
    ----------
    n_levels : int
        Highest level, at least 1. ``logit_thresholds`` has one threshold per level above 0.
    logit_thresholds : array-like of float, shape (n_levels,) or (n_classes, n_levels)
        Strictly increasing logit thresholds: shape ``(n_levels,)`` shared by all outputs, or
        ``(n_classes, n_levels)`` when ``per_output`` is True. See :meth:`from_Y`.
    per_output : bool, default=False
        One row of thresholds per output (True) or shared thresholds (False).

    References
    ----------
    .. [1] P. McCullagh, "Regression Models for Ordinal Data," *J. R. Stat. Soc. B*, 42(2), 1980.
       `doi:10.1111/j.2517-6161.1980.tb01109.x <https://doi.org/10.1111/j.2517-6161.1980.tb01109.x>`_
    """

    activation_name = "sigmoid"
    activation_expr = "1.0f / (1.0f + expf(-z))"
    loss_name = "cumulative_logit"

    def __init__(self, n_levels: int, logit_thresholds: list[float] | np.ndarray, per_output: bool = False):
        assert n_levels >= 1, f"n_levels must be >= 1, got {n_levels}"

        self.n_levels = n_levels
        self.per_output = per_output
        self.set_logit_thresholds(logit_thresholds)
        self.loss_sum_c = {"cum_logit": "_cum_logit_loss(c, y, z)"}
        self.loss_expr = "cum_logit"
        self.loss_grad_wrt_z = "_cum_logit_grad(c, y, z)"

    def set_logit_thresholds(self, logit_thresholds: list[float] | np.ndarray) -> None:
        """Set logit thresholds for subsequent model fitting or inference.

        Models using this loss regenerate their kernels from these thresholds
        on the next ``fit`` or ``infer`` call.

        Parameters
        ----------
        logit_thresholds : array-like of float, shape (n_levels,) or (n_classes, n_levels)
            Strictly increasing thresholds. Use shape (n_classes, n_levels)
            only when ``per_output=True``.

        Raises
        ------
        AssertionError
            If the shape is invalid or thresholds are not strictly increasing.
        """
        thr = np.array(logit_thresholds, dtype=np.float64)
        self._check_thresholds(thr)
        self.logit_thresholds = thr

    def _check_thresholds(self, thr: np.ndarray) -> None:
        n = self.n_levels
        expected = "(n_classes, n_levels)" if self.per_output else "(n_levels,)"
        assert thr.ndim == (2 if self.per_output else 1) and thr.shape[-1] == n, (
            f"logit_thresholds must have shape {expected} with n_levels = {n}, got {thr.shape}"
        )
        rows = thr if self.per_output else thr[None]
        assert np.all(np.diff(rows, axis=1) > 0), "logit_thresholds must be strictly increasing"

    def _preamble_src(self) -> str:
        """C code of the loss, generated from the current thresholds."""
        thr = self.logit_thresholds
        key = (thr.shape, thr.tobytes())
        if getattr(self, "_preamble_key", None) != key:
            self._check_thresholds(thr)
            self._preamble = self._generate_preamble(thr)
            self._preamble_key = key
        return self._preamble

    def _generate_preamble(self, thr: np.ndarray) -> str:
        n = self.n_levels
        rows = thr if self.per_output else thr[None]
        # Finite proxy for c_0 = -inf and c_{n+1} = +inf so softplusf stays finite.
        edges = np.full((len(rows), 1), 1e30)
        thr_table = np.concatenate([-edges, rows, edges], axis=1)
        # sigmoid(z - c_k) - sigmoid(z - c_{k+1}) = (1 - exp(c_k - c_{k+1})) * sigmoid(z - c_k) * sigmoid(c_{k+1} - z),
        # so -log(...) = softplus(c_k - z) + softplus(z - c_{k+1}) - log(-expm1(c_k - c_{k+1})).
        # Outer levels (0 and n) have one infinite edge, so log_gap is log(1) = 0.
        log_gap = np.zeros((len(rows), n + 1))
        log_gap[:, 1:n] = np.log(-np.expm1(rows[:, :-1] - rows[:, 1:]))
        row = "c" if self.per_output else "0"

        return rf"""
static const float _cum_logit_thr[{thr_table.size}] = {{{_c_array(thr_table.ravel())}}};
static const float _cum_logit_log_gap[{log_gap.size}] = {{{_c_array(log_gap.ravel())}}};

INLINE_FN int _cum_logit_level(float y) {{
    int k = (int)rintf(y * {n}.0f);
    return k < 0 ? 0 : (k > {n} ? {n} : k);
}}

INLINE_FN float _cum_logit_loss(int c, float y, float z) {{
    int k = _cum_logit_level(y);
    const float* thr = &_cum_logit_thr[{row} * {n + 2}];

    return softplusf(thr[k] - z) + softplusf(z - thr[k + 1]) - _cum_logit_log_gap[{row} * {n + 1} + k];
}}

INLINE_FN float _cum_logit_grad(int c, float y, float z) {{
    int k = _cum_logit_level(y);
    const float* thr = &_cum_logit_thr[{row} * {n + 2}];

    float a = 1.0f / (1.0f + expf(thr[k] - z));
    float b = 1.0f / (1.0f + expf(thr[k + 1] - z));
    return a + b - 1.0f;
}}
"""

    @classmethod
    def from_Y(cls, n_levels: int, Y: np.ndarray, per_output: bool = False, smooth: float = 0.5) -> "CumulativeLogitLoss":
        """Build the loss with logit thresholds from training targets.

        ``c_j = log((1 - f_j) / f_j)``, where ``f_j`` is the share of targets with level ``>= j``, so a zero output
        ``z`` reproduces the level frequencies. Each level count gets ``smooth`` added, so unseen levels keep a small
        probability and the thresholds stay strictly increasing.

        Parameters
        ----------
        n_levels : int
            Highest level.

        Y : array-like of float, shape (N, n_classes)
            Training targets, ``level / n_levels``.

        per_output : bool, default=False
            One row of thresholds per output (True) or shared thresholds (False).

        smooth : float, default=0.5
            Added to the count of every level, must be > 0.

        Returns
        -------
        CumulativeLogitLoss
            New loss instance with smoothed empirical logit thresholds.

        Raises
        ------
        AssertionError
            If ``smooth <= 0``.
        """

        assert smooth > 0, f"smooth must be > 0, got {smooth}"

        levels = np.rint(np.asarray(Y) * n_levels).astype(np.int64)
        if per_output:
            counts = np.stack([(levels == k).sum(0) for k in range(n_levels + 1)], 1).astype(np.float64) + smooth
        else:
            counts = np.array([[(levels == k).sum() for k in range(n_levels + 1)]], dtype=np.float64) + smooth

        at_least = np.cumsum(counts[:, ::-1], 1)[:, ::-1]
        f = at_least[:, 1:] / at_least[:, :1]
        thr = np.log((1 - f) / f)
        return cls(n_levels, thr if per_output else thr[0], per_output)
