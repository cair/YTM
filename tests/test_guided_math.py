"""Guided activations and losses against torch / scipy references and autograd."""

import numpy as np
import pytest

from .support import act_loss_grad, activation, guided, is_cuda, norm, set_clauses, set_weights

torch = pytest.importorskip("torch")
F = torch.nn.functional
scipy_special = pytest.importorskip("scipy.special")

from ytm.guided.backends.act_loss import ASL, MAE, MSE, SCE, CumulativeLogitLoss, FocalBCE, FocalCE, Huber, SigmoidBCE, SoftmaxCE, Tversky

C = 4
Z = np.array([-3.5, -1.0, 0.5, 2.0])


def test_softmax_activation_matches_scipy(device):
    """Votes are divided by NORM before softmax; forgetting it (or dividing twice) shifts every probability."""
    tm = guided("multi", device, n_classes=C, act_loss=SoftmaxCE())
    votes = Z * 2.0  # NORM = n_clauses / 2 = 2 -> z = Z
    assert np.allclose(activation(tm, votes), scipy_special.softmax(Z), atol=1e-6)


def test_sigmoid_activation_matches_scipy(device):
    """Sigmoid activation must equal expit(votes / NORM); a wrong NORM or a softmax mix-up changes every probability."""
    tm = guided("multi", device, n_classes=C, act_loss=SigmoidBCE())
    assert np.allclose(activation(tm, Z * 2.0), scipy_special.expit(Z), atol=1e-6)


def test_identity_activation_is_votes_over_norm(device):
    """Identity activation must still divide by NORM; skipping it makes MSE/MAE/Huber act on unnormalised votes."""
    tm = guided("multi", device, n_classes=C, act_loss=MSE())
    assert np.allclose(activation(tm, Z * 2.0), Z, atol=1e-6)


def test_model_score_applies_the_activation(device):
    """`score` returns y_hat."""
    tm = guided("multi", device, n_classes=C, act_loss=SoftmaxCE())
    set_clauses(tm, {})  # all clauses empty, fire everywhere
    w = np.zeros((4, C), dtype=np.float32)
    w[0, :] = Z * 2.0
    set_weights(tm, w)
    X = np.zeros((1, 4), dtype=int)
    assert np.allclose(tm.predict_proba(X, force_repack=True), [scipy_special.softmax(Z)], atol=1e-6)


def test_custom_activation(device):
    """`activation_expr` defines the activation."""

    class Tanh(SigmoidBCE):
        activation_name = "tanh"
        activation_expr = "tanhf(z)"

    tm = guided("multi", device, n_classes=C, act_loss=Tanh())
    set_clauses(tm, {})
    w = np.zeros((4, C), dtype=np.float32)
    w[0, :] = Z * 2.0
    set_weights(tm, w)
    assert np.allclose(tm.predict_proba(np.zeros((1, 4), dtype=int), force_repack=True), [np.tanh(Z)], atol=1e-6)


def test_custom_normalized_activation(device):
    """With `normalized`, each output is divided by the sum over all outputs; `z_max` is available."""

    class Square(SigmoidBCE):
        activation_name = "square"
        activation_expr = "z * z + 0.0f * z_max"
        normalized = True

    tm = guided("multi", device, n_classes=C, act_loss=Square())
    set_clauses(tm, {})
    w = np.zeros((4, C), dtype=np.float32)
    w[0, :] = Z * 2.0
    set_weights(tm, w)
    assert np.allclose(tm.predict_proba(np.zeros((1, 4), dtype=int), force_repack=True), [Z**2 / (Z**2).sum()], atol=1e-6)


def _t(a):
    return torch.tensor(np.asarray(a), dtype=torch.float64)


# own transcriptions of act_loss.py as written (no library reference exists): consistency of loss and gradient only
def _asl(z, y, gp=0.0, gn=4.0, clip=0.05, eps=1e-7):
    p = torch.sigmoid(z)
    pm = torch.clamp(p - clip, min=0.0)
    return -(y * (1 - p) ** gp * torch.log(p.clamp(min=eps)) + (1 - y) * pm**gn * torch.log((1 - pm).clamp(min=eps))).sum()


def _sce(z, y, a=1.0, b=1.0, eps=1e-4):
    p = torch.softmax(z, 0)
    return a * -(y * torch.log_softmax(z, 0)).sum() + b * -(p * torch.log(y + eps)).sum()


def _tversky(z, y, a=0.5, b=0.5, eps=1e-7):
    p = torch.sigmoid(z)
    tp, fp, fn = (y * p).sum(), ((1 - y) * p).sum(), (y * (1 - p)).sum()
    return 1 - (tp + eps) / (tp + a * fp + b * fn + eps)


def _focal_ce(z, y, alpha=1.0, gamma=2.0, eps=1e-7):
    p = torch.softmax(z, 0)
    return -(alpha * y * (1 - p).clamp(min=eps) ** gamma * torch.log_softmax(z, 0)).sum()


CL_THR = np.array([-1.0, 0.0, 0.5, 2.0])
CL_THR_PER_OUTPUT = CL_THR + np.array([[0.0], [0.5], [-0.5], [1.0]])
LEVELS = np.array([0.0, 0.25, 0.75, 1.0])


def _cumulative_logit(thr):
    def loss(z, y):
        c = _t(np.broadcast_to(thr, (C, len(CL_THR))))
        c = torch.cat([torch.full((C, 1), -torch.inf, dtype=c.dtype), c, torch.full((C, 1), torch.inf, dtype=c.dtype)], 1)
        k = torch.round(y * len(CL_THR)).long()
        a = torch.sigmoid(z - c.gather(1, k[:, None])[:, 0])
        b = torch.sigmoid(z - c.gather(1, k[:, None] + 1)[:, 0])
        return -torch.log(a - b).sum()

    return loss


def _bce_pos_neg(z, y, pw, nw):
    return -(pw * y * F.logsigmoid(z) + nw * (1 - y) * F.logsigmoid(-z)).sum()


PW = np.array([1.0, 2.0, 3.0, 0.5])
NW = np.array([0.5, 1.5, 1.0, 2.0])
ONE_HOT = np.array([0.0, 0.0, 1.0, 0.0])
MULTI = np.array([1.0, 0.0, 1.0, 0.0])
REAL = np.array([0.3, -0.7, 1.2, 0.0])

# id, loss, act, target, torch loss of (z, y), library-backed?
CASES = [
    ("softmax_ce", SoftmaxCE(), "softmax", ONE_HOT, lambda z, y: F.cross_entropy(z[None], y[None], reduction="sum"), True),
    (
        "softmax_ce_weighted",
        SoftmaxCE(weights=PW),
        "softmax",
        ONE_HOT,
        lambda z, y: F.cross_entropy(z[None], y[None], weight=_t(PW), reduction="sum"),
        True,
    ),
    ("sigmoid_bce", SigmoidBCE(), "sigmoid", MULTI, lambda z, y: F.binary_cross_entropy_with_logits(z, y, reduction="sum"), True),
    (
        "sigmoid_bce_pos",
        SigmoidBCE(pos_weights=PW),
        "sigmoid",
        MULTI,
        lambda z, y: F.binary_cross_entropy_with_logits(z, y, pos_weight=_t(PW), reduction="sum"),
        True,
    ),
    (
        "sigmoid_bce_pos_neg",
        SigmoidBCE(pos_weights=PW, neg_weights=NW),
        "sigmoid",
        MULTI,
        lambda z, y: _bce_pos_neg(z, y, _t(PW), _t(NW)),
        False,
    ),
    ("mse", MSE(), "identity", REAL, lambda z, y: F.mse_loss(z, y, reduction="sum"), True),
    ("mae", MAE(), "identity", REAL, lambda z, y: F.l1_loss(z, y, reduction="sum"), True),
    ("huber", Huber(delta=0.5), "identity", REAL, lambda z, y: F.huber_loss(z, y, reduction="sum", delta=0.5), True),
    ("focal_bce", FocalBCE(alpha=0.25, gamma=2.0), "sigmoid", MULTI, None, True),  # torchvision, see below
    ("asl", ASL(), "sigmoid", MULTI, _asl, False),
    ("sce", SCE(), "softmax", ONE_HOT, _sce, False),
    ("tversky", Tversky(), "sigmoid", MULTI, _tversky, False),
    ("focal_ce", FocalCE(), "softmax", ONE_HOT, _focal_ce, False),
    ("cumulative_logit", CumulativeLogitLoss(4, CL_THR), "sigmoid", LEVELS, _cumulative_logit(CL_THR), False),
    (
        "cumulative_logit_per_output",
        CumulativeLogitLoss(4, CL_THR_PER_OUTPUT, per_output=True),
        "sigmoid",
        LEVELS,
        _cumulative_logit(CL_THR_PER_OUTPUT),
        False,
    ),
    # gamma=0 is plain cross-entropy, so this one has an independent library reference
    ("focal_ce_gamma0", FocalCE(gamma=0.0), "softmax", ONE_HOT, lambda z, y: F.cross_entropy(z[None], y[None], reduction="sum"), True),
]


def _focal_bce_ref(z, y):
    tvo = pytest.importorskip("torchvision.ops")
    return tvo.sigmoid_focal_loss(z, y, alpha=0.25, gamma=2.0, reduction="sum")


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_loss_value_and_gradient_match_reference(device, case):
    """Loss equals the reference loss; grad equals dL/dz by autograd. Library-backed cases are marked in CASES; the rest
    only prove the hand-derived gradient is consistent with the loss as written, not that the loss matches its paper."""
    _name, loss, _act_name, y, ref, _lib = case
    ref = ref or _focal_bce_ref
    tm = guided("multi", device, n_classes=C, act_loss=loss)
    z = _t(Z).requires_grad_(True)
    yt = _t(y)
    ref_loss = ref(z, yt)
    (ref_grad,) = torch.autograd.grad(ref_loss, z)

    _, got_loss, got_grad = act_loss_grad(tm, Z * norm(tm), y)

    assert got_loss == pytest.approx(float(ref_loss.detach()), rel=2e-4, abs=1e-5)
    assert np.allclose(got_grad, ref_grad.numpy(), rtol=2e-3, atol=2e-5)


def test_huber_loss_matches_scipy():
    """scipy.special.huber is an independent implementation of the same piecewise loss."""
    tm = guided("multi", "cpu:1", n_classes=C, act_loss=Huber(delta=0.5))
    _, loss, _ = act_loss_grad(tm, Z * norm(tm), REAL)
    assert loss == pytest.approx(float(scipy_special.huber(0.5, REAL - Z).sum()), rel=1e-5)


def test_saturated_bce_loss_matches_logits_bce_and_the_gradient_is_still_exact(device):
    """At saturation y_hat rounds to 0 and 1, but the loss is written in terms of z, so it still matches torch's
    logits BCE, which grows linearly in |z|. The gradient y_hat - y never touches the log and stays exact."""
    tm = guided("multi", device, n_classes=2, act_loss=SigmoidBCE())
    votes = np.array([-1e13, 1e13])
    y_hat, loss, grad = act_loss_grad(tm, votes, [1.0, 0.0])
    ref = F.binary_cross_entropy_with_logits(_t(votes / norm(tm)), _t([1.0, 0.0]), reduction="sum")
    assert np.array_equal(y_hat, [0.0, 1.0])
    assert loss == pytest.approx(float(ref), rel=1e-5)
    assert np.array_equal(grad, [-1.0, 1.0])


# FocalCE with gamma < 1 (including 0) has the exponent gamma - 1 < 0 on (1 - p); at a saturated p = 1 that is powf(0, negative) = inf,
# and 0 * inf = NaN would poison the softmax backward sum. The `split` votes pattern (EXTREME_VOTES[1]) reaches p = 1 exactly.
ALL_LOSSES = [
    pytest.param(SoftmaxCE(), ONE_HOT, id="softmax_ce"),
    pytest.param(SoftmaxCE(weights=PW), ONE_HOT, id="softmax_ce_weighted"),
    pytest.param(SigmoidBCE(), MULTI, id="sigmoid_bce"),
    pytest.param(SigmoidBCE(pos_weights=PW, neg_weights=NW), MULTI, id="sigmoid_bce_pos_neg"),
    pytest.param(MSE(), REAL, id="mse"),
    pytest.param(MAE(), REAL, id="mae"),
    pytest.param(Huber(), REAL, id="huber"),
    pytest.param(ASL(), MULTI, id="asl"),
    pytest.param(SCE(), ONE_HOT, id="sce"),
    pytest.param(Tversky(), MULTI, id="tversky"),
    pytest.param(FocalBCE(), MULTI, id="focal_bce"),
    pytest.param(FocalCE(), ONE_HOT, id="focal_ce"),
    pytest.param(FocalCE(gamma=0.5), ONE_HOT, id="focal_ce_gamma0.5"),
    pytest.param(FocalCE(gamma=0.0), ONE_HOT, id="focal_ce_gamma0"),
    pytest.param(ASL(gamma_pos=0.5), MULTI, id="asl_gamma_pos0.5"),
    pytest.param(CumulativeLogitLoss(4, CL_THR), LEVELS, id="cumulative_logit"),
]
EXTREME_VOTES = [
    np.zeros(C),
    np.array([1e13, -1e13, 0.0, 0.0]),
    np.full(C, -1e13),
    np.full(C, 1e13),
    np.array([1e13, 1e13, -1e13, -1e13]),
]


@pytest.mark.parametrize("loss, y", ALL_LOSSES)
@pytest.mark.parametrize("votes", EXTREME_VOTES, ids=["zero", "split", "all_neg", "all_pos", "mixed"])
def test_activation_loss_and_gradient_stay_finite_for_finite_votes(device, loss, y, votes):
    """Votes reach about max_weight * n_clauses (1e13 at defaults). Every act x loss must stay finite there
    (softmax max-shift, expf overflow, powf(0, gamma-1), 1/(D*D)). NaN or inf here would silently poison every weight."""
    tm = guided("multi", device, n_classes=C, act_loss=loss)
    y_hat, got_loss, grad = act_loss_grad(tm, votes, y)
    assert np.all(np.isfinite(y_hat)) and np.isfinite(got_loss) and np.all(np.isfinite(grad))


def test_cumulative_logit_thresholds_from_Y_reproduce_the_level_frequencies_at_z_zero():
    """With thresholds from `from_Y`, z = 0 gives each level its smoothed training frequency."""
    rng = np.random.default_rng(0)
    levels = rng.choice(5, size=(200, 3), p=[0.4, 0.3, 0.15, 0.1, 0.05])
    loss = CumulativeLogitLoss.from_Y(4, levels / 4)
    counts = np.bincount(levels.ravel(), minlength=5) + 0.5
    at_least = np.concatenate([[1.0], scipy_special.expit(-loss.logit_thresholds), [0.0]])
    assert np.all(np.diff(loss.logit_thresholds) > 0)
    assert np.allclose(at_least[:-1] - at_least[1:], counts / counts.sum())


def test_cumulative_logit_thresholds_must_match_n_levels():
    with pytest.raises(AssertionError, match="n_levels = 5"):
        CumulativeLogitLoss(5, CL_THR)


def _kernels(tm):
    return tm.dev.cu if is_cuda(tm) else tm.dev.lib


MODEL_ARRAYS = ("ta_states", "clause_weights", "patch_weights", "packed_clauses")


def test_new_logit_thresholds_recompile_on_the_next_infer_and_keep_the_model(device):
    """Kernels recompile only when the generated loss code changed; the model arrays stay, not copied."""
    loss = CumulativeLogitLoss(4, CL_THR)
    tm = guided("multi", device, n_classes=C, act_loss=loss)
    X = np.zeros((2, 4), dtype=np.uint8)
    arrays = {name: getattr(tm.dev, name) for name in MODEL_ARRAYS}
    kernels = _kernels(tm)

    tm.infer(X)
    assert _kernels(tm) is kernels, "recompiled without a change"

    rng = np.random.default_rng(2)
    loss.set_logit_thresholds(CumulativeLogitLoss.from_Y(4, rng.integers(0, 5, size=(300, C)) / 4).logit_thresholds)
    tm.infer(X)
    assert _kernels(tm) is not kernels, "new thresholds not compiled"

    for name, arr in arrays.items():
        assert getattr(tm.dev, name) is arr, f"{name} was replaced"
    ref = float(_cumulative_logit(loss.logit_thresholds)(_t(Z), _t(LEVELS)))
    _, got_loss, _ = act_loss_grad(tm, Z * norm(tm), LEVELS)
    assert got_loss == pytest.approx(ref, rel=2e-4, abs=1e-5)


def test_thresholds_edited_in_place_are_picked_up_and_checked(device):
    loss = CumulativeLogitLoss(4, CL_THR)
    tm = guided("multi", device, n_classes=C, act_loss=loss)
    kernels = _kernels(tm)

    loss.logit_thresholds[0] = -2.0
    tm.dev._sync_kernels()
    assert _kernels(tm) is not kernels
    ref = float(_cumulative_logit(loss.logit_thresholds)(_t(Z), _t(LEVELS)))
    _, got_loss, _ = act_loss_grad(tm, Z * norm(tm), LEVELS)
    assert got_loss == pytest.approx(ref, rel=2e-4, abs=1e-5)

    loss.logit_thresholds[0] = 5.0
    with pytest.raises(AssertionError, match="strictly increasing"):
        tm.dev._sync_kernels()


def test_fit_with_force_recompile_recompiles_without_a_change(device):
    tm = guided("multi", device, n_classes=C, act_loss=CumulativeLogitLoss(4, CL_THR))
    X, Y = np.zeros((2, 4), dtype=np.uint8), np.tile(LEVELS, (2, 1))
    kernels = _kernels(tm)
    tm.fit(X, Y)
    assert _kernels(tm) is kernels
    tm.fit(X, Y, force_recompile=True)
    assert _kernels(tm) is not kernels


def test_swapping_the_loss_resizes_the_loss_sums(device):
    """A loss with another number of `loss_sum_c` keys needs other loss sum buffers; fit still runs."""
    tm = guided("multi", device, n_classes=C, act_loss=CumulativeLogitLoss(4, CL_THR))
    tm.config.act_loss = Tversky()
    tm.fit(np.zeros((2, 4), dtype=np.uint8), np.tile(LEVELS, (2, 1)))
    n_sums = len(tm.config.act_loss.loss_sum_c)
    assert n_sums > 1
    assert tm.dev.buf.loss_sums.shape == (n_sums,)
    assert tm.dev.buf.loss_sums_per_class.shape == (n_sums, C)


def test_cumulative_logit_thresholds_must_match_per_output():
    with pytest.raises(AssertionError, match=r"shape \(n_classes, n_levels\)"):
        CumulativeLogitLoss(4, CL_THR, per_output=True)
    with pytest.raises(AssertionError, match=r"shape \(n_levels,\)"):
        CumulativeLogitLoss(4, CL_THR_PER_OUTPUT)
