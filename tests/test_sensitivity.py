"""vote_sensitivity and loss_sensitivity: change of the class sums and of the loss of each sample when one input
feature is set to each of its values.

The oracle runs every changed copy of a sample through decision_function, and for the loss through the compiled loss.
Weights are integers, so the votes are exact and can be recovered from decision_function * NORM.
"""

import numpy as np
import pytest

from ytm import tm as plain
from ytm.guided import BinaryTM, MultiClassTM, MultiOutputTM, RegressionTM
from ytm.guided.backends.act_loss import MSE, CumulativeLogitLoss, SigmoidBCE, SoftmaxCE

from .support import act_loss_grad, host, norm, set_clauses, set_ta_states, set_weights

CL_THR = [-1.0, 0.0, 0.5, 2.0]


def make_model(kind, device, dim=(6,), n_clauses=40, n_classes=3, **kw):
    if kind == "multiclass":
        return MultiClassTM(n_clauses, 1.0, dim, n_classes, act_loss=SoftmaxCE(), device=device, **kw)
    if kind == "binary":
        return BinaryTM(n_clauses, 1.0, dim, device=device, **kw)
    if kind == "multioutput":
        return MultiOutputTM(n_clauses, 1.0, dim, n_classes, act_loss=SigmoidBCE(), device=device, **kw)
    if kind == "cumulative_logit":
        return MultiOutputTM(n_clauses, 1.0, dim, n_classes, act_loss=CumulativeLogitLoss(4, CL_THR), device=device, **kw)
    assert kind == "regression"
    return RegressionTM(n_clauses, 1.0, dim, act_loss=MSE(), device=device, **kw)


def targets(kind, N, n_classes, rng):
    if kind in ("multiclass", "binary"):
        return rng.integers(0, 2 if kind == "binary" else n_classes, size=N)
    if kind == "cumulative_logit":
        return rng.integers(0, len(CL_THR) + 1, size=(N, n_classes)) / len(CL_THR)
    if kind == "regression":
        return rng.normal(size=N) * 3  # also outside [0, 1]
    return rng.integers(0, 2, size=(N, n_classes)).astype(np.float32)


def randomize(tm, max_lits=6, seed=0):
    """Clauses of 1..max_lits random literals, clause 0 empty, clause 1 a contradiction; integer weights."""
    cfg = tm.config
    rng = np.random.default_rng(seed)
    states = np.full((cfg._total_clauses, cfg._n_literals), cfg._include_state - 1)
    for c in range(2, cfg._total_clauses):
        states[c, rng.choice(cfg._n_literals, size=rng.integers(1, max_lits + 1), replace=False)] = cfg._include_state
    states[1, [0, cfg._n_literals // 2]] = cfg._include_state  # first literal and its negation
    set_ta_states(tm, states)
    set_weights(tm, rng.integers(-3, 4, size=host(tm, tm.dev.clause_weights).shape))
    return tm


def random_X(tm, N, rng):
    """Raw inputs in [feat_mins, feat_maxs] per feature, flat (N, F)."""
    cfg = tm.config
    lo, hi = cfg._feat_mins.astype(np.int64), cfg._feat_maxs.astype(np.int64)
    return (lo + np.floor(rng.random((N, len(lo))) * (hi - lo + 1))).astype(np.int64)


def brute_loss_sensitivity(tm, X, Y) -> np.ndarray:
    """(N, F, V + 1): loss with feature f set to v (after feat_mins), minus the loss of the unchanged sample."""
    cfg = tm.config
    X = np.asarray(X).reshape(len(X), -1)
    N, F = X.shape
    lo = cfg._feat_mins.astype(np.int64)
    n_values = (cfg._feat_maxs - cfg._feat_mins).astype(np.int64) + 1
    Yp = np.asarray(cfg.prepare_Y(Y), dtype=np.float32)
    feats = np.repeat(np.arange(F), n_values)
    values = np.concatenate([np.arange(k) for k in n_values])

    def losses(Xs, y):
        votes = np.rint(tm.decision_function(Xs) * norm(tm))
        return np.array([act_loss_grad(tm, v, y)[1] for v in votes])

    out = np.full((N, F, int(n_values.max())), np.nan, dtype=np.float32)
    for n in range(N):
        copies = np.repeat(X[n : n + 1], len(feats) + 1, axis=0)
        copies[np.arange(len(feats)), feats] = lo[feats] + values  # last row unchanged
        L = losses(copies, Yp[n])
        out[n, feats, values] = L[:-1] - L[-1]
    return out


def assert_matches_brute(tm, X, Y):
    want = brute_loss_sensitivity(tm, X, Y)
    got = tm.loss_sensitivity(X, Y)
    assert got.shape == want.shape
    assert got.dtype == np.float32
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    scale = max(1.0, float(np.nanmax(np.abs(want))))
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5 * scale)


def test_oracle_on_a_hand_built_clause():
    """One clause x_0 and not x_1, weight 1, NORM 1, MSE: loss = (y - z)^2, z = 1 when the clause fires."""
    tm = RegressionTM(1, 1.0, (3,), act_loss=MSE(), negative_clauses=False)
    set_clauses(tm, {0: [0, 3 + 1]})
    set_weights(tm, [[1.0]])
    X = np.array([[1, 0, 0], [0, 0, 0], [1, 1, 0]])
    Y = np.array([1.0, 1.0, 0.0])
    want = np.zeros((3, 3, 2), dtype=np.float32)
    want[0, 0, 0] = want[0, 1, 1] = 1.0  # fires: x_0 = 0 or x_1 = 1 stops it, z 1 -> 0, loss 0 -> 1
    want[1, 0, 1] = -1.0  # x_0 = 1 starts it, z 0 -> 1, loss 1 -> 0
    want[2, 1, 0] = 1.0  # x_1 = 0 starts it, z 0 -> 1, loss 0 -> 1
    np.testing.assert_allclose(brute_loss_sensitivity(tm, X, Y), want, atol=1e-6)


def test_hand_built_clause(device):
    tm = RegressionTM(1, 1.0, (3,), act_loss=MSE(), negative_clauses=False, device=device)
    set_clauses(tm, {0: [0, 3 + 1]})
    set_weights(tm, [[1.0]])
    X = np.array([[1, 0, 0], [0, 0, 0], [1, 1, 0]])
    Y = np.array([1.0, 1.0, 0.0])
    assert_matches_brute(tm, X, Y)


@pytest.mark.parametrize("kind", ["multiclass", "binary", "multioutput", "cumulative_logit", "regression"])
def test_binary_inputs_match_brute_force(device, kind):
    rng = np.random.default_rng(1)
    tm = randomize(make_model(kind, device))
    X = random_X(tm, 8, rng)
    assert_matches_brute(tm, X, targets(kind, 8, tm.config.n_classes, rng))


@pytest.mark.parametrize("kind", ["multiclass", "multioutput", "regression"])
def test_discrete_inputs_match_brute_force(device, kind):
    """Thermometer features with different ranges, including one binary feature and a nonzero feat_mins."""
    rng = np.random.default_rng(2)
    tm = randomize(make_model(kind, device, dim=(4,), feat_mins=[0, 2, 0, 0], feat_maxs=[1, 5, 8, 4]))
    X = random_X(tm, 6, rng)
    assert_matches_brute(tm, X, targets(kind, 6, tm.config.n_classes, rng))


def test_shape_padding_and_zero_at_the_current_value(device):
    tm = randomize(make_model("multioutput", device, dim=(4,), feat_mins=[0, 2, 0, 0], feat_maxs=[1, 5, 8, 4]))
    rng = np.random.default_rng(3)
    X = random_X(tm, 5, rng)
    out = tm.loss_sensitivity(X, targets("multioutput", 5, 3, rng))
    assert out.shape == (5, 4, 9)
    n_values = np.array([2, 4, 9, 5])
    padded = np.arange(9)[None, :] >= n_values[:, None]  # (F, V + 1)
    assert np.isnan(out[:, padded]).all()
    assert not np.isnan(out[:, ~padded]).any()
    current = X - np.array([0, 2, 0, 0])
    np.testing.assert_array_equal(out[np.arange(5)[:, None], np.arange(4)[None, :], current], 0.0)


def test_binary_inputs_give_two_values(device):
    tm = randomize(make_model("multiclass", device, dim=(2, 3, 1)))
    rng = np.random.default_rng(4)
    X = rng.integers(0, 2, size=(4, 2, 3, 1))
    assert tm.loss_sensitivity(X, targets("multiclass", 4, 3, rng)).shape == (4, 6, 2)


def test_leaves_the_model_unchanged(device):
    tm = randomize(make_model("multioutput", device))
    rng = np.random.default_rng(5)
    ta, w = host(tm, tm.dev.ta_states).copy(), host(tm, tm.dev.clause_weights).copy()
    tm.loss_sensitivity(random_X(tm, 4, rng), targets("multioutput", 4, 3, rng))
    np.testing.assert_array_equal(host(tm, tm.dev.ta_states), ta)
    np.testing.assert_array_equal(host(tm, tm.dev.clause_weights), w)


def test_convolution_is_not_implemented(device):
    tm = MultiClassTM(10, 1.0, (4, 4, 1), 3, patch_dim=(2, 2), device=device)
    with pytest.raises(NotImplementedError):
        tm.loss_sensitivity(np.zeros((2, 4, 4, 1), dtype=np.uint8), np.array([0, 1]))


def brute_vote_sensitivity(tm, X) -> np.ndarray:
    """(N, F, V + 1, n_classes): decision_function with feature f set to v (after feat_mins), minus the unchanged one."""
    cfg = tm.config
    X = np.asarray(X).reshape(len(X), -1)
    N, F = X.shape
    lo = cfg._feat_mins.astype(np.int64)
    n_values = (cfg._feat_maxs - cfg._feat_mins).astype(np.int64) + 1
    feats = np.repeat(np.arange(F), n_values)
    values = np.concatenate([np.arange(k) for k in n_values])

    out = np.full((N, F, int(n_values.max()), cfg.n_classes), np.nan, dtype=np.float32)
    for n in range(N):
        copies = np.repeat(X[n : n + 1], len(feats) + 1, axis=0)
        copies[np.arange(len(feats)), feats] = lo[feats] + values  # last row unchanged
        v = tm.decision_function(copies)
        out[n, feats, values] = v[:-1] - v[-1]
    return out


def assert_votes_match_brute(tm, X):
    want = brute_vote_sensitivity(tm, X)
    got = tm.vote_sensitivity(X)
    assert got.shape == want.shape
    assert got.dtype == np.float32
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def make_plain(device, dim=(6,), n_clauses=40, n_classes=3, **kw):
    return plain.MultiClassTM(n_clauses, 10.0, 1.0, dim, n_classes, device=device, **kw)


DISCRETE = {"dim": (4,), "feat_mins": [0, 2, 0, 0], "feat_maxs": [1, 5, 8, 4]}


@pytest.mark.parametrize("inputs", ["binary", "discrete"])
@pytest.mark.parametrize("coalesced", [True, False])
@pytest.mark.parametrize("n_classes", [3, 40])
def test_votes_match_brute_force_guided(device, inputs, coalesced, n_classes):
    rng = np.random.default_rng(6)
    kw = DISCRETE if inputs == "discrete" else {}
    tm = randomize(make_model("multioutput", device, n_classes=n_classes, coalesced=coalesced, **kw))
    assert_votes_match_brute(tm, random_X(tm, 6, rng))


@pytest.mark.parametrize("inputs", ["binary", "discrete"])
@pytest.mark.parametrize("coalesced", [True, False])
@pytest.mark.parametrize("n_classes", [3, 40])
def test_votes_match_brute_force_plain(device, inputs, coalesced, n_classes):
    rng = np.random.default_rng(7)
    kw = DISCRETE if inputs == "discrete" else {}
    tm = randomize(make_plain(device, n_classes=n_classes, coalesced=coalesced, **kw))
    assert_votes_match_brute(tm, random_X(tm, 6, rng))


def test_votes_shape_padding_and_zero_at_the_current_value(device):
    tm = randomize(make_plain(device, **DISCRETE))
    rng = np.random.default_rng(8)
    X = random_X(tm, 5, rng)
    out = tm.vote_sensitivity(X)
    assert out.shape == (5, 4, 9, 3)
    n_values = np.array([2, 4, 9, 5])
    padded = np.arange(9)[None, :] >= n_values[:, None]  # (F, V + 1)
    assert np.isnan(out[:, padded]).all()
    assert not np.isnan(out[:, ~padded]).any()
    current = X - np.array([0, 2, 0, 0])
    np.testing.assert_array_equal(out[np.arange(5)[:, None], np.arange(4)[None, :], current], 0.0)


def test_votes_convolution_is_not_implemented(device):
    tm = make_plain(device, dim=(4, 4, 1), patch_dim=(2, 2))
    with pytest.raises(NotImplementedError):
        tm.vote_sensitivity(np.zeros((2, 4, 4, 1), dtype=np.uint8))
