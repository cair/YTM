"""Public inference API: `infer`, `decision_function`, `predict_proba`, `predict`, and the deprecated `score`."""

import numpy as np
import pytest

from .support import discrete, guided

MODELS = [("discrete", "multi"), ("discrete", "binary"), ("guided", "multi"), ("guided", "binary")]


def _fitted(family: str, kind: str, device: str):
    tm = (discrete if family == "discrete" else guided)(kind, device)
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(40, 4), dtype=np.uint32)
    Y = rng.integers(0, 2 if kind == "binary" else tm.config.n_classes, size=40)
    for _ in range(2):
        tm.fit(X, Y)
    return tm, X


@pytest.mark.parametrize(("family", "kind"), MODELS)
def test_infer_matches_the_single_methods(device, family, kind):
    tm, X = _fitted(family, kind, device)
    out = tm.infer(X)

    assert out._fields == ("y_pred", "y_prob", "v")
    assert out.v.shape == out.y_prob.shape == (len(X), tm.config.n_classes)
    np.testing.assert_array_equal(out.y_pred, tm.predict(X))
    np.testing.assert_array_equal(out.y_prob, tm.predict_proba(X))
    np.testing.assert_array_equal(out.v, tm.decision_function(X))
    np.testing.assert_array_equal(out.v, tm.calc_class_sums(X))


@pytest.mark.parametrize("kind", ["multi", "binary"])
def test_discrete_y_prob_is_v_rescaled_from_T_range(device, kind):
    tm, X = _fitted("discrete", kind, device)
    out = tm.infer(X)
    t_min, t_max = tm.config._T_min, tm.config._T_max

    np.testing.assert_allclose(out.y_prob, (np.clip(out.v, t_min, t_max) - t_min) / (t_max - t_min), atol=1e-6)


def test_discrete_clip_bounds_v_to_T_range(device):
    tm, X = _fitted("discrete", "multi", device)
    v = tm.decision_function(X)

    np.testing.assert_array_equal(tm.decision_function(X, clip=True), np.clip(v, tm.config._T_min, tm.config._T_max))
    np.testing.assert_array_equal(tm.calc_class_sums(X, clip=True), tm.decision_function(X, clip=True))


@pytest.mark.parametrize(("family", "key"), [("discrete", "v"), ("guided", "y_prob")])
def test_multiclass_predict_is_argmax(device, family, key):
    tm, X = _fitted(family, "multi", device)

    np.testing.assert_array_equal(tm.predict(X), np.argmax(getattr(tm.infer(X), key), axis=1))


@pytest.mark.parametrize(("family", "key", "default", "custom"), [("discrete", "v", 0.0, 2.0), ("guided", "y_prob", 0.5, 0.8)])
def test_binary_predict_uses_the_given_or_default_threshold(device, family, key, default, custom):
    tm, X = _fitted(family, "binary", device)
    col = getattr(tm.infer(X), key)[:, 0]

    np.testing.assert_array_equal(tm.predict(X), (col > default).astype(np.uint32))
    np.testing.assert_array_equal(tm.predict(X, decision_threshold=custom), (col > custom).astype(np.uint32))


@pytest.mark.parametrize("kind", ["multiout", "binary"])
def test_guided_predict_without_threshold_raises(device, kind):
    from ytm.guided.backends.act_loss import SigmoidBCE

    loss = SigmoidBCE()
    loss.set_decision_threshold(None)
    tm = guided(kind, device, act_loss=loss) if kind == "binary" else _multiout(device, loss)
    X = np.zeros((3, 4), dtype=np.uint32)
    out = tm.infer(X)

    assert out.y_pred is None
    np.testing.assert_array_equal(out.y_prob, tm.predict_proba(X))
    np.testing.assert_array_equal(out.v, tm.decision_function(X))
    with pytest.raises(ValueError, match="decision threshold of SigmoidBCE is None"):
        tm.predict(X)
    assert tm.predict(X, decision_threshold=0.5).shape[0] == len(X)


def _multiout(device, loss):
    from ytm.guided import MultiOutputTM

    return MultiOutputTM(4, 1.0, (4, 1, 1), 3, act_loss=loss, seed=1, device=device)


def test_regressors_have_no_prediction_probabilities(device):
    from ytm import guided as g
    from ytm import tm as t

    X = np.zeros((3, 4), dtype=np.uint32)
    for reg in (t.RegressionTM(4, 10, 1.0, (4, 1, 1), (0.0, 1.0), device=device), g.RegressionTM(4, 1.0, (4, 1, 1), device=device)):
        out = reg.infer(X)

        assert out.y_prob is None
        np.testing.assert_array_equal(out.y_pred, reg.predict(X))
        with pytest.raises(NotImplementedError):
            reg.predict_proba(X)


@pytest.mark.parametrize(("family", "method"), [("discrete", "decision_function"), ("guided", "predict_proba")])
def test_score_warns_and_matches_its_replacement(device, family, method):
    tm, X = _fitted(family, "multi", device)

    with pytest.warns(FutureWarning, match="`score` is deprecated"):
        scores = tm.score(X)
    np.testing.assert_array_equal(scores, getattr(tm, method)(X))
