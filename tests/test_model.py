import copy
import ctypes
import pickle
import warnings

import numpy as np
import pytest

from .conftest import DEVICES
from .support import discrete, guided, set_clauses, set_weights


def _data(n=120, f=16, classes=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n, f), dtype=np.int32)
    Y = ((X[:, : f // 2].sum(1) > X[:, f // 2 :].sum(1)).astype(int) + (X[:, 0] == 1)) % classes
    return X, Y


def _trained(make, device, epochs=4):
    X, Y = _data()
    tm = make(device)
    for _ in range(epochs):
        tm.fit(X, Y)
    fresh = make(device)
    # discrete learns through TA states; guided may move only weights or only states, so either counts as "training did something"
    assert not np.array_equal(tm.get_ta_states(), fresh.get_ta_states()) or not np.array_equal(tm.get_weights(), fresh.get_weights())
    return tm, X


def _discrete(device):
    return discrete("multi", device, n_clauses=32, T=30.0, s=5.0, dim=(4, 4, 1), n_classes=3, feat_maxs=1)


def _guided(device):
    return guided("multi", device, n_clauses=32, s=5.0, dim=(4, 4, 1), n_classes=3, feat_maxs=1)


@pytest.mark.parametrize("make", [_discrete, _guided], ids=["discrete", "guided"])
@pytest.mark.parametrize("clone", [pickle, copy], ids=["pickle", "deepcopy"])
def test_predictions_survive_a_round_trip(device, make, clone):
    """A trained model, not a fresh one: an untrained one hides anything that confuses initial arrays with loaded ones."""
    tm, X = _trained(make, device)
    back = pickle.loads(pickle.dumps(tm)) if clone is pickle else copy.deepcopy(tm)
    assert np.array_equal(back.predict(X), tm.predict(X))


def test_the_c_side_sees_the_loaded_arrays():
    """Comparing python arrays is not enough: `load_state_dict` once left the ctypes pointers on the old buffers."""
    tm, _ = _trained(_discrete, "cpu:1")
    back = pickle.loads(pickle.dumps(tm))
    for name in ("ta_states", "clause_weights", "patch_weights"):
        arr, ptr = getattr(back.dev, name), getattr(back.dev, f"p_{name}")
        assert arr.ctypes.data == ctypes.cast(ptr, ctypes.c_void_p).value, name


def test_predictions_survive_a_device_move():
    """`to("cpu:2")` rebuilds the device and loads the state; predictions must not change."""
    tm, X = _trained(_discrete, "cpu:1")
    before = tm.predict(X)
    moved = pickle.loads(pickle.dumps(tm))
    moved.to("cpu:2")
    assert moved.device_config.device == "cpu:2"
    assert np.array_equal(moved.predict(X), before)


@pytest.mark.skipif("cuda" not in DEVICES, reason="no usable cuda device")
def test_cpu_and_cuda_agree_on_the_same_state():
    """Same TA states and weights must give the same votes on both backends (float32 reduction noise only)."""
    tm, X = _trained(_discrete, "cpu:1")
    on_gpu = pickle.loads(pickle.dumps(tm))
    on_gpu.to("cuda")
    assert np.allclose(on_gpu.decision_function(X), tm.decision_function(X), atol=1e-4)
    assert np.array_equal(on_gpu.predict(X), tm.predict(X))


def test_a_reloaded_model_continues_its_rng_instead_of_replaying():
    """Both generators are stored as `bit_generator.state`; reseeding would replay shuffles and drop masks."""
    tm, _ = _trained(_discrete, "cpu:1")
    fresh = _discrete("cpu:1")
    assert tm._rng.bit_generator.state != fresh._rng.bit_generator.state  # training advanced both generators
    assert tm.dev._rng.bit_generator.state != fresh.dev._rng.bit_generator.state
    a, b = pickle.loads(pickle.dumps(tm)), pickle.loads(pickle.dumps(tm))
    assert a._rng.bit_generator.state == tm._rng.bit_generator.state
    assert a.dev._rng.bit_generator.state == tm.dev._rng.bit_generator.state
    assert np.array_equal(a._rng.random(5), b._rng.random(5))


def test_loading_state_invalidates_the_packed_clauses(device):
    """Packed clauses are cached; `load_state_dict` must mark them stale or predictions keep using the old clause."""
    tm = discrete("multi", device)
    set_weights(tm, np.array([[3, 0], [0, 0], [0, 0], [0, 0]]))
    set_clauses(tm, {0: [0]})
    X = np.array([[1, 0, 0, 0]])
    assert tm.decision_function(X)[0, 0] == 3  # packs the clause "x0"
    state = tm.dev.get_state_dict()
    state["ta_states"] = state["ta_states"].copy()
    state["ta_states"][0, :] = tm.config._include_state - 1
    state["ta_states"][0, 1] = tm.config._include_state  # now the clause is "x1"
    tm.dev.load_state_dict(state)
    assert tm.decision_function(X)[0, 0] == 0  # no force_repack: the load itself must have invalidated the pack


def test_set_ta_states_helper_invalidates_the_pack(device):
    """The test helper's own contract: hand-set states must show up in the next score without `force_repack`."""
    tm = discrete("multi", device)
    set_weights(tm, np.array([[3, 0], [0, 0], [0, 0], [0, 0]]))
    set_clauses(tm, {0: [0]})
    X = np.array([[0, 0, 0, 0]])
    assert tm.decision_function(X)[0, 0] == 0
    set_clauses(tm, {})
    assert tm.decision_function(X)[0, 0] == 3


@pytest.mark.parametrize("make", [_discrete, _guided], ids=["discrete", "guided"])
@pytest.mark.parametrize("chunk", [1, 7])
def test_chunked_fit_matches_whole_fit(device, make, chunk, monkeypatch):
    X, Y = _data()
    whole, chunked = make(device), make(device)
    monkeypatch.setattr(chunked.dev, "_chunk_size", lambda N, bytes_per_smp: chunk)
    loads = []
    load_chunk = chunked.dev.buf.load_chunk
    monkeypatch.setattr(chunked.dev.buf, "load_chunk", lambda start, end: (loads.append((start, end)), load_chunk(start, end)))
    for _ in range(2):
        assert whole.fit(X, Y, clause_drop_p=0.2) == chunked.fit(X, Y, clause_drop_p=0.2)
    assert len(loads) == 2 * -(-X.shape[0] // chunk)
    np.testing.assert_array_equal(whole.get_ta_states(), chunked.get_ta_states())
    np.testing.assert_array_equal(whole.get_weights(), chunked.get_weights())


@pytest.mark.parametrize("make", [_discrete, _guided], ids=["discrete", "guided"])
def test_auto_batched_inference_matches_one_batch(device, make, monkeypatch):
    tm, X = _trained(make, device)
    target = np.zeros(X.shape[0], dtype=np.int32)
    whole = (tm.decision_function(X), tm.transform(X), tm.transform_patchwise(X), tm.wac(X, target, +1))
    monkeypatch.setattr(tm.dev, "_chunk_size", lambda N, bytes_per_smp: 7)
    batched = (tm.decision_function(X), tm.transform(X), tm.transform_patchwise(X), tm.wac(X, target, +1))
    for a, b in zip(whole, batched, strict=True):
        np.testing.assert_array_equal(a, b)


def _soft_xy(n_classes):
    rng = np.random.default_rng(0)
    X = (rng.random((40, 4)) < 0.5).astype(np.uint32)
    Y = rng.random((40, n_classes)).astype(np.float32)
    return X, Y / Y.sum(axis=1, keepdims=True) if n_classes > 1 else Y


@pytest.mark.parametrize("kind", ["binary", "multi"])
def test_guided_soft_targets_fit_like_fit_epoch(device, kind):
    a, b = guided(kind, device), guided(kind, device)
    X, Y = _soft_xy(a.config.n_classes)
    a.fit(X, Y[:, 0] if kind == "binary" else Y, shuffle=False)
    b.fit_epoch(b.config.prepare_X(X), Y, 0.0, False, lr=b.config.lr, lambda_=b.config.lambda_)
    for arr in ("ta_states", "clause_weights"):
        assert np.array_equal(np.asarray(a.dev._to_host(getattr(a.dev, arr))), np.asarray(b.dev._to_host(getattr(b.dev, arr))))


@pytest.mark.parametrize("bad", [1.5, -0.1, np.nan])
def test_guided_targets_outside_unit_interval_rejected(bad):
    tm = guided("multi")
    X, Y = _soft_xy(tm.config.n_classes)
    Y[3, 1] = bad
    with pytest.raises(AssertionError, match=r"Targets must be in \[0, 1\]"):
        tm.fit(X, Y)


def test_sample_ta_init_picks_soft_targets_by_threshold():
    from ytm import SampleTAInit

    X, Y = _soft_xy(3)
    a = guided("multi", n_clauses=8, coalesced=False, ta_init=SampleTAInit(X, Y))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        b = guided("multi", n_clauses=8, coalesced=False, ta_init=SampleTAInit(X, (Y >= 0.5).astype(np.float32)))
    assert np.array_equal(np.asarray(a.dev.ta_states), np.asarray(b.dev.ta_states))


def test_softmax_targets_not_summing_to_one_warn_and_fit():
    tm = guided("multi")
    X, Y = _soft_xy(tm.config.n_classes)
    with pytest.warns(UserWarning, match="do not sum to 1"):
        tm.fit(X, Y * 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tm.fit(X, Y)


def _dropped_literals(tm, fids):
    cfg = tm.config
    half = cfg._n_literals // 2
    lits = []
    for fid in fids:
        start = cfg._n_position_feats + int(cfg._literal_offsets[fid])
        end = cfg._n_position_feats + int(cfg._literal_offsets[fid + 1])
        lits += list(range(start, end))
        if cfg.negated_literals:
            lits += list(range(half + start, half + end))
    return np.array(lits)


@pytest.mark.parametrize("feat_maxs", [1, 3], ids=["binary", "thermometer"])
def test_feature_drop_survives_a_kernel_recompile(device, feat_maxs):
    rng = np.random.default_rng(0)
    X = rng.integers(0, feat_maxs + 1, size=(120, 16), dtype=np.int32)
    Y = rng.integers(0, 3, size=120)
    tm = guided("multi", device, n_clauses=32, s=5.0, dim=(4, 4, 1), n_classes=3, feat_maxs=feat_maxs, ta_init="random")
    fids = [0, 5]
    lits = _dropped_literals(tm, fids)
    tm.dev.set_feat_drop(fids, 1)
    before = tm.get_ta_states()[..., lits]

    for _ in range(3):
        tm.fit(X, Y, force_recompile=True)

    after = tm.get_ta_states()
    assert np.array_equal(after[..., lits], before), "dropped literals changed after a recompile"
