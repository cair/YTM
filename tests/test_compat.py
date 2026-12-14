"""Models pickled by older ytm versions load with the same outputs."""

import pickle
from pathlib import Path

import numpy as np
import pytest

import ytm
from ytm._compat import _rebuild_act_loss, _release

# Made with ytm 1.0.1: each entry has the model pickle and its `score(X)`, the class sums (tm) or the activated outputs
# (guided).
OLD_MODELS = Path(__file__).parent / "fixtures" / "ytm_1_0_1_models.pkl"


@pytest.mark.parametrize("name", ["tm_multi", "tm_reg", "g_multi", "g_multiout", "g_reg"])
def test_models_saved_by_1_0_1_give_the_same_outputs(name):
    old = pickle.loads(OLD_MODELS.read_bytes())
    tm = pickle.loads(old[name]["pickle"])
    out = tm.infer(old["X"])

    if name.startswith("tm"):
        new = out.v
    else:
        new = out.y_pred[:, None] if out.y_prob is None else out.y_prob
    np.testing.assert_array_equal(new, old[name]["score"])
    assert tm.get_weights().shape == old[name]["weights"].shape[::-1]


def test_saved_state_records_the_current_version():
    from ytm.tm import MultiClassTM

    state = MultiClassTM(4, 10.0, 1.0, (4, 1, 1), 2).__getstate__()

    assert state["version"] == ytm.__version__


def test_clause_major_weights_stamped_with_an_old_version_are_not_transposed():
    from ytm.tm import MultiClassTM

    tm = MultiClassTM(6, 10.0, 1.0, (4, 1, 1), 3)
    state = tm.__getstate__()
    state["version"] = "1.0.1"

    loaded = MultiClassTM.__new__(MultiClassTM)
    loaded.__setstate__(state)

    np.testing.assert_array_equal(loaded.get_weights(), tm.get_weights())


def test_custom_act_loss_cannot_be_upgraded():
    class Custom:
        pass

    with pytest.raises(ValueError, match="custom ActLoss"):
        _rebuild_act_loss(Custom())


def test_release_ignores_pre_and_local_parts():
    assert _release("1.1.0.dev0") == _release("1.1.0+local") == (1, 1, 0)
    assert _release("1.0.1") < _release("1.1.0.dev0")
