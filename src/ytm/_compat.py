"""Models saved by an older ytm version are upgraded when they are loaded, so they work with the installed version.

- Every saved model records the ytm version that saved it. Models saved by ytm 1.0.x have no version and are
  treated as 1.0.
- Loading a model saved by a newer ytm than the installed one warns that it may not load correctly.
- A guided model saved by ytm 1.0.x with a custom ``ActLoss`` cannot be upgraded. Recreate the loss with the current
  ``ActLoss`` API, then load the model again.
- Upgrades from one major version are kept through the next, then removed: ytm 2.0 drops the upgrades for models
  saved by ytm 1.x. Before moving to 2.0, load and save such models again with the latest 1.x release.

Ideally, this should happen automatically and just work. But, in certain cases user intervention might be needed to
make older pickles compatible.
"""

import inspect
import warnings

import numpy as np

from . import __version__

# Nothing here is for users; the module docstring is shown in the docs.
__all__: list[str] = []


def _release(version: str) -> tuple[int, ...]:
    """Release numbers of a version string: ``"1.1.0.dev0"`` gives ``(1, 1, 0)``."""
    numbers = []
    for part in version.split("+")[0].split("."):
        if not part.isdigit():
            break
        numbers.append(int(part))

    return tuple(numbers)


def _rebuild_act_loss(old):
    """Current ``ActLoss`` of the same class, from the constructor arguments the old instance stored as attributes."""
    cls = type(old)
    if cls.__module__ != "ytm.guided.backends.act_loss":
        raise ValueError(
            f"Cannot upgrade the custom ActLoss {cls.__qualname__} of a model saved by ytm 1.0.x: recreate it with the "
            "current ActLoss API, then load the model again."
        )

    params = list(inspect.signature(cls.__init__).parameters)[1:]
    kwargs = {name: old.__dict__[name] for name in params if name in old.__dict__}

    return cls(**kwargs)


def _to_1_1_0(state: dict) -> None:
    cfg, params = state["config"], state["params"]

    # Clause weights became clause-major: (n_classes, n_clauses) to (n_clauses, n_classes).
    weights = np.asarray(params["clause_weights"])
    n_classes = cfg["n_classes"]
    is_clause_major = weights.shape[-1] == n_classes and weights.shape[0] != n_classes

    if not is_clause_major:
        params["clause_weights"] = np.ascontiguousarray(weights.T)

    # guided: fb_signal is ignored, and ActLoss is now defined with C expressions.
    cfg.pop("fb_signal", None)
    if "act_loss" in cfg and not hasattr(cfg["act_loss"], "loss_sum_c"):
        cfg["act_loss"] = _rebuild_act_loss(cfg["act_loss"])


_STEPS = [("1.1.0", _to_1_1_0)]


def migrate_state(state: dict) -> dict:
    """Upgrade ``state`` (from ``BaseTM.__getstate__``) in place to the current ytm version, and return it.

    Runs every step in ``_STEPS`` newer than the saved version, oldest first."""
    current = __version__
    saved = state.get("version", "1.0")

    if _release(saved) > _release(current):
        warnings.warn(f"Model saved by ytm {saved}, newer than the installed {current}; it may not load correctly.", stacklevel=3)

    for version, step in _STEPS:
        if _release(saved) < _release(version):
            step(state)

    state["version"] = current
    return state
