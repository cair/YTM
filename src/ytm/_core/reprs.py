"""Short reprs in the form of the constructor call, with arguments left out where they equal their default."""

import inspect
from dataclasses import MISSING, fields

import numpy as np

# Arrays with more elements are shown as their shape and dtype.
_ARRAY_MAX = 8


def _value(v) -> str:
    """``repr(v)``, or shape and dtype for large arrays."""
    if isinstance(v, np.ndarray) and v.size > _ARRAY_MAX:
        return f"<ndarray shape={v.shape} dtype={v.dtype}>"
    return repr(v)


def call_repr(name: str, args: dict, defaults: dict) -> str:
    """``name(k=v, ...)`` with each argument that has no default or differs from it."""
    shown = [f"{k}={_value(v)}" for k, v in args.items() if k not in defaults or _value(v) != _value(defaults[k])]
    return f"{name}({', '.join(shown)})"


def init_repr(obj) -> str:
    """Repr of ``obj`` from its constructor arguments, read back from the attributes of the same name."""
    params = list(inspect.signature(type(obj).__init__).parameters.values())[1:]
    params = [p for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and hasattr(obj, p.name)]

    args = {p.name: getattr(obj, p.name) for p in params}
    defaults = {p.name: p.default for p in params if p.default is not p.empty}
    return call_repr(type(obj).__name__, args, defaults)


def dataclass_args(obj) -> tuple[dict, dict]:
    """Constructor arguments of a dataclass instance, and the defaults of those that have one."""
    args, defaults = {}, {}
    for f in fields(obj):
        if not f.init:
            continue

        args[f.name] = getattr(obj, f.name)
        if f.default is not MISSING:
            defaults[f.name] = f.default
        elif f.default_factory is not MISSING:
            defaults[f.name] = f.default_factory()

    return args, defaults
