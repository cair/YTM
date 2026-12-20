"""Progress bar settings for YTM.

YTM shows a tqdm progress bar during ``fit`` and inference (``predict``, ``transform``, ``wac``, ...). The tqdm
options used for every bar live in ``KWARGS``. Change them with ``set_config``, or turn the bars off with
``disable`` or the ``TQDM_DISABLE`` environment variable. ``bar`` wraps any iterable in a progress bar with
these settings.

``TQDM_DISABLE`` is read once, at import. Any value other than ``0``, ``false``, ``False`` or empty turns the bars
off.
"""

from tqdm import tqdm

from . import _env

__all__ = ["KWARGS", "bar", "disable", "set_config"]

KWARGS: dict = {
    "leave": False,
    "dynamic_ncols": True,
    "bar_format": "{desc}: {percentage:3.0f}% {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
    "disable": _env.TQDM_DISABLE.get("0") not in ("0", "", "false", "False"),
}
"""tqdm options used for every YTM progress bar."""


def set_config(**kwargs) -> None:
    """Change the progress bar's tqdm options, e.g. ``set_config(bar_format="...")``.

    Parameters
    ----------
    **kwargs
        tqdm options, merged into ``KWARGS``. They apply to every bar created afterwards.
    """
    KWARGS.update(kwargs)


def disable() -> None:
    """Turn the progress bar off entirely. Use ``set_config(disable=False)`` to turn it back on."""
    KWARGS["disable"] = True


def bar(iterable, **kwargs):
    """Make a tqdm progress bar with the ``KWARGS`` options.

    Parameters
    ----------
    iterable : iterable or None
        Iterable to wrap. None for a bar updated by hand, with ``total`` given.

    **kwargs
        tqdm options for this bar only, overriding ``KWARGS``.

    Returns
    -------
    tqdm.tqdm
        The progress bar.
    """
    args = {**KWARGS, **kwargs}
    return tqdm(iterable, **args)
