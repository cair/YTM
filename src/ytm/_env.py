"""Environment variables respected by YTM.

Setting a variable in the shell, before the command that runs Python:

.. code-block:: bash

    # Disable progress bar, and use gpu 1
    TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=1 python train.py

Or set it in Python with ``os.environ``. ``TQDM_DISABLE`` and ``CUDA_VISIBLE_DEVICES`` must be set before
``ytm`` is imported; the others before the model is created:

.. code-block:: python

    import os

    os.environ["TQDM_DISABLE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"

    from ytm.tm import MultiClassTM

    os.environ["YTM_CACHE_DIR"] = "/tmp/ytm-cache"
    tm = MultiClassTM(...)

"""

import os
from dataclasses import dataclass

# Nothing here is for users; the module docstring is shown in the docs.
__all__: list[str] = []


@dataclass(frozen=True)
class EnvVar:
    """An environment variable ytm reads, or documents. ``listed=False`` keeps it out of the docs table."""

    name: str
    doc: str
    listed: bool = True

    def get(self, default: str | None = None) -> str | None:
        """The variable's current value, or ``default`` when it is not set."""
        return os.environ.get(self.name, default)


TQDM_DISABLE = EnvVar(
    "TQDM_DISABLE",
    "Turn the progress bars off. Read once, when ``ytm`` is imported. Any value other than ``0``, ``false``, ``False`` or empty disables them. See :mod:`ytm.pbar`.",
)
CUDA_VISIBLE_DEVICES = EnvVar(
    "CUDA_VISIBLE_DEVICES",
    'Standard way to select GPUs a process can see. e.g. ``1`` or ``0,2``. They are renumbered from 0, so ``device="cuda:0"`` is the first visible GPU. Set it before the first GPU use.',
)
CC = EnvVar("CC", 'C compiler for ``device="cpu"``. Default: the first of ``clang``, ``gcc``, ``cc`` on the ``PATH``.')
CFLAGS = EnvVar("CFLAGS", "Extra compile flags for the CPU kernels, appended after the defaults.")
LDFLAGS = EnvVar("LDFLAGS", "Extra link flags for the CPU kernels, appended after the defaults.")
YTM_CACHE_DIR = EnvVar(
    "YTM_CACHE_DIR",
    "Cache directory for the compiler settings and the built CPU kernels. Default: ``$XDG_CACHE_HOME/ytm``, or ``~/.cache/ytm``.",
)
XDG_CACHE_HOME = EnvVar("XDG_CACHE_HOME", "Base of the default cache directory, when ``YTM_CACHE_DIR`` is not set.")
HOME = EnvVar("HOME", "Base of the fallback cache directory. Without it, caching is off.", listed=False)
YTM_NO_CACHE = EnvVar(
    "YTM_NO_CACHE",
    "Set to any non-empty value to turn the caches off. Every model then compiles its kernels again. Helpful for debugging.",
)
YTM_CACHE_SRC = EnvVar(
    "YTM_CACHE_SRC",
    "Set to any non-empty value to also write each kernel's C source next to its cached library, for debugging.",
)
OMP_PREFIX = EnvVar(
    "OMP_PREFIX",
    "macOS only: a place to look for ``libomp``, as ``<prefix>/include/omp.h`` and ``<prefix>/lib/libomp.dylib``.",
)
CONDA_PREFIX = EnvVar("CONDA_PREFIX", "macOS only: also searched for ``libomp``, like ``OMP_PREFIX``.")
HOMEBREW_PREFIX = EnvVar("HOMEBREW_PREFIX", "macOS only: ``libomp`` is also searched in ``<prefix>/opt/libomp``.")

ALL = [v for v in list(globals().values()) if isinstance(v, EnvVar)]


def _table(variables: list[EnvVar]) -> str:
    """RST list-table of the listed variables."""
    rows = "".join(f"   * - ``{v.name}``\n     - {v.doc}\n" for v in variables if v.listed)
    head = ".. list-table::\n   :header-rows: 1\n   :widths: 25 75\n\n   * - Variable\n     - Effect\n"
    return head + rows


__doc__ = (__doc__ or "") + _table(ALL) + "\nThe compiler and cache variables are read when a CPU model is created.\n"
