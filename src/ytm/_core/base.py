import abc
import inspect
import warnings
from dataclasses import fields
from typing import Any

import numpy as np

from .. import __version__, pbar
from .._compat import migrate_state
from .backends.base import BaseDevice
from .config import BaseTMConfig
from .device_config import DeviceConfig
from .inference import Inference
from .info import ClauseInfo
from .reprs import call_repr, dataclass_args


class BaseTM(abc.ABC):
    """Base class of the TM models: fitting loop, inference, interpretation, saving and device moves.

    Model state and kernels live in ``dev``, the backend for the configured device.
    """

    def __init__(self, config: BaseTMConfig, device_config: DeviceConfig):
        self.dev = self._build_device(config, device_config)

    @staticmethod
    @abc.abstractmethod
    def _config_cls() -> type[BaseTMConfig]:
        """Config class of this model, used to rebuild the config when unpickling."""

    @staticmethod
    @abc.abstractmethod
    def _device_cls(kind: str) -> type[BaseDevice]:
        """Backend class for device kind ``"cpu"`` or ``"cuda"``."""

    def _build_device(self, config: BaseTMConfig, device_config: DeviceConfig, state: dict | None = None) -> BaseDevice:
        """Backend for ``device_config``, restored from ``state`` when given."""
        return self._device_cls(device_config.kind)(config, device_config, state)

    @property
    def config(self) -> BaseTMConfig:
        """Model settings, see :class:`~ytm._core.config.BaseTMConfig`. Treat it as read-only: the kernels and derived values are built from it at construction."""
        return self.dev.config

    @property
    def device_config(self) -> DeviceConfig:
        """Device settings, see :class:`~ytm._core.device_config.DeviceConfig`. Use :meth:`to` to change the device."""
        return self.dev.device_config

    @property
    def _rng(self) -> np.random.Generator:
        """The backend's RNG, shared by fitting and initialization."""
        return self.dev._rng

    def to(self, device: str, **device_kwargs) -> None:
        """Move the model to another device, in place.

        Parameters
        ----------
        device : str
            ``"cpu[:n_threads]"`` or ``"cuda[:gpu_id]"``.

        **device_kwargs
            Other :class:`~ytm._core.device_config.DeviceConfig` options, e.g. ``block_size``.
            Options not given go back to their defaults.
        """
        self.dev = self._build_device(self.config, DeviceConfig(device=device, **device_kwargs), self.dev.get_state_dict())

    def set_threads(self, n: int) -> None:
        """Set the number of threads to use with OpenMP. Only applicable for CPU device.

        Parameters
        ----------
        n : int
            Requested thread count, clamped to at least 1.

        Raises
        ------
        NotImplementedError
            If the model runs on a device other than CPU.
        """
        self.dev.set_threads(max(1, n))

    @staticmethod
    def _defaults() -> dict[str, Any]:
        """Options whose default for this model class differs from the config default."""
        return {}

    def __repr__(self) -> str:
        """Constructor call of the model: its named arguments, then the options and device settings that differ from
        their default."""
        args, defaults = dataclass_args(self.config)
        named = [n for n, p in inspect.signature(type(self).__init__).parameters.items() if n != "self" and p.kind is not p.VAR_KEYWORD]

        # Named arguments are always shown; config fields fixed by the class (like n_classes of BinaryTM) never.
        shown = {n: args[n] for n in named if n in args}
        shown |= {k: v for k, v in args.items() if k not in named and k in defaults}
        defaults = {k: v for k, v in (defaults | self._defaults()).items() if k not in named}

        device_args, device_defaults = dataclass_args(self.device_config)
        return call_repr(type(self).__name__, shown | device_args, defaults | device_defaults)

    def __getstate__(self) -> dict:
        """Config is saved as its constructor arguments, minus ``ta_init``: its only use is at construction. ``version`` is
        the ytm version that saved the model."""
        cfg = self.config
        return {
            "version": __version__,
            "config": {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.init and f.name != "ta_init"},
            "params": self.dev.get_state_dict(),
        }

    def __setstate__(self, state: dict) -> None:
        """Unpickling always lands on ``cpu:1``; use ``.to()`` afterwards to move it."""
        state = migrate_state(state)
        cfg = self._config_cls()(**state["config"])
        self.dev = self._build_device(cfg, DeviceConfig(), state["params"])

    def fit_epoch(
        self, X: np.ndarray, Y: np.ndarray, clause_drop_p: float, shuffle: bool = True, force_recompile: bool = False, **kwargs
    ) -> Any:
        """Fit one epoch. Called by each model's ``fit`` after it prepares the inputs.

        Parameters
        ----------
        X : ndarray of shape (N, H, W, C)
            Prepared inputs, from :meth:`~ytm._core.config.BaseTMConfig.prepare_X`.

        Y : ndarray of shape (N, n_classes), float32
            Prepared targets, as the model's ``fit`` builds them.

        clause_drop_p : float
            Probability of masking each clause for this epoch.

        shuffle : bool, default=True
            Visit the samples in a random order.

        force_recompile : bool, default=False
            Force recompile of kernels even when their source is unchanged.

        **kwargs
            Backend-specific inputs forwarded to :meth:`start_epoch`, e.g. ``label_probs``, ``lr`` or ``lambda_``.

        Returns
        -------
        Any
            Value returned by :meth:`post_epoch`. Guided models return the epoch loss; discrete models usually
            return ``None``.
        """
        dev = self.dev
        with dev._ctx():
            dev._sync_kernels(force_recompile)
            self.start_epoch(X, Y, clause_drop_p, shuffle, **kwargs)
            self.pre_epoch()

            N = X.shape[0]
            chunk_N = dev._chunk_size(N, dev.buf.per_sample_bytes())

            for e in pbar.bar(range(N), desc="Fit"):
                if e == dev.buf.chunk_end:
                    dev.buf.load_chunk(e, min(e + chunk_N, N))

                self.pre_sample(e)
                dev.fit_sample(e - dev.buf.chunk_start)
                self.post_sample(e)

            out = self.post_epoch()
            self.end_epoch()
            return out

    def start_epoch(self, X: np.ndarray, Y: np.ndarray, clause_drop_p: float, shuffle: bool = True, **kwargs) -> None:
        """Load the epoch's inputs into the fit buffers, with the visit order, the clause drop mask and the per sample rng keys.

        Parameters
        ----------
        X : ndarray of shape (N, H, W, C)
            Prepared inputs, from :meth:`~ytm._core.config.BaseTMConfig.prepare_X`.

        Y : ndarray of shape (N, n_classes), float32
            Prepared targets, as the model's ``fit`` builds them.

        clause_drop_p : float
            Probability of masking each clause for this epoch. Values ``<= 0`` disable dropout.

        shuffle : bool, default=True
            Generate a random visit order instead of visiting the samples in input order.

        **kwargs
            Backend-specific inputs stored in the fit buffers, e.g. ``label_probs``, ``lr`` or ``lambda_``.
        """
        cfg, dev = self.config, self.dev
        assert X.dtype == cfg._fbound_dtype, f"X must be {np.dtype(cfg._fbound_dtype)}, got {X.dtype}"

        iota = self._rng.permutation(X.shape[0]) if shuffle else None

        if clause_drop_p <= 0:
            clause_drop_mask = dev.xp.asarray(np.zeros(cfg._total_clauses, dtype=np.uint8))
        else:
            clause_drop_mask = dev.xp.asarray((self._rng.random(cfg._total_clauses) <= clause_drop_p), dtype=np.uint8)

        dev.buf.start_epoch(
            iota=iota,
            X=X,
            Y=Y,
            clause_drop_mask=clause_drop_mask,
            rng_keys=self._rng.integers(1, 1 << 62, size=X.shape[0], dtype=np.uint64),
            **kwargs,
        )

    def end_epoch(self) -> None:
        """Release the epoch's inputs from the fit buffers."""
        self.dev.buf.end_epoch()

    ## ========Hooks========
    def pre_epoch(self) -> None:
        """Hook called once before iterating over the samples of an epoch."""

    def post_epoch(self) -> Any:
        """Hook called once after all samples of an epoch.

        Returns
        -------
        Any
            Becomes the return value of :meth:`fit_epoch`.
        """
        return None

    def pre_sample(self, e: int) -> None:
        """Hook called before fitting sample ``e``.

        Parameters
        ----------
        e : int
            Index of the sample in the epoch's visit order.
        """

    def post_sample(self, e: int) -> None:
        """Hook called after fitting sample ``e``.

        Parameters
        ----------
        e : int
            Index of the sample in the epoch's visit order.
        """

    def score(self, X: np.ndarray, force_repack: bool = False) -> np.ndarray:
        """Prediction probabilities of each class.

        .. deprecated:: 1.1.0
            ``score`` will be removed in a future release. Use ``decision_function`` for the class sums, or
            ``predict_proba`` for the prediction probabilities.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            Inputs, each feature within ``[feat_mins, feat_maxs]``.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        ndarray of shape (N, n_classes), float32
            Same as :meth:`predict_proba`.
        """
        warnings.warn(
            "`score` is deprecated and will be removed in a future release; use `decision_function` or `predict_proba`.",
            FutureWarning,
            stacklevel=2,
        )

        return self.dev.infer(self.config.prepare_X(X), force_repack)[1]

    def calc_class_sums(self, X: np.ndarray, force_repack: bool = False) -> np.ndarray:
        """Class sums (``v``) of each class.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            ``N`` input samples.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        ndarray of shape (N, n_classes), float32
            ``v`` of each class.
        """
        return self.infer(X, force_repack).v

    def decision_function(self, X: np.ndarray, force_repack: bool = False) -> np.ndarray:
        """Same as :meth:`calc_class_sums`, under the scikit-learn name."""
        return self.calc_class_sums(X, force_repack)

    def predict_proba(self, X: np.ndarray, force_repack: bool = False) -> np.ndarray:
        """Prediction probabilities (``y_prob``) of each class.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            ``N`` input samples.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        ndarray of shape (N, n_classes), float32
            Prediction probability of each class.
        """
        return self.infer(X, force_repack).y_prob

    def predict(self, X: np.ndarray, force_repack: bool = False) -> np.ndarray:
        """Prediction of each sample (``y_pred``).

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            ``N`` input samples.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        ndarray of shape (N,) or (N, n_classes)
            Predictions.
        """
        return self.infer(X, force_repack).y_pred

    def vote_sensitivity(self, X: np.ndarray, force_repack: bool = False) -> np.ndarray:
        """Change in the class sums of each sample when one input feature is set to each of its values, the other
        features unchanged.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            Inputs, each feature within ``[feat_mins, feat_maxs]``.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        ndarray of shape (N, n_feats, V, n_classes), float32
            Element ``[n, f, v, c]`` is ``v_c(sample n with feature f set to feat_mins[f] + v) - v_c(sample n)``,
            in the units of ``decision_function`` (unclipped). ``V = max(feat_maxs - feat_mins) + 1`` is the largest
            number of values of a feature. Values outside the range of a feature are NaN, and the current value
            gives 0.

        Raises
        ------
        NotImplementedError
            If the model uses convolution.
        """
        cfg = self.config
        if cfg._n_patches > 1:
            raise NotImplementedError("vote_sensitivity does not support convolution yet.")

        return self.dev.vote_sensitivity(cfg.prepare_X(X), force_repack)

    @abc.abstractmethod
    def infer(self, X: np.ndarray, force_repack: bool = False) -> Inference:
        """``y_pred``, ``y_prob`` and ``v`` together from one inference pass.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            ``N`` input samples.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        Inference
            Named tuple ``(y_pred, y_prob, v)``.
        """

    def transform(self, X: np.ndarray, force_repack: bool = False) -> np.ndarray:
        """Clause outputs per sample: 1 where the clause fires (on any patch), else 0.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            Inputs, each feature within ``[feat_mins, feat_maxs]``.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        ndarray of shape (N, n_clause_banks, n_clauses), int8
            Clause outputs. ``n_clause_banks`` is 1 when coalesced, else ``n_classes``.
        """
        return self.dev.transform(self.config.prepare_X(X), force_repack)

    def transform_patchwise(self, X: np.ndarray, force_repack: bool = False) -> np.ndarray:
        """Patchwise clause outputs per sample.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            Inputs, each feature within ``[feat_mins, feat_maxs]``.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        ndarray of shape (N, n_clause_banks, n_clauses, n_patches_y, n_patches_x), int8
            Clause outputs. ``n_clause_banks`` is 1 when coalesced, else ``n_classes``.
        """
        return self.dev.transform_patchwise(self.config.prepare_X(X), force_repack)

    def wic(self, class_id: int, polarity: int, pw_th: float = 0.0, force_repack: bool = False) -> np.ndarray:
        """Calculate the WIC score :cite:p:`shende2025methodology`, obtained by taking weighted sum of a set of clauses. This does not
        depend on X, does not care about clause activations, and thus provides the **Global
        Interpretation** of the model.

        ``class_id`` and ``polarity`` define which set of clauses to use.

        .. note::
            This function does not normalize the WIC, it simply returns the raw values. Use
            :func:`~ytm.utils.norm_asymmetric` on the scores to normalize them.

        Parameters
        ----------
        class_id : int
            Class whose clause weights are used.

        polarity : int
            ``+1`` for the clauses with positive weight for ``class_id``, ``-1`` for negative.

        pw_th : float, default=0.0
            Convolutional models only: skip patches whose patch weight, normalized per clause to
            ``[0, 1]``, is at or below this value.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        ndarray of shape (H, W, C), float32
            WIC score per input feature.

        Raises
        ------
        ValueError
            If the model uses convolution and ``config.track_patch_weights`` is ``False``.
        """
        if self.config._n_patches > 1 and not self.config.track_patch_weights:
            raise ValueError("track_patch_weights=True is required for wic() on a convolutional model.")
        return self.dev.wic(class_id, polarity, pw_th, force_repack)

    def wac(self, X: np.ndarray, target_classes: np.ndarray, polarity: int, force_repack: bool = False) -> np.ndarray:
        """Calculate the WAC score :cite:p:`shende2025methodology,clarke2026thirdway`, obtained by taking the weighted sum of activated clauses for each
        sample in ``X``. This provides the **Local Interpretation** of the model for a given input.

        .. note::
            This function does not normalize the WAC, it simply returns the raw values. Use
            :func:`~ytm.utils.norm_asymmetric` on the scores to normalize them.

        Parameters
        ----------
        X : array-like of int, shape ``(N, *dim)`` or ``(N, prod(dim))``
            Inputs, each feature within ``[feat_mins, feat_maxs]``.

        target_classes : array-like of int, shape (N,)
            Class whose clause weights are used, per sample.

        polarity : int
            ``+1`` for the clauses with positive weight for the target class, ``-1`` for negative.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        ndarray of shape (N, H, W, C), float32
            WAC score per sample and input feature.
        """
        return self.dev.wac(self.config.prepare_X(X), target_classes, polarity, force_repack)

    # == getters ==
    def get_weights(self) -> np.ndarray:
        """Get weights.

        Returns
        -------
        ndarray of shape (n_clauses, n_classes), float32
            Weight of clause ``j`` for class ``c`` at ``[j, c]``. Not coalesced: clause ``j`` of class ``c``'s own
            clauses.
        """
        return self.dev.get_weights()

    def get_ta_states(self) -> np.ndarray:
        """Get TA states.

        Returns
        -------
        ndarray of shape (n_clause_banks, n_clauses, n_literals), uint8, uint16 or uint32
            Automaton state of each clause literal, in the backend's unsigned
            integer type selected from ``n_states``.
        """
        return self.dev.get_ta_states()

    def get_patch_weights(self) -> np.ndarray:
        """Get patch weights.

        Returns
        -------
        ndarray of shape (n_clause_banks, n_clauses, n_patches_y, n_patches_x), int32
            Number of times each clause picked each patch during fit.

        Raises
        ------
        RuntimeError
            If ``config.track_patch_weights`` is ``False``.
        """
        return self.dev.get_patch_weights()

    def get_literals(self) -> np.ndarray:
        """Get clause literal inclusions/exclusions.

        Returns
        -------
        ndarray of shape (n_clause_banks, n_clauses, n_literals), uint8
            1 where the literal is included, 0 where excluded.
        """
        return np.asarray(self.get_ta_states() >= self.config._include_state, dtype=np.uint8)

    def get_clauses(self, force_repack: bool = True) -> ClauseInfo:
        """Get the clauses as feature bounds, position bounds and weights.

        The result is cached in ``clauseinfo``.

        Parameters
        ----------
        force_repack : bool, default=True
            Build the clauses again from the current TA states. False returns the cached result
            when there is one.

        Returns
        -------
        ClauseInfo
            See :class:`~ytm._core.info.ClauseInfo`.
        """
        if hasattr(self, "clauseinfo") and not force_repack:
            return self.clauseinfo

        cfg = self.config

        # Pack clauses with `full=true`, so that we dont early skip any clauses.
        self.dev.pack_clauses(force_repack=True, full=True)
        packed = self.dev.get_packed_clauses()
        shape = (cfg._n_clause_banks, cfg._n_clauses)

        position_bounds = None
        if cfg._n_patches > 1:
            position_bounds = packed.clause_position_bounds.reshape(*shape, 4)

        # Convert from list based sparse feature bounds to dense per clause array.
        n_feat = cfg._n_raw_patch_feats
        feature_bounds = np.empty((cfg._total_clauses, n_feat, 2), dtype=np.int32)
        feature_bounds[:, :, 0] = 0  # Set default
        feature_bounds[:, :, 1] = cfg._therm_bits  # Set default

        if packed.clause_pos_bits.ndim == 2:
            pos = np.unpackbits(packed.clause_pos_bits.view(np.uint8), axis=1, bitorder="little")[:, :n_feat]
            neg = np.unpackbits(packed.clause_neg_bits.view(np.uint8), axis=1, bitorder="little")[:, :n_feat]
            feature_bounds[:, :, 0] = pos
            feature_bounds[:, :, 1] = 1 - neg
        else:
            fids = packed.clause_feat_ids.reshape(cfg._total_clauses, n_feat)  # feature ids.
            compact = packed.clause_feat_bounds.reshape(cfg._total_clauses, n_feat, 2)  # feature bounds for the fids.
            used = np.arange(n_feat)[None, :] < packed.clause_n_feats[:, None]  # mask to select packed.clause_n_feats entries
            ci, si = np.nonzero(used)
            feature_bounds[ci, fids[ci, si]] = compact[ci, si]

        # Shift back the feature bounds back, since the model is trained on shifted X.
        feature_bounds = feature_bounds.reshape(*shape, n_feat, 2) + cfg._feat_mins.reshape(-1, 1)

        # Cache and Return ClauseInfo
        self.clauseinfo = ClauseInfo(
            feature_bounds=feature_bounds.reshape(*shape, cfg._n_raw_patch_feats * 2),
            position_bounds=position_bounds,
            has_contra=packed.has_contra.reshape(*shape),
            clause_len=packed.clause_len.reshape(*shape),
            clause_weights=self.get_weights(),
            config=self.config,
        )
        return self.clauseinfo
