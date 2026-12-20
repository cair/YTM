import abc
import contextlib
import copy
import types
from collections.abc import Iterator
from typing import Generic, TypeVar

import numpy as np

from ... import pbar
from ..config import BaseTMConfig
from ..device_config import DeviceConfig
from .buffers import FitBuffers, PackedClauses

BuffersT = TypeVar("BuffersT", bound=FitBuffers)
ConfigT = TypeVar("ConfigT", bound=BaseTMConfig)
ArrayT = TypeVar("ArrayT")


class BaseDevice(abc.ABC, Generic[BuffersT, ConfigT, ArrayT]):
    """Model state and kernels on one device. Subclasses implement the CPU and CUDA backends.

    Construction runs ``_setup`` (toolchain, compile), then, inside ``_ctx``: ``_init_consts``, ``_init_params``
    or ``_restore_params`` from ``state``, ``_bind``, and the fit buffers.
    """

    xp: types.ModuleType
    _src_suffix: str  # suffix of this backend's kernel sources, ".c" or ".cu"

    # =========Initialization and helpers============
    def __init__(self, config: ConfigT, device_config: DeviceConfig, state: dict | None = None):
        self.config = config
        self.device_config = device_config
        self._rng = np.random.default_rng(self.config.seed)
        self._setup()
        with self._ctx():
            self._init_consts()
            if state is None:
                self._init_params()
            else:
                self._restore_params(state)
            self._bind()
            self.buf = self._fit_buffers_cls()(make_ptrs=self.xp is np, xp=self.xp, cfg=self.config)

    def _ctx(self):
        """Context to run methods in. Useful for CUDA which needs cuda context for running on the correct device. For CPU, it is nullcontext."""
        return contextlib.nullcontext()

    @abc.abstractmethod
    def _setup(self):
        """Prepare the device, resolve the toolchain, compile the kernels."""

    @abc.abstractmethod
    def _compile(self) -> None:
        """Compile the kernel source and load the kernels."""

    def _generated_sections(self) -> dict[str, str]:
        """Code sections generated at runtime. :meth:`_sync_kernels` recompiles when they change."""
        return {}

    def _sync_kernels(self, force: bool = False) -> None:
        """Recompile the kernels if the generated code changed since the last compile, or with ``force``."""
        if force or self._generated_sections() != self._compiled_sections:
            self._compile()
            self.buf = self._fit_buffers_cls()(make_ptrs=self.xp is np, xp=self.xp, cfg=self.config)

    @abc.abstractmethod
    def _bind(self):
        """Bind the model arrays to the kernels, create pointers."""

    @abc.abstractmethod
    def _to_host(self, arr: ArrayT) -> np.ndarray:
        """Copy an array from device to host."""

    @abc.abstractmethod
    def _to_dev(self, arr: np.ndarray) -> ArrayT:
        """Move ``arr`` from host to device."""

    @abc.abstractmethod
    def _code_sections(self) -> dict[str, str]:
        """Kernel sources to compile. Stored by name, so that subclasses can add/replace/drop entries as needed."""

    def _build_code(self) -> str:
        """Create source for compilation by combining header and code sections."""
        self._compiled_sections = self._generated_sections()
        return self.config._header + "\n".join(self._code_sections().values())

    def _chunk_size(self, N: int, bytes_per_smp: int) -> int:
        """Return chunk size based on the available memory of the device, for automatic chunking."""
        return N

    def _batches(self, N: int, desc: str, bytes_per_sample: int) -> Iterator[tuple[int, int]]:
        """``(start, end)`` of batches sized by :meth:`_chunk_size`, with a progress bar."""
        bs = self._chunk_size(N, bytes_per_sample)
        with pbar.bar(None, total=N, desc=desc) as bar:
            for start in range(0, N, bs):
                end = min(start + bs, N)
                yield start, end
                bar.update(end - start)

    def _init_params(self):
        self._init_weights()
        self._init_clauses()
        self._init_packed_clauses()
        self._init_patch_weights()

    def _init_consts(self):
        cfg = self.config
        self.therm_bits = self.xp.asarray(cfg._therm_bits, dtype=cfg._fbound_dtype)
        self.literal_offsets = self.xp.asarray(cfg._literal_offsets, dtype=cfg._nlits_dtype)
        self.lit_drop_mask = self.xp.zeros(cfg._n_literals, dtype=np.uint8)
        self.feat_drop_bits = self.xp.zeros(cfg._n_bin_feat_chunks if cfg._all_binary_feats else 1, dtype=np.uint64)

    def _init_clauses(self):
        cfg = self.config
        states = cfg._ta_init(self._rng, cfg, self._to_host(self.clause_weights))
        self.ta_states = self.xp.asarray(states, dtype=cfg._ta_dtype)

    def _init_weights(self):
        cfg = self.config
        shape = (cfg._n_clauses, cfg.n_classes)
        sign = np.ones(shape, dtype=np.float32)

        if cfg.negative_clauses:
            n_neg = cfg._n_clauses // 2
            if cfg.coalesced:
                pol = np.ones(cfg._n_clauses, dtype=np.float32)
                pol[n_neg:] = -1.0
                for i in range(cfg.n_classes):
                    sign[:, i] = self._rng.permutation(pol)
            else:
                sign[n_neg:, :] = -1.0

        if cfg.weight_init == "random":
            mag = self._rng.uniform(0.0, 1.0, size=shape)
        elif isinstance(cfg.weight_init, str):
            mag = self._rng.uniform(0.0, float(cfg.weight_init[len("random:") :]), size=shape)
        else:
            mag = float(cfg.weight_init)

        self.clause_weights = self.xp.asarray(sign * mag, dtype=np.float32)

    def _init_patch_weights(self):
        cfg = self.config
        shape = (cfg._total_clauses, cfg._n_patches) if cfg.track_patch_weights else (1, 1)
        self.patch_weights = self.xp.zeros(shape, dtype=np.int32)

    def _init_packed_clauses(self):
        cfg = self.config
        binary = cfg._all_binary_feats
        self.packed_clauses = PackedClauses(
            make_ptrs=self.xp is np,
            clause_feat_ids=self.xp.empty(1 if binary else (cfg._total_clauses, cfg._n_raw_patch_feats), dtype=cfg._nfeat_dtype),
            clause_feat_bounds=self.xp.empty(1 if binary else (cfg._total_clauses, cfg._n_raw_patch_feats, 2), dtype=cfg._fbound_dtype),
            clause_n_feats=self.xp.empty(1 if binary else cfg._total_clauses, dtype=cfg._nfeat_dtype),
            clause_position_bounds=self.xp.empty((cfg._total_clauses, 4) if cfg._n_patches > 1 else (1, 1), dtype=cfg._pbound_dtype),
            has_contra=self.xp.empty(cfg._total_clauses, dtype=np.int8),
            clause_len=self.xp.empty(cfg._total_clauses, dtype=cfg._nlits_dtype),
            is_clause_synced=self.xp.zeros(cfg._total_clauses, dtype=np.int8),
            clause_pos_bits=self.xp.zeros((cfg._total_clauses, cfg._n_bin_feat_chunks) if binary else 1, dtype=np.uint64),
            clause_neg_bits=self.xp.zeros((cfg._total_clauses, cfg._n_bin_feat_chunks) if binary else 1, dtype=np.uint64),
        )

    def set_threads(self, n: int):
        raise NotImplementedError(f"set_threads is not supported on {self.device_config.device!r}.")

    def set_feat_drop(self, fids: int | list[int], value: int) -> None:
        """Drop (``value=1``) or restore (``value=0``) raw features ``fids`` during fit.

        A dropped feature is skipped when matching clauses, and its literals, negations included, get no
        feedback. Inference ignores the drop.
        """
        cfg = self.config
        half = cfg._n_literals // 2
        for fid in [fids] if isinstance(fids, int) else fids:
            start = cfg._n_position_feats + int(cfg._literal_offsets[fid])
            end = cfg._n_position_feats + int(cfg._literal_offsets[fid + 1])
            self.lit_drop_mask[start:end] = value
            if cfg.negated_literals:
                self.lit_drop_mask[half + start : half + end] = value
            if cfg._all_binary_feats:
                bit = np.uint64(1) << np.uint64(fid % 64)
                if value:
                    self.feat_drop_bits[fid // 64] |= bit
                else:
                    self.feat_drop_bits[fid // 64] &= ~bit

    # =========Pack clauses============
    @abc.abstractmethod
    def pack_clauses(self, force_repack: bool = False, full: bool = False):
        """Repack the clauses whose TA states changed since the last pack, or all of them with ``force_repack``.
        A clause scan stops at its first contradiction unless ``full``."""

    # =========Fit methods and hooks============
    @staticmethod
    @abc.abstractmethod
    def _fit_buffers_cls() -> type[BuffersT]:
        """FitBuffers class to use. Subclasses override it to add their own buffers."""

    def fit_sample(self, i: int) -> None:
        """Fit sample ``i`` of the current chunk."""
        self.pack_clauses()
        self._fit_eval(i)
        self._fit_voting()
        self._fit_decide_fb(i)
        self._fit_apply_fb(i)
        if self.config.weighted:
            self._fit_update_weights()

    @abc.abstractmethod
    def _fit_eval(self, e: int):
        """Evaluate every clause on sample ``e`` of the current chunk, and select the patch each clause fires on."""

    @abc.abstractmethod
    def _fit_voting(self):
        """Sum the weighted clause outputs into the class votes."""

    @abc.abstractmethod
    def _fit_decide_fb(self, e: int):
        """Decide each clause's feedback type for sample ``e`` from the votes and the target. The decision per class is combined, so that applying feedback does not need to happen per class."""

    @abc.abstractmethod
    def _fit_apply_fb(self, e: int):
        """Apply the decided feedback to the TA states, T1b first, then T1a and T2."""

    @abc.abstractmethod
    def _fit_update_weights(self):
        """Update the clause weights from the decided feedback. Only runs when ``weighted``."""

    def _sample_bytes(self, X: np.ndarray) -> int:
        cfg = self.config
        n = int(np.prod(X.shape[1:])) * np.dtype(cfg._fbound_dtype).itemsize
        if cfg._all_binary_feats:
            n += cfg._n_patches * cfg._n_bin_feat_chunks * 8
        return n

    # =========Inference============
    def infer(self, X: np.ndarray, force_repack: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Class sums ``v`` and prediction probabilities ``y_prob`` for X, from one pass over the batches.

        Parameters
        ----------
        X : ndarray of shape (N, H, W, C)
            Prepared inputs, from :meth:`~ytm._core.config.BaseTMConfig.prepare_X`.

        force_repack : bool, default=False
            Force repacking of all the clauses.

        Returns
        -------
        v : ndarray of shape (N, n_classes), float32
            Class sums of each class.

        y_prob : ndarray of shape (N, n_classes), float32
            Prediction probabilities of each class.
        """
        cfg = self.config
        N = X.shape[0]
        x_bytes = self._sample_bytes(X)
        v = np.empty((N, cfg.n_classes), dtype=np.float32)
        y_prob = np.empty((N, cfg.n_classes), dtype=np.float32)

        with self._ctx():
            self._sync_kernels()
            self.pack_clauses(force_repack)

            for start, end in self._batches(N, "Infer", x_bytes + cfg._total_clauses + 2 * cfg.n_classes * 4):
                Xb = self.xp.asarray(X[start:end], dtype=cfg._fbound_dtype)
                v_b, y_prob_b = self._infer_batch(Xb, end - start)
                v[start:end] = self._to_host(v_b)
                y_prob[start:end] = self._to_host(y_prob_b)

        return v, y_prob

    @abc.abstractmethod
    def _infer_batch(self, Xb: ArrayT, bs: int) -> tuple[ArrayT, ArrayT]:
        """Class sums ``v`` and prediction probabilities ``y_prob`` of a batch of ``bs`` samples, each (bs, n_classes)."""

    def vote_sensitivity(self, X: np.ndarray, force_repack: bool = False) -> np.ndarray:
        """Change in the class sums when one feature is set to each of its values, shape (N, n_feats, V, n_classes).
        NaN for the values outside a feature's range. See :meth:`~ytm._core.base.BaseTM.vote_sensitivity`."""
        cfg = self.config
        N = X.shape[0]
        n_feats = cfg._n_raw_patch_feats
        n_values = int(cfg._therm_bits.max()) + 1
        shape = (n_feats, n_values, cfg.n_classes)

        out = np.empty((N, *shape), dtype=np.float32)
        sample_bytes = self._sample_bytes(X) + cfg._total_clauses * (np.dtype(cfg._nfeat_dtype).itemsize + 4) + int(np.prod(shape)) * 4

        with self._ctx():
            self._sync_kernels()
            self.pack_clauses(force_repack)
            index = self._feat_to_clause()

            for start, end in self._batches(N, "Vote sensitivity", sample_bytes):
                bs = end - start
                Xb = self.xp.asarray(X[start:end], dtype=cfg._fbound_dtype)
                n_misses, first_miss_id = self._clause_mismatches(Xb, bs, limit=2)

                out_b = self.xp.full((bs, *shape), np.nan, dtype=np.float32)
                self._vote_sensitivity_batch(n_misses, first_miss_id, *index, bs, out_b)
                out[start:end] = self._to_host(out_b)

        return out

    @abc.abstractmethod
    def _vote_sensitivity_batch(
        self,
        n_misses: ArrayT,
        first_miss_id: ArrayT,
        feat_clause_ids: ArrayT,
        feat_clause_offsets: ArrayT,
        feat_clause_ranges: ArrayT,
        bs: int,
        out: ArrayT,
    ) -> None:
        """Write the class sum changes of a batch of ``bs`` samples into ``out``, shape (bs, n_feats, V, n_classes),
        for the values of each feature only. The other entries are left as they are."""

    @abc.abstractmethod
    def _votes_batch(self, Xb: ArrayT, bs: int) -> ArrayT:
        """Votes of a batch of ``bs`` samples, shape (bs, n_classes)."""

    @abc.abstractmethod
    def _clause_mismatches(self, Xb: ArrayT, bs: int, limit: int) -> tuple[ArrayT, ArrayT]:
        """Mismatch count of each clause for each sample, capped at ``limit``, and the first mismatching feature,
        each (bs, total_clauses)."""

    @abc.abstractmethod
    def _feat_to_clause(self) -> tuple[ArrayT, ArrayT, ArrayT]:
        """Non-contradiction clauses containing each feature: ids (total,), row offsets (n_feats + 1,), and the range
        [lo, hi] each clause allows on the feature (total, 2)."""

    # =========Transform============
    def transform(self, X: np.ndarray, force_repack: bool = False) -> np.ndarray:
        """Clause outputs of prepared ``X``, shape (N, n_clause_banks, n_clauses), int8."""
        cfg = self.config
        N = X.shape[0]
        x_bytes = self._sample_bytes(X)
        out = np.empty((N, cfg._total_clauses), dtype=np.int8)
        with self._ctx():
            self.pack_clauses(force_repack)
            for start, end in self._batches(N, "Transform", x_bytes + cfg._total_clauses):
                Xb = self.xp.asarray(X[start:end], dtype=cfg._fbound_dtype)
                out[start:end] = self._to_host(self._clause_outputs(Xb, end - start))
        return out.reshape(N, cfg._n_clause_banks, cfg._n_clauses)

    def transform_patchwise(self, X: np.ndarray, force_repack: bool = False) -> np.ndarray:
        """Clause outputs per patch of prepared ``X``, shape (N, n_clause_banks, n_clauses, n_patches_y, n_patches_x), int8."""
        cfg = self.config
        N = X.shape[0]
        x_bytes = self._sample_bytes(X)
        out = np.empty((N, cfg._total_clauses, cfg._n_patches), dtype=np.int8)
        with self._ctx():
            self.pack_clauses(force_repack)
            for start, end in self._batches(N, "Transform", x_bytes + cfg._total_clauses * cfg._n_patches):
                Xb = self.xp.asarray(X[start:end], dtype=cfg._fbound_dtype)
                out[start:end] = self._to_host(self._patch_outputs(Xb, end - start))
        return out.reshape(N, cfg._n_clause_banks, cfg._n_clauses, cfg._n_patches_y, cfg._n_patches_x)

    @abc.abstractmethod
    def _clause_outputs(self, Xb: ArrayT, bs: int) -> ArrayT:
        """Clause outputs for a batch of samples."""

    @abc.abstractmethod
    def _patch_outputs(self, Xb: ArrayT, bs: int) -> ArrayT:
        """Clause outputs per patch for a batch of samples."""

    # =========WAC and WIC============
    @abc.abstractmethod
    def wic(self, class_id: int, polarity: int, pw_th: float = 0.0, force_repack: bool = False) -> np.ndarray:
        """WIC score, shape (H, W, C). See :meth:`~ytm._core.base.BaseTM.wic`."""

    def wac(self, X: np.ndarray, target_classes: np.ndarray, polarity: int, force_repack: bool = False) -> np.ndarray:
        """WAC score of prepared ``X``, shape (N, H, W, C). See :meth:`~ytm._core.base.BaseTM.wac`."""
        cfg = self.config
        N = X.shape[0]
        x_bytes = self._sample_bytes(X)
        out_bytes = int(np.prod(cfg._dim)) * 4
        output = np.empty((N, *cfg._dim), dtype=np.float32)
        with self._ctx():
            self.pack_clauses(force_repack)
            for start, end in self._batches(N, "WAC", x_bytes + cfg._total_clauses * cfg._n_patches + out_bytes + 4):
                Xb = self.xp.asarray(X[start:end], dtype=cfg._fbound_dtype)
                target_b = self.xp.asarray(target_classes[start:end], dtype=np.int32)
                output[start:end] = self._to_host(self._wac_batch(Xb, target_b, polarity, end - start))
        return output

    @abc.abstractmethod
    def _wac_batch(self, Xb: ArrayT, target_b: ArrayT, polarity: int, bs: int) -> ArrayT:
        """Calculate WAC score for a batch."""

    # =========Getters============
    def get_ta_states(self) -> np.ndarray:
        """Host copy of the TA states, shape (n_clause_banks, n_clauses, n_literals)."""
        cfg = self.config
        return self._to_host(self.ta_states).reshape(cfg._n_clause_banks, cfg._n_clauses, cfg._n_literals)

    def get_weights(self) -> np.ndarray:
        """Host copy of the clause weights, shape (n_clauses, n_classes)."""
        return self._to_host(self.clause_weights)

    def get_patch_weights(self) -> np.ndarray:
        """Host copy of the patch weights, shape (n_clause_banks, n_clauses, n_patches_y, n_patches_x).
        Raises ``RuntimeError`` without ``track_patch_weights``."""
        cfg = self.config
        if not cfg.track_patch_weights:
            raise RuntimeError("`track_patch_weights` must be True to get the patch weights.")
        return self._to_host(self.patch_weights).reshape(cfg._n_clause_banks, cfg._n_clauses, cfg._n_patches_y, cfg._n_patches_x)

    def get_packed_clauses(self) -> PackedClauses:
        """Return packed clauses."""
        pc = self.packed_clauses
        return PackedClauses(
            make_ptrs=False,
            clause_feat_bounds=self._to_host(pc.clause_feat_bounds),
            clause_position_bounds=self._to_host(pc.clause_position_bounds),
            clause_feat_ids=self._to_host(pc.clause_feat_ids),
            clause_n_feats=self._to_host(pc.clause_n_feats),
            has_contra=self._to_host(pc.has_contra),
            clause_len=self._to_host(pc.clause_len),
            is_clause_synced=self._to_host(pc.is_clause_synced),
            clause_pos_bits=self._to_host(pc.clause_pos_bits),
            clause_neg_bits=self._to_host(pc.clause_neg_bits),
        )

    # =========Saving and loading============
    def get_state_dict(self) -> dict:
        """Get state dictionary for saving the model."""
        return {
            "ta_states": self._to_host(self.ta_states),
            "clause_weights": self._to_host(self.clause_weights),
            "patch_weights": self._to_host(self.patch_weights),
            "rng": copy.deepcopy(self._rng),
        }

    def load_state_dict(self, state: dict) -> None:
        """Load a state from :meth:`get_state_dict`. Written in place, so anything already pointing at these
        arrays stays valid. Marks every clause for repacking."""
        with self._ctx():
            self.ta_states[:] = self.xp.asarray(state["ta_states"])
            self.clause_weights[:] = self.xp.asarray(state["clause_weights"])
            self.patch_weights[:] = self.xp.asarray(state["patch_weights"])
            self._rng = copy.deepcopy(state["rng"])
            self.packed_clauses.is_clause_synced.fill(0)

    def _restore_params(self, state: dict):
        """Restore device from a given state."""
        cfg = self.config
        self.clause_weights = self.xp.array(state["clause_weights"], dtype=np.float32, order="C")
        self.ta_states = self.xp.array(state["ta_states"], dtype=cfg._ta_dtype, order="C")
        self.patch_weights = self.xp.array(state["patch_weights"], dtype=np.int32, order="C")
        self._rng = copy.deepcopy(state["rng"])
        self._init_packed_clauses()
