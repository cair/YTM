import pathlib
import warnings
from ctypes import CDLL, POINTER, c_float, c_int, c_int8, c_int32, c_uint8, c_uint32, c_uint64

import numpy as np

from .base import BaseDevice, BuffersT, ConfigT
from .toolchain import Toolchain

int8_p = POINTER(c_int8)
int32_p = POINTER(c_int32)
uint8_p = POINTER(c_uint8)
uint32_p = POINTER(c_uint32)
uint64_p = POINTER(c_uint64)
float_p = POINTER(c_float)


class CPUDevice(BaseDevice[BuffersT, ConfigT, np.ndarray]):
    """CPU backend: kernels compiled to a shared library with the C toolchain, called through ctypes.

    Arrays are numpy, passed to the kernels as ``p_<name>`` pointers. With more than one thread and no working
    OpenMP, it warns and runs single threaded.
    """

    _src_suffix = ".c"
    xp = np

    def _setup(self):
        self._n_threads = self.device_config.n
        self.toolchain = Toolchain(openmp=self._n_threads > 1)
        if self._n_threads > 1 and not self.toolchain.is_openmp_working:
            warnings.warn(
                f"OpenMP is not usable with {' '.join(self.toolchain.comp)}, continuing with single thread. "
                f"Install an OpenMP runtime (`pixi add llvm-openmp`, `conda install llvm-openmp`, `brew install libomp`), point $OMP_PREFIX "
                f"at one, or set $CC to a compiler that has it. Tried:\n" + "\n".join(self.toolchain.omp_failures),
                stacklevel=2,
            )
            self._n_threads = 1

        self._compile()

    def _compile(self) -> None:
        self.lib: CDLL = self.toolchain.compile(self._build_code())
        self.set_threads(self._n_threads)

    def _bind(self):
        cfg = self.config

        ta_state_p = POINTER(np.ctypeslib.as_ctypes_type(cfg._ta_dtype))
        fbound_p = POINTER(np.ctypeslib.as_ctypes_type(cfg._fbound_dtype))
        nlits_p = POINTER(np.ctypeslib.as_ctypes_type(cfg._nlits_dtype))

        self.p_ta_states = self.ta_states.ctypes.data_as(ta_state_p)
        self.p_clause_weights = self.clause_weights.ctypes.data_as(float_p)
        self.p_patch_weights = self.patch_weights.ctypes.data_as(int32_p)

        self.p_therm_bits = self.therm_bits.ctypes.data_as(fbound_p)
        self.p_literal_offsets = self.literal_offsets.ctypes.data_as(nlits_p)
        self.p_lit_drop_mask = self.lit_drop_mask.ctypes.data_as(uint8_p)
        self.p_feat_drop_bits = self.feat_drop_bits.ctypes.data_as(uint64_p)

    def _to_host(self, arr: np.ndarray) -> np.ndarray:
        return arr.copy()

    def _to_dev(self, arr: np.ndarray) -> np.ndarray:
        return np.asarray(arr, order="C")

    def _code_sections(self) -> dict[str, str]:
        core = pathlib.Path(__file__).parent
        names = (
            "cpu.h",
            "common.h",
            "rng.h",
            "feedback.h",
            "pack_clauses.h",
            "pack_clauses.c",
            "evaluate.c",
            "interpret.c",
            "feedback.c",
            "sensitivity.h",
            "sensitivity.c",
        )
        return {name: (core / name).read_text() for name in names}

    def set_threads(self, n: int):
        """Set the OpenMP thread count of the kernels, at least 1."""
        self._n_threads = max(1, n)
        self.lib.set_num_threads(c_int(self._n_threads))

    def pack_clauses(self, force_repack: bool = False, full: bool = False):
        pc = self.packed_clauses
        if force_repack:
            pc.is_clause_synced.fill(0)

        self.lib.pack_clauses(
            self.p_ta_states,
            self.p_therm_bits,
            self.p_literal_offsets,
            pc.p_clause_position_bounds,
            pc.p_clause_feat_bounds,
            pc.p_clause_feat_ids,
            pc.p_clause_n_feats,
            pc.p_has_contra,
            pc.p_clause_len,
            pc.p_clause_pos_bits,
            pc.p_clause_neg_bits,
            pc.p_is_clause_synced,
            c_int(full),
        )

    # == fit steps ==
    def _fit_eval(self, e: int):
        pc = self.packed_clauses
        buf = self.buf
        self.lib.eval_fit(
            buf.p_rng_keys,
            buf.p_X,
            c_int(e),
            buf.p_clause_drop_mask,
            buf.p_class_active,
            self.p_lit_drop_mask,
            self.p_feat_drop_bits,
            self.p_literal_offsets,
            buf.p_x_bits,
            pc.p_clause_position_bounds,
            pc.p_clause_feat_bounds,
            pc.p_clause_feat_ids,
            pc.p_clause_n_feats,
            pc.p_clause_pos_bits,
            pc.p_clause_neg_bits,
            pc.p_has_contra,
            pc.p_clause_len,
            buf.p_clause_output,
            buf.p_selected_pids,
            self.p_patch_weights,
        )

    def _fit_voting(self):
        buf = self.buf
        self.lib.vote_sum(buf.p_clause_output, self.p_clause_weights, buf.p_class_active, c_int(1), buf.p_votes)

    def _fit_apply_fb(self, e: int) -> None:
        pc = self.packed_clauses
        buf = self.buf
        self.lib.update_t1b(
            buf.p_rng_keys,
            c_int(e),
            buf.p_t1b_n,
            buf.p_t1b_cid,
            buf.p_t1b_cnt,
            self.p_lit_drop_mask,
            self.p_ta_states,
            pc.p_is_clause_synced,
        )
        self.lib.update_t1a_t2(
            buf.p_rng_keys,
            c_int(e),
            buf.p_selected_pids,
            buf.p_X,
            self.p_literal_offsets,
            self.p_lit_drop_mask,
            buf.p_t1a_t2_n,
            buf.p_t1a_t2_cid,
            buf.p_t1a_cnt,
            buf.p_t2_cnt,
            self.p_ta_states,
            pc.p_is_clause_synced,
        )

    def _votes_batch(self, Xb: np.ndarray, bs: int) -> np.ndarray:
        cfg = self.config
        class_sums = np.empty((bs, cfg.n_classes), dtype=np.float32)
        class_active = np.ones(cfg.n_classes, dtype=np.uint8)

        clause_outputs = self._clause_outputs(Xb, bs)
        self.lib.vote_sum(
            clause_outputs.ctypes.data_as(int8_p),
            self.p_clause_weights,
            class_active.ctypes.data_as(uint8_p),
            c_int(bs),
            class_sums.ctypes.data_as(float_p),
        )
        return class_sums

    def _bit_pack_X(self, p_Xb, bs: int) -> np.ndarray | None:
        """Bit packed batch, shape (bs, n_patches, n_bin_feat_chunks). None unless all features are binary."""
        cfg = self.config
        if not cfg._all_binary_feats:
            return None
        x_bits = np.empty((bs, cfg._n_patches, cfg._n_bin_feat_chunks), dtype=np.uint64)
        self.lib.bit_pack_X(p_Xb, c_int(bs), x_bits.ctypes.data_as(uint64_p))
        return x_bits

    def _clause_mismatches(self, Xb: np.ndarray, bs: int, limit: int) -> tuple[np.ndarray, np.ndarray]:
        pc = self.packed_clauses
        cfg = self.config

        Xb = np.asarray(Xb, dtype=cfg._fbound_dtype, order="C")
        p_Xb = Xb.ctypes.data_as(POINTER(np.ctypeslib.as_ctypes_type(cfg._fbound_dtype)))
        x_bits = self._bit_pack_X(p_Xb, bs)
        p_x_bits = None if x_bits is None else x_bits.ctypes.data_as(uint64_p)

        n_misses_per_clause = np.empty((bs, cfg._total_clauses), dtype=cfg._nfeat_dtype)
        first_miss_id_per_clause = np.empty((bs, cfg._total_clauses), dtype=np.int32)
        nfeat_p = POINTER(np.ctypeslib.as_ctypes_type(cfg._nfeat_dtype))

        self.lib.clause_mismatches(
            p_Xb,
            p_x_bits,
            c_int(bs),
            c_int(limit),
            pc.p_clause_feat_bounds,
            pc.p_clause_feat_ids,
            pc.p_clause_n_feats,
            pc.p_clause_pos_bits,
            pc.p_clause_neg_bits,
            pc.p_has_contra,
            n_misses_per_clause.ctypes.data_as(nfeat_p),
            first_miss_id_per_clause.ctypes.data_as(int32_p),
        )
        return n_misses_per_clause, first_miss_id_per_clause

    def _feat_to_clause(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.config
        pc = self.packed_clauses
        clause_args = (
            pc.p_clause_feat_ids,
            pc.p_clause_n_feats,
            pc.p_clause_pos_bits,
            pc.p_clause_neg_bits,
            pc.p_has_contra,
        )

        feat_n_clauses = np.empty(cfg._n_raw_patch_feats, dtype=np.uint64)
        self.lib.count_feat_clauses(*clause_args, feat_n_clauses.ctypes.data_as(uint64_p))

        feat_clause_offsets = np.zeros(cfg._n_raw_patch_feats + 1, dtype=np.uint64)
        np.cumsum(feat_n_clauses, out=feat_clause_offsets[1:])

        total = int(feat_clause_offsets[-1])
        feat_clause_ids = np.empty(total, dtype=np.uint32)
        feat_clause_ranges = np.empty((total, 2), dtype=cfg._fbound_dtype)
        fbound_p = POINTER(np.ctypeslib.as_ctypes_type(cfg._fbound_dtype))
        self.lib.fill_feat_clauses(
            *clause_args,
            pc.p_clause_feat_bounds,
            feat_clause_offsets.ctypes.data_as(uint64_p),
            feat_clause_ids.ctypes.data_as(uint32_p),
            feat_clause_ranges.ctypes.data_as(fbound_p),
        )
        return feat_clause_ids, feat_clause_offsets, feat_clause_ranges

    def _vote_sensitivity_batch(
        self,
        n_misses: np.ndarray,
        first_miss_id: np.ndarray,
        feat_clause_ids: np.ndarray,
        feat_clause_offsets: np.ndarray,
        feat_clause_ranges: np.ndarray,
        bs: int,
        out: np.ndarray,
    ) -> None:
        cfg = self.config
        fbound_p = POINTER(np.ctypeslib.as_ctypes_type(cfg._fbound_dtype))
        nfeat_p = POINTER(np.ctypeslib.as_ctypes_type(cfg._nfeat_dtype))

        self.lib.vote_sensitivity(
            n_misses.ctypes.data_as(nfeat_p),
            first_miss_id.ctypes.data_as(int32_p),
            feat_clause_ids.ctypes.data_as(uint32_p),
            feat_clause_offsets.ctypes.data_as(uint64_p),
            feat_clause_ranges.ctypes.data_as(fbound_p),
            self.p_clause_weights,
            self.p_therm_bits,
            c_int(bs),
            c_int(out.shape[2]),
            out.ctypes.data_as(float_p),
        )

    def _clause_outputs(self, Xb: np.ndarray, bs: int) -> np.ndarray:
        pc = self.packed_clauses
        cfg = self.config
        Xb = np.asarray(Xb, dtype=cfg._fbound_dtype, order="C")
        p_Xb = Xb.ctypes.data_as(POINTER(np.ctypeslib.as_ctypes_type(cfg._fbound_dtype)))
        clause_outputs = np.empty((bs, cfg._total_clauses), dtype=np.int8)

        x_bits = self._bit_pack_X(p_Xb, bs)

        self.lib.eval_infer(
            p_Xb,
            None if x_bits is None else x_bits.ctypes.data_as(uint64_p),
            c_int(bs),
            pc.p_clause_position_bounds,
            pc.p_clause_feat_bounds,
            pc.p_clause_feat_ids,
            pc.p_clause_n_feats,
            pc.p_clause_pos_bits,
            pc.p_clause_neg_bits,
            pc.p_has_contra,
            pc.p_clause_len,
            clause_outputs.ctypes.data_as(int8_p),
        )
        return clause_outputs

    def _patch_outputs(self, Xb: np.ndarray, bs: int) -> np.ndarray:
        pc = self.packed_clauses
        cfg = self.config
        Xb = np.asarray(Xb, dtype=cfg._fbound_dtype, order="C")
        p_Xb = Xb.ctypes.data_as(POINTER(np.ctypeslib.as_ctypes_type(cfg._fbound_dtype)))
        patch_output = np.empty((bs, cfg._total_clauses, cfg._n_patches), dtype=np.int8)
        x_bits = self._bit_pack_X(p_Xb, bs)

        self.lib.eval_patchwise(
            p_Xb,
            None if x_bits is None else x_bits.ctypes.data_as(uint64_p),
            c_int(bs),
            pc.p_clause_position_bounds,
            pc.p_clause_feat_bounds,
            pc.p_clause_feat_ids,
            pc.p_clause_n_feats,
            pc.p_clause_pos_bits,
            pc.p_clause_neg_bits,
            pc.p_has_contra,
            pc.p_clause_len,
            patch_output.ctypes.data_as(int8_p),
        )
        return patch_output

    def wic(self, class_id: int, polarity: int, pw_th: float = 0.0, force_repack: bool = False) -> np.ndarray:
        pc = self.packed_clauses
        cfg = self.config
        self.pack_clauses(force_repack)

        # Per clause max normalisation, on a copy so `patch_weights` is left alone.
        pw = self._to_host(self.patch_weights).astype(np.float32)
        pw_norm = pw / (pw.max(axis=-1, keepdims=True) + 1e-7)

        output = np.zeros(cfg._dim, dtype=np.float32)
        self.lib.wic(
            c_int(class_id),
            c_int(polarity),
            self.p_clause_weights,
            pc.p_clause_feat_bounds,
            pc.p_clause_feat_ids,
            pc.p_clause_n_feats,
            pc.p_clause_pos_bits,
            pc.p_clause_neg_bits,
            pc.p_clause_position_bounds,
            pc.p_has_contra,
            pw_norm.ctypes.data_as(float_p),
            self.p_therm_bits,
            c_float(pw_th),
            output.ctypes.data_as(float_p),
        )
        return output

    def _wac_batch(self, Xb: np.ndarray, target_b: np.ndarray, polarity: int, bs: int) -> np.ndarray:
        pc = self.packed_clauses
        cfg = self.config
        patch_output = self._patch_outputs(Xb, bs)
        p_patch_output = patch_output.ctypes.data_as(int8_p)
        out_b = np.zeros((bs, *cfg._dim), dtype=np.float32)
        p_out_b = out_b.ctypes.data_as(float_p)

        for e in range(bs):
            self.lib.wac_sample(
                c_int(int(target_b[e])),
                c_int(polarity),
                p_patch_output,
                c_int(e),
                self.p_clause_weights,
                pc.p_clause_feat_bounds,
                pc.p_clause_feat_ids,
                pc.p_clause_n_feats,
                pc.p_clause_pos_bits,
                pc.p_clause_neg_bits,
                pc.p_has_contra,
                self.p_therm_bits,
                p_out_b,
            )
        return out_b
