try:
    import cupy as cp
except ImportError as e:
    raise ImportError("`device='cuda'` requires `cupy` to be installed. But `cupy` is not installed.") from e

import pathlib

import numpy as np

from .base import BaseDevice, BuffersT, ConfigT


class Launcher:
    """Launches one kernel with a 1D grid.

    The grid is capped at the number of blocks that can be resident at once, since the kernels loop over their
    work with grid or warp stride loops.
    """

    def __init__(self, fn: cp.RawKernel, dev: cp.cuda.Device, block_size: int, n_sms: int):
        self.fn = fn
        self.block_size = block_size
        with dev:
            per_sm = cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(fn.kernel.ptr, block_size, 0)
        self.max_grid_size = max(1, n_sms * per_sm)

    def __call__(self, n: int, args: tuple):
        """Launch with enough blocks for ``n`` threads, up to the cap."""
        grid_size = min(max(1, (n + self.block_size - 1) // self.block_size), self.max_grid_size)
        self.fn((grid_size, 1, 1), (self.block_size, 1, 1), args)


class Kernel:
    """Compiled CUDA module. ``kernel.name`` returns a :class:`Launcher` for kernel ``name``, created on first use
    and cached."""

    def __init__(self, code: str, dev: cp.cuda.Device, block_size: int, n_sms: int):
        self._dev = dev
        self._block_size = block_size
        self._n_sms = n_sms
        with dev:
            self._mod = cp.RawModule(code=code)
            self._mod.compile()

    def __getattr__(self, name: str) -> Launcher:
        if name.startswith("_"):
            raise AttributeError(name)
        with self._dev:
            try:
                fn = self._mod.get_function(name)
            except cp.cuda.driver.CUDADriverError as e:
                raise AttributeError(name) from e
        launcher = Launcher(fn, self._dev, self._block_size, self._n_sms)
        setattr(self, name, launcher)
        return launcher


class CUDADevice(BaseDevice[BuffersT, ConfigT, cp.ndarray]):
    """CUDA backend: kernels compiled with CuPy, arrays are cupy arrays on GPU ``device_config.n``.

    ``block_size`` is capped at the GPU maximum and rounded down to a multiple of the warp size. Most kernels
    give one warp to each clause, sample or feature.
    """

    _src_suffix = ".cu"
    _VOTING_MIN_CHUNK_SIZE = 128  # smallest clause chunk one warp sums alone
    _FEAT_INDEX_MIN_TILE = 128  # fewest clauses one warp scans for one feature

    xp = cp

    def _ctx(self):
        return self.cuda_dev

    def _setup(self):
        dev = self.device_config

        self.cuda_dev = cp.cuda.Device(dev.n)
        self.cuda_dev.use()

        props = cp.cuda.runtime.getDeviceProperties(dev.n)
        self._warp_size = props["warpSize"]
        block_size = min(max(1, int(dev.block_size)), props["maxThreadsPerBlock"])
        self._block_size = max(self._warp_size, (block_size // self._warp_size) * self._warp_size)
        self._n_sms = props["multiProcessorCount"]

        self._compile()

        cfg = self.config
        self._fit_vote_chunks = -(-cfg._n_clauses // self._VOTING_MIN_CHUNK_SIZE)
        self._chunk_sums = cp.empty(cfg.n_classes * self._fit_vote_chunks, dtype=np.float32)

    def _compile(self) -> None:
        self.cu = Kernel(self._build_code(), self.cuda_dev, self._block_size, self._n_sms)

    def _bind(self):
        pass

    def _to_host(self, arr: cp.ndarray) -> np.ndarray:
        with self.cuda_dev:
            return arr.get()

    def _to_dev(self, arr: np.ndarray) -> cp.ndarray:
        with self.cuda_dev:
            return cp.asarray(arr)

    def _code_sections(self) -> dict[str, str]:
        core = pathlib.Path(__file__).parent
        names = (
            "cuda.h",
            "common.h",
            "rng.h",
            "feedback.h",
            "pack_clauses.h",
            "pack_clauses.cu",
            "evaluate.cu",
            "interpret.cu",
            "feedback.cu",
            "sensitivity.h",
            "sensitivity.cu",
        )
        return {name: (core / name).read_text() for name in names}

    def _chunk_size(self, N, bytes_per_smp):
        """Samples that fit in free GPU memory, after releasing CuPy's cached blocks."""
        with self.cuda_dev:
            cp.get_default_memory_pool().free_all_blocks()
            free = self.cuda_dev.mem_info[0]
            return min(N, max(1, free // bytes_per_smp))

    def pack_clauses(self, force_repack: bool = False, full: bool = False):
        with self.cuda_dev:
            if force_repack:
                self.packed_clauses.is_clause_synced.fill(0)

            self.cu.pack_clauses(
                self.config._total_clauses * self._warp_size,
                (
                    self.ta_states,
                    self.therm_bits,
                    self.literal_offsets,
                    self.packed_clauses.clause_position_bounds,
                    self.packed_clauses.clause_feat_bounds,
                    self.packed_clauses.clause_feat_ids,
                    self.packed_clauses.clause_n_feats,
                    self.packed_clauses.has_contra,
                    self.packed_clauses.clause_len,
                    self.packed_clauses.clause_pos_bits,
                    self.packed_clauses.clause_neg_bits,
                    self.packed_clauses.is_clause_synced,
                    np.int32(full),
                ),
            )

    # == fit steps ==
    def _fit_eval(self, e: int):
        buf = self.buf
        cfg = self.config
        pc = self.packed_clauses

        if cfg._all_binary_feats:
            self.cu.bit_pack_X(cfg._n_patches * cfg._n_bin_feat_chunks * self._warp_size, (buf.X[e], np.int32(1), buf.x_bits))

        self.cu.eval_fit(
            cfg._total_clauses * self._warp_size,
            (
                buf.rng_keys,
                buf.X,
                np.int32(e),
                buf.clause_drop_mask,
                buf.class_active,
                self.lit_drop_mask,
                self.feat_drop_bits,
                self.literal_offsets,
                buf.x_bits,
                pc.clause_position_bounds,
                pc.clause_feat_bounds,
                pc.clause_feat_ids,
                pc.clause_n_feats,
                pc.clause_pos_bits,
                pc.clause_neg_bits,
                pc.has_contra,
                pc.clause_len,
                buf.clause_output,
                buf.selected_pids,
                self.patch_weights,
            ),
        )

    def _vote_sum(self, clause_outputs, N: int, class_sums, class_active, chunks: int = 1) -> None:
        """Class sums of N samples into ``class_sums``. With ``chunks > 1``, each class sums its clauses in that many
        chunks in parallel, then the chunks are added in order."""
        n_sums = N * self.config.n_classes

        # If one chunk per class sum, then write the class sums directly.
        out = class_sums if chunks == 1 else self._chunk_sums
        class_blocks = -(-self.config.n_classes // self._warp_size)
        self.cu.vote_over_clause_chunks(
            N * class_blocks * chunks * self._warp_size,
            (clause_outputs, self.clause_weights, class_active, np.int32(N), np.int32(chunks), out),
        )
        if chunks > 1:
            self.cu.vote_combine_chunks(n_sums, (self._chunk_sums, np.int32(N), np.int32(chunks), class_sums))

    def _fit_voting(self):
        buf = self.buf
        self._vote_sum(buf.clause_output, 1, buf.votes, buf.class_active, self._fit_vote_chunks)

    def _fit_apply_fb(self, e: int) -> None:
        buf = self.buf
        self.cu.update_t1b(
            self.config._total_clauses * self._warp_size,
            (
                buf.rng_keys,
                np.int32(e),
                buf.t1b_n,
                buf.t1b_cid,
                buf.t1b_cnt,
                self.lit_drop_mask,
                self.ta_states,
                self.packed_clauses.is_clause_synced,
            ),
        )
        self.cu.update_t1a_t2(
            self.config._total_clauses * self._warp_size,
            (
                buf.rng_keys,
                np.int32(e),
                buf.selected_pids,
                buf.X,
                self.literal_offsets,
                self.lit_drop_mask,
                buf.t1a_t2_n,
                buf.t1a_t2_cid,
                buf.t1a_cnt,
                buf.t2_cnt,
                self.ta_states,
                self.packed_clauses.is_clause_synced,
            ),
        )

    def _votes_batch(self, Xb: cp.ndarray, bs: int) -> cp.ndarray:
        class_sums = cp.zeros((bs, self.config.n_classes), dtype=np.float32)
        class_active = cp.ones(self.config.n_classes, dtype=np.uint8)
        self._vote_sum(self._clause_outputs(Xb, bs), bs, class_sums, class_active)
        return class_sums

    def _bit_pack_X(self, Xb: cp.ndarray, bs: int) -> cp.ndarray:
        """Bit packed batch, shape (bs, n_patches, n_bin_feat_chunks). A placeholder of shape (1,) unless all
        features are binary."""
        cfg = self.config
        if not cfg._all_binary_feats:
            return cp.zeros(1, dtype=np.uint64)
        x_bits = cp.empty((bs, cfg._n_patches, cfg._n_bin_feat_chunks), dtype=np.uint64)
        self.cu.bit_pack_X(bs * cfg._n_patches * cfg._n_bin_feat_chunks * self._warp_size, (Xb, np.int32(bs), x_bits))
        return x_bits

    def _clause_mismatches(self, Xb: cp.ndarray, bs: int, limit: int) -> tuple[cp.ndarray, cp.ndarray]:
        cfg = self.config
        pc = self.packed_clauses

        n_misses_per_clause = cp.empty((bs, cfg._total_clauses), dtype=cfg._nfeat_dtype)
        first_miss_id_per_clause = cp.empty((bs, cfg._total_clauses), dtype=np.int32)
        x_bits = self._bit_pack_X(Xb, bs)

        self.cu.clause_mismatches(
            bs * cfg._total_clauses,
            (
                Xb,
                x_bits,
                np.int32(bs),
                np.int32(limit),
                pc.clause_feat_bounds,
                pc.clause_feat_ids,
                pc.clause_n_feats,
                pc.clause_pos_bits,
                pc.clause_neg_bits,
                pc.has_contra,
                n_misses_per_clause,
                first_miss_id_per_clause,
            ),
        )
        return n_misses_per_clause, first_miss_id_per_clause

    def _feat_to_clause(self) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        cfg = self.config
        pc = self.packed_clauses

        n_feats = cfg._n_raw_patch_feats
        n_clauses = cfg._total_clauses
        resident_warps = self.cu.count_feat_clauses.max_grid_size * self._block_size // self._warp_size

        # Split each feature's clause scan into tiles, one warp per (feature, tile): enough tiles to fill the
        # resident warps, but at least _FEAT_INDEX_MIN_TILE clauses per tile. Tile lengths are a multiple of the
        # warp size so each ballot word of contains_bits lies in one tile.
        n_tiles = min(-(-resident_warps // n_feats), -(-n_clauses // self._FEAT_INDEX_MIN_TILE))
        tile_len = -(-n_clauses // n_tiles)
        tile_len = -(-tile_len // self._warp_size) * self._warp_size
        n_tiles = -(-n_clauses // tile_len)

        n_groups = -(-n_clauses // self._warp_size)
        n_threads = n_feats * n_tiles * self._warp_size

        contains_bits = cp.empty((n_feats, n_groups), dtype=np.uint32)
        tile_n_clauses = cp.empty((n_feats, n_tiles), dtype=np.uint32)
        self.cu.count_feat_clauses(
            n_threads,
            (
                pc.clause_feat_ids,
                pc.clause_n_feats,
                pc.clause_pos_bits,
                pc.clause_neg_bits,
                pc.has_contra,
                np.int32(n_tiles),
                np.int32(tile_len),
                contains_bits,
                tile_n_clauses,
            ),
        )

        # Tiles are in (feature, tile) order, so a cumulative sum gives each tile's first slot, and the first tile
        # of each feature gives the feature offsets.
        tile_ends = cp.cumsum(tile_n_clauses.ravel(), dtype=np.uint64)
        tile_starts = tile_ends - tile_n_clauses.ravel()
        feat_clause_offsets = cp.concatenate([tile_starts[::n_tiles], tile_ends[-1:]])

        total = int(tile_ends[-1])
        feat_clause_ids = cp.empty(total, dtype=np.uint32)
        feat_clause_ranges = cp.empty((total, 2), dtype=cfg._fbound_dtype)
        self.cu.fill_feat_clauses(
            n_threads,
            (
                contains_bits,
                tile_starts,
                np.int32(n_tiles),
                np.int32(tile_len),
                pc.clause_feat_bounds,
                pc.clause_feat_ids,
                pc.clause_n_feats,
                pc.clause_pos_bits,
                feat_clause_ids,
                feat_clause_ranges,
            ),
        )
        return feat_clause_ids, feat_clause_offsets, feat_clause_ranges

    def _vote_sensitivity_batch(
        self,
        n_misses: cp.ndarray,
        first_miss_id: cp.ndarray,
        feat_clause_ids: cp.ndarray,
        feat_clause_offsets: cp.ndarray,
        feat_clause_ranges: cp.ndarray,
        bs: int,
        out: cp.ndarray,
    ) -> None:
        self.cu.vote_sensitivity(
            bs * self.config._n_raw_patch_feats * self._warp_size,
            (
                n_misses,
                first_miss_id,
                feat_clause_ids,
                feat_clause_offsets,
                feat_clause_ranges,
                self.clause_weights,
                self.therm_bits,
                np.int32(bs),
                np.int32(out.shape[2]),
                out,
            ),
        )

    def _clause_outputs(self, Xb: cp.ndarray, bs: int) -> cp.ndarray:
        cfg = self.config
        pc = self.packed_clauses
        clause_outputs = cp.empty((bs, cfg._total_clauses), dtype=np.int8)
        x_bits = self._bit_pack_X(Xb, bs)
        self.cu.eval_infer(
            bs * cfg._total_clauses * self._warp_size,
            (
                Xb,
                x_bits,
                np.int32(bs),
                pc.clause_position_bounds,
                pc.clause_feat_bounds,
                pc.clause_feat_ids,
                pc.clause_n_feats,
                pc.clause_pos_bits,
                pc.clause_neg_bits,
                pc.has_contra,
                pc.clause_len,
                clause_outputs,
            ),
        )
        return clause_outputs

    def _patch_outputs(self, Xb: cp.ndarray, bs: int) -> cp.ndarray:
        cfg = self.config
        pc = self.packed_clauses
        patch_output = cp.empty((bs, cfg._total_clauses, cfg._n_patches), dtype=np.int8)
        x_bits = self._bit_pack_X(Xb, bs)
        self.cu.eval_patchwise(
            bs * cfg._total_clauses * cfg._n_patches,
            (
                Xb,
                x_bits,
                np.int32(bs),
                pc.clause_position_bounds,
                pc.clause_feat_bounds,
                pc.clause_feat_ids,
                pc.clause_n_feats,
                pc.clause_pos_bits,
                pc.clause_neg_bits,
                pc.has_contra,
                pc.clause_len,
                patch_output,
            ),
        )
        return patch_output

    def wic(self, class_id: int, polarity: int, pw_th: float = 0.0, force_repack: bool = False) -> np.ndarray:
        cfg = self.config
        pc = self.packed_clauses

        with self.cuda_dev:
            self.pack_clauses(force_repack)

            pw = self.patch_weights.astype(np.float32)
            pw_norm = pw / (pw.max(axis=-1, keepdims=True) + 1e-7)
            output = cp.zeros(cfg._dim, dtype=np.float32)

            self.cu.wic(
                cfg._total_clauses * cfg._n_patches,
                (
                    np.int32(class_id),
                    np.int32(polarity),
                    self.clause_weights,
                    pc.clause_feat_bounds,
                    pc.clause_feat_ids,
                    pc.clause_n_feats,
                    pc.clause_pos_bits,
                    pc.clause_neg_bits,
                    pc.clause_position_bounds,
                    pc.has_contra,
                    pw_norm,
                    self.therm_bits,
                    np.float32(pw_th),
                    output,
                ),
            )
            return output.get()

    def _wac_batch(self, Xb: cp.ndarray, target_b: cp.ndarray, polarity: int, bs: int) -> cp.ndarray:
        cfg = self.config
        pc = self.packed_clauses
        patch_output = self._patch_outputs(Xb, bs)
        out_b = cp.zeros((bs, *cfg._dim), dtype=np.float32)
        self.cu.wac(
            bs * cfg._total_clauses * cfg._n_patches,
            (
                target_b,
                np.int32(polarity),
                np.int32(bs),
                self.clause_weights,
                pc.clause_feat_bounds,
                pc.clause_feat_ids,
                pc.clause_n_feats,
                pc.clause_pos_bits,
                pc.clause_neg_bits,
                patch_output,
                pc.has_contra,
                self.therm_bits,
                out_b,
            ),
        )
        return out_b
