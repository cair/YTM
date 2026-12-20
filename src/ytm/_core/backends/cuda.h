#pragma once

#define WARP_SIZE 32

// Fixed width types and INFINITY, defined here instead of from the host headers, which NVRTC may not provide.
typedef unsigned int uint;
typedef unsigned long long ull;
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

#define INLINE_FN __device__ inline
#define RESTRICT __restrict__
#define LANE_COUNT WARP_SIZE

// Set bit count, and 1-based index of the lowest set bit (0 when none).
INLINE_FN int popc64(uint64_t v) { return __popcll(v); }
INLINE_FN int ffs64(uint64_t v) { return __ffsll((long long)v); }

// One warp per item. Needs warp_id and total_warps from warp_grid().
#define WARP_STRIDE_LOOP(var, count) for (ull var = warp_id; var < (ull)(count); var += total_warps)

// One thread per item.
#define GRID_STRIDE_LOOP(var, count)                                                                                   \
    for (ull var = blockIdx.x * (ull)blockDim.x + threadIdx.x; var < (ull)(count); var += (ull)blockDim.x * gridDim.x)

#define FULL_MASK 0xffffffffu

// The warp of the calling thread. Block sizes are multiples of WARP_SIZE, so every warp has all 32 lanes, and the
// vote functions take the full mask. All 32 lanes must call them together.
struct warp_t {
    __device__ int thread_rank() const { return (int)(threadIdx.x & (WARP_SIZE - 1)); }
    __device__ uint size() const { return WARP_SIZE; }
    __device__ uint ballot(bool p) const { return __ballot_sync(FULL_MASK, p); }
    __device__ bool any(bool p) const { return __any_sync(FULL_MASK, p); }
    __device__ bool all(bool p) const { return __all_sync(FULL_MASK, p); }
};

struct WarpGrid {
    warp_t warp;
    int lane;        // lane of the calling thread in its warp
    ull warp_id;     // global warp index in the grid
    ull total_warps; // warps in the grid
};

// Warp position of the calling thread, unpacked with `auto [warp, lane, warp_id, total_warps] = warp_grid();`.
__device__ inline WarpGrid warp_grid() {
    warp_t warp;
    ull thread = blockIdx.x * (ull)blockDim.x + threadIdx.x;
    return {warp, warp.thread_rank(), thread / WARP_SIZE, (ull)gridDim.x * blockDim.x / WARP_SIZE};
}

// Lane primitives for warp cooperative loops. All 32 lanes must call them together.

// Inclusive prefix sum over the lanes: lane i gets the sum of lanes 0..i.
INLINE_FN float lane_scan_add(float v) {
    const int lane = (int)(threadIdx.x & (WARP_SIZE - 1));
    for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
        float other = __shfl_up_sync(FULL_MASK, v, offset);
        if (lane >= offset)
            v += other;
    }
    return v;
}

// Value of the last lane, given to every lane.
INLINE_FN float lane_last(float v) { return __shfl_sync(FULL_MASK, v, WARP_SIZE - 1); }

INLINE_FN int lane_id() { return (int)(threadIdx.x & (WARP_SIZE - 1)); }
INLINE_FN void lane_sync() { __syncwarp(); }

// Sum and max over the lanes, every lane gets the result.
INLINE_FN float lane_sum(float v) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(FULL_MASK, v, offset);
    return v;
}

INLINE_FN uint lane_sum(uint v) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(FULL_MASK, v, offset);
    return v;
}

INLINE_FN float lane_max(float v) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, offset));
    return v;
}

// Append `id` to a list with length counter `n`. Returns the slot it took.
INLINE_FN uint list_push(uint* RESTRICT n, uint* RESTRICT ids, ull id) {
    // Called by any subset of lanes: the first active lane reserves one slot per active lane, each lane takes the slot
    // of its rank among the active lanes.
    const uint active = __activemask();
    const int lane = (int)(threadIdx.x & (WARP_SIZE - 1));
    const int leader = __ffs(active) - 1;
    const uint rank = __popc(active & ((1u << lane) - 1u));

    uint base;
    if (lane == leader)
        base = atomicAdd(n, (uint)__popc(active));
    base = __shfl_sync(active, base, leader);

    uint i = base + rank;
    ids[i] = (uint)id;
    return i;
}
