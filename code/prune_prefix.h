#pragma once

#include <cmath>
#include <cstddef>

// Exact pruning, shared by fps_cpu and fps_gpu (proposal 5.12; proof in code/cpu/README.md).
//
// A point i keeps d_i = s(x_i, c_a(i)), the reference sum (k = 0..D-1, fmaf) for its current center. The Voronoi
// test cc > 4 d_i * PRUNE_MARGIN, with cc the center-center distance summed in any order, proposes skipping the new
// center c. A skip is exact only if s(x_i, c) >= d_i, so that the reference would not update d_i or a(i).
//  - If d_i >= PRUNE_MIN_DISTANCE and D <= PRUNE_MAX_DIMS, rounding-error bounds turn the test into that inequality:
//    no extra work. scripts/test_prune.py checks the bound for these constants in exact rational arithmetic.
//  - Otherwise (tiny d_i, where underflow breaks relative error bounds, or huge D) a prefix of the reference sum must
//    reach d_i: each fmaf adds a non-negative term and round-to-nearest is monotone, so a prefix bounds the full sum.
#define PRUNE_MARGIN 1.001f
#define PRUNE_MIN_DISTANCE 0x1p-100f
#define PRUNE_MAX_DIMS 4096

#ifdef __CUDACC__
#define PRUNE_HD __host__ __device__
#else
#define PRUNE_HD
#endif

PRUNE_HD inline bool voronoi_proposes_skip(float cc, float distance) {
    return cc > 4.f * distance * PRUNE_MARGIN;
}

// True when the Voronoi test alone is exact (see above).
PRUNE_HD inline bool voronoi_is_exact(float distance, int dims) {
    return distance >= PRUNE_MIN_DISTANCE && dims <= PRUNE_MAX_DIMS;
}

// Use the reference subtraction and FMA order. Each remaining squared term
// can only increase (or preserve) the rounded sum, even under underflow.
// Limit the probe to half the coordinates to bound the cost of a failed probe.
PRUNE_HD inline bool prefix_reaches_distance(const float* x, std::size_t x_stride,
                                             const float* center, std::size_t center_stride,
                                             int dims, float distance) {
    float sum = 0.0f;
    for (int k = 0; k < dims / 2 && sum < distance; ++k) {
        float delta = x[k * x_stride] - center[k * center_stride];
        sum = fmaf(delta, delta, sum);
    }
    return sum >= distance;
}

// One point, one new center: may the update be skipped?
PRUNE_HD inline bool prune_can_skip(float cc, float distance, const float* x, std::size_t x_stride,
                                    const float* center, std::size_t center_stride, int dims) {
    return voronoi_proposes_skip(cc, distance) &&
           (voronoi_is_exact(distance, dims) ||
            prefix_reaches_distance(x, x_stride, center, center_stride, dims, distance));
}
