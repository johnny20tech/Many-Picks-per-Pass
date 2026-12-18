// Exact farthest point sampling on the GPU.
//
// Methods:
//   base        one center per pass over all N points
//   prune       base + triangle-inequality pruning (same rule as scikit-matter VoronoiFPS)
//   pool        candidate pool: many exact picks per pass, then one batched flush
//   pool+prune  pool + tile-level pruning in the flush
//
// One invocation runs one setting (data, M, method, K) and appends one CSV row per repetition,
// in the format of docs/EXPERIMENTS.md section 6 (repository root). See README.md in this folder.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <cmath>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>
#include <functional>
#include <array>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/extrema.h>
#include <thrust/functional.h>
#include <thrust/gather.h>
#include <thrust/scatter.h>
#include <thrust/reduce.h>
#include <thrust/tuple.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/counting_iterator.h>
using namespace std;
#include "../prune_prefix.h"
#ifdef FPS_GEMM
#include <cublas_v2.h>
#endif

#define BTMAX 64     // largest --BT (centers per tile in the batched flush)
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

static double now() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
static int G(long n) { return (int)((n + 255) / 256); }

// ---------------------------------------------------------------- kernels
// Data X is column-major: X[k*N + i]. Centers are column-major too: CM[k*MM + j].

__global__ void addC(const float* X, const int* I, float* CM, int N, int MM, int m0, int nb, int D) {
    int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= nb * D) return;
    int b = id % nb, k = id / nb;
    CM[(size_t)k * MM + m0 + b] = X[(size_t)k * N + I[b]];
}

// base: apply one center cj
__global__ void upd1(const float* X, const float* CM, float* d, int* a, int N, int D, int MM, int cj) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= N) return;
    float s = 0;
    for (int k = 0; k < D; k++) { float t = X[(size_t)k * N + i] - CM[(size_t)k * MM + cj]; s = fmaf(t, t, s); }
    if (s < d[i]) { d[i] = s; a[i] = cj; }
}

// --fused (base only): upd1 with the argmax fused in. Pick m applies center c (the start point, or the previous pick,
// read from keys[m-1] on the device) and leaves the next pick in keys[m] as (d bits << 32 | ~index). Since d >= 0,
// the largest key has the largest d and, among equal d, the smallest index, as thrust::max_element. Same distance
// sum as upd1, so the sequence is identical; no host round trip per pick.
__global__ void __launch_bounds__(256) upd1F(const float* X, float* d, int* a, unsigned long long* keys, int N, int D,
                                             int m, int start) {
    int c = m == 0 ? start : (int)~(unsigned)keys[m - 1];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long best = 0;
    if (i < N) {
        float s = 0;
        for (int k = 0; k < D; k++) { float t = X[(size_t)k * N + i] - X[(size_t)k * N + c]; s = fmaf(t, t, s); }
        float v = d[i];
        if (s < v) { d[i] = s; a[i] = m; v = s; }
        best = ((unsigned long long)__float_as_uint(v) << 32) | (unsigned)~(unsigned)i;
    }
    for (int o = 16; o > 0; o >>= 1) {
        unsigned long long y = __shfl_down_sync(0xffffffffu, best, o);
        best = y > best ? y : best;
    }
    __shared__ unsigned long long w[8];
    if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int j = 1; j < 8; j++) best = w[j] > best ? w[j] : best;
        atomicMax(&keys[m], best);
    }
}

// cc[j*nbp + b] = |center j - center (m0+b)|^2 for every old center j < m0
__global__ void ccMat(const float* CM, float* cc, int MM, int m0, int nb, int nbp, int D) {
    int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= m0 * nb) return;
    int j = id % m0, b = id / m0;
    float s = 0;
    for (int k = 0; k < D; k++) { float t = CM[(size_t)k * MM + j] - CM[(size_t)k * MM + m0 + b]; s = fmaf(t, t, s); }
    cc[(size_t)j * nbp + b] = s;
}

// prune: one center cj; skip point i only when prune_can_skip proves the update cannot happen
__global__ void updP(const float* X, const float* CM, const float* cc, float* d, int* a, int N, int D, int MM, int cj,
                     unsigned long long* cnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= N) return;
    float di = d[i];
    if (cj > 0 && prune_can_skip(cc[a[i]], di, X + i, N, CM + cj, MM, D)) return;
    if (cnt) atomicAdd(cnt, 1ULL);
    float s = 0;
    for (int k = 0; k < D; k++) { float t = X[(size_t)k * N + i] - CM[(size_t)k * MM + cj]; s = fmaf(t, t, s); }
    if (s < di) { d[i] = s; a[i] = cj; }
}

// Batched flush of centers m0..m0+nb-1, BT centers per tile; nbp = nb rounded up to a multiple of BT, and the
// padding slots of the last tile repeat the last center (their sums are computed but never used).
// For every (point, center) pair the sum runs over k = 0..D-1 with fmaf, in the same order as upd1, so the
// distances are bit-identical to base whatever BT is and whichever kernel is used.
//
// updS (default, C8): the block stages the tile's centers in shared memory, DK coordinates at a time; each thread
// then reads each coordinate of its point once from global memory and uses it for BT fmafs. The padding is done
// while staging, so the inner loop has no clamp. Pruning is per point and per tile; a tile that every point of
// the block skips is not staged at all.
// updB (--flush gmem, the pre-C8 kernel): centers read straight from global memory, clamp in the inner loop.
#define DK 32  // coordinates per shared-memory stage

__device__ inline bool canSkipTile(const float* x, const float* centers, const float* cc,
                                   int n, int mm, int dims, int count, float distance) {
    // Check the cheap center-center filter for the entire tile before reading x.
    for (int j = 0; j < count; ++j)
        if (!voronoi_proposes_skip(cc[j], distance)) return false;
    if (voronoi_is_exact(distance, dims)) return true;
    for (int j = 0; j < count; ++j)
        if (!prefix_reaches_distance(x, n, centers + j, mm, dims, distance)) return false;
    return true;
}

template <int BT, bool PR>
__global__ void __launch_bounds__(256) updS(const float* X, const float* CM, const float* cc, float* d, int* a, int N,
                                            int D, int MM, int m0, int nb, int nbp, unsigned long long* cnt) {
    __shared__ float sc[DK][BT];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool live = i < N;
    float d0 = live ? d[i] : 0.f, m = d0; int a0 = live ? a[i] : 0, am = a0;
    for (int o = 0; o < nbp; o += BT) {
        bool work = live;
        if (PR && m0 > 0 && work) {
            work = !canSkipTile(X + i, CM + m0 + o, cc + (size_t)a0 * nbp + o,
                                N, MM, D, min(BT, nb - o), d0);
        }
        if (!__syncthreads_or(work)) continue;  // same value in every thread of the block
        if (work && cnt) atomicAdd(cnt, 1ULL);
        float s[BT];
#pragma unroll
        for (int j = 0; j < BT; j++) s[j] = 0;
        for (int k0 = 0; k0 < D; k0 += DK) {
            int kn = min(DK, D - k0);
            __syncthreads();  // every thread is done with the previous stage
            for (int e = threadIdx.x; e < kn * BT; e += blockDim.x) {
                int j = e % BT, kk = e / BT;
                sc[kk][j] = CM[(size_t)(k0 + kk) * MM + m0 + min(o + j, nb - 1)];
            }
            __syncthreads();
            if (work) {
                const float* xp = X + (size_t)k0 * N + i;
                for (int kk = 0; kk < kn; kk++) {
                    float x = xp[(size_t)kk * N];
#pragma unroll
                    for (int j = 0; j < BT; j++) { float t = x - sc[kk][j]; s[j] = fmaf(t, t, s[j]); }
                }
            }
        }
        if (work) {
#pragma unroll
            for (int j = 0; j < BT; j++) if (o + j < nb && s[j] < m) { m = s[j]; am = m0 + o + j; }
        }
    }
    if (live) { d[i] = m; a[i] = am; }
}

// N2 (--ppt P, P = 2 or 4): register-blocked tiled flush without pruning. Each thread owns P points of its block
// (i, i + 256, ...), so every coordinate a thread reads from shared memory feeds P subtractions and P FMAs. Each
// distance still sums (x_k - c_k)^2 with fmaf in coordinate order, so the result is bit-identical to updS.
template <int BT, int P>
__global__ void __launch_bounds__(256) updSP(const float* X, const float* CM, float* d, int* a, int N, int D, int MM,
                                             int m0, int nb, int nbp, unsigned long long* cnt) {
    __shared__ float sc[DK][BT];
    int base = blockIdx.x * (256 * P) + threadIdx.x;
    float m[P]; int am[P]; bool live[P];
#pragma unroll
    for (int p = 0; p < P; p++) {
        int i = base + p * 256; live[p] = i < N;
        m[p] = live[p] ? d[i] : 0.f; am[p] = live[p] ? a[i] : 0;
    }
    for (int o = 0; o < nbp; o += BT) {
        if (cnt) { int c = 0;
#pragma unroll
            for (int p = 0; p < P; p++) c += live[p];
            if (c) atomicAdd(cnt, (unsigned long long)c); }
        float s[P][BT];
#pragma unroll
        for (int p = 0; p < P; p++)
#pragma unroll
            for (int j = 0; j < BT; j++) s[p][j] = 0;
        for (int k0 = 0; k0 < D; k0 += DK) {
            int kn = min(DK, D - k0);
            __syncthreads();
            for (int e = threadIdx.x; e < kn * BT; e += blockDim.x) {
                int j = e % BT, kk = e / BT;
                sc[kk][j] = CM[(size_t)(k0 + kk) * MM + m0 + min(o + j, nb - 1)];
            }
            __syncthreads();
            if (live[0]) {
                const float* xp = X + (size_t)k0 * N + base;
                for (int kk = 0; kk < kn; kk++) {
                    float x[P];
#pragma unroll
                    for (int p = 0; p < P; p++) x[p] = live[p] ? xp[(size_t)kk * N + p * 256] : 0.f;
#pragma unroll
                    for (int j = 0; j < BT; j++) {
                        float c = sc[kk][j];
#pragma unroll
                        for (int p = 0; p < P; p++) { float t = x[p] - c; s[p][j] = fmaf(t, t, s[p][j]); }
                    }
                }
            }
        }
#pragma unroll
        for (int p = 0; p < P; p++)
            if (live[p]) {
#pragma unroll
                for (int j = 0; j < BT; j++) if (o + j < nb && s[p][j] < m[p]) { m[p] = s[p][j]; am[p] = m0 + o + j; }
            }
    }
#pragma unroll
    for (int p = 0; p < P; p++) { int i = base + p * 256; if (live[p]) { d[i] = m[p]; a[i] = am[p]; } }
}

template <int BT, bool PR>
__global__ void updB(const float* X, const float* CM, const float* cc, float* d, int* a, int N, int D, int MM,
                     int m0, int nb, int nbp, unsigned long long* cnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= N) return;
    float d0 = d[i], m = d0; int a0 = a[i], am = a0;
    for (int o = 0; o < nbp; o += BT) {
        if (PR && m0 > 0 && canSkipTile(X + i, CM + m0 + o, cc + (size_t)a0 * nbp + o,
                                         N, MM, D, min(BT, nb - o), d0)) continue;
        if (cnt) atomicAdd(cnt, 1ULL);
        float s[BT];
        for (int j = 0; j < BT; j++) s[j] = 0;
        for (int k = 0; k < D; k++) {
            float x = X[(size_t)k * N + i]; const float* c = CM + (size_t)k * MM + m0 + o;
#pragma unroll
            for (int j = 0; j < BT; j++) { int b = min(o + j, nb - 1) - o; float t = x - c[b]; s[j] = fmaf(t, t, s[j]); }
        }
        for (int j = 0; j < BT; j++) if (o + j < nb && s[j] < m) { m = s[j]; am = m0 + o + j; }
    }
    d[i] = m; a[i] = am;
}

// P[k*K + p] = X[k*N + I[p]]
__global__ void gather(const float* X, const int* I, float* P, int N, int K, int D) {
    int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= K * D) return;
    P[id] = X[(size_t)(id / K) * N + I[id % K]];
}

// Mat[p*K + q] = |P_p - P_q|^2, same summation order as upd1
__global__ void pairK(const float* P, float* Mat, int K, int D) {
    int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= K * K) return;
    int p = id / K, q = id % K;
    float s = 0;
    for (int k = 0; k < D; k++) { float t = P[k * K + p] - P[k * K + q]; s = fmaf(t, t, s); }
    Mat[id] = s;
}

// Xo[k*N + i] = X[k*N + perm[i]]  (C9: move every point to its new position, all coordinates)
__global__ void permX(const float* X, const int* perm, float* Xo, int N, int D) {
    long id = (long)blockIdx.x * blockDim.x + threadIdx.x; if (id >= (long)N * D) return;
    int i = (int)(id % N); long k = id / N;
    Xo[k * N + i] = X[k * N + perm[i]];
}

// ---------------------------------------------------------------- state
struct Dev {
    int N = 0, D = 0, MM = 0, KM = 0;
    float *X = nullptr, *d = nullptr, *dk = nullptr, *CM = nullptr, *cc = nullptr, *P = nullptr, *Mat = nullptr;
    int *a = nullptr, *I = nullptr;
    unsigned long long* cnt = nullptr;
    // C9 (--reorder): X, d and a are stored in a permuted order. orig[p] is the original index of the point at
    // position p and inv[o] its position; Xb, tf, ti1, ti2 are scratch for the permutation.
    float *Xb = nullptr, *tf = nullptr;
    int *orig = nullptr, *inv = nullptr, *ti1 = nullptr, *ti2 = nullptr;
} g;

static int gBT = 16;         // --BT
static int gStart = 0;       // --start: index of the first pick (default 0)
static bool gFused = false;  // --fused: base with the argmax fused into the update kernel
static bool gShared = true;  // --flush smem|gmem
static int gPPT = 1;         // --ppt: points per thread in the pool flush without pruning (1, 2, 4)
// --K auto (C3): K changes every round, between gKmin and gKmax (powers of two), starting at gK0
static bool gAuto = false;
static int gKmin = 64, gKmax = 1024, gK0 = 256;
// --Kprobe S (N2): after S consecutive rounds of at most 2 picks, the next round uses Kmax once, since the growth
// from K to 2K extrapolates poorly when every K tried certifies one pick (tight clusters larger than K). After a
// probe, S doubles. 0 turns it off.
static int gKprobe = 16;
static double gKhyst = 0.98;  // --Khyst: K moves only if the estimate is below this fraction of the current cost
// --reorder (C9): prune methods re-sort the points by (assigned center, d) after pick gReorder0, then each time the
// number of picks has grown by gReorderGrow, so that the threads of a warp agree on the pruning test and skip
// loads together.
static bool gReorder = false;
static int gReorder0 = 16;
static double gReorderGrow = 2;  // --reorder-grow: next reorder after this factor more picks
static int gReorders = 0;  // reorders done in the last run

// Apply a permutation: the point at new position i is the one at old position perm[i] (perm in g.ti1).
static void applyPerm() {
    thrust::device_ptr<int> perm(g.ti1);
    permX<<<(int)(((long)g.N * g.D + 255) / 256), 256>>>(g.X, g.ti1, g.Xb, g.N, g.D);
    swap(g.X, g.Xb);
    thrust::device_ptr<float> d(g.d), tf(g.tf);
    thrust::gather(perm, perm + g.N, d, tf);
    swap(g.d, g.tf);
    thrust::device_ptr<int> a(g.a), o(g.orig), t2(g.ti2);
    thrust::gather(perm, perm + g.N, a, t2);
    swap(g.a, g.ti2);
    t2 = thrust::device_ptr<int>(g.ti2);
    thrust::gather(perm, perm + g.N, o, t2);
    swap(g.orig, g.ti2);
    // inv[orig[p]] = p
    thrust::device_ptr<int> no(g.orig), inv(g.inv);
    thrust::scatter(thrust::counting_iterator<int>(0), thrust::counting_iterator<int>(g.N), no, inv);
}

// Sort the points by assigned center, and by d (largest first) within a center.
static void reorderPoints() {
    thrust::device_ptr<int> perm(g.ti1), a(g.a), t2(g.ti2);
    thrust::device_ptr<float> d(g.d), tf(g.tf);
    thrust::sequence(perm, perm + g.N);
    thrust::copy(d, d + g.N, tf);
    thrust::stable_sort_by_key(tf, tf + g.N, perm, thrust::greater<float>());
    thrust::gather(perm, perm + g.N, a, t2);
    thrust::stable_sort_by_key(t2, t2 + g.N, perm);
    applyPerm();
    gReorders++;
}

// Back to the original order (before each run, so every run and the verify run start from the same layout).
static void restoreOrder() {
    if (!g.orig) return;
    thrust::copy(thrust::device_ptr<int>(g.inv), thrust::device_ptr<int>(g.inv) + g.N, thrust::device_ptr<int>(g.ti1));
    applyPerm();
}

// argmax of d with ties to the smallest original index; returns the position
struct ArgMaxOrig {
    typedef thrust::tuple<float, int, int> T3;  // d, original index, position
    __host__ __device__ T3 operator()(const T3& x, const T3& y) const {
        float dx = thrust::get<0>(x), dy = thrust::get<0>(y);
        if (dx > dy) return x;
        if (dy > dx) return y;
        return thrust::get<1>(x) < thrust::get<1>(y) ? x : y;
    }
};
static int argmaxPos(int* origOut) {
    thrust::device_ptr<float> d(g.d); thrust::device_ptr<int> o(g.orig);
    auto z = thrust::make_zip_iterator(thrust::make_tuple(d, o, thrust::counting_iterator<int>(0)));
    ArgMaxOrig::T3 r = thrust::reduce(z, z + g.N, ArgMaxOrig::T3(-INFINITY, 0x7fffffff, -1), ArgMaxOrig());
    *origOut = thrust::get<1>(r);
    return thrust::get<2>(r);
}

template <int BT>
static void flushBT(bool prune, int m0, int nb, int nbp, unsigned long long* cnt) {
    if (gShared && !prune && gPPT == 2) {
        updSP<BT, 2><<<(g.N + 511) / 512, 256>>>(g.X, g.CM, g.d, g.a, g.N, g.D, g.MM, m0, nb, nbp, cnt);
    } else if (gShared && !prune && gPPT == 4) {
        updSP<BT, 4><<<(g.N + 1023) / 1024, 256>>>(g.X, g.CM, g.d, g.a, g.N, g.D, g.MM, m0, nb, nbp, cnt);
    } else if (gShared) {
        if (prune) updS<BT, true><<<G(g.N), 256>>>(g.X, g.CM, g.cc, g.d, g.a, g.N, g.D, g.MM, m0, nb, nbp, cnt);
        else updS<BT, false><<<G(g.N), 256>>>(g.X, g.CM, g.cc, g.d, g.a, g.N, g.D, g.MM, m0, nb, nbp, cnt);
    } else {
        if (prune) updB<BT, true><<<G(g.N), 256>>>(g.X, g.CM, g.cc, g.d, g.a, g.N, g.D, g.MM, m0, nb, nbp, cnt);
        else updB<BT, false><<<G(g.N), 256>>>(g.X, g.CM, g.cc, g.d, g.a, g.N, g.D, g.MM, m0, nb, nbp, cnt);
    }
}
#ifdef FPS_GEMM
// N1 (--flush gemm|tf32, built with -DFPS_GEMM -lcublas): NOT exact. The flush gets |x - c|^2 by the norm
// expansion |x|^2 + |c|^2 - 2 x.c, with x.c from one cuBLAS SGEMM per chunk of GCH centers (FP32, or TF32 tensor
// cores), clamped at 0. Selection, the K x K matrix and the greedy are unchanged, so the run measures what a GEMM
// flush costs and how far its picks drift; the pick sequence is expected to differ from base.
#define GCH 256
static int gGemm = 0;  // 1: FP32 SGEMM, 2: TF32 tensor cores
static cublasHandle_t gH;
static float *gGm = nullptr, *gXn = nullptr, *gCn = nullptr;
#define CB(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS error %d at line %d\n", (int)s, __LINE__); exit(1); } } while (0)

__global__ void normX(const float* X, float* xn, int N, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= N) return;
    float s = 0;
    for (int k = 0; k < D; k++) { float v = X[(size_t)k * N + i]; s = fmaf(v, v, s); }
    xn[i] = s;
}
__global__ void normC(const float* CM, float* cn, int MM, int m0, int nb, int D) {
    int b = blockIdx.x * blockDim.x + threadIdx.x; if (b >= nb) return;
    float s = 0;
    for (int k = 0; k < D; k++) { float v = CM[(size_t)k * MM + m0 + b]; s = fmaf(v, v, s); }
    cn[b] = s;
}
// Gm[j*N + i] = x_i . c_j for the nc centers of this chunk
__global__ void minG(const float* Gm, const float* xn, const float* cn, float* d, int* a, int N, int nc, int jbase) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= N) return;
    float m = d[i], x = xn[i]; int am = a[i];
    for (int j = 0; j < nc; j++) {
        float v = fmaxf(x + cn[j] - 2.f * Gm[(size_t)j * N + i], 0.f);
        if (v < m) { m = v; am = jbase + j; }
    }
    d[i] = m; a[i] = am;
}
// --flush dot: the updS tiled kernel (same staging, one point per thread, min in registers) with the inner step
// s += x*c (one FMA) instead of t = x - c; s += t*t (a subtraction and an FMA), then |x|^2 + |c|^2 - 2s clamped at 0.
// It isolates what the exact difference form costs in the same kernel. NOT exact.
template <int BT>
__global__ void __launch_bounds__(256) updDot(const float* X, const float* CM, const float* xn, const float* cn,
                                              float* d, int* a, int N, int D, int MM, int m0, int nb, int nbp) {
    __shared__ float sc[DK][BT];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool live = i < N;
    float m = live ? d[i] : 0.f, xi = live ? xn[i] : 0.f; int am = live ? a[i] : 0;
    for (int o = 0; o < nbp; o += BT) {
        float s[BT];
#pragma unroll
        for (int j = 0; j < BT; j++) s[j] = 0;
        for (int k0 = 0; k0 < D; k0 += DK) {
            int kn = min(DK, D - k0);
            __syncthreads();
            for (int e = threadIdx.x; e < kn * BT; e += blockDim.x) {
                int j = e % BT, kk = e / BT;
                sc[kk][j] = CM[(size_t)(k0 + kk) * MM + m0 + min(o + j, nb - 1)];
            }
            __syncthreads();
            if (live) {
                const float* xp = X + (size_t)k0 * N + i;
                for (int kk = 0; kk < kn; kk++) {
                    float x = xp[(size_t)kk * N];
#pragma unroll
                    for (int j = 0; j < BT; j++) s[j] = fmaf(x, sc[kk][j], s[j]);
                }
            }
        }
        if (live) {
#pragma unroll
            for (int j = 0; j < BT; j++) {
                float v = fmaxf(xi + cn[min(o + j, nb - 1)] - 2.f * s[j], 0.f);
                if (o + j < nb && v < m) { m = v; am = m0 + o + j; }
            }
        }
    }
    if (live) { d[i] = m; a[i] = am; }
}

static void flushGemm(int m0, int nb) {
    normC<<<G(nb), 256>>>(g.CM, gCn, g.MM, m0, nb, g.D);
    if (gGemm == 3) {
        int nbp = (nb + gBT - 1) / gBT * gBT;
        if (gBT == 16) updDot<16><<<G(g.N), 256>>>(g.X, g.CM, gXn, gCn, g.d, g.a, g.N, g.D, g.MM, m0, nb, nbp);
        else if (gBT == 32) updDot<32><<<G(g.N), 256>>>(g.X, g.CM, gXn, gCn, g.d, g.a, g.N, g.D, g.MM, m0, nb, nbp);
        else updDot<64><<<G(g.N), 256>>>(g.X, g.CM, gXn, gCn, g.d, g.a, g.N, g.D, g.MM, m0, nb, nbp);
        return;
    }
    const float one = 1, zero = 0;
    for (int o = 0; o < nb; o += GCH) {
        int nc = min(GCH, nb - o);
        // X is N x D column-major (ld N); the centers m0+o.. are rows of the MM x D column-major CM (ld MM)
        CB(cublasSgemm(gH, CUBLAS_OP_N, CUBLAS_OP_T, g.N, nc, g.D, &one, g.X, g.N, g.CM + m0 + o, g.MM, &zero, gGm, g.N));
        minG<<<G(g.N), 256>>>(gGm, gXn, gCn + o, g.d, g.a, g.N, nc, m0 + o);
    }
}
#endif

static void flush(bool prune, int m0, int nb, int nbp, unsigned long long* cnt) {
#ifdef FPS_GEMM
    if (gGemm) { flushGemm(m0, nb); return; }
#endif
    if (gBT == 16) flushBT<16>(prune, m0, nb, nbp, cnt);
    else if (gBT == 32) flushBT<32>(prune, m0, nb, nbp, cnt);
    else flushBT<64>(prune, m0, nb, nbp, cnt);
}

struct RunInfo {
    vector<int> seq;          // pick sequence
    vector<int> batch;        // picks certified in each selection round (one pass over N per round)
    vector<int> ks;           // pool size used in each round (pool methods)
    unsigned long long evals = 0, evalsTotal = 0;  // only filled when stats == true
    double phase[4] = {0, 0, 0, 0};                // seconds per phase (see Phase), when phase timing is on
};

// Phase timing. A CUDA event is recorded at every phase boundary on the default stream; the time between two
// consecutive events is charged to the phase that just ended. Host-only phases (the greedy loop) are covered too,
// because an event recorded while the GPU is idle completes as soon as it is submitted.
enum Phase { SELECT = 0, PAIRS = 1, GREEDY = 2, FLUSH = 3 };
struct PhaseTimer {
    bool on = true;
    vector<cudaEvent_t> ev;   // reused across runs
    vector<int> tag;
    size_t n = 0;
    void record(int t) {
        if (!on) return;
        if (n == ev.size()) { cudaEvent_t x; CK(cudaEventCreate(&x)); ev.push_back(x); }
        if (tag.size() <= n) tag.resize(n + 1);
        CK(cudaEventRecord(ev[n]));
        tag[n++] = t;
    }
    void start() { n = 0; record(-1); }
    void end(int t) { record(t); }
    void collect(double* out) {  // call after cudaDeviceSynchronize
        if (!on) return;
        for (size_t i = 1; i < n; i++) { float ms; CK(cudaEventElapsedTime(&ms, ev[i - 1], ev[i])); out[tag[i]] += ms / 1e3; }
    }
} T;

static void resetState() {
    restoreOrder();
    vector<float> inf(g.N, INFINITY);
    CK(cudaMemcpy(g.d, inf.data(), (size_t)g.N * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(g.a, 0, (size_t)g.N * 4));
    CK(cudaDeviceSynchronize());
}

static unsigned long long readCount() { unsigned long long h; CK(cudaMemcpy(&h, g.cnt, 8, cudaMemcpyDeviceToHost)); return h; }

// base and prune. Pick 0 is point 0; ties pick the smaller index (thrust::max_element returns the first).
// One pass per pick after the first (M - 1 passes): the M-th pick needs no update, since only indices are returned.
// --fused: one upd1F launch per pick, no host synchronization until the end.
static unsigned long long* gKeys = nullptr;
static int gKeysN = 0;
static RunInfo runBaseFused(int M) {
    RunInfo r; r.seq.push_back(gStart);
    if (gKeysN < M) { if (gKeys) CK(cudaFree(gKeys)); CK(cudaMalloc(&gKeys, (size_t)M * 8)); gKeysN = M; }
    CK(cudaMemset(gKeys, 0, (size_t)M * 8));
    T.start();
    for (int m = 0; m + 1 < M; m++) upd1F<<<G(g.N), 256>>>(g.X, g.d, g.a, gKeys, g.N, g.D, m, gStart);
    CK(cudaDeviceSynchronize());
    T.end(FLUSH);
    vector<unsigned long long> k(M > 1 ? M - 1 : 0);
    if (M > 1) CK(cudaMemcpy(k.data(), gKeys, (size_t)(M - 1) * 8, cudaMemcpyDeviceToHost));
    for (auto x : k) { r.seq.push_back((int)~(unsigned)x); r.batch.push_back(1); }
    T.collect(r.phase);
    return r;
}

static RunInfo runBase(int M, bool prune, bool stats) {
    if (gFused && !prune) return runBaseFused(M);
    RunInfo r; r.seq.push_back(gStart);
    thrust::device_ptr<float> td(g.d);
    unsigned long long* cnt = stats ? g.cnt : nullptr;
    if (stats) CK(cudaMemset(g.cnt, 0, 8));
    bool ro = prune && gReorder;
    int nextRo = gReorder0, pos = gStart;  // pos: position of the current pick (the original index without reordering)
    gReorders = 0;
    T.start();
    for (int m = 0; (int)r.seq.size() < M; m++) {
        int c = ro ? pos : r.seq[m];
        CK(cudaMemcpy(g.I, &c, 4, cudaMemcpyHostToDevice));
        addC<<<G(g.D), 256>>>(g.X, g.I, g.CM, g.N, g.MM, m, 1, g.D);
        if (prune) {
            if (m > 0) ccMat<<<G(m), 256>>>(g.CM, g.cc, g.MM, m, 1, 1, g.D);
            updP<<<G(g.N), 256>>>(g.X, g.CM, g.cc, g.d, g.a, g.N, g.D, g.MM, m, cnt);
        } else {
            upd1<<<G(g.N), 256>>>(g.X, g.CM, g.d, g.a, g.N, g.D, g.MM, m);
        }
        T.end(FLUSH);
        r.batch.push_back(1);
        if (ro) {
            if (m + 1 >= nextRo && m + 2 < M) { reorderPoints(); nextRo = max(nextRo + 1, (int)(nextRo * gReorderGrow)); }
            int o; td = thrust::device_ptr<float>(g.d);
            pos = argmaxPos(&o);
            r.seq.push_back(o);
        } else {
            r.seq.push_back((int)(thrust::max_element(td, td + g.N) - td));
        }
        T.end(SELECT);
    }
    CK(cudaDeviceSynchronize());
    T.collect(r.phase);
    if (stats) { r.evals = readCount(); r.evalsTotal = (unsigned long long)g.N * (M - 1); }
    return r;
}

// Greedy inside a pool of size K (val/idx: the top K+1 by d, mat: K x K, row stride ld). Certifies picks while the
// best remaining candidate beats tau = the (K+1)-th, at most K and at most `room`. Modifies val. Returns the picks.
static int greedy(vector<float>& val, const vector<int>& idx, const vector<float>& mat, int K, int ld, int room,
                  vector<int>* out) {
    float tv = val[K]; int tx = idx[K];
    int n = 0;
    while (n < room && n < K) {
        int b = 0;
        for (int j = 1; j < K; j++) if (val[j] > val[b] || (val[j] == val[b] && idx[j] < idx[b])) b = j;
        if (!(val[b] > tv || (val[b] == tv && idx[b] < tx))) break;
        if (out) out->push_back(idx[b]);
        n++;
        for (int j = 0; j < K; j++) val[j] = min(val[j], mat[(size_t)j * ld + b]);
    }
    return n;
}

// pool and pool+prune. Each round: flush the previous round's picks (the first center on the first pass), choose
// the pool, certify picks inside it. The last round's picks are never flushed, since only indices are returned,
// so the number of passes over N equals the number of rounds.
//
// Any K is exact in any round (the certificate only compares the pool with its own (K+1)-th value), so with
// --K auto (C3) K changes between rounds. After each round we estimate the cost per pick of the next round for
// K/2, K and 2K and keep the cheapest:
//   cost(K') = (t_sort + t_pairs*(K'/K)^2 + t_greedy*(b'K')/(bK) + t_scan*(b'/BT + 1/2)) / b'
// t_* are this round's measured times, t_scan is the last flush's time per tile (b'/BT + 1/2: the last tile of a
// round is half empty on average). b' for K/2 is exact: the greedy is replayed on the first K/2 candidates with
// tau = the (K/2+1)-th. b' for 2K extrapolates the growth from K/2 to K, smoothed over rounds:
// b(2K) = b(K) * g, g = running mean of b(K)/b(K/2), capped at 2K (the replay also runs below Kmin, so g keeps
// being measured at K = Kmin). K moves only when the estimate is at least 1 - Khyst (default 2%)
// cheaper, so measurement noise does not make it oscillate.
// End game: the last round's picks are never flushed, so finishing in one big round saves their scans. When the
// R picks still needed fit in the next round for some K' <= Kmax (predicted b(K') >= R) and that round costs less
// than R picks at the current rate, the next round uses the smallest such K'.
static RunInfo runPool(int M, int K, bool prune, bool stats) {
    RunInfo r; r.seq.push_back(gStart);
    vector<int> B{gStart};
    thrust::device_ptr<float> tk(g.dk);
    thrust::device_ptr<int> ti(g.I);
    int KM = gAuto ? gKmax : K;
    if (gAuto) K = gK0;
    vector<float> val(KM + 1), val2(KM + 1), mat((size_t)KM * KM);
    vector<int> idx(KM + 1), pidx(KM + 1);  // idx: original indices of the pool, pidx: their positions
    bool ro = prune && gReorder;
    int nextRo = gReorder0;
    gReorders = 0;
    vector<int> BP{gStart};  // positions of B
    unsigned long long* cnt = stats ? g.cnt : nullptr;
    unsigned long long tiles = 0;
    if (stats) CK(cudaMemset(g.cnt, 0, 8));
    int m0 = 0;
    double tScan = 0, grow = 1.5;
    int stall = 0, probeAt = gKprobe;
    const double HYST = gKhyst;
    T.start();
#ifdef FPS_GEMM
    if (gGemm) normX<<<G(g.N), 256>>>(g.X, gXn, g.N, g.D);  // once per run, timed with the first flush
#endif
    while ((int)r.seq.size() < M) {
        // flush batch B over all N points
        int nb = (int)B.size(), nbp = (nb + gBT - 1) / gBT * gBT;
        tiles += nbp / gBT;
        double h0 = now();
        CK(cudaMemcpy(g.I, (ro ? BP : B).data(), nb * 4, cudaMemcpyHostToDevice));
        addC<<<G((long)nb * g.D), 256>>>(g.X, g.I, g.CM, g.N, g.MM, m0, nb, g.D);
        if (prune && m0 > 0) ccMat<<<G((long)m0 * nb), 256>>>(g.CM, g.cc, g.MM, m0, nb, nbp, g.D);
        flush(prune, m0, nb, nbp, cnt);
        T.end(FLUSH);
        if (gAuto) { CK(cudaDeviceSynchronize()); tScan = (now() - h0) / (nbp / gBT); }
        m0 += nb;
        if (ro && m0 >= nextRo && (int)r.seq.size() < M) { reorderPoints(); while (nextRo <= m0) nextRo = max(nextRo + 1, (int)(nextRo * gReorderGrow)); }

        // pool = top-K by d (ties: smaller index first, via stable sort); tau = the (K+1)-th
        double h1 = now();
        if (ro) {  // positions listed in original-index order, so the stable sort still breaks ties by original index
            thrust::device_ptr<int> inv(g.inv);
            thrust::copy(inv, inv + g.N, ti);
            thrust::gather(inv, inv + g.N, thrust::device_ptr<float>(g.d), tk);
        } else {
            CK(cudaMemcpy(g.dk, g.d, (size_t)g.N * 4, cudaMemcpyDeviceToDevice));
            thrust::sequence(ti, ti + g.N);
        }
        thrust::stable_sort_by_key(tk, tk + g.N, ti, thrust::greater<float>());
        CK(cudaMemcpy(val.data(), g.dk, (K + 1) * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(idx.data(), g.I, (K + 1) * 4, cudaMemcpyDeviceToHost));
        if (ro) {  // idx holds positions; the greedy needs original indices for its ties and the output
            pidx = idx;
            thrust::gather(ti, ti + K + 1, thrust::device_ptr<int>(g.orig), thrust::device_ptr<int>(g.ti1));
            CK(cudaMemcpy(idx.data(), g.ti1, (K + 1) * 4, cudaMemcpyDeviceToHost));
        }
        T.end(SELECT);
        double h2 = now();
        gather<<<G((long)K * g.D), 256>>>(g.X, g.I, g.P, g.N, K, g.D);
        pairK<<<G((long)K * K), 256>>>(g.P, g.Mat, K, g.D);
        CK(cudaMemcpy(mat.data(), g.Mat, (size_t)K * K * 4, cudaMemcpyDeviceToHost));
        T.end(PAIRS);
        double h3 = now();

        // At most K picks per round: more is only possible once every distance is 0 (M above the number of
        // distinct points), and it would overflow g.cc.
        int room = M - (int)r.seq.size();
        int half = K / 2, bHalf = 0;
        if (gAuto && half >= 1) {  // replay on the first K/2 (before val is modified), also below Kmin: it measures growth
            copy(val.begin(), val.begin() + half + 1, val2.begin());
            bHalf = greedy(val2, idx, mat, half, K, room, nullptr);
        }
        double h4 = now();
        B.clear();
        greedy(val, idx, mat, K, K, room, &B);
        r.seq.insert(r.seq.end(), B.begin(), B.end());
        if (ro) {  // positions of the picks, for the flush (no reorder happens before it)
            BP.clear();
            for (int o : B) for (int j = 0; j < K; j++) if (idx[j] == o) { BP.push_back(pidx[j]); break; }
        }
        T.end(GREEDY);
        r.batch.push_back((int)B.size());
        r.ks.push_back(K);

        if (gAuto && (int)r.seq.size() < M) {
            double tSort = h2 - h1, tPairs = h3 - h2, tGreedy = now() - h4;
            int b = max(1, (int)B.size());
            auto cost = [&](int k2, double b2) {
                b2 = max(1.0, b2);
                double kr = (double)k2 / K;
                return (tSort + tPairs * kr * kr + tGreedy * kr * b2 / b + tScan * (b2 / gBT + 0.5)) / b2;
            };
            if (bHalf > 0) grow = 0.5 * grow + 0.5 * min(2.0, (double)b / bHalf);
            int best = K; double c0 = cost(K, b), cb = HYST * c0;
            if (half >= gKmin) { double c = cost(half, bHalf); if (c < cb) { cb = c; best = half; } }
            if (2 * K <= gKmax && 2 * K + 1 <= g.N) {
                if (cost(2 * K, min(2.0 * K, b * grow)) < cb) best = 2 * K;
            }
            int R = M - (int)r.seq.size();
            double pred = half >= gKmin ? bHalf : 0, rate = min(c0, cost(best, best == half ? bHalf : best == K ? b
                                                                     : min(2.0 * K, b * grow)));
            for (int k2 = half >= gKmin ? half : K; k2 <= gKmax && k2 + 1 <= g.N; k2 *= 2) {
                if (k2 == K) pred = b; else if (k2 > K) pred = min((double)k2, pred * grow);
                if (pred < R) continue;
                double kr = (double)k2 / K, fin = tSort + tPairs * kr * kr + tGreedy * kr * R / b;
                if (fin < rate * R) best = k2;
                break;
            }
            K = best;
            if (gKprobe > 0) {
                stall = (int)B.size() <= 2 ? stall + 1 : 0;
                if (stall >= probeAt && K < gKmax) {
                    int kp = gKmax;
                    while (kp + 1 > g.N) kp /= 2;
                    K = max(K, kp); stall = 0; probeAt *= 2;
                }
            }
        }
    }
    CK(cudaDeviceSynchronize());
    T.collect(r.phase);
    if (stats) { r.evals = readCount(); r.evalsTotal = (unsigned long long)g.N * tiles; }
    return r;
}

// ---------------------------------------------------------------- CLI
static void usage() {
    fprintf(stderr,
        "usage: fps_gpu --data FILE.bin --M N --method base|prune|pool|pool+prune [options]\n"
        "  --start I        index of the first pick (default 0)\n"
        "  --Kprobe S       with --K auto: after S rounds of at most 2 picks, try Kmax once (default 16, 0: off)\n"
        "  --fused          base only: argmax fused into the update kernel, no host sync per pick\n"
        "  --ppt P          points per thread in the pool flush without pruning: 1 (default), 2 or 4\n"
        "  --K N|auto       pool size (pool methods, default 256); auto (C3) picks K per round between\n"
        "                   --Kmin and --Kmax (default 64, 1024), starting at --K0 (default 256)\n"
        "  --BT N           centers per flush tile: 16, 32 or 64 (pool methods, default 16)\n"
        "  --flush KIND     smem (default, tiles staged in shared memory) or gmem (the pre-C8 kernel;\n"
        "                   its CSV method gets the suffix /gmem)\n"
        "  --reps N         timed repetitions (default 5)\n"
        "  --csv FILE       append one row per repetition (header written if the file is new)\n"
        "  --dataset NAME   name in the CSV (default: file name without directory and .bin)\n"
        "  --device NAME    device label in the CSV (default rtx5080)\n"
        "  --verify         also run base (untimed) and check each timed pick sequence against it\n"
        "  --stats          one extra untimed run that counts evaluations (prune methods)\n"
        "  --no-phases      do not record per-phase times (t_select, t_pairs, t_greedy, t_flush)\n"
        "  --seq-out FILE   write the pick sequence, one index per line\n"
        "  --batch-out FILE write the number of picks certified in each round, one per line\n"
        "  --k-out FILE     write the pool size used in each round, one per line (pool methods)\n"
        "  --radius         print the covering radius (squared, reference sum) of the last timed run's picks\n"
#ifdef FPS_GEMM
        "  --flush gemm|tf32  pool only, NOT exact: flush by norm expansion with cuBLAS SGEMM (FP32 or TF32)\n"
        "  --flush dot      pool only, NOT exact: the tiled flush with x.c (one FMA) and norm expansion\n"
#endif
        "  --reorder [N]    prune methods (C9): sort the points by (assigned center, d) after pick N (default 16)\n"
        "                   and again each time the picks grow by --reorder-grow F (default 2); the CSV\n"
        "                   method gets the suffix /reorder\n");
    exit(2);
}

int main(int argc, char** argv) {
    string data, method, csv, dataset, device = "rtx5080", seqOut, batchOut, kOut;
    int M = 0, K = 256, reps = 5; bool verify = false, stats = false, phaseTiming = true, radius = false;
    for (int i = 1; i < argc; i++) {
        string o = argv[i];
        auto next = [&]() -> string { if (i + 1 >= argc) usage(); return argv[++i]; };
        if (o == "--data") data = next();
        else if (o == "--M") M = atoi(next().c_str());
        else if (o == "--K") { string v = next(); if (v == "auto") gAuto = true; else K = atoi(v.c_str()); }
        else if (o == "--Kmin") gKmin = atoi(next().c_str());
        else if (o == "--Kmax") gKmax = atoi(next().c_str());
        else if (o == "--K0") gK0 = atoi(next().c_str());
        else if (o == "--Kprobe") gKprobe = atoi(next().c_str());
        else if (o == "--start") gStart = atoi(next().c_str());
        else if (o == "--fused") gFused = true;
        else if (o == "--ppt") gPPT = atoi(next().c_str());
        else if (o == "--Khyst") gKhyst = atof(next().c_str());
        else if (o == "--BT") gBT = atoi(next().c_str());
        else if (o == "--flush") {
            string v = next();
            if (v == "smem") gShared = true; else if (v == "gmem") gShared = false;
#ifdef FPS_GEMM
            else if (v == "gemm") gGemm = 1; else if (v == "tf32") gGemm = 2; else if (v == "dot") gGemm = 3;
#endif
            else usage();
        }
        else if (o == "--radius") radius = true;
        else if (o == "--method") method = next();
        else if (o == "--reps") reps = atoi(next().c_str());
        else if (o == "--csv") csv = next();
        else if (o == "--dataset") dataset = next();
        else if (o == "--device") device = next();
        else if (o == "--verify") verify = true;
        else if (o == "--no-phases") phaseTiming = false;
        else if (o == "--stats") stats = true;
        else if (o == "--seq-out") seqOut = next();
        else if (o == "--batch-out") batchOut = next();
        else if (o == "--k-out") kOut = next();
        else if (o == "--reorder-grow") gReorderGrow = atof(next().c_str());
        else if (o == "--reorder") { gReorder = true; if (i + 1 < argc && isdigit((unsigned char)argv[i + 1][0])) gReorder0 = atoi(argv[++i]); }
        else usage();
    }
    bool isPool = method == "pool" || method == "pool+prune";
    bool isPrune = method == "prune" || method == "pool+prune";
    if (data.empty() || M <= 0 || reps <= 0 || !(isPool || method == "base" || method == "prune")) usage();
    if (gBT != 16 && gBT != 32 && gBT != 64) usage();
    if (gAuto && !(gKmin >= 1 && gKmin <= gK0 && gK0 <= gKmax)) usage();
    if (gAuto) K = gKmax;  // allocation size; runPool starts at gK0
    string kCol = gAuto ? "auto" : to_string(K);
    if (gReorder && !isPrune) usage();
    string methodOut = method + (isPool && !gShared ? "/gmem" : "") + (isPool && gPPT > 1 ? "/ppt" + to_string(gPPT) : "") + (gReorder ? "/reorder" : "");
    if (gFused && method != "base") usage();
    if (gFused) methodOut = method + "/fused";
#ifdef FPS_GEMM
    if (gGemm && (!isPool || isPrune || gReorder)) usage();
    if (gGemm) methodOut = method + (gGemm == 1 ? "/gemm" : gGemm == 2 ? "/tf32" : "/dot");
#endif
    if (dataset.empty()) {
        dataset = data.substr(data.find_last_of("/\\") + 1);
        if (dataset.size() > 4 && dataset.compare(dataset.size() - 4, 4, ".bin") == 0) dataset.resize(dataset.size() - 4);
    }

    // load
    FILE* f = fopen(data.c_str(), "rb");
    if (!f) { perror(data.c_str()); return 1; }
    int hd[2];
    if (fread(hd, 4, 2, f) != 2) { fprintf(stderr, "bad header\n"); return 1; }
    g.N = hd[0]; g.D = hd[1]; g.MM = M;
    if (M > g.N) { fprintf(stderr, "M > N\n"); return 1; }
    if (gStart < 0 || gStart >= g.N) { fprintf(stderr, "need 0 <= start < N\n"); return 1; }
    if (isPool && (K < 1 || K + 1 > g.N)) { fprintf(stderr, "need 1 <= K < N\n"); return 1; }
    vector<float> X((size_t)g.N * g.D);
    if (fread(X.data(), 4, X.size(), f) != X.size()) { fprintf(stderr, "file too short\n"); return 1; }
    fclose(f);
    // NaN or Inf would break the total order the exactness argument needs
    for (size_t i = 0; i < X.size(); i++)
        if (!std::isfinite(X[i])) { fprintf(stderr, "non-finite value at element %zu\n", i); return 1; }

    // allocate
    CK(cudaMalloc(&g.X, X.size() * 4));
    CK(cudaMemcpy(g.X, X.data(), X.size() * 4, cudaMemcpyHostToDevice));
    vector<float>().swap(X);
    CK(cudaMalloc(&g.d, (size_t)g.N * 4));
    CK(cudaMalloc(&g.a, (size_t)g.N * 4));
    CK(cudaMalloc(&g.I, (size_t)g.N * 4));
    CK(cudaMalloc(&g.cnt, 8));
    CK(cudaMalloc(&g.CM, (size_t)g.MM * g.D * 4));
    if (isPrune) CK(cudaMalloc(&g.cc, (size_t)g.MM * (isPool ? K + BTMAX : 1) * 4));
    if (gReorder) {
        CK(cudaMalloc(&g.Xb, (size_t)g.N * g.D * 4));
        CK(cudaMalloc(&g.tf, (size_t)g.N * 4));
        CK(cudaMalloc(&g.orig, (size_t)g.N * 4));
        CK(cudaMalloc(&g.inv, (size_t)g.N * 4));
        CK(cudaMalloc(&g.ti1, (size_t)g.N * 4));
        CK(cudaMalloc(&g.ti2, (size_t)g.N * 4));
        thrust::sequence(thrust::device_ptr<int>(g.orig), thrust::device_ptr<int>(g.orig) + g.N);
        thrust::sequence(thrust::device_ptr<int>(g.inv), thrust::device_ptr<int>(g.inv) + g.N);
        if (!g.dk) CK(cudaMalloc(&g.dk, (size_t)g.N * 4));
    }
    if (isPool) {
        g.KM = K;
        if (!g.dk) CK(cudaMalloc(&g.dk, (size_t)g.N * 4));
        CK(cudaMalloc(&g.P, (size_t)K * g.D * 4));
        CK(cudaMalloc(&g.Mat, (size_t)K * K * 4));
    }
#ifdef FPS_GEMM
    if (gGemm) {
        CB(cublasCreate(&gH));
        if (gGemm == 2) CB(cublasSetMathMode(gH, CUBLAS_TF32_TENSOR_OP_MATH));
        CK(cudaMalloc(&gGm, (size_t)g.N * GCH * 4));
        CK(cudaMalloc(&gXn, (size_t)g.N * 4));
        CK(cudaMalloc(&gCn, (size_t)(K + 1) * 4));
    }
#endif

    T.on = phaseTiming;
    auto run = [&](int m, bool st) {
        resetState();
        return isPool ? runPool(m, K, isPrune, st) : runBase(m, isPrune, st);
    };

    // warm-up (JIT, caches), then timed repetitions. resetState() is not timed.
    run(min(M, 64), false);
    vector<double> times; vector<array<double, 4>> phases; RunInfo last;
    vector<int> rounds(reps);
    vector<vector<int>> sequences;
    for (int r = 0; r < reps; r++) {
        resetState();
        double t0 = now();
        last = isPool ? runPool(M, K, isPrune, false) : runBase(M, isPrune, false);
        times.push_back(now() - t0);
        rounds[r] = (int)last.batch.size();
        if (verify) sequences.push_back(last.seq);
        phases.push_back({last.phase[0], last.phase[1], last.phase[2], last.phase[3]});
    }
    T.on = false;  // the untimed runs below need no phase timing

    vector<string> identical(reps);
    bool allIdentical = true;
    if (verify) {
        resetState();
        gFused = false;  // the reference is the unfused base
        RunInfo ref = runBase(M, false, false);
        for (int r = 0; r < reps; r++) {
            bool match = sequences[r] == ref.seq;
            identical[r] = match ? "1" : "0";
            if (!match) allIdentical = false;
        }
    }
    string evalsFrac = "";
    if (stats && isPrune && M > 1) {
        RunInfo s = run(M, true);
        char b[32]; snprintf(b, sizeof b, "%.6f", (double)s.evals / (double)s.evalsTotal); evalsFrac = b;
    }

    // --radius: covering radius of the last timed run's picks, max over points of the squared distance to the nearest
    // pick, with the reference sum (upd1). Untimed; one pass per pick.
    if (radius) {
        resetState();
        for (int m = 0; m < (int)last.seq.size(); m++) {
            int c = last.seq[m];
            CK(cudaMemcpy(g.I, &c, 4, cudaMemcpyHostToDevice));
            addC<<<G(g.D), 256>>>(g.X, g.I, g.CM, g.N, g.MM, m, 1, g.D);
            upd1<<<G(g.N), 256>>>(g.X, g.CM, g.d, g.a, g.N, g.D, g.MM, m);
        }
        thrust::device_ptr<float> td(g.d);
        float r2 = *thrust::max_element(td, td + g.N);
        fprintf(stderr, "radius2=%.9g\n", r2);
    }

    // output
    if (!csv.empty()) {
        FILE* c = fopen(csv.c_str(), "a");
        if (!c) { perror(csv.c_str()); return 1; }
        fseek(c, 0, SEEK_END);
        if (ftell(c) == 0)
            fprintf(c, "dataset,N,D,M,method,K,BT,device,threads,rep,time_s,rounds,identical,"
                       "t_select,t_pairs,t_greedy,t_flush,evals_frac\n");
        for (int r = 0; r < reps; r++) {
            // phase columns: empty with --no-phases; t_pairs and t_greedy are empty for base methods (no such phase)
            char ph[4][24] = {"", "", "", ""};
            if (phaseTiming)
                for (int p = 0; p < 4; p++)
                    if (isPool || p == SELECT || p == FLUSH) snprintf(ph[p], sizeof ph[p], "%.6f", phases[r][p]);
            fprintf(c, "%s,%d,%d,%d,%s,%s,%s,%s,,%d,%.6f,%d,%s,%s,%s,%s,%s,%s\n", dataset.c_str(), g.N, g.D, M,
                    methodOut.c_str(), isPool ? kCol.c_str() : "", isPool ? to_string(gBT).c_str() : "",
                    device.c_str(), r, times[r], rounds[r], identical[r].c_str(), ph[SELECT], ph[PAIRS], ph[GREEDY],
                    ph[FLUSH], evalsFrac.c_str());
        }
        fclose(c);
    }
    if (!seqOut.empty()) { FILE* s = fopen(seqOut.c_str(), "w"); if (!s) { perror(seqOut.c_str()); return 1; } for (int x : last.seq) fprintf(s, "%d\n", x); fclose(s); }
    if (!kOut.empty()) { FILE* s = fopen(kOut.c_str(), "w"); if (!s) { perror(kOut.c_str()); return 1; } for (int x : last.ks) fprintf(s, "%d\n", x); fclose(s); }
    if (!batchOut.empty()) { FILE* s = fopen(batchOut.c_str(), "w"); if (!s) { perror(batchOut.c_str()); return 1; } for (int x : last.batch) fprintf(s, "%d\n", x); fclose(s); }

    vector<double> st = times; sort(st.begin(), st.end());
    double med = st[st.size() / 2];
    fprintf(stderr, "%s N=%d D=%d M=%d %s%s: median %.4fs over %d reps, rounds %d%s%s%s%s\n", dataset.c_str(), g.N, g.D, M,
            methodOut.c_str(), isPool ? (" K=" + kCol + " BT=" + to_string(gBT)).c_str() : "", med, reps, rounds.back(),
            verify ? ", identical=" : "", verify ? (allIdentical ? "1" : "0") : "", evalsFrac.empty() ? "" : ", evals_frac=", evalsFrac.c_str());
    return allIdentical ? 0 : 3;
}
