// fps_cpu.cpp: exact farthest point sampling on the CPU (OpenMP + AVX2/FMA).
//
// Methods
//   serial  scalar single-thread oracle (reference)
//   base    one parallel pass over all points + argmax per pick
//   prune   Voronoi pruning, made exact: an error bound, or a reference distance prefix, certifies each skip
//   pool    candidate pool: many exact picks per pass (proposal Section 2)
//
// Exactness. Every distance that decides a pick is computed exactly like the GPU kernels do:
//     s = 0; for k = 0..D-1: t = x[k] - c[k]; s = fma(t, t, s)
// The AVX2 kernels vectorize across 8 points (never across k), so this order is kept bit for bit.
// Hence all methods, any thread count and any OpenMP schedule give the same distances, and the same pick
// sequence as the serial oracle and as the GPU code. Ties: larger distance first, then smaller index.
//
// Input: --data file.bin (int32 N, int32 D, float32 column-major X[k*N+i], see code/convert_hdf5.py)
//        or --synth kind,N,D,seed with kind in uni, clu, sphere, grid (many ties), dup (exact duplicates).
// Output: one CSV row per timed run in the shared format of docs/EXPERIMENTS.md Section 6, and a summary on stdout.
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "../prune_prefix.h"
using namespace std;

struct Cand {
  float v;
  int i;
};
static inline bool better(const Cand& a, const Cand& b) { return a.v > b.v || (a.v == b.v && a.i < b.i); }
static const Cand NONE = {-INFINITY, INT_MAX};
// Ablation of the two pool rules (rebuttal, reviewer hvQb W3); --ablate, pool only, default 0 (ours).
//   1 (thr): our (K+1)-th threshold, but candidates compared by distance only: ties go to the first in pool
//            position (as in MAX-DIV), and a pick must be strictly farther than the threshold.
//   2 (ord): our (distance, index) order, but MAX-DIV's stop rule: the threshold is the K-th pool distance at the
//            start of the round, and picks continue while the best is at least that distance.
static int ABL = 0;
static inline bool pbetter(const Cand& a, const Cand& b) { return ABL == 1 ? a.v > b.v : better(a, b); }

static int N = 0, D = 0;
static long NT = 0;              // number of 8-point tiles
static float* X = nullptr;       // row-major, N rows of D floats
static float* dbuf = nullptr;    // distance to the selected set; NT*8 entries, padding lanes hold -inf
static vector<float*> TB;        // per-thread tile buffer, D*8 floats

static double now() { return omp_get_wtime(); }
[[noreturn]] static void die(const string& msg) {
  fprintf(stderr, "error: %s\n", msg.c_str());
  exit(1);
}
static float* falloc(size_t n) {
  size_t bytes = ((n ? n : 1) * sizeof(float) + 63) / 64 * 64;
  float* p = (float*)aligned_alloc(64, bytes);
  if (!p) die("out of memory");
  return p;
}
static inline const float* row(long i) { return X + (size_t)i * D; }

// ---------------------------------------------------------------- distance kernels
static inline float dist_seq(const float* x, const float* c) {
  float s = 0.f;
  for (int k = 0; k < D; k++) {
    float t = x[k] - c[k];
    s = fmaf(t, t, s);
  }
  return s;
}

// Any summation order: center-center distances for the Voronoi test (prune_prefix.h allows any order).
static inline float dist_fast(const float* x, const float* c) {
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  int k = 0;
  for (; k + 16 <= D; k += 16) {
    __m256 t0 = _mm256_sub_ps(_mm256_loadu_ps(x + k), _mm256_loadu_ps(c + k));
    __m256 t1 = _mm256_sub_ps(_mm256_loadu_ps(x + k + 8), _mm256_loadu_ps(c + k + 8));
    a0 = _mm256_fmadd_ps(t0, t0, a0);
    a1 = _mm256_fmadd_ps(t1, t1, a1);
  }
  for (; k + 8 <= D; k += 8) {
    __m256 t0 = _mm256_sub_ps(_mm256_loadu_ps(x + k), _mm256_loadu_ps(c + k));
    a0 = _mm256_fmadd_ps(t0, t0, a0);
  }
  alignas(32) float tmp[8];
  _mm256_store_ps(tmp, _mm256_add_ps(a0, a1));
  float s = 0.f;
  for (int l = 0; l < 8; l++) s += tmp[l];
  for (; k < D; k++) {
    float t = x[k] - c[k];
    s = fmaf(t, t, s);
  }
  return s;
}

static inline void transpose8(__m256 r[8]) {
  __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]);
  __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
  __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]);
  __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
  __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
  r[0] = _mm256_permute2f128_ps(s0, s4, 0x20);
  r[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
  r[2] = _mm256_permute2f128_ps(s2, s6, 0x20);
  r[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
  r[4] = _mm256_permute2f128_ps(s0, s4, 0x31);
  r[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
  r[6] = _mm256_permute2f128_ps(s2, s6, 0x31);
  r[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
}

// tile[k*8 + l] = rows[l][k]: 8 points side by side, so one AVX2 register holds dimension k of 8 points.
static inline void load_tile(const float* const rows[8], float* __restrict tile) {
  int k = 0;
  for (; k + 8 <= D; k += 8) {
    __m256 r[8];
    for (int l = 0; l < 8; l++) r[l] = _mm256_loadu_ps(rows[l] + k);
    transpose8(r);
    for (int j = 0; j < 8; j++) _mm256_store_ps(tile + (size_t)(k + j) * 8, r[j]);
  }
  for (; k < D; k++)
    for (int l = 0; l < 8; l++) tile[(size_t)k * 8 + l] = rows[l][k];
}

static inline void tile_rows(long t, const float* rows[8]) {
  for (int l = 0; l < 8; l++) rows[l] = row(min<long>(t * 8 + l, N - 1));
}

// acc[b] lane l = distance from point l of the tile to center c[b], summed over k in order.
template <int NB>
static inline void tile_dist(const float* __restrict tile, const float* const* c, __m256* acc) {
  for (int b = 0; b < NB; b++) acc[b] = _mm256_setzero_ps();
  for (int k = 0; k < D; k++) {
    __m256 x = _mm256_load_ps(tile + (size_t)k * 8);
    for (int b = 0; b < NB; b++) {
      __m256 t = _mm256_sub_ps(x, _mm256_broadcast_ss(c[b] + k));
      acc[b] = _mm256_fmadd_ps(t, t, acc[b]);
    }
  }
}

// min(m, distance to each of the nc centers); nc is a multiple of NB.
template <int NB>
static __m256 tile_min(const float* tile, const float* const* cp, size_t nc, __m256 m) {
  for (size_t g = 0; g < nc; g += NB) {
    __m256 acc[NB];
    tile_dist<NB>(tile, cp + g, acc);
    for (int b = 0; b < NB; b++) m = _mm256_min_ps(m, acc[b]);
  }
  return m;
}
typedef __m256 (*MinFn)(const float*, const float* const*, size_t, __m256);
static MinFn pick_min(int bt) {
  switch (bt) {
    case 1: return tile_min<1>;
    case 2: return tile_min<2>;
    case 4: return tile_min<4>;
    case 8: return tile_min<8>;
  }
  die("--bt must be 1, 2, 4 or 8");
}

// ---------------------------------------------------------------- methods
struct Run {
  vector<int> S;
  double t = 0, t_select = -1, t_pairs = -1, t_greedy = -1, t_flush = -1, evals = -1;
  long rounds = -1;
};

static void init_d() {
  for (long i = 0; i < NT * 8; i++) dbuf[i] = i < N ? INFINITY : -INFINITY;
}

static Run run_serial(int M) {
  Run r;
  vector<float> d(N, INFINITY);
  r.S.assign(1, 0);
  double t0 = now();
  // one pass per pick after the first: the M-th pick needs no update, since only indices are returned
  while ((int)r.S.size() < M) {
    const float* c = row(r.S.back());
    for (int i = 0; i < N; i++) {
      float s = dist_seq(row(i), c);
      if (s < d[i]) d[i] = s;
    }
    int b = 0;
    for (int i = 1; i < N; i++)
      if (d[i] > d[b]) b = i;  // strict: the first maximum, i.e. the smallest index on ties
    r.S.push_back(b);
  }
  r.t = now() - t0;
  r.rounds = M - 1;
  return r;
}

static Run run_base(int M) {
  Run r;
  init_d();
  r.S.assign(1, 0);
  vector<Cand> best(omp_get_max_threads());
  double t0 = now();
  while ((int)r.S.size() < M) {
    const float* c = row(r.S.back());
#pragma omp parallel
    {
      int tid = omp_get_thread_num();
      float* tile = TB[tid];
      Cand bt = NONE;
#pragma omp for schedule(runtime) nowait
      for (long t = 0; t < NT; t++) {
        const float* rows[8];
        tile_rows(t, rows);
        load_tile(rows, tile);
        __m256 acc;
        tile_dist<1>(tile, &c, &acc);
        float* dt = dbuf + t * 8;
        _mm256_store_ps(dt, _mm256_min_ps(_mm256_load_ps(dt), acc));
        long lim = min<long>(8, N - t * 8);
        for (long l = 0; l < lim; l++) {
          Cand ci = {dt[l], (int)(t * 8 + l)};
          if (better(ci, bt)) bt = ci;
        }
      }
      best[tid] = bt;
    }
    Cand b = NONE;
    for (auto& x : best)
      if (better(x, b)) b = x;
    r.S.push_back(b.i);
  }
  r.t = now() - t0;
  r.rounds = M - 1;
  return r;
}

static Run run_prune(int M) {
  Run r;
  init_d();
  r.S.assign(1, 0);
  vector<int> a(N, 0);    // index (in pick order) of the current nearest center
  vector<float> cc(M);    // cc[j] = |center j - new center|^2
  vector<Cand> best(omp_get_max_threads());
  long long evals = 0;
  double t0 = now();
  for (int m = 0; (int)r.S.size() < M; m++) {
    const float* c = row(r.S[m]);
    if (m > 0) {
#pragma omp parallel for schedule(static) if ((long)m * D >= 65536)
      for (int j = 0; j < m; j++) cc[j] = dist_fast(row(r.S[j]), c);
    }
#pragma omp parallel reduction(+ : evals)
    {
      int tid = omp_get_thread_num();
      float* tile = TB[tid];
      Cand bt = NONE;
      int pend[8], np = 0;
      auto process = [&]() {  // exact distances for up to 8 surviving points, vectorized across points
        const float* rows[8];
        for (int l = 0; l < 8; l++) rows[l] = row(pend[min(l, np - 1)]);
        load_tile(rows, tile);
        __m256 acc;
        tile_dist<1>(tile, &c, &acc);
        alignas(32) float s[8];
        _mm256_store_ps(s, acc);
        for (int l = 0; l < np; l++) {
          int i = pend[l];
          if (s[l] < dbuf[i]) {
            dbuf[i] = s[l];
            a[i] = m;
          }
          Cand ci = {dbuf[i], i};
          if (better(ci, bt)) bt = ci;
        }
        evals += np;
        np = 0;
      };
#pragma omp for schedule(runtime) nowait
      for (long t = 0; t < NT; t++) {
        long lim = min<long>(8, N - t * 8);
        for (long l = 0; l < lim; l++) {
          int i = (int)(t * 8 + l);
          if (m > 0 && prune_can_skip(cc[a[i]], dbuf[i], row(i), 1, c, 1, D)) {
            Cand ci = {dbuf[i], i};
            if (better(ci, bt)) bt = ci;
          } else {
            pend[np++] = i;
            if (np == 8) process();
          }
        }
      }
      if (np) process();
      best[tid] = bt;
    }
    Cand b = NONE;
    for (auto& x : best)
      if (better(x, b)) b = x;
    r.S.push_back(b.i);
  }
  r.t = now() - t0;
  r.rounds = M - 1;
  if (M > 1) r.evals = (double)evals / ((double)N * (M - 1));
  return r;
}

// heap whose front is the worst kept candidate
static inline void heap_push(vector<Cand>& h, const Cand& c, size_t cap) {
  if (h.size() < cap) {
    h.push_back(c);
    push_heap(h.begin(), h.end(), pbetter);
  } else if (pbetter(c, h.front())) {
    pop_heap(h.begin(), h.end(), pbetter);
    h.back() = c;
    push_heap(h.begin(), h.end(), pbetter);
  }
}

static Run run_pool(int M, int K, int bt) {
  MinFn tmin = pick_min(bt);
  Run r;
  init_d();
  r.S.assign(1, 0);
  r.rounds = 0;
  r.t_select = r.t_pairs = r.t_greedy = r.t_flush = 0;
  vector<vector<Cand>> H(omp_get_max_threads());
  size_t cap = (size_t)min<long>((long)K + 1, N);
  int PTmax = (min(K, N) + 7) / 8;
  float* ptile = falloc((size_t)PTmax * 8 * D);  // pool points as tiles
  float* pval = falloc((size_t)PTmax * 8);       // pool distances, kept current within the round
  vector<int> B(1, 0);                           // picks of the current round, flushed at the next pass
  vector<Cand> all;
  vector<const float*> cp;
  double t0 = now();
  // One pass per round: flush the previous round's picks (point 0 on the first pass), choose the pool, certify picks.
  // The last round's picks are never flushed, since only indices are returned.
  while ((int)r.S.size() < M) {
    r.rounds++;
    // flush: update every point against the whole batch in one pass, and keep each thread's top K+1
    double ta = now();
    cp.clear();
    for (int b : B) cp.push_back(row(b));
    while (cp.size() % bt) cp.push_back(cp.back());
#pragma omp parallel
    {
      int tid = omp_get_thread_num();
      float* tile = TB[tid];
      auto& h = H[tid];
      h.clear();
#pragma omp for schedule(runtime) nowait
      for (long t = 0; t < NT; t++) {
        const float* rows[8];
        tile_rows(t, rows);
        load_tile(rows, tile);
        float* dt = dbuf + t * 8;
        _mm256_store_ps(dt, tmin(tile, cp.data(), cp.size(), _mm256_load_ps(dt)));
        long lim = min<long>(8, N - t * 8);
        for (long l = 0; l < lim; l++) heap_push(h, {dt[l], (int)(t * 8 + l)}, cap);
      }
    }
    r.t_flush += now() - ta;
    // select: pool = top K, tau = the (K+1)-th point
    ta = now();
    all.clear();
    for (auto& h : H) all.insert(all.end(), h.begin(), h.end());
    if (ABL == 1) stable_sort(all.begin(), all.end(), pbetter);
    else sort(all.begin(), all.end(), better);
    Cand tau = NONE;
    float thr2 = -INFINITY;  // ABL 2 only
    if ((long)all.size() > K) {
      tau = all[K];
      thr2 = all[K - 1].v;
      all.resize(K);
    }
    int P = (int)all.size(), PT = (P + 7) / 8;
    for (int pt = 0; pt < PT; pt++) {
      const float* rows[8];
      for (int l = 0; l < 8; l++) rows[l] = row(all[min(pt * 8 + l, P - 1)].i);
      load_tile(rows, ptile + (size_t)pt * 8 * D);
    }
    for (int j = 0; j < PT * 8; j++) pval[j] = j < P ? all[j].v : -INFINITY;
    r.t_select += now() - ta;
    // local greedy: pick while the pool's best still beats tau's start-of-round value; at most K picks per round,
    // as in fps_gpu (more is only possible once every distance is 0, i.e. M above the number of distinct points)
    B.clear();
    while ((int)r.S.size() < M && (int)B.size() < K) {
      ta = now();
      int b = 0;
      for (int j = 1; j < P; j++)
        if (pbetter({pval[j], all[j].i}, {pval[b], all[b].i})) b = j;
      r.t_greedy += now() - ta;
      bool go = ABL == 0   ? better({pval[b], all[b].i}, tau)
                : B.empty() ? pval[b] > -INFINITY  // the first pick of a round is the global best under any rule
                : ABL == 1 ? pval[b] > tau.v
                           : pval[b] > -INFINITY && pval[b] >= thr2;
      if (!go) break;
      r.S.push_back(all[b].i);
      B.push_back(all[b].i);
      ta = now();
      const float* c = row(all[b].i);
#pragma omp parallel for schedule(static) if ((long)PT * D >= 8192)
      for (int pt = 0; pt < PT; pt++) {
        __m256 acc;
        tile_dist<1>(ptile + (size_t)pt * 8 * D, &c, &acc);
        float* v = pval + pt * 8;
        _mm256_store_ps(v, _mm256_min_ps(_mm256_load_ps(v), acc));
      }
      if (ABL) pval[b] = -INFINITY;  // ablations: never pick the same point twice, even when distances reach 0
      r.t_pairs += now() - ta;
    }
  }
  r.t = now() - t0;
  free(ptile);
  free(pval);
  return r;
}

// ---------------------------------------------------------------- data
static string DSNAME;

static void load_bin(const string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) die("cannot open " + path);
  int32_t hd[2];
  if (fread(hd, 4, 2, f) != 2) die("cannot read header of " + path);
  N = hd[0];
  D = hd[1];
  if (N <= 0 || D <= 0) die("bad header in " + path);
  X = falloc((size_t)N * D);
  const int CH = 16;  // read 16 columns at a time and scatter them into row-major order
  vector<float> buf((size_t)CH * N);
  for (int k0 = 0; k0 < D; k0 += CH) {
    int nk = min(CH, D - k0);
    if (fread(buf.data(), 4, (size_t)nk * N, f) != (size_t)nk * N) die("file too short: " + path);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < N; i++)
      for (int kk = 0; kk < nk; kk++) X[(size_t)i * D + k0 + kk] = buf[(size_t)kk * N + i];
  }
  fclose(f);
  // NaN or Inf would break the total order the exactness argument needs
  long bad = -1;
#pragma omp parallel for schedule(static) reduction(max : bad)
  for (long e = 0; e < (long)N * D; e++)
    if (!std::isfinite(X[e])) bad = max(bad, e);
  if (bad >= 0) die("non-finite value at element " + to_string(bad) + " of " + path);
  string b = path.substr(path.find_last_of('/') + 1);
  DSNAME = b.size() > 4 && b.substr(b.size() - 4) == ".bin" ? b.substr(0, b.size() - 4) : b;
}

struct Rng {  // splitmix64: same stream on every compiler and machine
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ULL + 12345) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  float uni() { return (float)(next() >> 40) * (1.0f / 16777216.0f); }
  float normal() {
    double u1 = ((next() >> 11) + 1) * 0x1p-53, u2 = (next() >> 11) * 0x1p-53;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
  }
  int below(int n) { return (int)(next() % (uint64_t)n); }
};

static void gen_synth(const string& spec) {
  char kind[32];
  long n, d;
  unsigned long long seed;
  if (sscanf(spec.c_str(), "%31[^,],%ld,%ld,%llu", kind, &n, &d, &seed) != 4 || n <= 0 || d <= 0)
    die("--synth expects kind,N,D,seed");
  N = (int)n;
  D = (int)d;
  X = falloc((size_t)N * D);
  Rng g(seed);
  string k = kind;
  if (k == "uni") {
    for (size_t i = 0; i < (size_t)N * D; i++) X[i] = g.uni();
  } else if (k == "clu") {  // 100 Gaussian clusters, as in the earlier synthetic runs
    vector<float> cen((size_t)100 * D);
    for (auto& x : cen) x = 3.f * g.normal();
    for (long i = 0; i < N; i++) {
      int q = g.below(100);
      for (int j = 0; j < D; j++) X[(size_t)i * D + j] = cen[(size_t)q * D + j] + g.normal();
    }
  } else if (k == "sphere") {
    for (long i = 0; i < N; i++) {
      float* x = X + (size_t)i * D;
      double s = 0;
      for (int j = 0; j < D; j++) {
        x[j] = g.normal();
        s += (double)x[j] * x[j];
      }
      float inv = (float)(1.0 / sqrt(s));
      for (int j = 0; j < D; j++) x[j] *= inv;
    }
  } else if (k == "grid") {  // small integers: many exactly equal distances
    for (size_t i = 0; i < (size_t)N * D; i++) X[i] = (float)g.below(4);
  } else if (k == "dup") {  // about N/8 distinct points, each repeated
    int U = max(1, N / 8);
    vector<float> base((size_t)U * D);
    for (auto& x : base) x = g.uni();
    for (long i = 0; i < N; i++) memcpy(X + (size_t)i * D, &base[(size_t)g.below(U) * D], sizeof(float) * D);
  } else {
    die("unknown synthetic kind " + k + " (uni, clu, sphere, grid, dup)");
  }
  DSNAME = "synth-" + k + "-s" + to_string(seed);
}

// ---------------------------------------------------------------- driver
static vector<string> split(const string& s) {
  vector<string> v;
  size_t a = 0;
  while (a <= s.size()) {
    size_t b = s.find(',', a);
    if (b == string::npos) b = s.size();
    if (b > a) v.push_back(s.substr(a, b - a));
    a = b + 1;
  }
  return v;
}

static const char* USAGE =
    "usage: fps_cpu (--data FILE.bin | --synth KIND,N,D,SEED) --M M [options]\n"
    "  --methods LIST   serial,base,prune,pool (default base,prune,pool)\n"
    "  --K LIST         pool sizes (default 64,256,1024)\n"
    "  --bt B           centers per register block in the pool flush: 1, 2, 4, 8 (default 4)\n"
    "  --reps R         timed runs per configuration (default 5)\n"
    "  --warmup W       untimed runs before them (default 1)\n"
    "  --ref METHOD     reference sequence: serial, base or none (default base)\n"
    "  --dataset NAME   value of the CSV dataset column (default: file name without .bin)\n"
    "  --device NAME    value of the CSV device column (default cpu)\n"
    "  --csv FILE       append one row per timed run (header written if the file is new)\n"
    "  --seq-out FILE   write the pick sequence, one index per line (the reference, else the first run)\n"
    "  --ablate RULE    pool ablation: none (default), thr (threshold only), ord (index order only)\n"
    "  --check          exit with status 2 if any run differs from the reference\n"
    "  --dump FILE      write the data set in the .bin format (int32 N, int32 D, column-major) and exit\n"
    "Threads: OMP_NUM_THREADS. Schedule: OMP_SCHEDULE (default dynamic,64).\n";

int main(int argc, char** argv) {
  string data, synth, methods = "base,prune,pool", Ks = "64,256,1024", ref = "base", device = "cpu", csv, seqOut,
         dsname, dump;
  int M = 0, reps = 5, warmup = 1, bt = 4;
  bool check = false;
  for (int i = 1; i < argc; i++) {
    string a = argv[i];
    auto val = [&]() -> string {
      if (i + 1 >= argc) die("missing value for " + a);
      return argv[++i];
    };
    if (a == "--data") data = val();
    else if (a == "--synth") synth = val();
    else if (a == "--M") M = atoi(val().c_str());
    else if (a == "--methods") methods = val();
    else if (a == "--K") Ks = val();
    else if (a == "--bt") bt = atoi(val().c_str());
    else if (a == "--reps") reps = atoi(val().c_str());
    else if (a == "--warmup") warmup = atoi(val().c_str());
    else if (a == "--ref") ref = val();
    else if (a == "--device") device = val();
    else if (a == "--csv") csv = val();
    else if (a == "--seq-out") seqOut = val();
    else if (a == "--dataset") dsname = val();
    else if (a == "--check") check = true;
    else if (a == "--ablate") {
      string v = val();
      ABL = v == "none" ? 0 : v == "thr" ? 1 : v == "ord" ? 2 : -1;
      if (ABL < 0) die("--ablate must be none, thr or ord");
    }
    else if (a == "--dump") dump = val();
    else if (a == "-h" || a == "--help") {
      fputs(USAGE, stdout);
      return 0;
    } else {
      fputs(USAGE, stderr);
      die("unknown option " + a);
    }
  }
  if (data.empty() == synth.empty()) die("give exactly one of --data and --synth");
  if (ref != "serial" && ref != "base" && ref != "none") die("--ref must be serial, base or none");
  pick_min(bt);
  if (!getenv("OMP_SCHEDULE")) omp_set_schedule(omp_sched_dynamic, 64);

  double tl = now();
  if (!data.empty()) load_bin(data);
  else gen_synth(synth);
  if (!dsname.empty()) DSNAME = dsname;
  if (!dump.empty()) {  // e.g. synthetic tie-heavy data for the GPU program
    FILE* f = fopen(dump.c_str(), "wb");
    if (!f) die("cannot open " + dump);
    int32_t hd[2] = {N, D};
    vector<float> col(N);
    bool ok = fwrite(hd, 4, 2, f) == 2;
    for (int k = 0; k < D && ok; k++) {
      for (long i = 0; i < N; i++) col[i] = X[(size_t)i * D + k];
      ok = fwrite(col.data(), 4, N, f) == (size_t)N;
    }
    if (fclose(f) != 0 || !ok) die("cannot write " + dump);
    printf("wrote %s: N=%d D=%d\n", dump.c_str(), N, D);
    return 0;
  }
  if (M <= 0 || M > N) die("need 1 <= M <= N");
  NT = (N + 7) / 8;
  dbuf = falloc((size_t)NT * 8);
  int T = omp_get_max_threads();
  for (int t = 0; t < T; t++) TB.push_back(falloc((size_t)8 * D));
  printf("%s N=%d D=%d M=%d threads=%d (loaded in %.1fs)\n", DSNAME.c_str(), N, D, M, T, now() - tl);

  // configurations; the reference method runs first so its first result becomes the reference
  struct Cfg {
    string method;
    int K;
  };
  vector<Cfg> cfgs;
  for (auto& m : split(methods)) {
    if (m == "pool") {
      for (auto& k : split(Ks)) {
        int K = atoi(k.c_str());
        if (K < 1) die("K must be >= 1");
        cfgs.push_back({m, K});
      }
    } else if (m == "serial" || m == "base" || m == "prune") {
      cfgs.push_back({m, -1});
    } else {
      die("unknown method " + m);
    }
  }
  stable_sort(cfgs.begin(), cfgs.end(), [&](const Cfg& a, const Cfg& b) { return a.method == ref && b.method != ref; });

  auto run = [&](const Cfg& c) -> Run {
    if (c.method == "serial") return run_serial(M);
    if (c.method == "base") return run_base(M);
    if (c.method == "prune") return run_prune(M);
    return run_pool(M, c.K, bt);
  };

  vector<int> Sref;
  bool haveRef = false;
  if (ref != "none" && (cfgs.empty() || cfgs[0].method != ref)) {
    Sref = run({ref, -1}).S;
    haveRef = true;
  }

  FILE* fc = nullptr;
  if (!csv.empty()) {
    FILE* probe = fopen(csv.c_str(), "r");
    bool fresh = true;
    if (probe) {
      fresh = fgetc(probe) == EOF;
      fclose(probe);
    }
    fc = fopen(csv.c_str(), "a");
    if (!fc) die("cannot open " + csv);
    if (fresh)
      fprintf(fc,
              "dataset,N,D,M,method,K,BT,device,threads,rep,time_s,rounds,identical,t_select,t_pairs,t_greedy,"
              "t_flush,evals_frac\n");
  }

  auto mname = [](const string& m) { return m == "pool" && ABL ? string(ABL == 1 ? "pool-thr" : "pool-ord") : m; };
  vector<int> firstSeq;
  bool allSame = true;
  double baseMed = -1;
  for (auto& c : cfgs) {
    vector<double> times;
    long rounds = -1;
    double evals = -1;
    bool same = true;
    for (int rep = -warmup; rep < reps; rep++) {
      Run r = run(c);
      if (firstSeq.empty()) firstSeq = r.S;
      if (ref != "none" && !haveRef) {
        Sref = r.S;
        haveRef = true;
      }
      int ident = haveRef ? (r.S == Sref) : -1;
      if (ident == 0) same = false;
      if (rep < 0) continue;
      times.push_back(r.t);
      rounds = r.rounds;
      evals = r.evals;
      if (fc) {
        auto opt = [&](double v) {
          if (v >= 0) fprintf(fc, "%.6f", v);
          fputc(',', fc);
        };
        fprintf(fc, "%s,%d,%d,%d,%s,", DSNAME.c_str(), N, D, M, mname(c.method).c_str());
        if (c.K >= 0) fprintf(fc, "%d", c.K);
        fputc(',', fc);
        if (c.method == "pool") fprintf(fc, "%d", bt);
        fprintf(fc, ",%s,%d,%d,%.6f,", device.c_str(), T, rep, r.t);
        if (r.rounds >= 0) fprintf(fc, "%ld", r.rounds);
        fputc(',', fc);
        if (ident >= 0) fprintf(fc, "%d", ident);
        fputc(',', fc);
        opt(r.t_select);
        opt(r.t_pairs);
        opt(r.t_greedy);
        opt(r.t_flush);
        if (r.evals >= 0) fprintf(fc, "%.6f", r.evals);
        fputc('\n', fc);
        fflush(fc);
      }
    }
    if (!same) allSame = false;
    if (times.empty()) continue;
    sort(times.begin(), times.end());
    double med = times[times.size() / 2];
    if (c.method == "base") baseMed = med;
    string name = mname(c.method) + (c.K >= 0 ? " K=" + to_string(c.K) : "");
    printf("  %-12s %9.4fs", name.c_str(), med);
    if (baseMed > 0) printf(" %6.2fx", baseMed / med);
    else printf("        ");
    if (c.method == "pool") printf("  rounds %ld", rounds);
    if (evals >= 0) printf("  evals %.1f%%", 100 * evals);
    printf("  %s\n", ref == "none" ? "" : same ? "IDENTICAL" : "DIFF");
  }
  if (fc) fclose(fc);
  if (!seqOut.empty()) {
    FILE* f = fopen(seqOut.c_str(), "w");
    if (!f) die("cannot open " + seqOut);
    for (int s : haveRef ? Sref : firstSeq) fprintf(f, "%d\n", s);
    fclose(f);
  }
  return check && !allSame ? 2 : 0;
}
