# CPU version (task C4)

`fps_cpu.cpp` runs exact farthest point sampling on the CPU with OpenMP and AVX2/FMA:

| Method | What it does |
|---|---|
| `serial` | Scalar single-thread oracle, used as the reference in tests |
| `base` | One parallel pass over all points plus an argmax per pick |
| `prune` | `base` plus triangle-inequality pruning, made exact: the Voronoi test \|c_a(i) − c_new\|² > 4·d_i·1.001 (scikit-matter's rule, as in the GPU `prune`) proposes skipping point i; a rounding-error bound certifies the skip for free when d_i ≥ 2^−100 and D ≤ 4096, otherwise a prefix of the reference distance must reach d_i (below) |
| `pool` | The candidate pool of the proposal: many exact picks per pass over the data |

## Exactness

Every distance that decides a pick is computed in the same order as the GPU kernels:
`s = 0; for k = 0..D-1: t = x[k] - c[k]; s = fma(t, t, s)`.
The AVX2 kernels put 8 points side by side in a tile and vectorize across points, never across `k`, so the order
is kept bit for bit. All methods therefore produce the same pick sequence for every thread count and OpenMP
schedule, and it should match the GPU code too (task C5). The Makefile passes `-ffp-contract=off` so the compiler
does not fuse any other multiply-add.

Ties: larger distance first, then smaller index. The first pick is point 0.

**Pruning is certified, not assumed** (`code/prune_prefix.h`, shared with the GPU code; fixed 2026-12-03). The
triangle inequality holds for real distances, not for these float sums: near underflow, a point can be updated by a
center that the Voronoi test, even with its 1.001 margin, declares too far. `scripts/test_prune.py` builds such a
case (squared terms of exactly half the smallest subnormal), and before the fix both `fps_cpu` and `fps_gpu`
returned a different sequence there. So the Voronoi test only proposes a skip, and the skip is taken only when one of
two certificates proves that the reference would not update the point.

Write s(x, c) for the reference sum: s_0 = 0, s_k = fma(t_k, t_k, s_{k−1}) with t_k = x[k] − c[k], s(x, c) = s_D.
A point is updated only when s(x, c_new) < d_i (strictly), so a skip is exact iff s(x, c_new) ≥ d_i. Both programs
keep d_i = s(x_i, c_a(i)) for the center a(i) they record: d and a start at +∞ and 0, change only together, from the
same sum, and no skip is proposed against d_i = +∞.

1. **Error bound** (`voronoi_is_exact`: d_i ≥ 2^−100 and D ≤ 4096; no extra work). Let u = 2^−24, λ = 2^−149, and
   A, B, C the real distances |x − c_a|, |x − c_new|, |c_a − c_new| between the float vectors. Every rounding has
   relative error ≤ u plus absolute error ≤ λ/2 (gradual underflow, no flush-to-zero), and a subtraction that
   underflows is exact. Then:
   - d_i ≥ (1−u)^{D+2} A² − Dλ/2: each squared term carries (1−u)² from its subtraction and at most D fused roundings.
   - The center-center distance q, summed in any order with at most D + 18 roundings on any term's path and at most
     D + 24 operations (`dist_fast` here, `ccMat` on the GPU), satisfies q ≤ (1+u)^{D+18} C² + 2(D+16)λ. If q
     overflows to +∞, the exact value that overflowed exceeds FLT_MAX, which is larger than any finite test value,
     so the same bound on C² follows.
   - The test value fl(fl(4 d_i)·m), m = 1.001f, is ≥ 4 m (1−u) d_i, because 4 d_i is exact and normal. If it
     overflows, no skip is proposed.
   - B ≥ C − A (triangle inequality for the real vectors), and s(x, c_new) ≥ (1−u)^{D+2} B² − Dλ/2 as above.

   With d_i ≥ 2^−100 the absolute terms are at most 2^−35 d_i, and chaining the four bounds gives s(x, c_new) ≥ d_i
   whenever q > fl(fl(4 d_i)·m). `scripts/test_prune.py` checks the last step in exact rational arithmetic at
   D = 4096 (every term gets worse as D grows), and the check fails for D = 9000, for a margin of 1.0002, or for a
   subnormal threshold. So the 1.001 margin is what pays for rounding, and only tiny d_i are unsafe.
2. **Prefix probe** (`prefix_reaches_distance`: tiny d_i, or D > 4096). The fused result s_k = RN(t_k² + s_{k−1})
   and t_k² + s_{k−1} ≥ s_{k−1}; round-to-nearest is monotone and s_{k−1} is representable, so s_k ≥ s_{k−1}, even
   when t_k² underflows. Every prefix s_j is therefore a lower bound on s_D. The probe computes the same s_j (same
   subtraction, same `fmaf`) and certifies the skip if some s_j ≥ d_i. It stops as soon as the sum reaches d_i and
   gives up after ⌊D/2⌋ coordinates, so a failed probe costs at most half a distance.

On real data every d_i is either 0 (the centers themselves, duplicates), where the probe succeeds before reading a
coordinate, or far above 2^−100, so the certified rule skips what the old margin rule skipped and costs the same: on
all six E4b settings `evals_frac` equals the pre-fix value (`results/E2/README.md`). An earlier version of the fix probed every proposed skip; it slowed `prune` noticeably (fashion-mnist,
M = 4096, 8 threads on the laptop: 1.48× over base before, 1.18× with the probe on every skip, 1.58× now).

## Build and test

```bash
make            # GCC with OpenMP; CPU with AVX2 + FMA
./test.sh       # 200 random cases (default) against the serial oracle; ./test.sh <cases> <seed>
```

The test mixes uniform, clustered, sphere, integer-grid (many exact ties) and duplicate-heavy data, dimensions that
are not multiples of 8, K from 1 to more than N, M up to N, random thread counts, schedules and `--bt`.

## Run

```bash
OMP_NUM_THREADS=8 taskset -c 0,2,4,6,8,10,12,14 \
  ./fps_cpu --data ../../data/sift-128-euclidean.bin --M 4096 --methods base,prune,pool --K 64,256,1024 \
            --reps 5 --device i7-14700-P --csv ../../results/E5/sift-<datetime>.csv
./fps_cpu --synth clu,200000,128,1 --M 2048     # synthetic: uni, clu, sphere, grid, dup
```

Options: `--bt` (centers per register block in the pool flush: 1, 2, 4, 8; default 4), `--warmup` (untimed runs,
default 1), `--ref serial|base|none` (default `base`), `--seq-out FILE` (pick sequence, one index per line, as in `fps_gpu`), `--dataset NAME`,
`--check` (exit status 2 if any run differs). Threads come from `OMP_NUM_THREADS`; the default schedule is
`dynamic,64`, which balances P-cores and E-cores; override with `OMP_SCHEDULE`.

The CSV uses the shared format of docs/EXPERIMENTS.md Section 6. `identical` is 1 or 0 against the reference; `rounds` is the number of passes over all points, as in `fps_gpu`: M − 1 for `serial`, `base` and `prune` (the M-th pick needs no update), and the number of selection rounds for `pool` (the last round's picks are never flushed, since only indices are returned). For `pool`,
`t_flush` is the pass over all points, `t_select` the top-K merge and pool setup, `t_pairs` the pool distance
updates, and `t_greedy` the argmax inside the pool. For `prune`, `evals_frac` is the share of the N·(M − 1) point-center
distances computed in full. A skip certified by the error bound costs nothing; one certified by a probe reads up to
⌊D/2⌋ coordinates, which is not counted. `evals_frac` can only rise compared with the old rule, and only for pairs
with 0 < d_i < 2^−100. `prune` timings measured before the fix (`results/E4b/`, 2026-12-03 01:14) used the
uncertified rule; see `results/E4b/README.md` for whether they still stand.
