# E2: exactness

Every pick sequence must equal sequential FPS (first pick = point 0; ties go to the larger distance, then the smaller
index). Evidence, after C8 (tiled flush in shared memory, BT ∈ {16, 32, 64}):

| Check | Where | What | Result |
|---|---|---|---|
| CPU methods vs scalar oracle | `code/cpu/test.sh` via `scripts/crosscheck.sh 100 2`, `CPU_CASES=500` | `base`, `prune`, `pool` on uniform, clustered, sphere, integer-grid (many exact ties) and duplicate-heavy data; D not a multiple of 8; K from 1 to more than N; M up to N; random thread counts, OpenMP schedules and `--bt` | 500 / 500 identical |
| GPU vs CPU oracle, synthetic | same run, RTX 3080 Laptop (sm_86, built with `-arch=sm_86`, nvcc 13.3) | 100 cases: grid, duplicates, clustered, uniform, sphere; N 300–4999, D ∈ {1, …, 100}, M 1–400, K ∈ {1, random, N − 1}; `base`, `prune`, and `pool`, `pool+prune` with the `smem` kernel at BT 16, 32, 64 and the pre-C8 `gmem` kernel | 2600 / 2600 identical |
| GPU vs CPU, real data | same run, M = 4096, K = 256 | the five datasets, same methods and kernels | 50 / 50 identical |
| Same script, other GPU and seed | johnny20tech, RTX 5080 (sm_120, PTX JIT from CUDA 12.4), `crosscheck.sh` defaults (30 cases, seed 1, M = 1024) | as above | 830 / 830 identical (proposal 5.6) |
| RTX 5080 tiled flush | C8, M = 4096 | final repetition of each pool setting vs same-device base | 40 / 40 matched |
| RTX 5080 main sweep | E3, 300 settings × 5 timed repetitions | final repetition of each non-base setting vs same-device base | 285 / 285 matched |
| H100 main sweep | C10, 165 settings × 5 timed repetitions | final repetition of each non-base setting vs same-device base | 150 / 150 matched |
| Same picks for every K | `scripts/e1_batches.sh` (E1) | 5 datasets × M ∈ {1024, 4096, 16384}: K = 64, 256, 1024 give the same sequence | 15 / 15 |
| Ties against MAX-DIV | `scripts/e9_ties.py`, `e9_verify.py` (E9) | 7 tie-heavy sets: our CPU and GPU `pool` | identical on all 7; MAX-DIV leaves the order at pick 2–17 on all 7 |

Log of the RTX 3080 run: `crosscheck-rtx3080-laptop-1203-0017.log` (git 8440d87, which includes C8). It took about
25 min, alongside the E1 sweep on the same GPU; sharing the GPU cannot change a pick sequence.

The archived GPU writer copied the final repetition's verification flag and round count to every row for a setting.
In E3 and C10 it assigned `identical=1` to base rows directly. The independent CPU–GPU comparisons on real data
cover M through 4096. At M = 16384 the archived GPU sweeps used the one-pick baseline on the same device.

## Pruning fix (2026-12-03): the checks above predate it for `prune` and `pool+prune`

The old pruning rule (Voronoi test with a 1.001 margin) could skip a point that the reference would update when the
squared terms underflow; none of the tests above produced such data, so their `prune` and `pool+prune` rows passed
with a rule that was not exact in general. `scripts/test_prune.py` now builds two such cases and runs at the start of
`crosscheck.sh`: the old `fps_cpu` and `fps_gpu` both fail it (`prune` returns 0, 1, 2 where the oracle gives 0, 1, 3),
and the fixed ones pass. The fix makes every skip certified (proposal 5.12): an error bound proves the Voronoi test
exact when d_i ≥ 2^−100 and D ≤ 4096 (checked in exact arithmetic by `test_prune.py`), and below that a prefix of
the reference sum must reach d_i. The pruning methods are now exact by construction, like the pool.

| Check after the fix | Where | Result |
|---|---|---|
| Error bound for the constants in `code/prune_prefix.h` | `scripts/test_prune.py`, exact rational arithmetic, D = 4096 | holds (relative slack 2.04·10^−3) |
| Underflow and partial-tile regression | `scripts/test_prune.py`: CPU `serial`, `prune`; GPU `prune`, `pool+prune` (smem and gmem, BT 16/32/64), each with and without `--reorder` | pass (old code: fail) |
| Full crosscheck, first fix (probe on every proposed skip) | `crosscheck.sh 30 1` on the RTX 3080 Laptop (sm_86): 200 CPU cases, 30 synthetic and 5 real data sets at M = 1024 | 200 / 200 and 830 / 830 identical |
| Full crosscheck, final fix (error bound, probe below 2^−100) | same | 200 / 200 and 830 / 830 identical |
| Full crosscheck on the RTX 5080, final fix | `crosscheck.sh 30 1` on cmlab-pc (RTX 5080, sm_120 via PTX JIT from CUDA 12.4; i7-14700), git 3ef7bc2 + e2e8a39, under the bench lock | 200 / 200 and 830 / 830 identical |
| Same skips as the old rule on the paper settings | every E3 prune and pool+prune setting (5 data sets × M ∈ {1024, 4096, 16384}; K, BT as in E3) re-run with `--stats` on the RTX 3080 Laptop; the six E4b CPU prune settings | `evals_frac` equal to the pre-fix value in 150 / 150 GPU and 6 / 6 CPU settings; the 15 H100 settings of C10 have the same values too |
| Same decisions as the old rule, exactly, on the paper data sets | `scripts/prune_data_check.py data/*.bin`: all values finite, D ≤ 960, and zeroing every coordinate with \|x\| < 2^−26 merges no two distinct rows (GloVe has 18 such coordinates, NYTimes 12, the others none), so no two points have a reference sum in (0, 2^−100) | holds on all 5: every d_i is 0, ≥ 2^−100 or +∞, where the certified rule and the old rule decide alike, for every M, K and BT |

Logs: `crosscheck-prunefix-rtx3080-laptop-1203.log` (first fix), `crosscheck-prunebound-rtx3080-laptop-1203.log`
and `crosscheck-prunebound-rtx5080-1203.log` (final fix), `prunebound-evals-rtx3080-laptop-1203.log` (the `evals_frac` comparison; laptop runs, so no CSV in
`results/`), `prune-data-check.log`. The certified rule only skips pairs that the old rule skips (it adds conditions),
and a difference could only come from a pair with 0 < d_i < 2^−100. `prune_data_check.py` proves that the five data
sets have no such pair (the proof is in its header), so on them the two rules make the same decision for every
(point, center) pair, and the pre-fix timings and the main-sweep `identical` counts above describe the same
computation. The `evals_frac` match is consistent with this but alone would not show it: at N(M − 1) ≈ 10^10, six
decimals cannot resolve a difference of thousands of evaluations. The one check not redone or covered is the synthetic part of the larger
seed-2 crosscheck (500 CPU cases, 2,600 synthetic GPU sequences, git 8440d87); the paper cites it as an earlier
version's run and cites the 200 / 830 runs for the final code.

## Paragraph for the paper (P8)

As in the paper (Overleaf `sections/results.tex`, Exactness, 12/03 16:10):

> Every pick sequence we report equals sequential FPS with the same tie rule. We test this in three ways. First, the
> CPU methods are compared with a scalar single-thread implementation on random cases, including integer grids and
> duplicated points, where exact distance ties are common, with random thread counts and OpenMP schedules. Second,
> every GPU method, with both flush kernels and all three tile widths, is compared with the CPU on tie-heavy synthetic
> cases and on the five datasets. With our final code both tests pass on the workstation and on a laptop with an
> RTX 3080 Laptop GPU (sm_86): on each, all 200 CPU cases and all 830 GPU sequences are identical. An earlier
> version, before the pruning change below, passed a larger run with another seed (500 CPU cases and 2,650 GPU
> sequences). Third, the final timed repetition of every setting is checked against the one-pick baseline on the
> same device: all 400 RTX 5080 settings (including adaptive K and the sorted pruning), the 150 non-base H100
> settings and all 30 CPU settings are identical.
>
> The pruning baselines need an argument of their own. The triangle inequality holds for real distances, not for
> rounded sums, and near underflow the usual test with its 0.1% margin can skip an update the reference makes: our
> tests include such a case, which an earlier version of our code got wrong. A rounding-error bound, checked in exact
> arithmetic, shows that the margin suffices whenever the point's current distance is at least 2^−100 and D ≤ 4096.
> Otherwise, a skip is taken only when a prefix of the reference sum, computed with the same FMAs, already reaches the
> current distance; each FMA adds a non-negative term and rounding is monotone, so the prefix bounds the full sum from
> below. On our five datasets no two points have a squared distance in (0, 2^−100) (checked exactly), so the
> certified rule skips exactly what the usual test skips, at the cost of one comparison per skip.
