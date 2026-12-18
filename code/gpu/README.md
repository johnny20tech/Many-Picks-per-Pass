# fps_gpu

Exact farthest point sampling on the GPU. One invocation runs one setting and appends one CSV row per repetition,
in the format of `docs/EXPERIMENTS.md` section 6.

## Build

```bash
export PATH=/usr/local/cuda/bin:$PATH
make
```

CUDA 12.4 cannot target the RTX 5080 (sm_120) directly, so the Makefile builds the default PTX and the driver
JIT-compiles it on first run. `-allow-unsupported-compiler` is needed because GCC 15 is newer than CUDA 12.4 supports.

## Run

```bash
./fps_gpu --data DATA.bin --M 4096 --method pool --K 256 --reps 5 --verify --csv results/E3/sift-1203-1530.csv
```

| Option | Meaning |
|---|---|
| `--data FILE` | binary from `code/convert_hdf5.py`: `int32 N`, `int32 D`, float32 column-major |
| `--M N` | number of picks |
| `--method` | `base`, `prune`, `pool`, `pool+prune` |
| `--K N` | pool size, pool methods only (default 256) |
| `--K auto` | C3: choose K every round, between `--Kmin` and `--Kmax` (default 64 and 1024, powers of two from `--K0`, default 256). After each round the next round's cost per pick is estimated for K/2, K and 2K from that round's measured sort, pair, greedy and per-tile flush times; K moves only if that is at least 2% cheaper (`--Khyst`, default 0.98). The picks K/2 would certify are replayed exactly on the host; for 2K they are extrapolated. When the remaining picks fit in one round, K grows to finish in it, since the last round's picks are never flushed. Exact in every round. The CSV `K` column says `auto` |
| `--k-out FILE` | the K used in each round, one per line (pool methods) |
| `--reorder [N]` | C9, prune methods only: after pick N (default 16), and each time the number of picks has grown by `--reorder-grow` (default 2), sort the points in memory by (assigned center, d), so that the threads of a warp make the same pruning decision. Ties and the output still use the original indices, so the sequence is unchanged. Needs a second copy of the data on the GPU. The CSV `method` gets the suffix `/reorder` |
| `--BT N` | centers per flush tile: 16, 32 or 64 (pool methods, default 16); goes into the `BT` column |
| `--flush KIND` | `smem` (default): the tile's centers are staged in shared memory 32 coordinates at a time (C8). `gmem`: the pre-C8 kernel, centers read from global memory; the CSV `method` becomes `pool/gmem` or `pool+prune/gmem` |
| `--reps N` | timed repetitions (default 5); one CSV row each |
| `--csv FILE` | append rows; writes the header if the file is new. The folder must exist |
| `--dataset NAME` | name in the CSV (default: file name without `.bin`) |
| `--device NAME` | device label (default `rtx5080`) |
| `--verify` | compare each timed repetition with one untimed same-device `base` run after timing. Each CSV row records its own result. Any mismatch gives exit code 3 |
| `--stats` | one untimed run that counts evaluations; fills `evals_frac` for prune methods |
| `--no-phases` | do not record the per-phase times |
| `--seq-out FILE` | pick sequence, one index per line (for C5 GPU/CPU cross-checks) |
| `--batch-out FILE` | picks certified in each selection round, one per line (for E1); `base`/`prune` write M − 1 ones |

Use `bench ./fps_gpu ...` for timings that go in the paper (`docs/EXPERIMENTS.md` section 5).

## What each CSV column means here

- `time_s`: one repetition, from the first pick to the last kernel finishing. Resetting `d` before each run and
  loading the data are not timed. A short warm-up run happens before the first repetition.
- `rounds`: passes over all N points. `base` and `prune` make one pass per pick after the first, so `rounds = M − 1`. `pool` methods make one pass per selection round, so `rounds` is also the number of rounds: the first pass applies point 0, and the last round's picks are never applied because only indices are returned.
- `identical`: empty without `--verify`. In the archived GPU sweeps through commit `1809e00`, verification and
  `rounds` describe the final repetition and were copied to every row. Base rows with verification enabled were
  marked 1 directly. New runs record each repetition separately. The console reports the last round count and
  whether all verified repetitions matched.
- `evals_frac`: `prune` = point-center distances computed in full / (N·(M − 1)); `pool+prune` = BT-center tiles
  evaluated in full per point / all tiles. A skip certified by the error bound costs nothing extra; one certified by
  a prefix probe (only when 0 < d_i < 2^−100 or D > 4096) reads up to ⌊D/2⌋ coordinates per center, which is not
  counted. Empty without `--stats`.
- `prune` and `pool+prune` timings from before the pruning fix (2026-12-03: `results/E3/` prune rows, `results/C9/`,
  prune rows of `results/C10/`) used the uncertified rule. On the E3 settings the certified rule skips exactly the
  same pairs (see `results/E2/README.md`). `base` and `pool` do not prune and are unaffected.
- `t_select`, `t_pairs`, `t_greedy`, `t_flush`: seconds per phase in that repetition. `select` = choosing the pool
  (copy, sort, read back top K+1; for `base`/`prune` the argmax), `pairs` = the K×K matrix, `greedy` = the host loop
  inside the pool, `flush` = applying the picks to all N points. A CUDA event marks every phase boundary, so the four
  add up to `time_s`. `t_pairs` and `t_greedy` are empty for `base`/`prune`. Measured overhead: about 1% on `base`
  (two events per pick), 0.3% on `pool`. `--no-phases` turns it off and leaves the four columns empty.
- `threads`: empty (GPU).

## Quick self-check

```bash
make test DATA=path/to/fashion-mnist-784-euclidean.bin
```

Runs the four methods at M=1024 with `--verify --stats`; stops at the first mismatch.

## Rules the code keeps

- Pick 0 is point 0. Ties go to the larger `d`, then the smaller index.
- Every distance is summed over dimensions in the same order with `fmaf`, in base, in the pool's K×K matrix, and in
  the flush. That is what makes `pool` bit-identical to `base`, for every BT and both flush kernels: tiling only
  changes which centers a thread handles together, never the order of the k loop for one (point, center) pair.
- The last tile of a flush is padded with copies of the last center while it is staged, so the inner loop has no
  clamp; padded slots are never compared. `ptxas -v` reports no spills for the `smem` kernel at BT = 16, 32, 64
  (sm_90: 48–120 registers, 2–8 KB shared memory per block).
- Pruning is certified (`code/prune_prefix.h`, shared with `fps_cpu`). The scikit-matter VoronoiFPS test
  |c_a(i) − c_new|² > 4·d_i·1.001 only proposes a skip: the triangle inequality holds for real distances, not for
  float sums near underflow, and `scripts/test_prune.py` has a case where the old rule changed the sequence. A point
  (in `updP`) or a tile (in `updS`/`updB`, every real center of it) is skipped only if the reference sum to the new
  center is proven ≥ d_i, so the update (which needs s < d_i) cannot happen. For d_i ≥ 2^−100 and D ≤ 4096 a
  rounding-error bound proves it from the test itself, at no cost; otherwise a prefix of the reference sum, with the
  same subtraction and `fmaf`, must reach d_i (a probe that stops at d_i or after ⌊D/2⌋ coordinates). The tile
  kernels certify against the round's starting d_i and assignment, and d_i is ≥ the running minimum. Proof in
  `code/cpu/README.md`; `scripts/test_prune.py` checks the error bound in exact arithmetic.
