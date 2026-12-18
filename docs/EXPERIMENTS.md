# Experiment settings, timing rules and CSV format

Comments in the code and scripts refer to the sections of this file by number
(for example "docs/EXPERIMENTS.md section 6").

## Section 0.1: Settings

Every timing in the paper was run on the workstation of the top-level README, under the timing lock of Section 5.
Every run starts from point 0.

**Datasets** (ANN-Benchmarks training sets, converted with `code/convert_hdf5.py`; the two angular sets are
L2-normalized first): `fashion-mnist-784-euclidean` (60k × 784), `nytimes-256-angular` (290k × 256),
`glove-100-angular` (1.18M × 100), `sift-128-euclidean` (1M × 128), `gist-960-euclidean` (1M × 960).
The CSV `dataset` column uses these file names.

**GPU** (`fps_gpu`, `--device rtx5080`)

| Item | Values |
|---|---|
| Datasets × M | 5 datasets × M ∈ {1024, 4096, 16384} |
| Methods | `base`, `prune`, `pool`, `pool+prune` |
| K (pool methods) | {64, 256, 1024} |
| BT | {16, 32, 64} |
| Repetitions | 5 timed runs, median reported; `fps_gpu` runs one warm-up first |
| Always on | `--verify` (fills `identical`); `--stats` for `prune` and `pool+prune` (fills `evals_frac`) |
| Batch files | one `--batch-out` run of `pool` per (dataset, M, K), in `results/E1/`. Picks are exact, so they do not depend on the GPU or BT |

**CPU** (`fps_cpu`, Intel i7-14700)

| Item | Values |
|---|---|
| Common | `--bt 4` (default), `OMP_SCHEDULE=dynamic,64` (default), `--ref base` (default) |
| Repetitions | 3 timed runs, median, `--warmup 0` |
| Methods (E4b) | 8 P-cores: `OMP_NUM_THREADS=8 taskset -c 0,2,4,6,8,10,12,14 ... --device i7-14700-P`; 5 datasets, M = 4096, `--methods base,prune,pool --K 64,256,1024`; plus fashion-mnist at M = 16384 |
| Strong scaling (E5) | sift, M = 1024, K = 256, `--methods base,pool`; 1, 2, 4, 8 P-cores, plus 8 P + 12 E = 20 threads (`--device i7-14700-PE`) |
| Weak scaling (E5) | `--synth clu,N,128,1` with N = 125000 × t, t ∈ {1, 2, 4, 8} P-cores, M = 1024, K = 256, `--methods base,pool` |

## Section 5: Timing lock

Development and correctness runs need no coordination. Every timed run goes through `bench`, which serializes timed
runs with one lock, so no two timed runs (GPU or CPU) overlap:

```bash
bench() {
  mkdir -p /tmp/pp && chmod 777 /tmp/pp 2>/dev/null
  touch /tmp/pp/bench.lock 2>/dev/null; chmod 666 /tmp/pp/bench.lock 2>/dev/null
  echo "[bench] waiting for lock..." >&2
  flock /tmp/pp/bench.lock "$@"
}

bench ./fps_gpu --data data/sift-128-euclidean.bin --M 4096 --method pool --K 256 --csv results/E3/sift-MMDD-HHMM.csv
```

## Section 6: CSV format

One row per run:

```text
dataset,N,D,M,method,K,BT,device,threads,rep,time_s,rounds,identical,t_select,t_pairs,t_greedy,t_flush,evals_frac
```

- `method`: `serial` (CPU only, single-thread oracle), `base`, `prune`, `pool`, `pool+prune`, or `lib:<name>`
  (currently `lib:coresets`).
- `device`: `rtx5080`, `i7-14700-P`, `i7-14700-PE`, `h100`, and the server CPUs. `fps_gpu` defaults to `rtx5080`
  and `fps_cpu` to `cpu`, so CPU timings must pass `--device`.
- `BT`: on the GPU, centers per flush tile; on the CPU, centers per register block (`fps_cpu --bt`, default 4).
- Missing fields are left empty.
- `rounds`: passes over all points. `base`, `prune` and `serial` make M − 1 (the M-th pick needs no update);
  `pool` makes one per selection round (the last round's picks are never flushed, since only indices are returned).
  CSV files from before the evening of 2026-12-02 count one extra round.
