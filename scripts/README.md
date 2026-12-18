# Scripts

## make_figures.py (task C7)

Rebuilds every figure and table of the paper from the CSV files in `results/` with one command:

```bash
python3 -m venv ~/.venvs/pp && ~/.venvs/pp/bin/pip install numpy pandas matplotlib   # once
~/.venvs/pp/bin/python scripts/make_figures.py                       # writes figures/
~/.venvs/pp/bin/python scripts/make_figures.py --out <overleaf clone>/figures --M 4096 --K 256
```

| Output | Experiment | Needs |
|---|---|---|
| `summary.csv` | all | paper timing inputs: median time per setting and speedup over `base` on the same device, M and thread count |
| `speedup_<device>.pdf` | E3, E4, E8 | `base` plus any of `prune`, `pool` (at `--K`), `pool+prune` (at `--K`), `lib:*` |
| `table_<device>.tex` | E3 | `base` plus other methods; every pool K becomes a column, best per row in bold |
| `ablation_<device>.tex` | E7 | `base` and `pool` at two or more K or BT values: speedup per (dataset, BT) row and K column |
| `model_<device>.tex`, `.csv` | E10 | GPU devices: `base` and `pool` with phase times, plus the batch file of each pool (dataset, K) |
| `rounds.tex`, `.csv` | E1 | batch files: rounds, mean and max picks per round, coordinate scans at each `--bts` value |
| `phases_<device>.pdf` | E6 | `pool` rows with `t_flush`, `t_select`, `t_pairs`, `t_greedy` (task C2) |
| `scaling_<dataset>.pdf`, `scaling_weak_<dataset>.pdf` | E5 | CPU rows at `--scaling-M` (default 1024) on `--cpu` (P-cores, incl. 1 thread) and optionally `--cpu-pe` (P+E). A data set whose N grows with the thread count is weak scaling: the plot shows the efficiency t(1)/t(p), ideal 1 |
| `batch.pdf` | E1 | `results/E1/<dataset>-M<M>-K<K>[-MMDD-HHMM].batch` from `fps_gpu --batch-out` (picks certified per round) |
| `ties.tex` | E9 | newest `results/E9/ties-<MMDD-HHMM>.csv` from `e9_ties.py` (below) |

Devices: `--gpu rtx5080` (comma-separated list allowed), `--cpu i7-14700-P`, `--cpu-pe i7-14700-PE`. A figure whose
data is missing is skipped with a note, so the script can run at any time.

**Several BT values.** Pool runs at different flush tile widths are separate settings. The speedup figure, the E3
table and the phase and scaling figures show one BT per setting: `--bt 32` picks that width where it was run, and the
default `--bt best` the fastest one; the E3 table then names the BT behind each cell in a LaTeX comment. The E7 and
E10 tables show every BT.

**Performance model (E10).** For each GPU `pool` run with a matching batch file:

- scans = 1 + Σ over every round but the last of ⌈b_r / BT⌉ (the first pass applies point 0; the last round's picks
  are never applied), where b_r are the picks certified in round r;
- t_pass = base `t_flush` / (M − 1), the time of one base pass over X;
- *ideal* speedup = (M − 1) / scans; *model* speedup = base time / (scans · t_pass + pool time − pool `t_flush`),
  i.e. the ideal plus the pool's measured select, pool-distance and greedy time;
- *Meas./model* = model time / measured time; *flush eff.* = scans · t_pass / pool `t_flush`, the pool flush's
  bandwidth relative to base's.

The .tex keeps the fastest K per (dataset, BT); the .csv has every pool run. Batch sizes do not depend on the device
(the picks are exact), so a batch file from any GPU can be used, but its round count must match the CSV `rounds`
(the script warns otherwise; CSVs from before the 12/02 evening fix count one extra round).

Rules it relies on:

- The RTX 5080 sweep uses E3, H100 uses C10, CPU method comparisons use E4b, and scaling uses E5. C6 supplies
  only external-library rows. The batch traces come from E1 and tie results from E9.
- **Newest file within the experiment wins.** If the same setting (dataset, N, D, M, method, K, BT, device, threads) appears in several
  CSV files, only the file with the latest `MMDD-HHMM` at the end of its name counts. So re-running a setting means
  writing a new file, never editing an old one. Name files `<dataset>-<MMDD-HHMM>.csv` as in docs/EXPERIMENTS.md.
- Medians over all repetitions of that file.
- Any setting with `identical = 0` is printed as a warning and marked with † in the tables.

Figures are 3.33 in wide (one ACM column), 8 pt text, TrueType fonts (ACM's PDF check rejects Type 3). Colours follow
the method, not its position: `pool` blue, `prune` orange with `////` hatching, `pool+prune` aqua with `\\\\`
hatching, external libraries yellow with dots; the hatching keeps the bars apart in grayscale print. Only `pool` bars
carry value labels.

## e1_batches.sh (experiment E1)

Writes the batch files behind the E1 figure and table and the E10 model: one `fps_gpu --method pool --batch-out` run
per dataset, M ∈ {1024, 4096, 16384} and K ∈ {64, 256, 1024} (docs/EXPERIMENTS.md section 0.1), each file listing the picks
certified in every round. The picks are exact, so the files do not depend on the GPU, BT or flush kernel, and any GPU
can make them. The CSV of these runs is not kept (pass `CSV=` to keep it; the timings are not the paper's).

```bash
make -C code/gpu
scripts/e1_batches.sh          # results/E1/<dataset>-M<M>-K<K>-<MMDD-HHMM>.batch; about 15 min on a laptop GPU
```

Checks per (dataset, M): every K returns the same pick sequence, each batch file has one line per round in the CSV,
and its picks add up to M − 1 (pick 0 is point 0). Environment: `GPU`, `DATA_DIR`, `DATASETS`, `MS`, `KS`, `DEVICE`,
`CSV`, `VERIFY=1` (adds `--verify`).

## sweep_cpu.sh (experiment E4b)

CPU timings for E4b on cmlab-pc (docs/EXPERIMENTS.md section 0.1): `fps_cpu` on the 8 P-cores (`taskset -c 0,2,...,14`,
device `i7-14700-P`), the five data sets at M = 4096 plus fashion-mnist at M = 16384, `base,prune,pool` with
K ∈ {64, 256, 1024}, 3 timed runs, no warm-up, `--check` against base. One bench lock per (data set, M), smallest
first; gist last (about 30–45 min of lock). Writes `results/E4b/<dataset>-<MMDD-HHMM>.csv`.

```bash
make -C code/cpu && tmux new -s e4b 'scripts/sweep_cpu.sh 2>&1 | tee ~/e4b.log'
```

Environment: `CPU`, `DATA_DIR`, `OUT`, `REPS`, `RUNS` (`dataset:M` pairs), `PCORES`, `DEVICE`, `LOCK`.

## sweep_cpu_scaling.sh (experiment E5)

CPU scaling on cmlab-pc (docs/EXPERIMENTS.md section 0.1), M = 1024, K = 256, `base,pool`, 3 timed runs, no warm-up, one bench
lock per thread count. Strong: sift on 1, 2, 4, 8 P-cores (`i7-14700-P`), then 8 P + 12 E = 20 threads
(`i7-14700-PE`). Weak: `--synth clu,N,128,1` with N = 125,000 per P-core. Writes
`results/E5/{sift-128-euclidean-strong,synth-clu-weak}-<MMDD-HHMM>.csv`; about 7 min of lock.

```bash
make -C code/cpu && tmux new -s e5 'bash scripts/sweep_cpu_scaling.sh 2>&1 | tee ~/e5.log'
```

Environment: `CPU`, `DATA_DIR`, `OUT`, `REPS`, `M`, `K`, `PARTS` (`strong weak`), `LOCK`, `PCORES`, `ECORES`,
`ETHREADS`, `STRONG_DATA`.

## e9_ties.py (task C11, experiment E9)

Does batched FPS reproduce sequential FPS when distances tie? Runs the MAX-DIV library's batched farthest-point
initialization (`top_k=1`, `candidate_pool_size=K`, squared L2, min separation) and our `pool` method in `fps_cpu`
and `fps_gpu` on tie-heavy data, and compares every pick sequence with `fps_cpu --methods serial`. All runs start at
index 0: MAX-DIV normally starts at a random item, so a subclass of its `InitFarthestPoint` pins the first pick and
records the picks in draw order; everything else is the library's own code.

```bash
python3 -m venv ~/.venvs/maxdiv && ~/.venvs/maxdiv/bin/pip install max-div==0.21.8   # once
make -C code/cpu && make -C code/gpu                                                  # the programs it runs
~/.venvs/maxdiv/bin/python scripts/e9_ties.py            # writes results/E9/ties-<MMDD-HHMM>.csv; about 2 min
~/.venvs/maxdiv/bin/python scripts/e9_ties.py --gpu-bin none                         # CPU only
```

Data (seeded): 20×20 integer grid, the same grid shuffled, all of {0..5}³, 2000 distinct points of {0..3}⁸,
200 points each repeated 10 times, random binary fingerprints (5000 × 256, 10% bits set) and clustered ones
(10000 × 1024), plus a Gaussian set as a no-tie control. Coordinates are small integers, so every squared distance
is an exact integer in float32 whatever the summation order: a difference can only come from tie-breaking.

Columns: `maxdiv_first_diff` (1-based pick, pick 1 = index 0; empty if identical), `maxdiv_diff_is_tie` (the two
picks there have equal distance), `maxdiv_valid_fps` (every MAX-DIV pick still attains the largest distance, i.e. a
valid FPS order under another tie-break), `maxdiv_onepick_identical` (its one-at-a-time mode, a check of the
harness), `ours_cpu_identical`, `ours_gpu_identical`, rounds of both.

## e9_verify.py (E9, independent re-check of C11)

Re-checks every row of the newest `results/E9/ties-*.csv` on C11's own data (it imports `e9_ties.datasets()`) and
M and K, recomputing each column with code `e9_ties.py` does not use: a numpy reference (also compared with the
`fps_cpu` serial sequence C11 used), raw pick sequences of `fps_cpu` (1 and 7 threads) and `fps_gpu`, MAX-DIV runs
pinned to index 0 as in C11, a check that the pin changes nothing but the start (against max-div's own random start),
and a set test with the library alone (no subclass). On C11's Gaussian set it also compares rounds and per-round
batch sizes of our K with MAX-DIV's K and K + 1, and checks whether MAX-DIV's extra pick is τ. Writes
`results/E9/verify-<MMDD-HHMM>.log`; exits 1 unless every C11 row is reproduced and the pin check passes.
Findings: `results/E9/README.md`.

```bash
~/.venvs/maxdiv/bin/python scripts/e9_verify.py     # about 1 min
```

## `bench_coresets.py` (task C6, external baseline)

Times `coresets`' `fps_cuda` (https://github.com/sofiia-chorna/coresets, MIT) on one `.bin` file and compares its
picks with ours. Setup used on the RTX 5080 machine (CUDA 12.4 toolkit, 15 GB RAM):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python numpy ninja
git clone -b develop https://github.com/sofiia-chorna/coresets.git
# nvcc 12.4 cannot target sm_120: build PTX for sm_90; one job at a time, or 15 GB of RAM runs out
export MAX_JOBS=1 CC=gcc-13 CXX=g++-13 TORCH_CUDA_ARCH_LIST="9.0+PTX" TORCH_EXTENSIONS_DIR=$PWD/ext PYTHONPATH=$PWD/coresets/src
fps_gpu --data data/sift-128-euclidean.bin --M 4096 --method base --reps 1 --seq-out sift.base.seq
bench .venv/bin/python scripts/bench_coresets.py --data data/sift-128-euclidean.bin --M 4096 --reps 5 \
    --ref sift.base.seq --csv results/C6/sift-<datetime>.csv --radius
