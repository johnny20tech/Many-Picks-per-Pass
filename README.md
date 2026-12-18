# Many Picks per Pass: Exact Batched Farthest Point Sampling on GPUs and Multicore CPUs

Code, scripts and raw results for the NTU-PP-MiniConf 2026 paper #8 by Zheng-Lin Wu and Wen-Yuan Chan.

Farthest point sampling (FPS) makes one pass over all N points per pick, so a GPU or CPU implementation is bound
by memory bandwidth. Each round of our method takes the top-K points by (distance, index) as a candidate pool, uses
the (K+1)-th pair as a threshold, and runs greedy FPS inside the pool while the pool's best pair beats the
threshold. All picks of a round are then applied to all points in one pass. The picks equal sequential FPS bit for
bit, including ties and floating-point rounding: every distance is summed in the same FMA order on both devices.

On an RTX 5080 the pool is 14.4–30.1× faster than a one-pick baseline that already runs at 91–95% of peak
bandwidth; on 8 cores of an i7-14700 it is 19.7–27.7× faster than the CPU baseline.

## Repository layout

| Path | Contents |
|---|---|
| `code/gpu/` | `fps_gpu.cu`: CUDA program with `base`, `prune`, `pool`, `pool+prune`; one setting per run, CSV output. See [its README](code/gpu/README.md) |
| `code/cpu/` | `fps_cpu.cpp`: OpenMP + AVX2/FMA program with `serial`, `base`, `prune`, `pool`; same CSV. See [its README](code/cpu/README.md) |
| `code/prune_prefix.h` | Certified triangle-inequality pruning shared by both programs (Appendix S1 of the paper) |
| `code/convert_hdf5.py` | Converts an ANN-Benchmarks `.hdf5` file to the binary input format |
| `code/tools/` | Synthetic clustered data generator (`gen_clusters.cpp`) and a memory-bandwidth test (`triad.c`) |
| `code/fps_real.cu`, `code/fps_synthetic.cu`, `code/fps_cpu_prototype.cpp` | Early prototypes, kept for reference |
| `scripts/` | Sweep scripts for every experiment, correctness cross-checks and `make_figures.py`, which rebuilds the paper's figures and tables from `results/`. See [its README](scripts/README.md) |
| `results/` | Raw CSV files and logs of every experiment, with a README per experiment |
| `docs/EXPERIMENTS.md` | Parameter grid, timing rules and the CSV format |

## Hardware and software

All timings in the main text come from one workstation:

| Component | Specification |
|---|---|
| CPU | Intel Core i7-14700: 8 P + 12 E cores, 33 MB L3 |
| Memory | 16 GB DDR5-5600, one module (one channel, 44.8 GB/s) |
| GPU | NVIDIA GeForce RTX 5080: 16 GB, 960 GB/s, 64 MB L2 |
| OS | Ubuntu 26.04, NVIDIA driver 595.99 (CUDA 13.2) |
| Compilers | CUDA toolkit 12.4 (PTX, JIT-compiled by the driver for sm_120), GCC 15.2 |

The appendix also uses an NVIDIA H100 80 GB HBM3 (CUDA 12.4, driver 550, `-arch=sm_90`), and the CPU comparison
uses two shared servers: an Intel Xeon Platinum 8480+ (8 memory channels) and a 2-socket Intel Xeon Gold 6242R
(6 channels per socket).

Requirements: Linux (tested on Ubuntu; the CPU code uses `aligned_alloc` and `taskset`); an NVIDIA GPU with CUDA 11 or newer; a CPU with AVX2 and FMA; GCC with OpenMP; Python 3 with
`h5py` and `numpy` for the data conversion, and `pandas` and `matplotlib` for the figures.

## Quick start

### 1. Download and convert the datasets (about 5.4 GB)

```bash
mkdir -p data
for f in fashion-mnist-784-euclidean nytimes-256-angular glove-100-angular sift-128-euclidean gist-960-euclidean; do
  curl -fL -o data/$f.hdf5 http://ann-benchmarks.com/$f.hdf5
done

python3 -m venv .venv && .venv/bin/pip install h5py numpy pandas matplotlib
for f in fashion-mnist-784-euclidean sift-128-euclidean gist-960-euclidean; do
  .venv/bin/python code/convert_hdf5.py data/$f.hdf5 data/$f.bin
done
for f in nytimes-256-angular glove-100-angular; do        # third argument: L2-normalize
  .venv/bin/python code/convert_hdf5.py data/$f.hdf5 data/$f.bin a
done
```

The `.bin` format is `int32 N`, `int32 D`, then float32 values in column-major order (`X[k*N + i]`).

### 2. Build

```bash
make -C code/gpu        # fps_gpu; add NVFLAGS="-O3 -std=c++17 -arch=sm_90" for an H100
make -C code/cpu        # fps_cpu; compiled with -O3 -march=native -ffp-contract=off -fopenmp
```

The GPU Makefile passes `-allow-unsupported-compiler` because GCC 15 is newer than CUDA 12.4 supports. With CUDA
12.4 the RTX 5080 (sm_120) runs the embedded PTX through the driver's JIT compiler; newer toolkits can target it
directly with `-arch=sm_120`.

### 3. Run one setting and check exactness

```bash
# GPU: one-pick baseline, then the candidate pool, each checked against base (--verify)
./code/gpu/fps_gpu --data data/sift-128-euclidean.bin --M 4096 --method base --reps 5
./code/gpu/fps_gpu --data data/sift-128-euclidean.bin --M 4096 --method pool --K 256 --BT 32 --reps 5 --verify

# CPU: 8 threads, base and pool, pool checked against base
OMP_NUM_THREADS=8 ./code/cpu/fps_cpu --data data/sift-128-euclidean.bin --M 4096 \
  --methods base,pool --K 256 --reps 3 --device cpu --check
```

Each program prints the median time and whether every pick sequence was identical to the reference, and appends
one CSV row per repetition when given `--csv FILE`. `make -C code/gpu test DATA=$PWD/data/sift-128-euclidean.bin` runs
all four GPU methods once with verification.

### 4. Reproduce the paper's experiments

| Paper | Script | Results |
|---|---|---|
| GPU speedup, ablation over K and BT, time breakdown (Sections 6.1, 6.4–6.6) | `scripts/sweep_gpu.sh` | `results/E3/`, `results/C8/` |
| Picks per round (Section 6.2) | `scripts/e1_batches.sh` | `results/E1/` |
| Exactness cross-checks (Section 6.8) | `scripts/crosscheck.sh`, `scripts/test_prune.py` | `results/E2/` |
| CPU methods (Section 6.7) | `scripts/sweep_cpu.sh` | `results/E4b/` |
| CPU strong and weak scaling (Section 6.7) | `scripts/sweep_cpu_scaling.sh` | `results/E5/` |
| Server CPUs (Section 6.7) | `scripts/n4_cml18_cpu.sh`, `scripts/n4_nano5_cpu.sbatch` | `results/N4/` |
| Hardware counters (Section 6.6, Appendix S6) | `scripts/e6_ncu.sh`, `scripts/n3_ncu.sh` | `results/E6/`, `results/N3/ncu/` |
| Ties and MAX-DIV (Section 7, Appendix S6) | `scripts/e9_ties.py`, `scripts/n3_maxdiv.py`, `scripts/n3_maxdiv_ties.py`, `scripts/e9_ablation.py` | `results/E9/`, `results/N3/` |
| `coresets` baseline (Section 6.1) | `scripts/bench_coresets.py` | `results/C6/` |
| H100 (Appendix S2, S6) | `scripts/c10_h100.sbatch`, `scripts/n3_h100.sbatch` | `results/C10/`, `results/N3/h100/` |
| Small M, adversarial data, higher D, start points, cost of exactness (Appendix S3–S5) | `scripts/overnight_n1.sh`, `scripts/n1_dot.sh`, `scripts/n2_*.sh` | `results/N1/`, `results/N2/` |
| Figures and tables | `scripts/make_figures.py` | writes `figures/` |

Timed runs were serialized with the lock in `docs/EXPERIMENTS.md` section 5, so no two timed runs overlapped. The
Slurm scripts take the account on the command line (`sbatch -A <project> ...`). Some result READMEs were written
in Traditional Chinese during the project.

## Correctness

Every timed non-base run in the paper was checked against the one-pick baseline on the same device, and the GPU and
CPU programs return the same sequences as each other (`scripts/crosscheck.sh`). The tie rule is: larger distance
first, then smaller index; the first pick is point 0. Pruning is certified rather than assumed, so `prune` and
`pool+prune` are exact too (`code/cpu/README.md`, Appendix S1).
