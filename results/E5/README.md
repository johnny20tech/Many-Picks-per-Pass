# E5: CPU strong and weak scaling

`scripts/sweep_cpu_scaling.sh` on cmlab-pc, 2026-12-03 09:24–09:31, i7-14700, `fps_cpu` at git 0b31f5e, BT 4,
schedule `dynamic,64`, M = 1024, K = 256. Median of 3 timed runs, no warm-up, one bench lock per thread count.
Every run returned exactly base's pick sequence (`--check`, 0 failures); runs of one setting agree within 1%
(4% for one weak-scaling base run at 8 threads). CSVs: `sift-128-euclidean-strong-1203-0924.csv`,
`synth-clu-weak-1203-0924.csv`; console output: `sweep-1203-0924.log`.

## Strong scaling: sift (1M × 128)

P-cores pinned one thread per core (`taskset -c 0,2,…`); 20 threads = 8 P-cores + 12 E-cores (device `i7-14700-PE`).

| Threads | base (s) | base speedup | pool (s) | pool speedup | pool efficiency | pool vs base |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 34.27 | 1.00× | 4.165 | 1.00× | 100% | 8.2× |
| 2 | 20.38 | 1.68× | 2.134 | 1.95× | 98% | 9.6× |
| 4 | 14.30 | 2.40× | 1.098 | 3.79× | 95% | 13.0× |
| 8 | 12.06 | 2.84× | 0.581 | 7.16× | 90% | 20.8× |
| 8 P + 12 E | 12.59 | 2.72× | 0.434 | 9.59× | — | 29.0× |

## Weak scaling: synthetic clustered data, D = 128, N = 125,000 per thread

`--synth clu,N,128,1` (dataset `synth-clu-s1`), P-cores only. Efficiency = t(1) / t(p); ideal 1.

| Threads | N | base (s) | base efficiency | pool (s) | pool rounds | pool efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 125,000 | 4.044 | 100% | 0.467 | 19 | 100% |
| 2 | 250,000 | 4.741 | 85% | 0.539 | 21 | 87% |
| 4 | 500,000 | 6.861 | 59% | 0.560 | 21 | 83% |
| 8 | 1,000,000 | 12.143 | 33% | 0.615 | 21 | 76% |

Findings:

1. **Base stops scaling at about 4 P-cores; the pool keeps scaling.** One pick per pass is bandwidth-bound: base
   streams sift at 15 GB/s on one core, 37 GB/s on four and 43 GB/s on eight (the E4b ceiling). The pool applies
   about 60 centers per pass (17 rounds for 1023 picks, as in E1), so its flush does far more arithmetic per byte and
   runs at 90% parallel efficiency on 8 P-cores.
2. **E-cores help only the pool.** Adding the 12 E-cores makes the pool 1.34× faster (0.581 → 0.434 s) and base 4%
   slower (more threads competing for the same bandwidth).
3. **So the pool's advantage grows with the core count:** 8.2× over base on one core, 20.8× on 8 P-cores, 29.0× on
   all 20 cores. Batching turns a memory-bound loop into a compute-bound one that can use the whole CPU.
4. **Weak scaling tells the same story.** With N growing with the threads, base's efficiency falls to 33% at 8
   threads (43 GB/s again) while the pool's stays at 76%. Part of the pool's loss is two more rounds at larger N
   (19 → 21: batch sizes depend on N); per round its efficiency at 8 threads is 84%.

Figures from `scripts/make_figures.py` (default `--scaling-M 1024`): `scaling_sift.pdf` (speedup over one thread,
P-cores filled, P+E hollow) and `scaling_weak_synth-clu-s1.pdf` (efficiency, ideal 1).
