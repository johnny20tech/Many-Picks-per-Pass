# E4b: CPU pruning vs the pool

> **The `prune` columns below used the pre-fix pruning rule** (proposal 5.12, 2026-12-03): the Voronoi test with its
> 1.001 margin, without a certificate. The certified `fps_cpu` gives exactly the same `evals_frac` in all six prune
> settings (re-run on the laptop, 8 threads), so it skips the same pairs and these timings measured the same work;
> the certified code adds one comparison per proposed skip. `base` and `pool` never prune.

`scripts/sweep_cpu.sh` on cmlab-pc, 2026-12-03 01:14–02:16, i7-14700 with 8 P-cores (`taskset -c 0,2,...,14`,
`OMP_NUM_THREADS=8`, schedule `dynamic,64`), `fps_cpu` at git 8965596, BT 4. Median of 3 timed runs, no warm-up, one
bench lock per (data set, M). Every run of every setting returned exactly base's pick sequence (`--check`, 0 failures).
Runs of one setting agree within 1% except glove pool K = 256 (3.8%) and nytimes pool K = 1024 (2.4%).
CSVs: `<dataset>-1203-0114.csv`; console output: `sweep-1203-0114.log`.

| Dataset (N × D), M | base (s) | prune | distances computed | pool K=64 | pool K=256 | pool K=1024 |
|---|---:|---:|---:|---:|---:|---:|
| fashion-mnist (60k × 784), 4096 | 15.57 | 1.67× | 53.2% | 17.7× | **19.7×** | 18.6× |
| fashion-mnist, 16384 | 62.00 | 2.34× | 28.1% | 18.0× | **19.3×** | 18.5× |
| nytimes (290k × 256), 4096 | 27.08 | 1.01× | 98.7% | 18.3× | 21.1× | **22.9×** |
| glove (1.18M × 100), 4096 | 44.90 | 1.00× | 99.7% | 21.0× | 23.7× | **27.8×** |
| sift (1M × 128), 4096 | 48.08 | 1.08× | 85.9% | 20.4× | 23.9× | **26.5×** |
| gist (1M × 960), 4096 | 367.28 | 1.24× | 77.6% | 21.4× | 24.4× | **26.4×** |

Findings:

1. **On the CPU, pruning helps where it skips work, unlike on the GPU.** Time follows the share of distances computed:
   fashion-mnist 1.67× at 53% (89% of the ideal 1/0.532), 2.34× at M = 16384 with 28% (66% of ideal), gist 1.24× at
   78% (96% of ideal), sift 1.08× at 86%. On the GPU the same rule gave 0.89–1.02× (proposal 5.2): divergent warps and
   scattered reads eat the savings there. The fractions of distances computed are within 0.1 point of the GPU's
   (5.2 measured them with the prototype), as expected from the same rule on the same pick sequence.
2. **The pool still wins by an order of magnitude.** Best pool over prune: 8.3× on fashion-mnist at M = 16384 (the
   most favourable case for pruning), 11.8× at M = 4096, and 21–28× on the other four. So the risk "pruning wins when
   the data has low intrinsic dimension" did not occur on the CPU either. `fps_cpu` has no pool+prune; on the GPU it
   was slower than the pool alone.
3. **CPU pool speedups match the GPU's.** 19.7–27.8× over base at the best K (GPU after C8: 17.6–27.8×, proposal
   5.6). The best K is 1024 except on fashion-mnist (256), where N is small and the K × K pool work weighs more.
   Rounds equal the E1 batch files for every setting: batch sizes are the same on CPU and GPU.
4. **The pool on 8 CPU cores beats the one-pick GPU baseline.** At M = 4096 the best CPU pool time is below the
   RTX 5080 base time on all five data sets: fashion-mnist 0.79 vs 0.97 s, nytimes 1.19 vs 1.48 s, glove 1.61 vs
   2.30 s, sift 1.82 vs 2.45 s, gist 13.9 vs 17.4 s (1.2–1.4×; GPU base from `results/C8/`). A CPU with
   ~45 GB/s beats a GPU with ~900 GB/s running one pick per pass, because the pool makes 10–37 passes over the
   data instead of 4095.
5. **Base is memory-bound at 43–50 GB/s** (bytes of X per pass × 4095 passes / time: gist 42.8, sift 43.6, glove
   43.2, nytimes 44.9, fashion-mnist 49.5 GB/s). X never fits in the 33 MB L3. The pool's time is 94–99% flush
   (`phases_i7-14700-P.pdf`), as on the GPU.

Lock time: about 55 min of CPU runs (gist alone 36 min), inside the 45–75 min estimate of docs/EXPERIMENTS.md 0.1.

Figures and tables from `scripts/make_figures.py` (device `i7-14700-P`, M = 4096): `table_i7-14700-P.tex` (this table
without the M = 16384 row), `speedup_i7-14700-P.pdf` (prune and pool at `--K`, default 256), `phases_i7-14700-P.pdf`,
and `ablation_i7-14700-P.tex` (speedup per K).
