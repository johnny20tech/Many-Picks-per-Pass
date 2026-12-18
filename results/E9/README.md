# E9: ties

Question: on data with many equal distances, do MAX-DIV's batched FPS and our `pool` method return exactly the
sequential FPS order (larger distance first, then smaller index)? How many selection rounds does each rule take at equal K?

| File | Made by | What it is |
|---|---|---|
| `ties-1202-2259.csv` | `scripts/e9_ties.py` (task C11) | The result: 8 data sets × K ∈ {16, 64, 256}, all runs from index 0; `make_figures.py` turns it into `ties.tex` |
| `verify-1202-2335.log` | `scripts/e9_verify.py` | Independent re-check of every C11 row on C11's data, plus the round-count comparison on C11's tie-free set |
| `cascade-M4096-1209-1959.log`, `cascade/` | `scripts/e9_cascade.py` (rebuttal, 12/09) | Five real data sets, M = 4096: how much of MAX-DIV's selection (K = 256, 1024) differs from sequential FPS and between the two K; `cascade/` holds the reference and MAX-DIV pick sequences |
| `ties-cascade-1209-2029.log` | `scripts/e9_ties_cascade.py` (rebuttal, 12/09) | The same on C11's eight sets, K ∈ {16, 64, 256}, plus the covering radius of both selections |

MAX-DIV 0.21.8 (`InitializationStrategy.farthest_point(top_k=1, candidate_pool_size=K)`, squared L2, minimum
separation). Every C11 data set except the Gaussian control has small integer coordinates, so every squared
distance is an exact integer in float32 whatever the summation order: any difference comes from how ties are broken,
not from rounding. GPU runs: RTX 3080 Laptop (correctness only; the same code as on the RTX 5080).

## Results (C11, re-checked)

**Ours.** `fps_cpu` pool and `fps_gpu` pool reproduce sequential FPS in all 23 C11 cases. The re-check compares 69
raw pick sequences (CPU at 1 thread static and 7 threads dynamic, GPU) with its own reference: all equal.

**MAX-DIV.** It leaves the sequential order on all 7 tie-heavy data sets at every pool size, first at pick 2–17
(pick 1 = index 0). Every first difference is at a distance tie, and every MAX-DIV order is still a valid FPS order:
the same quality of picks under another tie-break. Its one-at-a-time mode and its batched mode on the Gaussian
control match the reference. The difference does not depend on C11's start at index 0: with the library alone
(public API, its own random start, no subclass), the selected set is not the output of sequential FPS from any start
inside it in 60 of 60 tie-heavy runs, and is that output from the true start in 9 of 9 control runs.

Why, from the MAX-DIV 0.21.8 source (`_math/select_k_minmax.py`, `_init_farthest_point.py`): the candidate pool
comes back in min-heap order (`select_k_max_masked`), the in-pool argmax keeps the first maximum by pool position
(`select_k_max_into` replaces only on a strictly larger value), and a drawn candidate's slot is filled with the last
pool entry. Ties are therefore broken by heap position, not by index. The round also continues while the best live
candidate is at or above the pool's initial minimum (`>=`).

**Round counts** (C11's Gaussian set, N = 2000, D = 16, M = 300, all from index 0, K = 8–256; all runs give the same
picks):

| K | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| rounds, ours (K) | 45 | 27 | 16 | 11 | 8 | 5 |
| rounds, MAX-DIV (K) | 45 | 27 | 16 | 11 | 8 | 5 |
| rounds, MAX-DIV (K + 1) | 40 | 26 | 16 | 11 | 8 | 5 |

On this control, ours and MAX-DIV at the same K certified the same picks in every round. MAX-DIV with K + 1 certifies one pick more
in some rounds: in all 5 rounds where it first differs from ours, the extra pick is τ, the (K + 1)-th point at the
start of the round, which is in its larger pool and passes its `>=` test, while our rule stops just before τ.

Across the 23 equal-K comparisons in the archived CSV, 14 had equal round counts, ours took more rounds in seven
and fewer in two. Only the tie-free Gaussian control had a separate six-K comparison of the batch boundaries.
These experiments recorded picks and round counts. A runtime comparison would require elapsed-time measurements.

## What the re-check does differently from C11

| | `e9_ties.py` (C11) | `e9_verify.py` (re-check) |
|---|---|---|
| Data, M, K | 8 seeded sets; K ∈ {16, 64, 256} | the same (it imports C11's generator and checks N, D, M against the CSV) |
| Reference | `fps_cpu --methods serial` | numpy FPS on a float64 distance matrix (exact on the integer sets); also checked equal to C11's reference |
| Our CPU result | `fps_cpu`'s own comparison (`identical` column) | raw pick sequences at 1 and 7 threads, compared outside the program |
| Our rounds | `fps_cpu` CSV | `fps_gpu --batch-out` |
| MAX-DIV | subclass pinning the first pick to index 0 | the same pin, checked against unpinned runs (69/69 identical apart from the start), plus the library alone with no subclass (set test) |

Rerun: `~/.venvs/maxdiv/bin/python scripts/e9_ties.py` (about 2 min), then `scripts/e9_verify.py` (about 1 min); both
need `code/cpu/fps_cpu` and `code/gpu/fps_gpu` built.

## Drift after the first difference (rebuttal, 12/09)

Question (reviewer: "show a concrete case where exactness matters"): once MAX-DIV leaves the sequential order, how
much of its selection changes, and does it depend on the pool size K? Run on the RTX 3080 laptop (reference
sequences from `fps_gpu --method base`); these are pick sequences, not timings. First differences and round counts
equal `results/N3/maxdiv/maxdiv.csv` (workstation) in all 10 settings. `set` counts indices in one selection and
not the other; `vset` counts selected *vectors* (rows), so `vset = 0` means only which duplicate row was named,
or the order, changed.

**Real data, M = 4096** (`cascade-M4096-1209-1959.log`):

| Data set | MAX-DIV vs FPS: indices not in FPS's set | in the first 1024 picks | positions differing | K=256 vs K=1024: indices | vectors (any comparison) |
|---|---:|---:|---:|---:|---:|
| NYTimes | 226 (K=256), 270 (K=1024) | 65, 71 | 306, 350 | 239 | 0 |
| GIST | 38, 34 | 11, 14 | 56, 54 | 26 | 0 |
| SIFT | 14, 9 | 1, 1 | 231, 231 | 13 | 0 |
| GloVe | 0, 0 | 0, 0 | 28, 28 | 0 (order differs at 8) | 0 |
| Fashion-MNIST | 0, 0 | 0, 0 | 6, 2 | 0 (order differs at 4) | 0 |

On real data MAX-DIV never selects different vectors at M = 4096: it names a different row among identical
duplicates (NYTimes, SIFT, GIST) or reorders tied picks (all five). The index set still differs by up to 6.6% on
NYTimes, and between MAX-DIV's own K = 256 and K = 1024 runs by 239 indices. One changed pick does not change every
later pick here; the order re-aligns (as `results/N4/overlap` found for the FP32 non-exact flushes).

**Tie-heavy data** (`ties-cascade-1209-2029.log`; selected vectors not in FPS's selection, at K = 16/64/256):

| Set (M) | vectors differing from FPS | MAX-DIV K=16 vs K=256 (indices) | squared covering radius, FPS → MAX-DIV |
|---|---|---:|---|
| fp-256 (500) | 105 / 117 / 132 | 117 | 45 → 46 at every K |
| fp-1024-clustered (1000) | 44 / 75 / 145 | 142 | 49 → 49 |
| int-0to3-8d (300) | 172 / 182 / 210 | 212 | 4 → 4 |
| grid-20x20 (150) | 88 / 90 / 53 | 88 | 1 → 1 |
| grid-20x20-shuffled (150) | 75 / 77 / 77 | 82 | 1 → 1 |
| int-0to5-3d (100) | 25 / 38 / 49 | 52 | 1 → 1 |
| dup-200x10 (150) | 3 / 3 / 8 (indices: 129 / 140 / 134) | 137 | 92 → 93, 93, 92 |
| gauss-16d control (300) | 0 / 0 / 0 | 0 | 18 → 18 |

Where distinct points tie, MAX-DIV selects different vectors, and which ones depends on K: on binary fingerprints
(MAX-DIV's own domain) K = 16 and K = 256 differ in 117 of 500 picks, and the covering radius is 46 instead of 45.
The radius can differ in either direction; it is tie-breaking, not a worse algorithm. Our pools reproduce FPS on all
of these sets (C11 above).

Related, from `results/C3` (no new run): adaptive K picks K per round from measured times, and its K schedule
differs between BT = 16 and BT = 32 in 12 of 15 (data set, M) pairs (all but GIST), with different round counts
(up to 82 vs 51, GloVe M = 16384); all 30 sequences equal base. A rule that is not exact would make the output
depend on those timings.

Rerun: `~/.venvs/maxdiv/bin/python scripts/e9_ties_cascade.py` (about 2 min) and
`~/.venvs/maxdiv/bin/python scripts/e9_cascade.py` (about 30 min on the laptop, GIST 19 min of it); both need
`code/gpu/fps_gpu` built and the data in `data/`.

## Ablation of the two pool rules (rebuttal, hvQb W3, 12/10)

Question: which of the two rules makes the batched picks exact? `fps_cpu --ablate` (pool only; default `none`
is unchanged and gave the same sequences and times as before):

- `thr`, threshold only: our (K+1)-th threshold, but candidates compared by distance only (ties go to the first in
  pool position, as in MAX-DIV); a pick must be strictly farther than the threshold, except the first of a round
  (always the global best; without this exception a tie with the threshold stalls the round).
- `ord`, index order only: (distance, index) order, but MAX-DIV's stop rule (threshold = K-th pool distance at the
  round start, picks continue while at least that distance).

Script `scripts/e9_ablation.py` (`ties`: about 1 min; `real`: about 15 min, 8 P-cores under the bench lock).

**Tie-heavy sets** (`ablation-ties-1210-1503.{log,csv}`; the 23 (set, K) combinations of C11, 20 with ties):

| Variant | settings equal to sequential FPS (tie sets) | first difference | rounds vs ours |
|---|---|---|---|
| ours (`none`) | 20 / 20 | none | = |
| threshold only (`thr`) | 0 / 20 | pick 2–14 | 1.1–15× more (fp-1024-clustered K=64: 367 vs 24) |
| index order only (`ord`) | 6 / 20 | pick 7–129 | equal, or one fewer in 4 settings |
| Gaussian control, all three | 3 / 3 | none | equal |

**Real data, M = 4096, K = 256/1024** (`ablation-real-1210-1503.{log,csv}`, reference `cascade/ref-*`):

- `ord` equals sequential FPS in all 10 settings; `thr` differs in all 10 (first difference at pick 2–2482;
  NYTimes from pick 2 or 15, 237 indices of the set), but only by duplicate rows or order (`vset = 0` everywhere).
- Rounds equal ours in every setting and times within 3% (same passes): exactness costs nothing here.

Reading: the index order is needed wherever distances tie (real data with duplicate rows included); the (K+1)-th
threshold is needed as well once ties reach the pool boundary (tie-heavy sets), and without the index order a
threshold tie cannot be certified, so batching collapses.
