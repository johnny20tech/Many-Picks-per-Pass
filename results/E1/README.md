# E1: picks per round and rounds

`scripts/e1_batches.sh` on 2026-12-03 00:17 (RTX 3080 Laptop; batch sizes do not depend on the GPU, BT or flush
kernel, since the picks are exact). 45 files `<dataset>-M<M>-K<K>-1203-0017.batch`, one line per selection round
with the picks certified in it. Checks passed for all 45: same pick sequence for K = 64, 256, 1024 at every
(dataset, M); one batch line per round reported by `fps_gpu`; picks add up to M − 1. The M = 4096 rows also match
the RTX 5080 numbers of proposal Section 5.4 (sift K = 256: 32 rounds, 128 per round; gist K = 1024: 10 rounds, 410;
fashion-mnist K = 256: 27 rounds, 152).

`make_figures.py` turns them into `rounds.tex` (rounds, mean and max picks per round, scans at BT = 16, 32, 64),
`batch.pdf` (picks per round over the run) and the scan counts of the E10 model.

Rounds (mean picks per round):

| Dataset | M | K = 64 | K = 256 | K = 1024 |
|---|---:|---:|---:|---:|
| fashion-mnist | 1024 | 26 (39) | 13 (79) | 8 (128) |
| | 4096 | 77 (53) | 27 (152) | 14 (293) |
| | 16384 | 273 (60) | 79 (207) | 29 (565) |
| nytimes | 1024 | 36 (28) | 19 (54) | 12 (85) |
| | 4096 | 96 (43) | 37 (111) | 19 (216) |
| | 16384 | 329 (50) | 97 (169) | 36 (455) |
| glove | 1024 | 34 (30) | 18 (57) | 12 (85) |
| | 4096 | 87 (47) | 34 (120) | 18 (228) |
| | 16384 | 282 (58) | 85 (193) | 33 (497) |
| sift | 1024 | 31 (33) | 17 (60) | 11 (93) |
| | 4096 | 83 (49) | 32 (128) | 17 (241) |
| | 16384 | 280 (59) | 84 (195) | 32 (512) |
| gist | 1024 | 24 (43) | 10 (102) | 5 (205) |
| | 4096 | 77 (53) | 25 (164) | 10 (410) |
| | 16384 | 276 (59) | 78 (210) | 26 (630) |

Base needs M − 1 passes (1023, 4095, 16383).

Findings:

1. **Batches grow during the run, then level off.** The first rounds certify 1–50 picks (few centers, a large covering
   radius), the middle ones about 200 at K = 256 (`batch.pdf`). The last round only takes the picks left to reach M.
   So the mean batch grows with M: at K = 256 it is 54–102 at M = 1024, 111–164 at 4096 and 169–210 at 16384.
2. **K = 64 is capped by the pool.** At M ≥ 4096 its largest batch is 60–64, so nearly the whole pool is certified in
   the middle rounds; larger K certifies more per round but never fills the pool (K = 256: at most 207–250;
   K = 1024: at most 591–890).
3. **Higher dimension does not mean smaller batches.** At K ≥ 256, gist (D = 960) has the largest batches and nytimes
   (D = 256) the smallest; the data's distance distribution matters more than D.
4. **110–410× fewer passes than base:** at M = 4096, 25–37 rounds at K = 256 and 10–19 at K = 1024, against 4095.

Caveat for E10: `rounds.tex` counts *scans* as 1 + Σ⌈b_r/BT⌉ tile sweeps. With the C8 kernel (`updS`) a block sweeps
its own 256 points once per tile, so for small D (sift: 128 KB per block) the repeat sweeps of a round are largely
served from L2, not DRAM. A scan is then cheaper than one base pass, which is why the M = 4096 model table shows
measured/model above 100% for sift and glove at BT = 16.
