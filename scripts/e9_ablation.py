#!/usr/bin/env python3
"""E9 ablation of the pool's two rules (rebuttal, reviewer hvQb W3): which rule makes the batched picks exact?

fps_cpu --ablate selects the pool variant:
  none  ours: (K+1)-th (distance, index) threshold, candidates ordered by (distance, index)
  thr   threshold only: our (K+1)-th threshold, candidates compared by distance only (ties by pool position, as in
        MAX-DIV); a pick must be strictly farther than the threshold, except the first of a round
  ord   index order only: (distance, index) order, but MAX-DIV's stop rule (K-th pool distance at the round start,
        continue while at least that distance)
Each run is compared with the sequential reference: first differing pick, positions that differ, indices and
vectors (rows) in the reference set but not in the run's, and rounds.

  tie-heavy sets (those of e9_ties.py), K in {16, 64, 256}, reference fps_cpu --methods serial, 8 threads:
      ~/.venvs/maxdiv/bin/python scripts/e9_ablation.py ties
  five real data sets, M = 4096, K in {256, 1024}, 8 P-cores, median of 3 runs, reference results/E9/cascade/ref-*:
      ~/.venvs/maxdiv/bin/python scripts/e9_ablation.py real
Writes results/E9/ablation-<part>-<MMDD-HHMM>.log and .csv.
"""
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
CPU = os.path.join(ROOT, "code", "cpu", "fps_cpu")
MODES = ("none", "thr", "ord")
PCORES = "0,2,4,6,8,10,12,14"
LOCK = "/tmp/pp/bench.lock"

part = sys.argv[1] if len(sys.argv) > 1 else "ties"
stamp = time.strftime("%m%d-%H%M")
logf = open(os.path.join(ROOT, "results", "E9", f"ablation-{part}-{stamp}.log"), "a")
csvp = os.path.join(ROOT, "results", "E9", f"ablation-{part}-{stamp}.csv")


def say(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def read_seq(path):
    return np.loadtxt(path, dtype=np.int64, ndmin=1)


def run(data, M, K, mode, seq, csv, reps=1, pin=False):
    cmd = [CPU, "--data", data, "--M", str(M), "--methods", "pool", "--K", str(K), "--ablate", mode, "--ref", "none",
           "--reps", str(reps), "--warmup", "0", "--seq-out", seq, "--csv", csv]
    if pin:
        cmd = ["flock", LOCK, "taskset", "-c", PCORES] + cmd
    env = dict(os.environ, OMP_NUM_THREADS="8")
    out = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env).stdout
    m = re.search(r"(\d+\.\d+)s.*rounds (\d+)", out)
    return float(m.group(1)), int(m.group(2))


def compare(ref, seq, rowkey):
    diff = np.nonzero(ref != seq)[0]
    miss = sorted(set(ref.tolist()) - set(seq.tolist()))
    extra = sorted(set(seq.tolist()) - set(ref.tolist()))
    # vectors of the reference set that the run does not select (duplicate rows count as the same vector)
    vset = len({rowkey(i) for i in miss} - {rowkey(i) for i in extra}) if miss else 0
    return (int(diff[0]) + 1 if len(diff) else None), len(diff), len(miss), vset


rows = []
if part == "ties":
    from e9_ties import datasets, write_bin
    from e9_verify import sqdist

    with tempfile.TemporaryDirectory() as work:
        for name, X, M in datasets():
            f = os.path.join(work, name + ".bin")
            write_bin(f, X)
            rp = os.path.join(work, name + ".ref")
            subprocess.run([CPU, "--data", f, "--M", str(M), "--methods", "serial", "--ref", "serial", "--reps", "1",
                            "--warmup", "0", "--seq-out", rp], check=True, capture_output=True)
            ref = read_seq(rp)
            Dm = sqdist(X)
            rad = lambda s: Dm[:, s].min(1).max()  # noqa: E731
            key = lambda i: X[i].tobytes()  # noqa: E731
            for K in (16, 64, 256):
                if K >= len(X):
                    continue
                for mode in MODES:
                    sp = os.path.join(work, f"{name}.{K}.{mode}")
                    t, rounds = run(f, M, K, mode, sp, os.path.join(work, "x.csv"))
                    seq = read_seq(sp)
                    first, pos, iset, vset = compare(ref, seq, key)
                    rows.append((name, M, K, mode, rounds, first, pos, iset, vset, rad(ref), rad(seq), ""))
                    say(f"{name:20s} M={M:4d} K={K:3d} {mode:4s} rounds={rounds:4d} first={first} pos={pos}/{M} "
                        f"set={iset} vset={vset} rad_ref={rad(ref):.0f} rad={rad(seq):.0f}")
else:
    names = ["fashion-mnist-784-euclidean", "nytimes-256-angular", "glove-100-angular", "sift-128-euclidean",
             "gist-960-euclidean"]
    M = 4096
    with tempfile.TemporaryDirectory() as work:
        for name in names:
            data = os.path.join(ROOT, "data", name + ".bin")
            ref = read_seq(os.path.join(ROOT, "results", "E9", "cascade", f"ref-{name}-M{M}.txt"))
            n, d = np.fromfile(data, np.int32, 2)
            Xc = np.memmap(data, np.float32, "r", offset=8, shape=(d, n))  # column-major
            key = lambda i: Xc[:, i].tobytes()  # noqa: E731
            for K in (256, 1024):
                for mode in MODES:
                    sp = os.path.join(work, f"{name}.{K}.{mode}")
                    t, rounds = run(data, M, K, mode, sp, csvp.replace(".csv", "-runs.csv"), reps=3, pin=True)
                    seq = read_seq(sp)
                    first, pos, iset, vset = compare(ref, seq, key)
                    rows.append((name, M, K, mode, rounds, first, pos, iset, vset, "", "", f"{t:.4f}"))
                    say(f"{name:28s} K={K:4d} {mode:4s} {t:8.4f}s rounds={rounds:4d} first={first} pos={pos}/{M} "
                        f"set={iset} vset={vset}")
with open(csvp, "w") as fh:
    fh.write("dataset,M,K,mode,rounds,first_diff,positions_differ,set_diff,vset_diff,rad_ref,rad,time_s\n")
    for r in rows:
        fh.write(",".join("" if v is None else str(v) for v in r) + "\n")
say(f"== done {part}: {csvp}")
