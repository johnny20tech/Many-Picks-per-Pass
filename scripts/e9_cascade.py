#!/usr/bin/env python3
"""E9 drift: how far does MAX-DIV's batched FPS drift from sequential FPS after its first difference?

For each dataset at M picks: reference = fps_gpu base (sequential FPS, ties to smaller index);
MAX-DIV 0.21.8 with top_k=1, candidate_pool_size=K, start pinned to 0 (the wrapper of scripts/e9_ties.py).
Reports, against the reference and between the two K:
  first   first differing pick (1-based, pick 1 = index 0)
  pos     positions whose index differs
  dup_pos differing positions where the two rows are identical vectors
  set     |S_a \\ S_b| for the full M-sets; prefix1024_set the same for the first 1024 picks
  vset    the same, comparing selected *vectors* (rows) instead of indices: 0 means the
          difference is only which of several identical rows was named, or the order

    ~/.venvs/maxdiv/bin/python scripts/e9_cascade.py [dataset ...]
    # writes results/E9/cascade-M<M>-<MMDD-HHMM>.log and the sequences in results/E9/cascade/
"""
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from e9_ties import maxdiv_fps  # noqa: E402

OUT = os.path.join(ROOT, "results", "E9", "cascade")
M = int(os.environ.get("M", 4096))
KS = (256, 1024)
SETS = sys.argv[1:] or ["fashion-mnist-784-euclidean", "nytimes-256-angular", "glove-100-angular",
                        "sift-128-euclidean", "gist-960-euclidean"]


def load(path):
    with open(path, "rb") as f:
        n, d = np.fromfile(f, np.int32, 2)
        x = np.fromfile(f, np.float32, n * d).reshape(d, n)
    return np.ascontiguousarray(x.T)


def ref_seq(name):
    p = os.path.join(OUT, f"ref-{name}-M{M}.txt")
    if not os.path.exists(p):
        subprocess.run([os.path.join(ROOT, "code/gpu/fps_gpu"), "--data", os.path.join(ROOT, "data", name + ".bin"),
                        "--M", str(M), "--method", "base", "--reps", "1", "--seq-out", p],
                       check=True, stdout=subprocess.DEVNULL)
    return np.loadtxt(p, dtype=np.int64)


def compare(X, a, b, tag):
    diff = np.nonzero(a != b)[0]
    first = int(diff[0]) + 1 if len(diff) else None
    sa, sb = set(a.tolist()), set(b.tolist())
    pa, pb = set(a[:1024].tolist()), set(b[:1024].tolist())
    rows = lambda s: {X[i].tobytes() for i in s}  # noqa: E731
    va, vb = rows(sa), rows(sb)
    vpa, vpb = rows(pa), rows(pb)
    dup = int(sum(X[a[i]].tobytes() == X[b[i]].tobytes() for i in diff))
    return (f"{tag:22s} first={first} pos={len(diff)} dup_pos={dup} "
            f"set={len(sa - sb)} vset={len(va - vb)} prefix1024_set={len(pa - pb)} prefix1024_vset={len(vpa - vpb)}")


def main():
    os.makedirs(OUT, exist_ok=True)
    log = open(os.path.join(ROOT, "results", "E9", f"cascade-M{M}-{time.strftime('%m%d-%H%M')}.log"), "a")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    for name in SETS:
        X = load(os.path.join(ROOT, "data", name + ".bin"))
        ref = ref_seq(name)
        assert len(ref) == M and ref[0] == 0
        say(f"== {name} N={X.shape[0]} D={X.shape[1]} M={M}")
        md = {}
        for K in KS:
            t = time.time()
            seq, rounds = maxdiv_fps(X, M, K)
            np.savetxt(os.path.join(OUT, f"maxdiv-{name}-M{M}-K{K}.txt"), seq, fmt="%d")
            md[K] = seq
            say(f"   maxdiv K={K}: {time.time() - t:.1f}s, {len(rounds)} rounds")
            say("   " + compare(X, ref, seq, f"ref vs maxdiv K={K}"))
        say("   " + compare(X, md[KS[0]], md[KS[1]], f"maxdiv K={KS[0]} vs {KS[1]}"))


if __name__ == "__main__":
    main()
