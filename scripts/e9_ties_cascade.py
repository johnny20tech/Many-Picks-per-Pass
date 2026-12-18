#!/usr/bin/env python3
"""E9 drift on the tie-heavy sets of e9_ties.py: how much of MAX-DIV's selection differs from sequential FPS.

Reference: numpy FPS on the float64 distance matrix of e9_verify.py (exact: integer data). MAX-DIV 0.21.8,
top_k=1, candidate_pool_size=K in {16, 64, 256}, start pinned to 0. Per run: first differing pick, positions
that differ, |S_ref \\ S_maxdiv| by index (set) and by vector (vset), and the squared covering radius after M
picks, max_i min_c d(x_i, c), of both selections. Last line per set: MAX-DIV at K=16 against K=256.

    ~/.venvs/maxdiv/bin/python scripts/e9_ties_cascade.py   # about 2 min; writes results/E9/ties-cascade-<MMDD-HHMM>.log
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from e9_ties import datasets, maxdiv_fps  # noqa: E402
from e9_verify import sqdist, ref_fps     # noqa: E402

log = open(os.path.join(ROOT, "results", "E9", f"ties-cascade-{time.strftime('%m%d-%H%M')}.log"), "a")


def say(s):
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


for name, X, M in datasets():
    Dm = sqdist(X)
    ref = ref_fps(Dm, M)
    seqs = {}
    for K in (16, 64, 256):
        seq, rounds = maxdiv_fps(X, M, K)
        seq = np.asarray(seq)
        seqs[K] = seq
        diff = np.nonzero(ref != seq)[0]
        rows = lambda s: {X[i].tobytes() for i in s}  # noqa: E731
        sv, rv = rows(set(seq.tolist())), rows(set(ref.tolist()))
        rad = lambda s: Dm[:, s].min(1).max()  # noqa: E731
        say(f"{name:20s} M={M:4d} K={K:3d} first={diff[0]+1 if len(diff) else None} pos={len(diff)}/{M} "
            f"set={len(set(ref.tolist())-set(seq.tolist()))} vset={len(rv-sv)} rad_ref={rad(ref):.0f} rad_md={rad(seq):.0f}")
    a, b = seqs[16], seqs[256]
    say(f"{name:20s} maxdiv K=16 vs 256: pos={int((a!=b).sum())} set={len(set(a.tolist())-set(b.tolist()))}")
