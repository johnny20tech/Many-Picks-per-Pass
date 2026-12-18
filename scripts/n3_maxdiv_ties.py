#!/usr/bin/env python3
"""N3/H follow-up: at MAX-DIV's first pick that differs from sequential FPS, do the two candidates tie?
Distances to the earlier picks in float64 (exact for integer data), and in float32 with the reference order
(s = fmaf(t, t, s) over the coordinates, emulated with one float64 multiply-add rounded to float32).
    ~/.venvs/maxdiv/bin/python scripts/n3_maxdiv_ties.py DATASET M K
"""
import sys, subprocess, numpy as np, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from e9_ties import maxdiv_fps, read_seq
name, M, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ROOT = os.path.dirname(HERE)
f = os.path.join(ROOT, "data", name + ".bin")
hd = np.fromfile(f, np.int32, 2); N, D = int(hd[0]), int(hd[1])
X = np.ascontiguousarray(np.fromfile(f, np.float32, offset=8).reshape(D, N).T)
subprocess.run([os.path.join(ROOT, "code/gpu/fps_gpu"), "--data", f, "--M", str(M), "--method", "base",
                "--reps", "1", "--seq-out", "/tmp/pp/tie_ref.seq"], check=True, capture_output=True)
ref = read_seq("/tmp/pp/tie_ref.seq"); seq, _ = maxdiv_fps(X, M, K)
dif = np.nonzero(ref != seq)[0]
if not len(dif):
    print(name, M, K, "identical"); sys.exit()
p = int(dif[0]); a, b = int(ref[p]), int(seq[p])
def d64(i): return min(((X[i].astype(np.float64) - X[c].astype(np.float64)) ** 2).sum() for c in ref[:p])
def d32(i):
    best = np.float32(np.inf)
    for c in ref[:p]:
        t = (X[i] - X[c]).astype(np.float32); s = np.float32(0)
        for v in t: s = np.float32(np.float64(v) * np.float64(v) + np.float64(s))
        best = min(best, s)
    return best
print(name, M, K, "first diff pick", p + 1, "ours", a, "maxdiv", b, "dup", bool(np.array_equal(X[a], X[b])),
      "d64 %.17g %.17g" % (d64(a), d64(b)), "d32 %.9g %.9g" % (d32(a), d32(b)), flush=True)
