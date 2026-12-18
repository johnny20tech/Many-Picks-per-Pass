#!/usr/bin/env python3
"""External baseline (task C6): time coresets' fps_cuda on one of our .bin files.

coresets (https://github.com/sofiia-chorna/coresets, MIT) is exact one-pick FPS on the GPU: one warp per row, distances
from the norm expansion |x|^2 + |c|^2 - 2 x.c built with --use_fast_math, Voronoi (triangle-inequality) skipping, and
argmax ties to the smaller index. It starts at row 0, as fps_gpu does. Its rounding differs from ours, so its pick
sequence can leave ours at some point; the script reports where, and the coverage radius of both selections.

Usage (from the c6 venv, with coresets/src on PYTHONPATH):
  python bench_coresets.py --data data/sift-128-euclidean.bin --M 4096 --reps 5 \
      --ref sift.base.seq --csv results/C6/sift-1203-0100.csv [--radius]

--ref is a pick sequence from `fps_gpu --method base --seq-out FILE` with the same M. The CSV row uses the shared
format of docs/EXPERIMENTS.md Section 6 with method lib:coresets; `rounds` is M (it updates distances after every pick, including
the last); `identical` is 1 if the whole sequence equals --ref.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch


def load_bin(path):
    with open(path, "rb") as f:
        n, d = (int(v) for v in np.fromfile(f, dtype=np.int32, count=2))
        cols = np.fromfile(f, dtype=np.float32, count=n * d)
    if cols.size != n * d:
        sys.exit(f"{path}: file too short")
    # file is column-major (X[k*N + i]); coresets wants one row per point
    return np.ascontiguousarray(cols.reshape(d, n).T), n, d


def coverage_radius(X, sel, chunk=65536):
    """max over points of the squared distance to the nearest selected point, float32 via torch.cdist"""
    C = X[sel]
    worst = 0.0
    for s in range(0, X.shape[0], chunk):
        dmin = torch.cdist(X[s:s + chunk], C).min(dim=1).values
        worst = max(worst, float(dmin.max()))
    return worst * worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--M", type=int, required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--csv")
    ap.add_argument("--dataset")
    ap.add_argument("--device", default="rtx5080")
    ap.add_argument("--ref", help="our pick sequence (fps_gpu --seq-out), same M")
    ap.add_argument("--seq-out")
    ap.add_argument("--radius", action="store_true", help="also report the coverage radius of both selections")
    a = ap.parse_args()

    from coresets import fps_cuda
    from coresets.cuda.extension import warmup_fast_fps

    dataset = a.dataset or os.path.basename(a.data).removesuffix(".bin")
    Xh, n, d = load_bin(a.data)
    X = torch.from_numpy(Xh).cuda()
    del Xh
    warmup_fast_fps()                       # compile or load the cached extension, not timed
    fps_cuda(X, min(a.M, 64))               # warm-up run, not timed
    torch.cuda.synchronize()

    times, sel = [], None
    for _ in range(a.reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sel = fps_cuda(X, a.M)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    seq = sel.cpu().numpy()

    identical, first_diff = "", -1
    if a.ref:
        ref = np.loadtxt(a.ref, dtype=np.int64)
        if ref.shape != seq.shape:
            sys.exit(f"--ref has {ref.size} picks, expected {a.M}")
        diff = np.nonzero(ref != seq)[0]
        first_diff = int(diff[0]) if diff.size else -1
        identical = "1" if first_diff < 0 else "0"

    if a.seq_out:
        np.savetxt(a.seq_out, seq, fmt="%d")
    if a.csv:
        new = not os.path.exists(a.csv) or os.path.getsize(a.csv) == 0
        with open(a.csv, "a") as f:
            if new:
                f.write("dataset,N,D,M,method,K,BT,device,threads,rep,time_s,rounds,identical,"
                        "t_select,t_pairs,t_greedy,t_flush,evals_frac\n")
            for r, t in enumerate(times):
                f.write(f"{dataset},{n},{d},{a.M},lib:coresets,,,{a.device},,{r},{t:.6f},{a.M},{identical},,,,,\n")

    med = sorted(times)[len(times) // 2]
    msg = f"{dataset} N={n} D={d} M={a.M} lib:coresets: median {med:.4f}s over {a.reps} reps"
    if a.ref:
        msg += ", identical=" + identical + ("" if first_diff < 0 else f" (first differing pick {first_diff})")
    print(msg, file=sys.stderr)
    if a.radius and a.ref:
        r_ours = coverage_radius(X, torch.from_numpy(ref).cuda())
        r_lib = coverage_radius(X, sel)
        print(f"{dataset} coverage radius^2 (float32 cdist): ours {r_ours:.6g}, coresets {r_lib:.6g}, "
              f"ratio {r_lib / r_ours:.6f}", file=sys.stderr)


if __name__ == "__main__":
    main()
