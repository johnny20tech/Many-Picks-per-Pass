#!/usr/bin/env python3
"""E9 / task C11: does batched FPS reproduce sequential FPS when distances tie?

Runs, on tie-heavy data, (a) the MAX-DIV library's batched farthest-point initialization (`top_k=1`,
`candidate_pool_size=K`), (b) our pool method in fps_cpu and fps_gpu, and compares every pick sequence with the
sequential reference (fps_cpu --methods serial: larger distance first, then smaller index). All runs start at
index 0 (MAX-DIV normally starts at a random item; a subclass pins it to 0 and records its picks in draw order).

    python3 -m venv ~/.venvs/maxdiv && ~/.venvs/maxdiv/bin/pip install max-div==0.21.8   # once
    ~/.venvs/maxdiv/bin/python scripts/e9_ties.py                  # writes results/E9/ties-<MMDD-HHMM>.csv
    ~/.venvs/maxdiv/bin/python scripts/e9_ties.py --gpu-bin none   # CPU only

The data use small integer coordinates (binary fingerprints included), so every squared distance is an exact
integer in float32 whatever the summation order: a difference can only come from how ties are broken, not from
rounding. One Gaussian set (no ties, but rounding can differ) is the control.

Output: one row per (dataset, K). max-div's columns: first differing pick (1-based; pick 1 is index 0; empty when
identical), whether the two picks there tie in distance, and whether its whole sequence is still a valid FPS order
(each pick attains the largest distance to the picks before it, under some tie-break). Our columns: identical to
the reference (1/0) for fps_cpu pool and fps_gpu pool.
"""
import argparse
import csv
import importlib.metadata
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


# ---------------------------------------------------------------- data (seeded)
def datasets():
    rng = np.random.default_rng(20261203)
    grid = np.array([(i, j) for i in range(20) for j in range(20)], np.float32)
    yield "grid-20x20", grid, 150
    yield "grid-20x20-shuffled", grid[rng.permutation(len(grid))], 150
    cube = np.array(np.meshgrid(*[np.arange(6)] * 3, indexing="ij")).reshape(3, -1).T.astype(np.float32)
    yield "int-0to5-3d", cube[rng.permutation(len(cube))], 100
    pts = np.unique(rng.integers(0, 4, (4000, 8)), axis=0)
    yield "int-0to3-8d", pts[rng.permutation(len(pts))[:2000]].astype(np.float32), 300
    base = rng.integers(0, 10, (200, 16))
    yield "dup-200x10", np.repeat(base, 10, axis=0)[rng.permutation(2000)].astype(np.float32), 150
    yield "fp-256", (rng.random((5000, 256)) < 0.1).astype(np.float32), 500
    proto = rng.random((50, 1024)) < 0.05
    members = proto[rng.integers(0, 50, 10000)] ^ (rng.random((10000, 1024)) < 0.02)
    yield "fp-1024-clustered", members.astype(np.float32), 1000
    yield "gauss-16d", rng.standard_normal((2000, 16)).astype(np.float32), 300


def write_bin(path, X):
    with open(path, "wb") as f:
        np.array([X.shape[0], X.shape[1]], np.int32).tofile(f)
        np.ascontiguousarray(X.T, np.float32).tofile(f)  # column-major, as code/convert_hdf5.py writes


def read_seq(path):
    return np.loadtxt(path, dtype=np.int64, ndmin=1)


# ---------------------------------------------------------------- max-div
def maxdiv_fps(X, M, K):
    """max-div's farthest-point initialization from index 0; returns (picks in draw order, picks per round)."""
    import max_div as md
    from max_div._core.solver._strategies._initialization._init_farthest_point import InitFarthestPoint

    class Start0(InitFarthestPoint):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.picks, self.rounds = [], []

        def get_next_samples(self, state, k_remaining):
            if state.n_selected == 0:
                b = np.array([0], np.int32)
            else:
                b = super().get_next_samples(state, k_remaining)
                self.rounds.append(len(b))
            self.picks += [int(x) for x in b]
            return b

    problem = md.MaxDivProblem.new(X, k=M, distance_metric=md.DistanceMetric.l2s_euclidean_squared(),
                                   diversity_metric=md.DiversityMetric.min_separation())
    st = Start0(top_k=1, candidate_pool_size=K)
    sol = md.MaxDivSolverBuilder(problem).set_initialization_strategy(st).build().solve(verbosity=0)  # no progress bar
    assert sorted(st.picks) == sorted(int(i) for i in sol.i_selected), "recorded picks differ from the solution"
    return np.array(st.picks), st.rounds


# ---------------------------------------------------------------- checks against the reference
def min_dists(X, seq):
    """d before each pick, in float64 (exact for integer data): yields (t, d) for t = 1..len(seq)-1."""
    X = X.astype(np.float64)
    d = np.full(len(X), np.inf)
    for t in range(1, len(seq)):
        d = np.minimum(d, ((X - X[seq[t - 1]]) ** 2).sum(1))
        yield t, d


def first_diff(ref, seq):
    i = np.nonzero(ref != seq)[0]
    return int(i[0]) if len(i) else None


def valid_fps(X, seq):
    """Every pick attains the largest distance to the picks before it."""
    return all(d[seq[t]] == d.max() for t, d in min_dists(X, seq))


def tie_at(X, ref, seq, p):
    for t, d in min_dists(X, ref):
        if t == p:
            return d[ref[p]] == d[seq[p]]
    return False


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpu-bin", default=os.path.join(ROOT, "code", "cpu", "fps_cpu"))
    ap.add_argument("--gpu-bin", default=os.path.join(ROOT, "code", "gpu", "fps_gpu"), help="'none' to skip")
    ap.add_argument("--gpu-device", default="", help="label of the GPU in the CSV (default: from nvidia-smi)")
    ap.add_argument("--K", default="16,64,256", help="pool sizes (MAX-DIV candidate_pool_size and our K)")
    ap.add_argument("--out", default=None, help="CSV path (default results/E9/ties-<MMDD-HHMM>.csv)")
    a = ap.parse_args()
    Ks = [int(k) for k in a.K.split(",") if k]
    out = a.out or os.path.join(ROOT, "results", "E9", time.strftime("ties-%m%d-%H%M.csv"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    gpu = None if a.gpu_bin == "none" else a.gpu_bin
    if gpu and not os.access(gpu, os.X_OK):
        sys.exit(f"{gpu} not found: build it (code/gpu/Makefile) or pass --gpu-bin none")
    gpu_dev = a.gpu_device
    if gpu and not gpu_dev:
        try:
            gpu_dev = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                                     text=True).stdout.strip().splitlines()[0]
        except (OSError, IndexError):
            gpu_dev = "gpu"
    version = importlib.metadata.version("max-div")
    cols = ["dataset", "N", "D", "M", "K", "maxdiv_version", "maxdiv_rounds", "maxdiv_first_diff", "maxdiv_diff_is_tie",
            "maxdiv_valid_fps", "maxdiv_onepick_identical", "ours_cpu_rounds", "ours_cpu_identical",
            "ours_gpu_identical", "gpu_device"]
    rows = []
    with tempfile.TemporaryDirectory() as work:
        for name, X, M in datasets():
            N, D = X.shape
            f = os.path.join(work, name + ".bin")
            write_bin(f, X)
            ks = [k for k in Ks if k < N]
            # reference (serial) and our CPU pool at every K in one call
            ref_path, cpu_csv = os.path.join(work, name + ".ref"), os.path.join(work, name + ".csv")
            subprocess.run([a.cpu_bin, "--data", f, "--M", str(M), "--methods", "pool", "--K",
                            ",".join(map(str, ks)), "--ref", "serial", "--reps", "1", "--warmup", "0", "--seq-out",
                            ref_path, "--dataset", name, "--csv", cpu_csv], check=True, capture_output=True)
            ref = read_seq(ref_path)
            cpu = {r["K"]: r for r in csv.DictReader(open(cpu_csv)) if r["method"] == "pool"}
            if name != "gauss-16d":  # integer data: fps_cpu's float32 serial must equal the exact float64 order
                assert valid_fps(X, ref), f"{name}: fps_cpu serial is not an FPS order in exact arithmetic"
            one, _ = maxdiv_fps(X, M, None)
            onepick = int(np.array_equal(one, ref))
            for k in ks:
                seq, rounds = maxdiv_fps(X, M, k)
                p = first_diff(ref, seq)
                g = ""
                if gpu:
                    gp = os.path.join(work, f"{name}.gpu{k}")
                    subprocess.run([gpu, "--data", f, "--M", str(M), "--method", "pool", "--K", str(k), "--reps",
                                    "1", "--seq-out", gp], check=True, capture_output=True)
                    g = int(np.array_equal(read_seq(gp), ref))
                rows.append(dict(dataset=name, N=N, D=D, M=M, K=k, maxdiv_version=version, maxdiv_rounds=len(rounds),
                                 maxdiv_first_diff="" if p is None else p + 1,
                                 maxdiv_diff_is_tie="" if p is None else int(tie_at(X, ref, seq, p)),
                                 maxdiv_valid_fps=int(valid_fps(X, seq)), maxdiv_onepick_identical=onepick,
                                 ours_cpu_rounds=cpu[str(k)]["rounds"], ours_cpu_identical=cpu[str(k)]["identical"],
                                 ours_gpu_identical=g, gpu_device=gpu_dev if gpu else ""))
                r = rows[-1]
                print(f"{name:20s} N={N:5d} D={D:4d} M={M:4d} K={k:3d}  max-div: "
                      + ("identical" if p is None else f"first diff at pick {p + 1} (tie={r['maxdiv_diff_is_tie']}, "
                                                       f"valid FPS={r['maxdiv_valid_fps']})")
                      + f", {len(rounds)} rounds | ours: cpu={r['ours_cpu_identical']} gpu={g} "
                        f"({r['ours_cpu_rounds']} rounds) | max-div one-pick identical={onepick}", flush=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {os.path.relpath(out)}: {len(rows)} rows")


if __name__ == "__main__":
    main()
