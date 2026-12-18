#!/usr/bin/env python3
"""E9: an independent re-check of the C11 result (results/E9/ties-<MMDD-HHMM>.csv, from scripts/e9_ties.py).

It uses C11's data (e9_ties.datasets(), seeded) and C11's M and K, and recomputes every column of every C11 row with
code that e9_ties.py does not use; a row counts as reproduced only if every column agrees.

  reference  numpy FPS on the squared-distance matrix |x|^2 + |y|^2 - 2 x.y in float64 (exact: integer data), ties
             to the smaller index by np.argmax. Also checked: it equals the fps_cpu serial sequence that C11 used
             as its reference.
  ours       raw pick sequences of fps_cpu pool (1 thread static, 7 threads dynamic,3) and fps_gpu pool, compared
             here (C11 used fps_cpu's own `identical` column for the CPU); our rounds from fps_gpu --batch-out
             (C11 took them from fps_cpu).
  max-div    C11 pinned max-div's first pick to index 0 with a subclass. Here:
             (a) pin check: a recorder that changes nothing (max-div picks its own random start s) against a run
                 pinned to s, seeds 1-3: same picks and rounds means the pin changes only the start;
             (b) C11's max-div columns recomputed from a run pinned to 0 against the numpy reference;
             (c) the library alone (public API, no subclass), seeds 1-3: is the selected set the set of sequential
                 FPS from any start inside it? (A "no" proves a difference without trusting any subclass.)
  speed      on C11's tie-free set (gauss-16d), all from index 0: our per-round batch sizes at K (fps_gpu) against
             max-div's at K and at K + 1; at the first round where ours and max-div(K + 1) differ, whether
             max-div's extra pick is tau, the (K + 1)-th point when the round starts.

    ~/.venvs/maxdiv/bin/python scripts/e9_verify.py     # a few minutes; writes results/E9/verify-<MMDD-HHMM>.log
"""
import argparse
import csv
import glob
import importlib.metadata
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from e9_ties import datasets, write_bin  # noqa: E402  C11's data, by design

LOG = []


def say(msg=""):
    print(msg, flush=True)
    LOG.append(msg)


# ---------------------------------------------------------------- reference
def sqdist(X):
    X = X.astype(np.float64)
    n2 = (X * X).sum(1)
    Dm = n2[:, None] + n2[None, :] - 2 * (X @ X.T)
    np.fill_diagonal(Dm, 0)
    return Dm


def ref_fps(Dm, M, s=0, members=None):
    """Sequential FPS from s, ties to the smaller index. With `members`, return None once a pick leaves that set."""
    d = Dm[s].copy()
    S = [s]
    while len(S) < M:
        b = int(np.argmax(d))
        if members is not None and b not in members:
            return None
        S.append(b)
        d = np.minimum(d, Dm[b])
    return np.array(S)


def dist_before(Dm, seq, p):
    """Distances to the first p picks of seq."""
    d = Dm[seq[0]].copy()
    for t in range(1, p):
        d = np.minimum(d, Dm[seq[t]])
    return d


def valid_fps(Dm, seq):
    d = Dm[seq[0]].copy()
    for t in range(1, len(seq)):
        if d[seq[t]] != d.max():
            return False
        d = np.minimum(d, Dm[seq[t]])
    return True


def first_diff(a, b):
    i = np.nonzero(np.asarray(a) != np.asarray(b))[0]
    return int(i[0]) if len(i) else None


# ---------------------------------------------------------------- programs
def run(cmd, env=None):
    subprocess.run(cmd, check=True, capture_output=True, env=env)


def maxdiv(X, M, K, seed=42, start=None, record=True):
    """max-div farthest-point init, top_k=1. start=None: max-div chooses the start (seeded). record=False: the
    library's own strategy object, no subclass at all. Returns (selected set, picks in draw order, picks per round)."""
    import max_div as md
    from max_div._core.solver._strategies._initialization._init_farthest_point import InitFarthestPoint

    class Recorder(InitFarthestPoint):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.picks, self.rounds = [], []

        def get_next_samples(self, state, k_remaining):
            if state.n_selected == 0 and start is not None:
                b = np.array([start], np.int32)
            else:
                b = super().get_next_samples(state, k_remaining)
                if state.n_selected > 0:
                    self.rounds.append(len(b))
            self.picks += [int(x) for x in b]
            return b

    p = md.MaxDivProblem.new(X.astype(np.float32), k=M, distance_metric=md.DistanceMetric.l2s_euclidean_squared(),
                             diversity_metric=md.DiversityMetric.min_separation())
    st = Recorder(top_k=1, candidate_pool_size=K) if record else \
        md.InitializationStrategy.farthest_point(top_k=1, candidate_pool_size=K)
    sol = md.MaxDivSolverBuilder(p).set_initialization_strategy(st).with_seed(seed).build().solve(verbosity=0)
    sel = set(int(i) for i in sol.i_selected)
    return (sel, np.array(st.picks), st.rounds) if record else (sel, None, None)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--c11", default=None, help="C11 CSV (default: newest results/E9/ties-*.csv)")
    ap.add_argument("--cpu-bin", default=os.path.join(ROOT, "code", "cpu", "fps_cpu"))
    ap.add_argument("--gpu-bin", default=os.path.join(ROOT, "code", "gpu", "fps_gpu"))
    ap.add_argument("--speed-K", default="8,16,32,64,128,256", help="pool sizes for the speed check on gauss-16d")
    ap.add_argument("--log", default=os.path.join(ROOT, "results", "E9", time.strftime("verify-%m%d-%H%M.log")))
    a = ap.parse_args()
    c11 = a.c11 or max(glob.glob(os.path.join(ROOT, "results", "E9", "ties-*.csv")))
    rows = list(csv.DictReader(open(c11)))
    say(f"e9_verify: re-check of {os.path.relpath(c11, ROOT)} ({len(rows)} rows); max-div "
        f"{importlib.metadata.version('max-div')}, numpy {np.__version__}, {time.strftime('%Y-%m-%d %H:%M')}")
    seeds = [1, 2, 3]
    n_rows = n_ok = 0
    tot = dict(ours=0, ours_ok=0, pin=0, pin_ok=0, lib=0, lib_differs=0, lib_matches=0)
    speed = []
    with tempfile.TemporaryDirectory() as work:
        for name, X, M in datasets():
            mine = [r for r in rows if r["dataset"] == name]
            if not mine:
                continue
            N, D = X.shape
            tied = name != "gauss-16d"
            f = os.path.join(work, name + ".bin")
            write_bin(f, X)
            Dm = sqdist(X)
            ref = ref_fps(Dm, M)
            say(f"\n== {name}: N={N} D={D} M={M}" + ("" if tied else " (C11's no-tie control)"))
            assert all(int(r["N"]) == N and int(r["D"]) == D and int(r["M"]) == M for r in mine), "data differ from C11"
            # the reference C11 used
            so = os.path.join(work, name + ".serial")
            run([a.cpu_bin, "--data", f, "--M", str(M), "--methods", "serial", "--ref", "none", "--reps", "1",
                 "--warmup", "0", "--seq-out", so])
            say(f"fps_cpu serial (C11's reference) == numpy reference: {np.array_equal(np.loadtxt(so, dtype=int), ref)}")
            # max-div one-pick mode from 0 (C11 column maxdiv_onepick_identical)
            _, one, _ = maxdiv(X, M, None, start=0)
            onepick = int(np.array_equal(one, ref))
            # (c) the library alone, and (a) the pin check, at every C11 K and seeds 1-3
            lib = []
            for r in mine:
                k = int(r["K"])
                for seed in seeds:
                    sel, _, _ = maxdiv(X, M, k, seed=seed, record=False)
                    sel_r, seq_r, rnd_r = maxdiv(X, M, k, seed=seed)
                    s = int(seq_r[0])
                    _, seq_p, rnd_p = maxdiv(X, M, k, seed=seed, start=s)
                    pin_ok = sel == sel_r and np.array_equal(seq_r, seq_p) and rnd_r == rnd_p
                    tot["pin"] += 1
                    tot["pin_ok"] += pin_ok
                    starts = [c for c in sorted(sel) if (q := ref_fps(Dm, M, c, sel)) is not None and set(q) == sel]
                    tot["lib"] += 1
                    tot["lib_differs"] += not starts
                    tot["lib_matches"] += bool(starts)
                    lib.append(f"K={k} seed {seed}: start {s}, "
                               + (f"set = FPS from {starts}" if starts else "set != FPS from any start")
                               + ("" if pin_ok else ", PIN CHANGED THE RESULT"))
            say("library alone (c) + pin check (a): " + "; ".join(lib))
            # each C11 row
            for r in mine:
                k = int(r["K"])
                _, seq, rnd = maxdiv(X, M, k, start=0)  # (b)
                p = first_diff(ref, seq)
                tie = ""
                if p is not None:
                    d = dist_before(Dm, ref, p)
                    tie = int(d[ref[p]] == d[seq[p]])
                seqs = {}
                for thr, sched in ((1, "static"), (7, "dynamic,3")):
                    o = os.path.join(work, f"{name}.cpu{k}.{thr}")
                    run([a.cpu_bin, "--data", f, "--M", str(M), "--methods", "pool", "--K", str(k), "--ref", "none",
                         "--reps", "1", "--warmup", "0", "--seq-out", o],
                        dict(os.environ, OMP_NUM_THREADS=str(thr), OMP_SCHEDULE=sched))
                    seqs[f"cpu{thr}"] = np.loadtxt(o, dtype=int)
                go, gb = os.path.join(work, f"{name}.gpu{k}"), os.path.join(work, f"{name}.gpu{k}.batch")
                run([a.gpu_bin, "--data", f, "--M", str(M), "--method", "pool", "--K", str(k), "--reps", "1",
                     "--seq-out", go, "--batch-out", gb])
                seqs["gpu"] = np.loadtxt(go, dtype=int)
                ours_batches = np.loadtxt(gb, dtype=int, ndmin=1).tolist()
                ok_seq = {lab: int(np.array_equal(s_, ref)) for lab, s_ in seqs.items()}
                tot["ours"] += len(ok_seq)
                tot["ours_ok"] += sum(ok_seq.values())
                mine_cols = dict(maxdiv_rounds=str(len(rnd)), maxdiv_first_diff="" if p is None else str(p + 1),
                                 maxdiv_diff_is_tie=str(tie), maxdiv_valid_fps=str(int(valid_fps(Dm, seq))),
                                 maxdiv_onepick_identical=str(onepick), ours_cpu_rounds=str(len(ours_batches)),
                                 ours_cpu_identical=str(min(ok_seq["cpu1"], ok_seq["cpu7"])),
                                 ours_gpu_identical=str(ok_seq["gpu"]))
                bad = {c: (r[c], v) for c, v in mine_cols.items() if r[c] != v}
                n_rows += 1
                n_ok += not bad
                say(f"K={k:3d}: max-div first diff {mine_cols['maxdiv_first_diff'] or '-'} (tie "
                    f"{mine_cols['maxdiv_diff_is_tie'] or '-'}, valid FPS {mine_cols['maxdiv_valid_fps']}, "
                    f"{len(rnd)} rounds) | ours cpu1/cpu7/gpu = {ok_seq['cpu1']}/{ok_seq['cpu7']}/{ok_seq['gpu']} "
                    f"({len(ours_batches)} rounds) | C11 row "
                    + ("reproduced" if not bad else f"NOT reproduced (C11, here): {bad}"))
            # speed, on the no-tie control only
            if not tied:
                for k in [int(x) for x in a.speed_K.split(",") if x]:
                    gb = os.path.join(work, f"{name}.speed{k}")
                    go = gb + ".seq"
                    run([a.gpu_bin, "--data", f, "--M", str(M), "--method", "pool", "--K", str(k), "--reps", "1",
                         "--batch-out", gb, "--seq-out", go])
                    ours = np.loadtxt(gb, dtype=int, ndmin=1).tolist()
                    _, s_k, r_k = maxdiv(X, M, k, start=0)
                    _, s_k1, r_k1 = maxdiv(X, M, k + 1, start=0)
                    same = all(np.array_equal(x, ref) for x in (np.loadtxt(go, dtype=int), s_k, s_k1))
                    res = dict(K=k, same=same, ours=len(ours), md_k=len(r_k), md_k1=len(r_k1), vs_k=None, vs_k1=None,
                               tau=None)
                    for key, other in (("vs_k", r_k), ("vs_k1", r_k1)):
                        for i, (x, y) in enumerate(zip(ours, other)):
                            if x != y:
                                res[key] = (i + 1, x, y)
                                break
                    if res["vs_k1"] and same:
                        i, x, y = res["vs_k1"]
                        P = 1 + sum(ours[:i - 1])  # picks made before round i (the start counts)
                        d = dist_before(Dm, ref, P)
                        order = np.lexsort((np.arange(N), -d))  # larger distance first, then smaller index
                        res["tau"] = int(y == x + 1 and s_k1[P + y - 1] == int(order[k]))
                    speed.append(res)
                    say(f"speed K={k:3d}: same picks {int(same)}; rounds ours(K)={res['ours']} max-div(K)={res['md_k']}"
                        f" max-div(K+1)={res['md_k1']}; first differing round (round, ours, max-div): vs K "
                        f"{res['vs_k']}, vs K+1 {res['vs_k1']}"
                        + ("" if res["tau"] is None else f"; max-div(K+1)'s extra pick is tau: {res['tau']}"))
    say("\n== summary")
    say(f"C11 rows reproduced in every column: {n_ok}/{n_rows}")
    say(f"ours: {tot['ours_ok']}/{tot['ours']} pick sequences equal the numpy reference")
    say(f"pin check: the pinned start changed nothing else in {tot['pin_ok']}/{tot['pin']} runs")
    say(f"library alone: selected set is not sequential FPS from any start in {tot['lib_differs']}/{tot['lib']} runs; "
        f"matches from some start in {tot['lib_matches']}")
    if speed:
        d0 = [s["ours"] - s["md_k"] for s in speed]
        d1 = [s["ours"] - s["md_k1"] for s in speed]
        say(f"speed on gauss-16d, K in {a.speed_K}: rounds ours(K) - max-div(K) = {d0}; ours(K) - max-div(K+1) = {d1};"
            f" same picks in {sum(s['same'] for s in speed)}/{len(speed)}; extra pick of max-div(K+1) is tau in "
            f"{sum(1 for s in speed if s['tau'])}/{sum(1 for s in speed if s['tau'] is not None)}")
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    with open(a.log, "w") as fh:
        fh.write("\n".join(LOG) + "\n")
    print(f"wrote {os.path.relpath(a.log)}")
    sys.exit(0 if n_ok == n_rows and tot["pin_ok"] == tot["pin"] else 1)


if __name__ == "__main__":
    main()
