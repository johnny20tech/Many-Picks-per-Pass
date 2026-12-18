#!/usr/bin/env python3
"""N3/H: MAX-DIV's batched farthest-point initialization vs our pool, on the five real datasets.

MAX-DIV 0.21.8 (InitFarthestPoint, top_k=1, candidate_pool_size=K, start pinned to index 0 as in e9_ties.py) runs
single-threaded (its FPS initialization does not use the parallel batch add). We time it pinned to one P-core
after a warm-up solve on a 5000-point slice (numba compilation), one timed solve per setting; data are already in
memory, row-major, as MAX-DIV expects. Our side: fps_cpu pool on 1 P-core and on the 8 P-cores (median of 3),
same K. Also records rounds, and the first pick where MAX-DIV differs from sequential FPS (our base, via fps_gpu).

    ~/.venvs/maxdiv/bin/python scripts/n3_maxdiv.py        # writes results/N3/maxdiv/maxdiv.csv
"""
import csv, os, subprocess, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from e9_ties import maxdiv_fps, first_diff, read_seq
LOCK = "/tmp/pp/bench.lock"
SETS = ["fashion-mnist-784-euclidean", "nytimes-256-angular", "sift-128-euclidean", "glove-100-angular", "gist-960-euclidean"]
Ms, Ks = [1024, 4096], [256, 1024]
CPU = os.path.join(ROOT, "code/cpu/fps_cpu"); GPU = os.path.join(ROOT, "code/gpu/fps_gpu")
out = os.path.join(ROOT, "results/N3/maxdiv"); os.makedirs(out, exist_ok=True)
import fcntl
def locked():
    fh = open(LOCK, "a"); fcntl.flock(fh, fcntl.LOCK_EX); return fh
os.sched_setaffinity(0, {0})
rows = []
for name in SETS:
    f = os.path.join(ROOT, "data", name + ".bin")
    hd = np.fromfile(f, np.int32, 2); N, D = int(hd[0]), int(hd[1])
    X = np.ascontiguousarray(np.fromfile(f, np.float32, offset=8).reshape(D, N).T)
    with tempfile.TemporaryDirectory() as w:
        for M in Ms:
            ref_p = os.path.join(w, "ref")
            subprocess.run([GPU, "--data", f, "--M", str(M), "--method", "base", "--reps", "1", "--seq-out", ref_p],
                           check=True, capture_output=True)
            ref = read_seq(ref_p)
            for K in Ks:
                lk = locked()
                maxdiv_fps(X[:5000], 64, K)
                t = time.perf_counter(); seq, rounds = maxdiv_fps(X, M, K); tm = time.perf_counter() - t
                lk.close()
                p = first_diff(ref, seq)
                ours = {}
                for tag, cores in (("1", "0"), ("8", "0,2,4,6,8,10,12,14")):
                    c = os.path.join(w, f"c{tag}.csv")
                    if os.path.exists(c): os.remove(c)
                    env = dict(os.environ, OMP_NUM_THREADS=tag)
                    subprocess.run(["flock", LOCK, "taskset", "-c", cores, CPU, "--data", f, "--M", str(M), "--methods",
                                    "pool", "--K", str(K), "--reps", "3", "--warmup", "0", "--csv", c], check=True,
                                   capture_output=True, env=env)
                    rr = [r for r in csv.DictReader(open(c)) if r["method"] == "pool"]
                    ours[tag] = dict(t=float(np.median([float(r["time_s"]) for r in rr])), rounds=rr[-1]["rounds"])
                row = dict(dataset=name, N=N, D=D, M=M, K=K, maxdiv_s=round(tm, 4), maxdiv_rounds=len(rounds),
                           maxdiv_first_diff="" if p is None else p + 1,
                           ours1_s=round(ours["1"]["t"], 4), ours8_s=round(ours["8"]["t"], 4), ours_rounds=ours["8"]["rounds"])
                rows.append(row); print(row, flush=True)
                with open(os.path.join(out, "maxdiv.csv"), "w", newline="") as fh:
                    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
