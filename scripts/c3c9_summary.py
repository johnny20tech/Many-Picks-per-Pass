"""C3 and C9 summaries from results/C3/*.csv and results/C9/*.csv (medians over repetitions).

  C3: per (data set, M, BT): pool time with --K auto, the best tested fixed K and its time, auto / best;
      the acceptance test is auto / best <= 1.10 everywhere. Also auto against the best tested fixed (K, BT) overall.
  C9: per (data set, M): speedup over base of prune and pool+prune, with and without --reorder, and evals_frac.
Writes results/C3/c3_summary.csv and results/C9/c9_summary.csv and prints both.
Usage: python scripts/c3c9_summary.py     (needs pandas)
"""
import glob
import re
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
pd.set_option("display.width", 200)


def load(sub):
    files = glob.glob(os.path.join(RES, sub, "*.csv"))
    files = [f for f in files if not f.endswith("_summary.csv")]
    if not files:
        return None
    frames = []
    for f in files:
        df = pd.read_csv(f, dtype={"K": str})
        m = re.search(r"(\d{4}-\d{4})\.csv$", f)
        df["_stamp"] = m.group(1) if m else ""
        frames.append(df)
    d = pd.concat(frames, ignore_index=True)
    d["K"] = d.K.fillna("")
    d["BT"] = d.BT.fillna(0).astype(int)
    # newest file per setting wins (C9 was re-timed after the 12/03 pruning fix)
    d = d[d["_stamp"] == d.groupby(["dataset", "M", "method", "K", "BT"])["_stamp"].transform("max")]
    return d.groupby(["dataset", "D", "M", "method", "K", "BT"]).agg(
        time=("time_s", "median"), rounds=("rounds", "median"), identical=("identical", "min"),
        evals=("evals_frac", "median")).reset_index()


def c3():
    s = load("C3")
    if s is None:
        return
    pool = s[s.method == "pool"]
    rows = []
    for (ds, m), g in pool.groupby(["dataset", "M"]):
        fixed_all = g[g.K != "auto"]
        best_all = fixed_all.loc[fixed_all.time.idxmin()]
        for bt, h in g.groupby("BT"):
            a = h[h.K == "auto"].iloc[0]
            f = h[h.K != "auto"]
            b = f.loc[f.time.idxmin()]
            k256 = f[f.K == "256"].time.iloc[0]
            rows.append(dict(dataset=ds, M=m, BT=bt, auto_s=a.time, auto_rounds=int(a.rounds),
                             identical=a.identical, best_K=b.K, best_s=b.time,
                             auto_vs_best=a.time / b.time, k256_vs_best=k256 / b.time,
                             auto_vs_best_any_BT=a.time / best_all.time))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "C3", "c3_summary.csv"), index=False, float_format="%.4f")
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nauto / best tested fixed K (same BT): {t.auto_vs_best.min():.3f} - {t.auto_vs_best.max():.3f}; "
          f"K=256 / best: {t.k256_vs_best.min():.3f} - {t.k256_vs_best.max():.3f}; "
          f"all identical: {bool((t.identical == 1).all())}; pass (<= 1.10): {bool((t.auto_vs_best <= 1.10).all())}")


def c9():
    s = load("C9")
    if s is None:
        return
    rows = []
    for (ds, m), g in s.groupby(["dataset", "M"]):
        t = g.set_index("method")
        base = t.loc["base"].time
        row = dict(dataset=ds, M=m, base_s=base)
        for meth in ["prune", "prune/reorder", "pool+prune", "pool+prune/reorder"]:
            if meth in t.index:
                row[meth] = base / t.loc[meth].time
        row["reorder_gain_prune"] = t.loc["prune"].time / t.loc["prune/reorder"].time
        if "pool+prune/reorder" in t.index:
            row["reorder_gain_poolprune"] = t.loc["pool+prune"].time / t.loc["pool+prune/reorder"].time
            row["evals_poolprune"] = t.loc["pool+prune/reorder"].evals
        row["evals_prune"] = t.loc["prune/reorder"].evals
        row["identical"] = min(t.loc[[x for x in t.index if x.endswith("/reorder")]].identical)
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(RES, "C9", "c9_summary.csv"), index=False, float_format="%.4f")
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    c3()
    print()
    c9()
