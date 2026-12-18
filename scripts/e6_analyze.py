"""E6: summarize the Nsight Compute CSVs written by scripts/e6_ncu.sh.

For each data set and flush kernel: DRAM bytes read by all flush launches of one M = 4096 run, divided by the size of
X ("DRAM scans"), next to the scans the bandwidth model counts from the batch sizes (1 + sum ceil(b_r / BT) over all
rounds but the last). For base, the same per launch (the model says 1). Rates are averaged over launches weighted by
kernel time.

Usage: python scripts/e6_analyze.py [results/E6] > out.md     (needs pandas)
"""
import glob
import math
import os
import re
import sys

import pandas as pd

UNIT = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12,
        "nsecond": 1e-9, "usecond": 1e-6, "msecond": 1e-3, "ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1, "second": 1, "%": 1, "": 1, "register/thread": 1}
NAME = re.compile(r"(?P<ds>.+?)-(?:base|K(?P<K>\d+)-(?P<fl>smem|gmem)-BT(?P<BT>\d+))-(?P<st>\d{4}-\d{4})\.ncu$")
SHAPE = {"fashion-mnist-784-euclidean": (60000, 784), "nytimes-256-angular": (290000, 256),
         "glove-100-angular": (1183514, 100), "sift-128-euclidean": (1000000, 128),
         "gist-960-euclidean": (1000000, 960)}
COLS = {"t": "gpu__time_duration.sum", "rd": "dram__bytes_op_read.sum", "wr": "dram__bytes_op_write.sum",
        "l2": "lts__t_bytes.sum", "hit": "lts__t_sector_hit_rate.pct",
        "dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "issue": "smsp__issue_active.avg.pct_of_peak_sustained_active",
        "occ": "sm__warps_active.avg.pct_of_peak_sustained_active", "regs": "launch__registers_per_thread"}


def read_ncu(path):
    with open(path) as f:
        lines = [x for x in f if not x.startswith("==")]
    head, units, rows = lines[0], lines[1], lines[2:]
    import csv
    h = next(csv.reader([head]))
    u = next(csv.reader([units]))
    data = list(csv.reader(rows))
    out = {}
    for key, col in COLS.items():
        i = h.index(col)
        scale = UNIT.get(u[i], None)
        if scale is None:
            sys.exit(f"{path}: unknown unit {u[i]!r} for {col}")
        out[key] = [float(r[i].replace(",", "")) * scale for r in data if r and r[i] not in ("", "n/a")]
    return pd.DataFrame(out)


def scans(batch, bt):
    return 1 + sum(math.ceil(b / bt) for b in batch[:-1])


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results", "E6")
    recs = []
    for f in sorted(glob.glob(os.path.join(d, "*.ncu"))):
        m = NAME.match(os.path.basename(f))
        if not m:
            continue
        ds = m["ds"]
        N, D = SHAPE[ds]
        xb = 4.0 * N * D
        k = read_ncu(f)
        w = k.t / k.t.sum()
        rec = dict(dataset=ds.split("-")[0], D=D, kernel="base" if not m["K"] else f"{m['fl']} BT={m['BT']}",
                   launches=len(k), time_ms=1e3 * k.t.sum(),
                   hit=(k.hit * w).sum(), dram_pct=(k.dram_pct * w).sum(), sm_pct=(k.sm_pct * w).sum(),
                   issue=(k.issue * w).sum(), occ=(k.occ * w).sum(), regs=int(k.regs.max()),
                   gbs=k.rd.sum() / k.t.sum() / 1e9)
        if m["K"]:
            bf = glob.glob(os.path.join(d, f"{ds}-M*-K{m['K']}.batch"))
            batch = [int(x) for x in open(bf[0]).read().split()]
            if len(batch) != len(k):
                print(f"warning: {f}: {len(k)} launches, {len(batch)} rounds in {bf[0]}", file=sys.stderr)
            sc = scans(batch, int(m["BT"]))
            rec.update(K=int(m["K"]), model_scans=sc, dram_scans=k.rd.sum() / xb, l2_scans=k.l2.sum() / xb)
        else:
            rec.update(K="", model_scans=1, dram_scans=(k.rd / xb).mean(), l2_scans=(k.l2 / xb).mean())
        rec["dram/model"] = rec["dram_scans"] / rec["model_scans"]
        recs.append(rec)
    t = pd.DataFrame(recs)
    t["_o"] = t.D
    t = t.sort_values(["_o", "kernel"]).drop(columns="_o")
    pd.set_option("display.width", 250)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    t.to_csv(os.path.join(d, "e6_summary.csv"), index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
