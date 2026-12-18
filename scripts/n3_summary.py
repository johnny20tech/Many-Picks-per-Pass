#!/usr/bin/env python3
"""N3 summaries: fused base vs base (RTX 5080, H100) and MAX-DIV vs our CPU pool."""
import csv, glob, os, statistics as st
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
def fused(pattern):
    t = {}
    for f in glob.glob(pattern):
        for r in csv.DictReader(open(f)):
            t.setdefault((r["dataset"], int(r["M"]), r["method"]), []).append(float(r["time_s"]))
    t = {k: st.median(v) for k, v in t.items()}
    for (d, M, m) in sorted(t):
        if m == "base" and (d, M, "base/fused") in t:
            b, f = t[(d, M, m)], t[(d, M, "base/fused")]
            print(f"{d:30s} M={M:6d} base {b:.4f} fused {f:.4f} base/fused {b/f:.3f}")
print("== RTX 5080 fused"); fused(os.path.join(R, "N3/fused/*.csv"))
print("== H100 fused"); fused(os.path.join(R, "N3/h100/fused/*.csv"))
print("== MAX-DIV")
for r in csv.DictReader(open(os.path.join(R, "N3/maxdiv/maxdiv.csv"))):
    md, o1, o8 = float(r["maxdiv_s"]), float(r["ours1_s"]), float(r["ours8_s"])
    print(f"{r['dataset'][:10]:10s} M={r['M']:5s} K={r['K']:5s} maxdiv {md:8.2f}s rounds {r['maxdiv_rounds']:>3s} "
          f"ours {r['ours_rounds']:>3s} | ours1 {o1:7.2f}s ({md/o1:4.1f}x) ours8 {o8:6.3f}s ({md/o8:5.1f}x) | first diff {r['maxdiv_first_diff'] or 'none'}")
