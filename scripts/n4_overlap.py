#!/usr/bin/env python3
"""N4: how far a non-exact FPS sequence drifts from the exact one after its first different pick.

For every non-exact sequence (dot, gemm, tf32) in results/N1/{dot,gemm}/seq and results/N3/h100/h100k/seq, pair it
with the exact sequence of the same setting (same file name with the method replaced by "exact") and report:
  first   1-based position of the first different pick (none if identical)
  same_pos  picks equal position by position after the first difference, as a share of the picks after it
  in_set    picks of the non-exact subset that are also in the exact subset, as a share of M
  after_in_set  the same share, counted only over the picks after the first difference
Usage: scripts/n4_overlap.py [--out results/N4/overlap/overlap.csv]
"""
import argparse, csv, glob, os, re

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join(root, "results/N4/overlap/overlap.csv"))
args = ap.parse_args()

def load(p):
    with open(p) as f:
        return [int(x) for x in f.read().split()]

rows = []
for d, gpu in (("results/N1/dot/seq", "RTX 5080"), ("results/N1/gemm/seq", "RTX 5080"),
               ("results/N3/h100/h100k/seq", "H100")):
    for p in sorted(glob.glob(os.path.join(root, d, "*.seq"))):
        name = os.path.basename(p)[:-4]
        m = re.match(r"(.*)-(dot|gemm|tf32)$", name)
        if not m:
            continue
        ex = os.path.join(root, d, m.group(1) + "-exact.seq")
        if not os.path.exists(ex):
            continue
        a, b = load(ex), load(p)
        n = min(len(a), len(b))
        first = next((i for i in range(n) if a[i] != b[i]), None)
        sa = set(a)
        if first is None:
            same_pos = after_in = 1.0
        else:
            tail = range(first, n)
            same_pos = sum(a[i] == b[i] for i in tail) / len(tail)
            after_in = sum(b[i] in sa for i in tail) / len(tail)
        ds = m.group(1).split("-")[0]
        mm = re.search(r"-M(\d+)", m.group(1))
        kk = re.search(r"-K(\d+)", m.group(1))
        rows.append(dict(gpu=gpu, dataset=ds, M=int(mm.group(1)) if mm else n, K=int(kk.group(1)) if kk else "",
                         setting=m.group(1), method=m.group(2), picks=n,
                         first="none" if first is None else first + 1,
                         same_pos=round(same_pos, 4), in_set=round(len(sa & set(b)) / n, 4),
                         after_in_set=round(after_in, 4)))

os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} sequences -> {args.out}")
div = [r for r in rows if r["first"] != "none"]
print(f"{len(div)} differ from the exact sequence")
for M in sorted({r["M"] for r in div}):
    s = [r for r in div if r["M"] == M]
    print(f"M={M}: n={len(s)}  same_pos after first diff {min(r['same_pos'] for r in s):.3f}-{max(r['same_pos'] for r in s):.3f}"
          f"  in_set {min(r['in_set'] for r in s):.3f}-{max(r['in_set'] for r in s):.3f}"
          f"  after_in_set {min(r['after_in_set'] for r in s):.3f}-{max(r['after_in_set'] for r in s):.3f}")
