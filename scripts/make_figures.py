#!/usr/bin/env python3
"""Make the paper's figures and tables from the CSV files in results/ (task C7).

    python scripts/make_figures.py                       # everything, into figures/
    python scripts/make_figures.py --out ../../paper/figures --M 4096 --K 256

Timing sources: E3 (RTX 5080), C10 (H100), E4b (CPU method comparison), E5 (CPU scaling)
and C6 (external libraries). Batch traces come from E1 and tie comparisons from E9.
Within each experiment, the newest timestamped file supplies each setting.

Output (each one is skipped, with a note, when its data is missing):
  summary.csv               median time per setting and speedup over base on the same device
  speedup_<device>.pdf      bars: speedup over base per dataset (E3, E4, E8)
  table_<device>.tex        booktabs table: base time, speedups (E3)
  ablation_<device>.tex     pool speedup per K and flush tile width BT (E7)
  model_<device>.tex/.csv   performance model: predicted vs measured speedup (E10; GPU devices only)
  rounds.tex                rounds, picks per round and coordinate scans per BT, from the batch files (E1)
  ties.tex                  first pick where MAX-DIV differs from sequential FPS; ours identical? (E9, from
                            results/E9/ties-<MMDD-HHMM>.csv written by scripts/e9_ties.py)
  scaling_<dataset>.pdf     CPU strong scaling, P-cores then P+E (E5)
  phases_<device>.pdf       share of pool time per phase (E6)
  batch.pdf                 picks certified per selection round (E1)
Pool methods may be run at several BT values. The speedup figure, the E3 table and the phase and scaling figures
show one BT per setting: --bt, or by default the fastest one.
Figures are sized for the ACM two-column format (3.33 in column), 8 pt text, TrueType fonts embedded.
"""
import argparse
import glob
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# ---------------------------------------------------------------- style
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#8c8c8c"
COL = 3.33  # ACM sigplan column width, inches

# colour follows the entity, never its rank
METHOD = {  # method -> (colour, hatch, label)
    "base": (NEUTRAL, "", "base"),
    "pool": (SLOTS[0], "", "pool"),
    "prune": (SLOTS[1], "////", "prune"),
    "pool+prune": (SLOTS[2], "\\\\\\\\", "pool+prune"),
}
LIB = (SLOTS[3], "....")
PHASES = [("t_flush", "flush", SLOTS[0], ""), ("t_select", "select", SLOTS[1], "////"),
          ("t_pairs", "pool distances", SLOTS[2], "\\\\\\\\"), ("t_greedy", "pool argmax", SLOTS[3], "...."),
          ("other", "other", NEUTRAL, "")]
# known datasets: (prefix, display name), in a fixed order that also fixes their colours
DATASETS = [("fashion-mnist", "Fashion"), ("nytimes", "NYTimes"), ("glove", "GloVe"), ("sift", "SIFT"),
            ("gist", "GIST")]

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,  # TrueType, not Type 3 (ACM's PDF check rejects Type 3)
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 2.5, "ytick.major.width": 0.6,
    "legend.frameon": False, "legend.handlelength": 1.4, "legend.columnspacing": 1.0,
    "lines.linewidth": 1.4, "lines.markersize": 4, "hatch.linewidth": 0.6,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def darker(hex_colour, f=0.55):
    """Same hue, darker step: used for the hatch lines (the print / grayscale channel)."""
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % (int(r * f), int(g * f), int(b * f))


def kkey(k):
    """Sort key for pool sizes: numbers first, then names such as 'auto' (C3's adaptive K)."""
    k = str(k)
    return (0, int(k), "") if k.isdigit() else (1, 0, k)


def ds_order(name):
    for i, (p, _) in enumerate(DATASETS):
        if name.startswith(p):
            return (i, name)
    return (len(DATASETS), name)


def ds_label(name, D=None):
    for p, short in DATASETS:
        if name.startswith(p):
            return short if D is None else f"{short}\n{int(D)}-d"
    return name if D is None else f"{name}\n{int(D)}-d"


def ds_colour(name):
    i = ds_order(name)[0]
    return SLOTS[i] if i < len(DATASETS) else NEUTRAL


def method_style(m):
    if m in METHOD:
        return METHOD[m]
    if m.startswith("lib:"):
        return (LIB[0], LIB[1], m[4:])
    return (NEUTRAL, "", m)


def note(msg):
    print("  - " + msg)


def most_threads(d):
    """CPU rows: keep only the largest thread count per dataset (GPU rows have no thread count)."""
    thr = pd.to_numeric(d.threads, errors="coerce")
    top = thr.groupby(d.dataset).transform("max")
    return d[thr.isna() | (thr == top)]


SETTING = ["dataset", "N", "M", "method", "K", "device", "threads"]  # a setting without its BT
_said = set()  # BT fallback notes already printed


def choose_bt(d, bt):
    """One BT per setting for rows that have a BT (pool methods): bt, where that setting was run with it, else the
    fastest. Rows without a BT (base, prune, libraries) pass through."""
    has = d.BT != ""
    if not has.any():
        return d
    p = d[has]
    fastest = p.loc[p.groupby(SETTING, dropna=False)["time"].idxmin()]
    if bt == "best":
        return pd.concat([d[~has], fastest])
    fixed = p[p.BT == bt]
    keys = set(map(tuple, fixed[SETTING].astype(str).to_numpy()))
    rest = fastest[[tuple(x) not in keys for x in fastest[SETTING].astype(str).to_numpy()]]
    for _, r in rest.iterrows():
        msg = f"no BT={bt} run for {r.dataset} {r.method} K={r.K} {r.device}; using its fastest BT={r.BT}"
        if msg not in _said:
            _said.add(msg)
            note(msg)
    return pd.concat([d[~has], fixed, rest])


def bt_comment(d):
    """A LaTeX comment naming the BT behind each pool cell, when there is more than one BT overall."""
    p = d[d.BT != ""]
    if p.BT.nunique() < 2:
        return ""
    cells = [f"{r.dataset} {r.method} K={r.K}: BT={r.BT}" for _, r in p.sort_values(["dataset", "method"]).iterrows()]
    return "% BT per cell: " + "; ".join(cells) + "\n"


# ---------------------------------------------------------------- data
STAMP = re.compile(r"(\d{4}-\d{4})(?:\.[A-Za-z]+)+$")
KEY = ["dataset", "N", "D", "M", "method", "K", "BT", "device", "threads"]
NUM = ["time_s", "rounds", "identical", "t_select", "t_pairs", "t_greedy", "t_flush", "evals_frac"]


def stamp(path):
    m = STAMP.search(os.path.basename(path))
    return m.group(1) if m else ""


def load(results, experiments):
    files = sorted(f for exp in experiments for f in glob.glob(os.path.join(results, exp, "*.csv"))
                   if not f.endswith("_summary.csv") and not os.path.basename(f).startswith("probe-"))
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
        except Exception as e:  # noqa: BLE001
            print(f"warning: cannot read {f}: {e}", file=sys.stderr)
            continue
        if not set(KEY + ["time_s"]).issubset(df.columns):
            print(f"warning: {f} is not in the shared CSV format, skipped", file=sys.stderr)
            continue
        if os.path.basename(os.path.dirname(f)) == "C6":
            df = df[df.method.str.startswith("lib:")].copy()
        if df.empty:
            continue
        df["_file"], df["_stamp"] = f, stamp(f)
        frames.append(df)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    for c in ("N", "D", "M"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    # newest file wins for each setting
    newest = df.groupby(KEY)["_stamp"].transform("max")
    df = df[df["_stamp"] == newest]
    newest = df.groupby(KEY)["_file"].transform("max")
    return df[df["_file"] == newest]


def summarize(df):
    g = df.groupby(KEY, sort=False)
    s = g.agg(time=("time_s", "median"), reps=("time_s", "size"), rounds=("rounds", "median"),
              identical=("identical", "min"), t_select=("t_select", "median"), t_pairs=("t_pairs", "median"),
              t_greedy=("t_greedy", "median"), t_flush=("t_flush", "median"), evals=("evals_frac", "median"),
              file=("_file", "first")).reset_index()
    on = ["dataset", "N", "M", "device", "threads"]  # N too: weak scaling reuses a name at several sizes
    base = s[s.method == "base"].set_index(on)["time"]
    idx = pd.MultiIndex.from_frame(s[on])
    s["speedup"] = base.reindex(idx).to_numpy() / s["time"].to_numpy()
    return s


# ---------------------------------------------------------------- figures
def bar_value_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom",
                fontsize=8, color=INK)


def fig_speedup(s, device, M, K, bt, out):
    d = choose_bt(most_threads(s[(s.device == device) & (s.M == M)]), bt)
    if d.empty or not (d.method == "base").any():
        return note(f"speedup_{device}: no base runs at M={M}")
    series = [("prune", ""), ("pool", K), ("pool+prune", K)]
    series += [(m, "") for m in sorted(d.method.unique()) if m.startswith("lib:")]
    series = [(m, k) for m, k in series if ((d.method == m) & (d.K == k)).any()]
    if not series:
        return note(f"speedup_{device}: only base runs")
    dsets = sorted(d[d.method == "base"].dataset.unique(), key=ds_order)
    n = len(series)
    w = min(0.8 / n, 0.26)
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    for j, (m, k) in enumerate(series):
        col, hatch, lab = method_style(m)
        lab += f" (K={k})" if k else ""
        ys = []
        for ds in dsets:
            r = d[(d.dataset == ds) & (d.method == m) & (d.K == k)]
            ys.append(r.speedup.iloc[0] if len(r) else np.nan)
        xs = np.arange(len(dsets)) + (j - (n - 1) / 2) * w
        ax.bar(xs, ys, w * 0.92, color=col, label=lab, hatch=hatch, hatchcolor=darker(col), edgecolor="white",
               linewidth=0.6)
        if m == "pool":  # selective direct labels: the method the paper is about
            for x, y in zip(xs, ys):
                if np.isfinite(y):
                    bar_value_label(ax, x, y, f"{y:.1f}×" if y < 100 else f"{y:.0f}×")
    ax.axhline(1, color=INK2, linewidth=0.6, zorder=3)
    D = {ds: d[d.dataset == ds].D.iloc[0] for ds in dsets}
    ax.set_xticks(range(len(dsets)), [ds_label(ds, D[ds]) for ds in dsets])
    ax.set_ylabel("Speedup over base (×)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(n, 3), borderaxespad=0.2)
    path = os.path.join(out, f"speedup_{device}.pdf")
    fig.savefig(path)
    plt.close(fig)
    note(f"{path}: {len(dsets)} datasets, {n} methods, M={M}")


def fig_scaling(s, cpu_p, cpu_pe, M, K, bt, out):
    d = choose_bt(s[(s.M == M) & s.device.isin([cpu_p, cpu_pe])], bt).copy()
    d["thr"] = pd.to_numeric(d.threads, errors="coerce")
    d = d[d.thr.notna()]
    if d.empty:
        return note(f"scaling: no CPU runs on {cpu_p} / {cpu_pe} at M={M}")
    for ds in sorted(d.dataset.unique(), key=ds_order):
        dd = d[d.dataset == ds]
        if dd.thr.nunique() < 2:
            continue
        # weak scaling (E5): N grows with the thread count, so t(1)/t(p) is an efficiency with ideal 1, not a speedup
        weak = dd.N.nunique() > 1
        fig, ax = plt.subplots(figsize=(COL, 2.0))
        top = 1
        for m, k in (("base", ""), ("prune", ""), ("pool", K)):
            r = dd[(dd.method == m) & (dd.K == k)]
            one = r[(r.thr == 1) & (r.device == cpu_p)]
            if one.empty:
                continue
            t1 = one.time.iloc[0]
            col, _, lab = method_style(m)
            lab += f" (K={k})" if k else ""
            p = r[r.device == cpu_p].sort_values("thr")
            pe = r[r.device == cpu_pe].sort_values("thr")
            ax.plot(p.thr, t1 / p.time, "-o", color=col, label=lab, markeredgecolor="white", markeredgewidth=0.6)
            if len(pe):  # P+E: continue the line with hollow markers
                xs = list(p.thr.tail(1)) + list(pe.thr)
                ys = list(t1 / p.time.tail(1)) + list(t1 / pe.time)
                ax.plot(xs, ys, "--", color=col, linewidth=1.0)
                ax.plot(pe.thr, t1 / pe.time, "o", color=col, markerfacecolor="white", markeredgewidth=1.0)
            top = max(top, (t1 / r.time).max())
        pmax = dd[dd.device == cpu_p].thr.max()
        ax.set_xticks(sorted(dd.thr.unique().astype(int)))
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        if weak:
            n1 = int(dd[dd.thr == 1].N.iloc[0])
            ax.plot([1, pmax], [1, 1], ":", color=INK2, linewidth=0.8, label="ideal")
            ax.set_xlabel(f"Threads (P-cores), N = {n1:,} per thread")
            ax.set_ylabel("Efficiency t(1) / t(p)")
            ax.set_ylim(0, max(top, 1) * 1.08)
        else:
            ax.plot([1, pmax], [1, pmax], ":", color=INK2, linewidth=0.8, label="ideal (P-cores)")
            ax.set_xlabel("Threads (filled: P-cores, hollow: P+E-cores)")
            ax.set_ylabel("Speedup over 1 thread (×)")
            ax.set_ylim(0, max(top, pmax) * 1.08)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
        path = os.path.join(out, f"scaling{'_weak' if weak else ''}_{ds_label(ds).lower()}.pdf")
        fig.savefig(path)
        plt.close(fig)
        note(f"{path}: {int(dd.thr.nunique())} thread counts" + (" (weak scaling)" if weak else ""))


def fig_phases(s, device, M, K, bt, out):
    d = choose_bt(most_threads(s[(s.device == device) & (s.M == M) & (s.method == "pool") & (s.K == K)]), bt)
    d = d.dropna(subset=["t_flush"])
    if d.empty:
        return note(f"phases_{device}: no pool runs with phase times (task C2) at M={M}, K={K}")
    d = d.assign(other=(d.time - d[["t_flush", "t_select", "t_pairs", "t_greedy"]].sum(axis=1)).clip(lower=0))
    d = d.sort_values("dataset", key=lambda c: c.map(ds_order))
    fig, ax = plt.subplots(figsize=(COL, 0.35 + 0.28 * len(d)))
    left = np.zeros(len(d))
    for col_name, lab, colour, hatch in PHASES:
        frac = (d[col_name].fillna(0) / d.time).to_numpy()
        ax.barh(range(len(d)), frac, 0.62, left=left, color=colour, label=lab, hatch=hatch,
                hatchcolor=darker(colour), edgecolor="white", linewidth=0.6)
        left += frac
    ax.set_yticks(range(len(d)), [ds_label(x) for x in d.dataset])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"Share of pool time (K={K}, M={M})")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2)
    path = os.path.join(out, f"phases_{device}.pdf")
    fig.savefig(path)
    plt.close(fig)
    note(f"{path}: {len(d)} datasets")


BATCH = re.compile(r"^(?P<ds>.+)-M(?P<M>\d+)-K(?P<K>\d+)(?:-(?P<st>\d{4}-\d{4}))?\.batch$")


def load_batches(results, M):
    """{(dataset, K): picks certified per round} at M, newest file per (dataset, K). Batch sizes do not depend on the
    device (the picks are exact), so files from any device count."""
    found = {}
    for f in glob.glob(os.path.join(results, "E1", "*.batch")):
        m = BATCH.match(os.path.basename(f))
        if not m or int(m["M"]) != M:
            continue
        key, st = (m["ds"], m["K"]), m["st"] or ""
        if key not in found or st > found[key][0]:
            found[key] = (st, f)
    out = {}
    for key, (_, f) in found.items():
        b = np.loadtxt(f, dtype=int, ndmin=1)
        if b.sum() != M - 1:  # every pick but the first is certified in some round
            note(f"WARNING: {f} sums to {b.sum()}, not M - 1 = {M - 1}; skipped")
            continue
        out[key] = b
    return out


def scans(b, bt):
    """Coordinate scans of X by the pool flush: the first pass applies point 0 (one tile); each later pass applies
    the previous round's picks in tiles of bt centers; the last round's picks are never applied."""
    return 1 + int(np.sum(-(-b[:-1] // bt)))


def fig_batch(batches, M, K, out):
    found = {ds: b for (ds, k), b in batches.items() if k == K}
    if not found:
        return note(f"batch: no results/E1/<dataset>-M{M}-K{K}[-MMDD-HHMM].batch files")
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    for ds in sorted(found, key=ds_order):
        b = found[ds]
        ax.plot(np.arange(1, len(b) + 1), b, "-", color=ds_colour(ds), label=f"{ds_label(ds)} ({len(b)} rounds)",
                drawstyle="steps-mid")
    ax.set_xlabel(f"Selection round (K={K}, M={M})")
    ax.set_ylabel("Picks certified")
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    path = os.path.join(out, "batch.pdf")
    fig.savefig(path)
    plt.close(fig)
    note(f"{path}: {len(found)} datasets, M={M}, K={K}")


# ---------------------------------------------------------------- tables
def table(s, device, M, bt, out):
    d = choose_bt(most_threads(s[(s.device == device) & (s.M == M)]), bt)
    base = d[d.method == "base"]
    if base.empty:
        return note(f"table_{device}: no base runs at M={M}")
    cols = [("prune", "")] + [("pool", k) for k in sorted(d[d.method == "pool"].K.unique(), key=kkey)]
    cols += [("pool+prune", k) for k in sorted(d[d.method == "pool+prune"].K.unique(), key=kkey)]
    cols += [(m, "") for m in sorted(d.method.unique()) if m.startswith("lib:")]
    cols = [(m, k) for m, k in cols if ((d.method == m) & (d.K == k)).any()]
    head = ["Dataset", "$N$", "$D$", "base (s)"] + [m.replace("lib:", "") + (f" {k}" if k else "") for m, k in cols]
    lines = [r"\begin{tabular}{l" + "r" * (len(head) - 1) + "}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    bad = []
    for ds in sorted(base.dataset.unique(), key=ds_order):
        b = base[base.dataset == ds].iloc[0]
        row = [ds_label(ds), f"{int(b.N):,}".replace(",", "{,}"), str(int(b.D)), f"{b.time:.3f}"]
        best = max((d[(d.dataset == ds) & (d.method == m) & (d.K == k)].speedup.max() for m, k in cols), default=0)
        for m, k in cols:
            r = d[(d.dataset == ds) & (d.method == m) & (d.K == k)]
            if r.empty:
                row.append("--")
                continue
            r = r.iloc[0]
            cell = f"{r.speedup:.2f}$\\times$"
            if r.speedup == best:
                cell = r"\textbf{" + cell + "}"
            if r.identical == 0:
                bad.append(f"{ds} {m} {k}")
                cell += r"$^\dagger$"
            row.append(cell)
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path = os.path.join(out, f"table_{device}.tex")
    with open(path, "w") as f:
        f.write(f"% generated by scripts/make_figures.py: device {device}, M={M}; speedup over base\n")
        f.write(bt_comment(d))
        f.write("\n".join(lines) + "\n")
    note(f"{path}: {base.dataset.nunique()} datasets, columns {', '.join(m + (' K=' + k if k else '') for m, k in cols)}")
    if bad:
        note("WARNING: pick sequence differs from base in " + "; ".join(bad) + " (marked with a dagger)")


def write_tex(path, comment, align, head, rows):
    """booktabs table; head is a list of complete header lines (with their \\\\), rows lists of cells or raw lines."""
    lines = [r"\begin{tabular}{" + align + "}", r"\toprule"] + head + [r"\midrule"]
    lines += [r if isinstance(r, str) else " & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as f:
        f.write("% generated by scripts/make_figures.py: " + comment + "\n" + "\n".join(lines) + "\n")


def by_dataset_then(keys):
    return sorted(keys, key=lambda k: (ds_order(k[0]), *[int(x) for x in k[1:]]))


def table_rounds(batches, M, bts, out):
    """E1: rounds, picks per round and coordinate scans per BT, from the batch files (device independent)."""
    if not batches:
        return note(f"rounds: no batch files at M={M}")
    rows, recs, last = [], [], None
    for ds, k in by_dataset_then(batches):
        b = batches[(ds, k)]
        sc = [scans(b, bt) for bt in bts]
        if last is not None and ds != last:
            rows.append(r"\addlinespace")
        rows.append([ds_label(ds) if ds != last else "", k, str(len(b)), f"{(M - 1) / len(b):.0f}", str(b.max())]
                    + [str(x) for x in sc])
        recs.append(dict(dataset=ds, M=M, K=k, rounds=len(b), mean_picks=(M - 1) / len(b), max_picks=b.max(),
                         **{f"scans_bt{bt}": x for bt, x in zip(bts, sc)}))
        last = ds
    n = len(bts)
    head = [r" & & & \multicolumn{2}{c}{Picks per round} & \multicolumn{%d}{c}{Scans at $B_T =$}" % n
            + r" \\ \cmidrule(lr){4-5} \cmidrule(lr){6-%d}" % (5 + n),
            " & ".join(["Dataset", "$K$", "Rounds", "mean", "max"] + [str(bt) for bt in bts]) + r" \\"]
    write_tex(os.path.join(out, "rounds.tex"), f"M={M}; scans = passes of the flush over X (E1)",
              "llrrr" + "r" * n, head, rows)
    pd.DataFrame(recs).to_csv(os.path.join(out, "rounds.csv"), index=False, float_format="%.6g")
    note(f"{os.path.join(out, 'rounds.tex')} (+ .csv): {len(recs)} (dataset, K) pairs, M={M}, BT {bts}")


def table_ablation(s, device, M, out):
    """E7: pool speedup over base for every K and BT that was run."""
    d = most_threads(s[(s.device == device) & (s.M == M) & (s.method == "pool")])
    d = d[d.speedup.notna()]
    if d.empty or (d.K.nunique() < 2 and d.BT.nunique() < 2):
        return note(f"ablation_{device}: fewer than two K or BT values for pool at M={M}")
    Ks = sorted(d.K.unique(), key=kkey)
    rows, last = [], None
    for ds in sorted(d.dataset.unique(), key=ds_order):
        dd = d[d.dataset == ds]
        best = dd.speedup.max()
        if last is not None:
            rows.append(r"\addlinespace")
        for i, bt in enumerate(sorted(dd.BT.unique(), key=int)):
            row = [ds_label(ds) if i == 0 else "", bt]
            for k in Ks:
                r = dd[(dd.BT == bt) & (dd.K == k)]
                if r.empty:
                    row.append("--")
                    continue
                r = r.iloc[0]
                cell = f"{r.speedup:.2f}$\\times$"
                cell = r"\textbf{" + cell + "}" if r.speedup == best else cell
                row.append(cell + (r"$^\dagger$" if r.identical == 0 else ""))
            rows.append(row)
        last = ds
    head = [r" & & \multicolumn{%d}{c}{Speedup over base at $K =$} \\ \cmidrule(lr){3-%d}" % (len(Ks), 2 + len(Ks)),
            " & ".join(["Dataset", "$B_T$"] + Ks) + r" \\"]
    path = os.path.join(out, f"ablation_{device}.tex")
    write_tex(path, f"device {device}, M={M}; pool speedup over base per K and BT (E7)", "ll" + "r" * len(Ks),
              head, rows)
    note(f"{path}: {d.dataset.nunique()} datasets, K {', '.join(Ks)}, BT {', '.join(sorted(d.BT.unique(), key=int))}")


def table_model(s, batches, device, M, out):
    """E10: the bandwidth model against measurement, for every pool run that has a batch file.

    One pass of base streams X once; base's flush time per pass is t_pass. The pool flush streams X once per tile of
    BT centers, scans(b, BT) times in all. Model: pool time = scans * t_pass + the pool's measured non-flush time
    (select, pool distances, greedy). Scan ratio = (M - 1) / scans is the model without that overhead (the
    proposal's headline number); flush efficiency = scans * t_pass / measured pool flush time, i.e. the pool flush's
    bandwidth relative to base's."""
    d = most_threads(s[(s.device == device) & (s.M == M)])
    base, pool = d[d.method == "base"], d[(d.method == "pool") & (d.BT != "")]
    if base.empty or pool.empty:
        return note(f"model_{device}: needs base and pool runs at M={M}")
    recs = []
    for _, p in pool.iterrows():
        b = batches.get((p.dataset, p.K))
        bs = base[(base.dataset == p.dataset) & (base.N == p.N)]
        if b is None or bs.empty:
            note(f"model_{device}: skip {p.dataset} K={p.K}: no " + ("batch file" if b is None else "base run"))
            continue
        bs = bs.iloc[0]
        if len(b) != p.rounds:
            note(f"WARNING model_{device}: {p.dataset} K={p.K}: batch file has {len(b)} rounds, CSV {p.rounds:g}")
        if not np.isfinite(bs.t_flush):
            note(f"model_{device}: {p.dataset} base has no phase times; t_pass includes its argmax")
        sc = scans(b, int(p.BT))
        t_pass = (bs.t_flush if np.isfinite(bs.t_flush) else bs.time) / (M - 1)
        other = p.time - p.t_flush
        pred_t = sc * t_pass + other
        recs.append(dict(dataset=p.dataset, N=p.N, D=p.D, M=M, K=p.K, BT=p.BT, rounds=len(b), scans=sc,
                         scan_ratio=(M - 1) / sc, base_s=bs.time, t_pass_s=t_pass, pool_s=p.time, flush_s=p.t_flush,
                         other_s=other, predicted=bs.time / pred_t, measured=p.speedup, fit=pred_t / p.time,
                         flush_eff=sc * t_pass / p.t_flush, identical=p.identical))
    if not recs:
        return note(f"model_{device}: no pool run has a matching batch file at M={M}")
    m = pd.DataFrame(recs)
    m.to_csv(os.path.join(out, f"model_{device}.csv"), index=False, float_format="%.6g")
    # the paper table: per dataset and BT, the fastest K
    t = m.loc[m.groupby(["dataset", "BT"])["measured"].idxmax()]
    t = t.assign(_o=t.dataset.map(ds_order), _b=t.BT.astype(int)).sort_values(["_o", "_b"])
    rows, last = [], None
    for _, r in t.iterrows():
        if last is not None and r.dataset != last:
            rows.append(r"\addlinespace")

        def pct(x):
            return f"{100 * x:.0f}\\%" if np.isfinite(x) else "--"

        def x_(v):
            return f"{v:.1f}" if np.isfinite(v) else "--"
        rows.append([ds_label(r.dataset) if r.dataset != last else "", r.K, r.BT, str(r.scans), x_(r.scan_ratio),
                     x_(r.predicted), x_(r.measured) + (r"$^\dagger$" if r.identical == 0 else ""), pct(r.fit),
                     pct(r.flush_eff)])
        last = r.dataset
    head = [r" & & & & \multicolumn{3}{c}{Speedup over base ($\times$)} & & \\ \cmidrule(lr){5-7}",
            " & ".join(["Dataset", "$K$", "$B_T$", "Scans", "ideal", "model", "measured", "Meas./model",
                        "Flush eff."]) + r" \\"]
    path = os.path.join(out, f"model_{device}.tex")
    write_tex(path, f"device {device}, M={M}; E10. 'ideal' = (M-1)/scans; 'model' adds the measured non-flush time; "
              "Meas./model = model time / measured time; flush eff. = scans*t_pass / pool flush time",
              "llrrrrrrr", head, rows)
    note(f"{path} (+ .csv): {len(t)} rows ({len(m)} pool runs with batch files)")


def table_ties(results, out):
    """E9: per tie-heavy dataset, the first pick where MAX-DIV's batched FPS leaves the sequential order, per K, and
    whether our pool runs (CPU and GPU, every K) reproduce it. Reads the newest E9 ties CSV."""
    files = glob.glob(os.path.join(results, "E9", "ties-*.csv"))
    if not files:
        return note("ties: no results/E9/ties-<MMDD-HHMM>.csv (scripts/e9_ties.py)")
    f = max(files, key=lambda x: (stamp(x), x))
    t = pd.read_csv(f, dtype=str, keep_default_na=False)
    Ks = sorted(t.K.unique(), key=kkey)
    rows, notes = [], []
    for ds in t.dataset.unique():  # file order: grids, integer points, duplicates, fingerprints, control
        d = t[t.dataset == ds]
        r0 = d.iloc[0]
        row = [ds, f"{int(r0.N):,}".replace(",", "{,}"), r0.D, r0.M]
        for k in Ks:
            r = d[d.K == k]
            row.append("--" if r.empty else ("=" if r.iloc[0].maxdiv_first_diff == "" else r.iloc[0].maxdiv_first_diff))
        ours = d[["ours_cpu_identical", "ours_gpu_identical"]].to_numpy().ravel()
        ours = [x for x in ours if x != ""]
        row.append("yes" if ours and all(x == "1" for x in ours) else "\textbf{no}")
        rows.append(row)
        if (d.maxdiv_diff_is_tie == "0").any() or (d.maxdiv_valid_fps == "0").any():
            notes.append(ds)
    gpu = ", ".join(sorted(x for x in t.gpu_device.unique() if x)) or "no GPU"
    head = [r" & & & & \multicolumn{%d}{c}{MAX-DIV, pool $K =$} & \\ \cmidrule(lr){5-%d}" % (len(Ks), 4 + len(Ks)),
            " & ".join(["Data", "$N$", "$D$", "$M$"] + Ks + ["Ours"]) + r" \\"]
    path = os.path.join(out, "ties.tex")
    write_tex(path, f"E9 from {os.path.basename(f)} (max-div {t.maxdiv_version.iloc[0]}, top_k=1; GPU: {gpu}); "
              "cells: first pick (1-based) where MAX-DIV differs from sequential FPS, '=' if identical; "
              "Ours: fps_cpu and fps_gpu pool identical at every K" + (
                  "" if notes else "; every MAX-DIV difference is at a distance tie and its order is still valid FPS"),
              "lrrr" + "r" * len(Ks) + "c", head, rows)
    note(f"{path}: {len(rows)} datasets from {os.path.basename(f)}")
    for ds in notes:
        note(f"WARNING ties: {ds}: a MAX-DIV difference is not at a tie, or its order is not a valid FPS order")


# ---------------------------------------------------------------- main
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=os.path.join(here, "..", "results"))
    ap.add_argument("--out", default=os.path.join(here, "..", "figures"))
    ap.add_argument("--M", type=int, default=4096, help="picks for the speedup, phase and batch figures")
    ap.add_argument("--K", default="256", help="pool size shown in the figures")
    ap.add_argument("--gpu", default="rtx5080", help="GPU device label(s), comma separated")
    ap.add_argument("--cpu", default="i7-14700-P", help="CPU device label for P-core runs")
    ap.add_argument("--cpu-pe", default="i7-14700-PE", help="CPU device label for P+E-core runs")
    ap.add_argument("--scaling-M", type=int, default=1024, help="picks for the scaling figures (E5 runs at M = 1024)")
    ap.add_argument("--bt", default="best",
                    help="flush tile width shown for pool methods outside the E7/E10 tables: a number, or 'best' "
                         "(fastest per setting; also used where the number was not run)")
    ap.add_argument("--bts", default="16,32,64", help="tile widths for the scan columns of rounds.tex")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gpus = [x for x in a.gpu.split(",") if x]
    batches = load_batches(a.results, a.M)

    main_rows = load(a.results, ["E3", "E4b", "C6", "C10"])
    scaling_rows = load(a.results, ["E5"])
    summaries = []
    if main_rows is not None:
        s = summarize(main_rows)
        summaries.append(s)
        for dev in gpus + [a.cpu]:
            fig_speedup(s, dev, a.M, a.K, a.bt, a.out)
            table(s, dev, a.M, a.bt, a.out)
            table_ablation(s, dev, a.M, a.out)
            fig_phases(s, dev, a.M, a.K, a.bt, a.out)
        for dev in gpus:
            table_model(s, batches, dev, a.M, a.out)
    if scaling_rows is not None:
        scaling = summarize(scaling_rows)
        summaries.append(scaling)
        fig_scaling(scaling, a.cpu, a.cpu_pe, a.scaling_M, a.K, a.bt, a.out)
    if not summaries:
        print("no usable rows")
    else:
        s = pd.concat(summaries, ignore_index=True)
        s.sort_values(["device", "dataset", "M", "method", "K", "threads"]).to_csv(
            os.path.join(a.out, "summary.csv"), index=False, float_format="%.6g")
        note(f"{os.path.join(a.out, 'summary.csv')}: {len(s)} settings from {s.file.nunique()} files")
        bad = s[s.identical == 0]
        for _, r in bad.iterrows():
            note(f"WARNING: not identical: {r.dataset} {r.method} K={r.K} {r.device} M={r.M} ({r.file})")
    table_rounds(batches, a.M, [int(x) for x in a.bts.split(",") if x], a.out)
    table_ties(a.results, a.out)
    fig_batch(batches, a.M, a.K, a.out)


if __name__ == "__main__":
    main()
