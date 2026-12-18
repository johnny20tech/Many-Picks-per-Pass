"""P3: the worked example of one round (figure 'round_example.pdf' in the paper's Method section).

Ten points sorted by their distance d at the start of the round; pool K = 6, tau = the 7th point. The host greedy
certifies picks while the pool's best current distance beats tau; outside points keep their start-of-round values
(an upper bound: d only decreases). The numbers are made up but consistent: each pool value after a pick is
min(previous value, squared distance to the pick).
Usage: python scripts/example_figure.py [OUT.pdf]     (needs matplotlib)
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "font.family": "sans-serif",
                     "axes.spines.top": False, "axes.spines.right": False})
POOL, TAU, OUT, PICK = "#257de0", "#f47230", "#c2c2c2", "#191919"
K, tau = 6, 5.8
outside = [5.8, 5.1, 4.4, 3.9]            # point 7 is tau
states = [                                # pool values; None = already picked
    ([9.0, 8.4, 7.9, 7.1, 6.6, 6.2], "(a) start of round"),
    ([None, 8.1, 2.0, 6.9, 1.5, 6.0], "(b) pick 1"),
    ([None, None, 2.0, 6.3, 1.5, 3.0], "(c) pick 2"),
    ([None, None, 2.0, None, 1.5, 2.4], r"(d) pick 3; 2.4 < $\tau$: stop"),
]
picked_order = {0: 1, 1: 2, 3: 3}

fig, axes = plt.subplots(2, 2, figsize=(3.33, 2.05), sharex=True, sharey=True)
for s, (ax, (vals, title)) in enumerate(zip(axes.flat, states)):
    for i, v in enumerate(vals):
        if v is None:
            ax.text(i + 1, 0.3, str(picked_order[i]), ha="center", va="bottom", fontsize=8, color=PICK,
                    fontweight="bold")
            continue
        best = max(x for x in vals if x is not None)
        ax.bar(i + 1, v, width=0.75, color=POOL, edgecolor=PICK if (v == best and s < 3) else POOL, linewidth=1.0)
    for j, v in enumerate(outside):
        ax.bar(K + 1 + j, v, width=0.75, color=TAU if j == 0 else OUT)
    ax.axhline(tau, color=TAU, linestyle="--", linewidth=0.9)
    ax.set_title(title, fontsize=8, pad=2)
    ax.set_ylim(0, 10)
    ax.set_xticks(range(1, 11))
    ax.tick_params(length=2, pad=1)
axes[0, 0].text(K + 1, 6.3, r"$\tau$", ha="center", color=TAU, fontsize=8)
axes[0, 0].text(8.5, 7.6, "pool: $K=6$", ha="center", color=POOL, fontsize=8)
for ax in axes[:, 0]:
    ax.set_ylabel("$d$", labelpad=1)
for ax in axes[1, :]:
    ax.set_xlabel("point (by $d$ at start)", labelpad=1)
fig.tight_layout(pad=0.2, h_pad=0.3, w_pad=0.3)
out = sys.argv[1] if len(sys.argv) > 1 else "round_example.pdf"
fig.savefig(out)
print("wrote", out)
