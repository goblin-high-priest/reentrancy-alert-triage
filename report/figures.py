"""Figures for the IE 498 report, made from the saved results and the prior-sensitivity runs."""

import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = str(ROOT)
OUT = str(ROOT / "report/fig")
ORDER = ["random", "static", "greedy", "thompson", "dqn", "logistic_l2", "xgboost"]
NAMES = {
    "random": "Random",
    "static": "Static",
    "greedy": "Greedy",
    "thompson": "Thompson",
    "dqn": "DQN",
    "logistic_l2": "L2 LR",
    "xgboost": "XGBoost",
}
COLORS = dict(
    zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"])
)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    }
)

traces = pd.concat(
    [
        pd.read_csv(f"{R}/results/repeated100/{f}_trace.csv.gz")
        for f in ["baseline", "supervised", "dqn"]
    ],
    ignore_index=True,
)

# Figure: history patterns, size vs Beta(1,1) posterior mean
hist = pd.read_csv(f"{R}/data/processed/history.csv", dtype=str, keep_default_na=False)
hp = (
    hist.groupby("pattern")
    .true_positive.agg(n="size", pos=lambda x: (x == "1").sum())
    .reset_index()
)
hp["mean"] = (hp.pos + 1) / (hp.n + 2)
fig, ax = plt.subplots(figsize=(6.2, 3.0))
zero, some = hp[hp.pos == 0], hp[hp.pos > 0]
ax.scatter(
    zero.n,
    zero["mean"],
    s=14,
    color="#9c9c9c",
    edgecolor="white",
    linewidth=0.5,
    label="no history positives",
    zorder=2,
)
ax.scatter(
    some.n,
    some["mean"],
    s=26,
    color=COLORS["random"],
    edgecolor="white",
    linewidth=0.6,
    label="at least one history positive",
    zorder=3,
)
n = np.logspace(0, np.log10(7000), 200)
ax.plot(n, 1 / (n + 2), color=INK2, linewidth=1, linestyle="--", zorder=1)
ax.text(1.6e3, 1 / (1.6e3 + 2) * 1.45, "1/(n+2): zero positives", color=INK2, fontsize=7.5)
ax.axhline(38 / 13957, color=INK2, linewidth=0.8, linestyle=":")
ax.text(1.1, 38 / 13957 * 1.25, "history base rate 0.27%", color=INK2, fontsize=7.5)
top = hp[hp.pattern == "1|1|1|N/A|0|1"].iloc[0]
ax.annotate(
    f"{top.pattern}\n(10 of 15 positive)",
    (top.n, top["mean"]),
    xytext=(60, 0.5),
    fontsize=7.5,
    color=INK,
    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6),
)
ax.set(
    xscale="log",
    yscale="log",
    xlabel="History contracts in the pattern (n, log scale)",
    ylabel="Initial estimate (S+1)/(n+2)",
)
ax.legend(loc="lower left", fontsize=7.5)
fig.savefig(f"{OUT}/patterns.pdf")
plt.close(fig)

# Figure: mean cumulative findings over 100 seeds (budget-100 runs)
b100 = traces[traces.budget == 100]
curve = (
    b100.groupby(["strategy", "step"])
    .cumulative_findings.agg(
        mean="mean", lo=lambda x: x.quantile(0.05), hi=lambda x: x.quantile(0.95)
    )
    .reset_index()
)
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
panels = [["random", "static", "greedy", "thompson"], ["static", "dqn", "logistic_l2", "xgboost"]]
titles = ["Bayesian pattern strategies and random", "Learned rankers (static for reference)"]

for ax, group, title in zip(axes, panels, titles):
    for s in group:
        c = curve[curve.strategy == s]
        ref = s == "static" and group is panels[1]
        ax.fill_between(c.step, c.lo, c.hi, color=COLORS[s], alpha=0.12, linewidth=0)
        ax.plot(
            c.step,
            c["mean"],
            color=COLORS[s],
            linewidth=1.6,
            linestyle="--" if ref else "-",
            label=NAMES[s] + (" (ref.)" if ref else ""),
        )

    for b in (25, 50):
        ax.axvline(b, color=INK2, linewidth=0.6, linestyle=":")

    ax.set(title=title, xlabel="Reviews completed", xlim=(0, 100), ylim=(0, 8))
    ax.title.set_fontsize(8.5)
    ax.legend(loc="lower right", fontsize=7.2)

axes[0].set_ylabel("Author-labeled positives found")
fig.savefig(f"{OUT}/curves.pdf")
plt.close(fig)

# Figure: mean and 5-95% range at each budget
summary = pd.read_csv(f"{R}/results/repeated100/summary.csv")
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.6), sharey=True)

for ax, b in zip(axes, (25, 50, 100)):
    sub = summary[summary.budget == b].set_index("strategy").loc[ORDER]
    y = np.arange(len(ORDER))[::-1]

    for yi, s in zip(y, ORDER):
        r = sub.loc[s]
        ax.plot([r.p05, r.p95], [yi, yi], color=COLORS[s], linewidth=2, solid_capstyle="round")
        ax.scatter(
            [r["mean"]], [yi], s=34, color=COLORS[s], edgecolor="white", linewidth=0.8, zorder=3
        )
        ax.text(r["mean"], yi + 0.32, f"{r['mean']:.2f}", ha="center", fontsize=6.8, color=INK)

    ax.set(
        title=f"Budget {b}",
        xlim=(-0.3, 8),
        yticks=y,
        yticklabels=[NAMES[s] for s in ORDER],
        xlabel="Positives found",
    )
    ax.title.set_fontsize(8.5)

fig.savefig(f"{OUT}/budgets.pdf")
plt.close(fig)

# Figure: near-clone decomposition
lab = pd.read_csv(f"{R}/data/processed/evaluation_labels.csv", dtype=str)
near = {
    a
    for a in lab[lab.true_positive == "1"].address
    if a[:12] in ("0x85179ac15a", "0x941d225236", "0x96edbe8685")
}
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5), sharey=True)
dec = {}

for ax, b in zip(axes, (25, 50, 100)):
    sub = traces[(traces.budget == b) & (traces.label == 1)]
    runs = (
        traces[traces.budget == b].groupby(["strategy", "seed"]).size().groupby("strategy").size()
    )
    nc = sub[sub.address.isin(near)].groupby("strategy").size() / runs
    ot = sub[~sub.address.isin(near)].groupby("strategy").size() / runs
    nc, ot = nc.reindex(ORDER).fillna(0), ot.reindex(ORDER).fillna(0)
    dec[b] = pd.DataFrame({"near_clone": nc, "other": ot})
    y = np.arange(len(ORDER))[::-1]
    ax.barh(y, ot.values, height=0.62, color="#1757ac", label="other positives")
    ax.barh(
        y,
        nc.values,
        left=ot.values + 0.04,
        height=0.62,
        color="#9dc8f7",
        label="near-clone positives",
    )

    for yi, s in zip(y, ORDER):
        ax.text(
            ot[s] + nc[s] + 0.15,
            yi,
            f"{ot[s]:.2f} + {nc[s]:.2f}",
            va="center",
            fontsize=6.6,
            color=INK,
        )

    ax.set(
        title=f"Budget {b}",
        xlim=(0, 9.5),
        yticks=y,
        yticklabels=[NAMES[s] for s in ORDER],
        xlabel="Mean positives found",
    )
    ax.title.set_fontsize(8.5)
    ax.grid(axis="y", visible=False)

axes[0].legend(loc="lower center", bbox_to_anchor=(1.7, -0.45), ncol=2, fontsize=7.5)
fig.savefig(f"{OUT}/nearclone.pdf")
plt.close(fig)

# Figure: DQN training and validation
tl = pd.read_csv(f"{R}/results/dqn/training_log.csv")
vl = pd.read_csv(f"{R}/results/dqn/validation_log.csv")
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))

for b, color in zip((25, 50, 100), ["#84b9f3", "#257de0", "#0f4a96"]):
    t = tl[tl.budget == b]
    axes[0].scatter(t.episode, t.findings, s=10, color=color, label=f"budget {b}", zorder=2)

axes[0].plot(
    tl.episode,
    tl.epsilon * tl.findings.max(),
    color=INK2,
    linewidth=1,
    linestyle="--",
    label="epsilon (scaled)",
)
axes[0].set(
    title="Training episodes (inner training set)",
    xlabel="Episode",
    ylabel="Positives found in episode",
)
axes[0].legend(fontsize=7, loc="upper left")
v = vl.groupby(["episode", "budget"]).findings.mean().unstack()

for b, color in zip((25, 50, 100), ["#84b9f3", "#257de0", "#0f4a96"]):
    axes[1].plot(
        v.index, v[b], marker="o", markersize=4, color=color, linewidth=1.4, label=f"budget {b}"
    )

axes[1].text(
    120,
    1.35,
    "all three budgets overlap:\nexactly 1.0 at every checkpoint",
    ha="center",
    fontsize=7.5,
    color=INK,
)
axes[1].set(
    title="Checkpoint validation (2 positives)",
    xlabel="Episode",
    ylabel="Mean validation findings",
    ylim=(0, 2.2),
    xticks=list(v.index),
)
axes[1].legend(fontsize=7, loc="lower right")

for ax in axes:
    ax.title.set_fontsize(8.5)

fig.savefig(f"{OUT}/dqn_training.pdf")
plt.close(fig)

# Figure: prior sensitivity
ps = pd.read_csv(ROOT / "report/prior_sensitivity_runs.csv")
PRIORS = [
    ("beta_1_1", "Beta(1,1) (main)", "#0f4a96", "-", "o"),
    ("jeffreys_0.5_0.5", "Beta(0.5,0.5)", "#6aabf1", "-", "s"),
    ("base_rate_n2", "base rate, strength 2", "#9c9c9c", "--", "^"),
    ("base_rate_n20", "base rate, strength 20", "#4d4d4d", "--", "D"),
]
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5), sharey=True)

for ax, s in zip(axes, ["static", "greedy", "thompson"]):
    for key, label, color, ls, mk in PRIORS:
        m = ps[(ps.strategy == s) & (ps.prior == key)].groupby("budget").found.mean()
        ax.plot(
            m.index,
            m.values,
            color=color,
            linestyle=ls,
            marker=mk,
            markersize=4.5,
            linewidth=1.5,
            label=label,
        )

    ax.set(title=NAMES[s], xticks=[25, 50, 100], xlabel="Review budget", ylim=(0, 7))
    ax.title.set_fontsize(8.5)

axes[0].set_ylabel("Mean positives found")
axes[0].legend(loc="lower center", bbox_to_anchor=(1.65, -0.5), ncol=4, fontsize=7.2)
fig.savefig(f"{OUT}/prior.pdf")
plt.close(fig)
print("figures done")
