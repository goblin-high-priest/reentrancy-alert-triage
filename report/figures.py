"""Figures for the IE 498 report.

Made from the saved results and the prior-sensitivity runs; written to
report/fig/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_DIR / "report/fig"
ORDER = [
    "random",
    "static",
    "greedy",
    "thompson",
    "dqn",
    "logistic_l2",
    "xgboost",
]
NAMES = {
    "random": "Random",
    "static": "Static",
    "greedy": "Greedy",
    "thompson": "Thompson",
    "dqn": "DQN",
    "logistic_l2": "L2 LR",
    "xgboost": "XGBoost",
}
COLORS = {
    "random": "#257de0",
    "static": "#f47230",
    "greedy": "#00b894",
    "thompson": "#f2a600",
    "dqn": "#ee7fac",
    "logistic_l2": "#008a17",
    "xgboost": "#6a4ce2",
}
BUDGET_COLORS = ["#84b9f3", "#257de0", "#0f4a96"]
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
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
})
FIG_DIR.mkdir(parents=True, exist_ok=True)

repeated_dir = PROJECT_DIR / "results/repeated100"
traces = pd.concat(
    [
        pd.read_csv(repeated_dir / f"{family}_trace.csv.gz")
        for family in ["baseline", "supervised", "dqn"]
    ],
    ignore_index=True,
)

# Figure: history patterns, size vs Beta(1,1) posterior mean
history = pd.read_csv(
    PROJECT_DIR / "data/processed/history.csv",
    dtype=str,
    keep_default_na=False,
)
patterns = (
    history.groupby("pattern")
    .true_positive.agg(n="size", pos=lambda x: (x == "1").sum())
    .reset_index()
)
patterns["mean"] = (patterns.pos + 1) / (patterns.n + 2)
zero = patterns[patterns.pos == 0]
some = patterns[patterns.pos > 0]

fig, ax = plt.subplots(figsize=(6.2, 3.0))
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
ax.text(
    1.6e3,
    1 / (1.6e3 + 2) * 1.45,
    "1/(n+2): zero positives",
    color=INK2,
    fontsize=7.5,
)

base_rate = 38 / 13957
ax.axhline(base_rate, color=INK2, linewidth=0.8, linestyle=":")
ax.text(
    1.1,
    base_rate * 1.25,
    "history base rate 0.27%",
    color=INK2,
    fontsize=7.5,
)

top = patterns[patterns.pattern == "1|1|1|N/A|0|1"].iloc[0]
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
fig.savefig(FIG_DIR / "patterns.pdf")
plt.close(fig)

# Figure: mean cumulative findings over 100 seeds (budget-100 runs)
budget100 = traces[traces.budget == 100]
curve = (
    budget100.groupby(["strategy", "step"])
    .cumulative_findings.agg(
        mean="mean",
        lo=lambda x: x.quantile(0.05),
        hi=lambda x: x.quantile(0.95),
    )
    .reset_index()
)
panels = [
    ["random", "static", "greedy", "thompson"],
    ["static", "dqn", "logistic_l2", "xgboost"],
]
titles = [
    "Bayesian pattern strategies and random",
    "Learned rankers (static for reference)",
]

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)

for ax, group, title in zip(axes, panels, titles):
    for name in group:
        part = curve[curve.strategy == name]
        reference = name == "static" and group is panels[1]
        label = NAMES[name] + (" (ref.)" if reference else "")

        ax.fill_between(
            part.step,
            part.lo,
            part.hi,
            color=COLORS[name],
            alpha=0.12,
            linewidth=0,
        )
        ax.plot(
            part.step,
            part["mean"],
            color=COLORS[name],
            linewidth=1.6,
            linestyle="--" if reference else "-",
            label=label,
        )

    for budget in (25, 50):
        ax.axvline(budget, color=INK2, linewidth=0.6, linestyle=":")

    ax.set(title=title, xlabel="Reviews completed", xlim=(0, 100), ylim=(0, 8))
    ax.title.set_fontsize(8.5)
    ax.legend(loc="lower right", fontsize=7.2)

axes[0].set_ylabel("Author-labeled positives found")
fig.savefig(FIG_DIR / "curves.pdf")
plt.close(fig)

# Figure: mean and 5-95% range at each budget
summary = pd.read_csv(repeated_dir / "summary.csv")
y = np.arange(len(ORDER))[::-1]

fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.6), sharey=True)

for ax, budget in zip(axes, (25, 50, 100)):
    part = summary[summary.budget == budget].set_index("strategy").loc[ORDER]

    for yi, name in zip(y, ORDER):
        row = part.loc[name]
        ax.plot(
            [row.p05, row.p95],
            [yi, yi],
            color=COLORS[name],
            linewidth=2,
            solid_capstyle="round",
        )
        ax.scatter(
            [row["mean"]],
            [yi],
            s=34,
            color=COLORS[name],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.text(
            row["mean"],
            yi + 0.32,
            f"{row['mean']:.2f}",
            ha="center",
            fontsize=6.8,
            color=INK,
        )

    ax.set(
        title=f"Budget {budget}",
        xlim=(-0.3, 8),
        yticks=y,
        yticklabels=[NAMES[name] for name in ORDER],
        xlabel="Positives found",
    )
    ax.title.set_fontsize(8.5)

fig.savefig(FIG_DIR / "budgets.pdf")
plt.close(fig)

# Figure: near-clone decomposition
labels = pd.read_csv(
    PROJECT_DIR / "data/processed/evaluation_labels.csv", dtype=str
)
near_prefixes = ("0x85179ac15a", "0x941d225236", "0x96edbe8685")
near = set()

for address in labels[labels.true_positive == "1"].address:
    if address[:12] in near_prefixes:
        near.add(address)

decomposition = {}

fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5), sharey=True)

for ax, budget in zip(axes, (25, 50, 100)):
    found = traces[(traces.budget == budget) & (traces.label == 1)]
    runs = (
        traces[traces.budget == budget]
        .groupby(["strategy", "seed"])
        .size()
        .groupby("strategy")
        .size()
    )

    # Mean positives per run, split into near-clones and the rest
    is_near = found.address.isin(near)
    near_mean = found[is_near].groupby("strategy").size() / runs
    other_mean = found[~is_near].groupby("strategy").size() / runs
    near_mean = near_mean.reindex(ORDER).fillna(0)
    other_mean = other_mean.reindex(ORDER).fillna(0)
    decomposition[budget] = pd.DataFrame({
        "near_clone": near_mean,
        "other": other_mean,
    })

    ax.barh(
        y,
        other_mean.values,
        height=0.62,
        color="#1757ac",
        label="other positives",
    )
    ax.barh(
        y,
        near_mean.values,
        left=other_mean.values + 0.04,
        height=0.62,
        color="#9dc8f7",
        label="near-clone positives",
    )

    for yi, name in zip(y, ORDER):
        ax.text(
            other_mean[name] + near_mean[name] + 0.15,
            yi,
            f"{other_mean[name]:.2f} + {near_mean[name]:.2f}",
            va="center",
            fontsize=6.6,
            color=INK,
        )

    ax.set(
        title=f"Budget {budget}",
        xlim=(0, 9.5),
        yticks=y,
        yticklabels=[NAMES[name] for name in ORDER],
        xlabel="Mean positives found",
    )
    ax.title.set_fontsize(8.5)
    ax.grid(axis="y", visible=False)

axes[0].legend(
    loc="lower center", bbox_to_anchor=(1.7, -0.45), ncol=2, fontsize=7.5
)
fig.savefig(FIG_DIR / "nearclone.pdf")
plt.close(fig)

# Figure: DQN training and validation
train_log = pd.read_csv(PROJECT_DIR / "results/dqn/training_log.csv")
validation_log = pd.read_csv(PROJECT_DIR / "results/dqn/validation_log.csv")

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))

for budget, color in zip((25, 50, 100), BUDGET_COLORS):
    episodes = train_log[train_log.budget == budget]
    axes[0].scatter(
        episodes.episode,
        episodes.findings,
        s=10,
        color=color,
        label=f"budget {budget}",
        zorder=2,
    )

axes[0].plot(
    train_log.episode,
    train_log.epsilon * train_log.findings.max(),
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

validation_means = (
    validation_log.groupby(["episode", "budget"]).findings.mean().unstack()
)

for budget, color in zip((25, 50, 100), BUDGET_COLORS):
    axes[1].plot(
        validation_means.index,
        validation_means[budget],
        marker="o",
        markersize=4,
        color=color,
        linewidth=1.4,
        label=f"budget {budget}",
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
    xticks=list(validation_means.index),
)
axes[1].legend(fontsize=7, loc="lower right")

for ax in axes:
    ax.title.set_fontsize(8.5)

fig.savefig(FIG_DIR / "dqn_training.pdf")
plt.close(fig)

# Figure: prior sensitivity
prior_runs = pd.read_csv(PROJECT_DIR / "report/prior_sensitivity_runs.csv")
PRIORS = [
    ("beta_1_1", "Beta(1,1) (main)", "#0f4a96", "-", "o"),
    ("jeffreys_0.5_0.5", "Beta(0.5,0.5)", "#6aabf1", "-", "s"),
    ("base_rate_n2", "base rate, strength 2", "#9c9c9c", "--", "^"),
    ("base_rate_n20", "base rate, strength 20", "#4d4d4d", "--", "D"),
]

fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5), sharey=True)

for ax, name in zip(axes, ["static", "greedy", "thompson"]):
    for prior, label, color, linestyle, marker in PRIORS:
        runs = prior_runs[
            (prior_runs.strategy == name) & (prior_runs.prior == prior)
        ]
        means = runs.groupby("budget").found.mean()
        ax.plot(
            means.index,
            means.values,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=4.5,
            linewidth=1.5,
            label=label,
        )

    ax.set(
        title=NAMES[name],
        xticks=[25, 50, 100],
        xlabel="Review budget",
        ylim=(0, 7),
    )
    ax.title.set_fontsize(8.5)

axes[0].set_ylabel("Mean positives found")
axes[0].legend(
    loc="lower center", bbox_to_anchor=(1.65, -0.5), ncol=4, fontsize=7.2
)
fig.savefig(FIG_DIR / "prior.pdf")
plt.close(fig)
print("Figures done")
