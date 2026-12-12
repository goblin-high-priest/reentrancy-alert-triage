"""All seven strategies with selection seeds 0-99 at budgets 25, 50 and 100.

The data and trained models stay fixed. `python run_repeated.py` runs each
family in its own process (PyTorch and XGBoost cannot share one on macOS),
then writes the summaries.
"""

import argparse
import csv
import gzip
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from review_environment import environment_from_rows, load_evaluation_rows
from strategies import (
    RandomStrategy,
    StaticStrategy,
    GreedyStrategy,
    ThompsonStrategy,
    load_history_counts,
)

SEEDS = list(range(100))
BUDGETS = [25, 50, 100]
FAMILIES = {
    "baseline": ["random", "static", "greedy", "thompson"],
    "supervised": ["logistic_l2", "xgboost"],
    "dqn": ["dqn"],
}
POLICIES = [
    "random",
    "static",
    "greedy",
    "thompson",
    "dqn",
    "logistic_l2",
    "xgboost",
]


def policy_factories(project_dir, family):
    counts = load_history_counts(project_dir / "data/processed")

    if family == "supervised":
        from run_supervised import load_models
        from supervised import SupervisedStrategy

        models = load_models(project_dir)

        return {
            name: lambda seed, n=name: SupervisedStrategy(models[n], n, seed)
            for name in FAMILIES[family]
        }

    if family == "dqn":
        import torch
        from dqn import QNetwork, DQNStrategy

        torch.set_num_threads(2)
        model_path = project_dir / "results/dqn/selected_model.pt"
        network = QNetwork()
        network.load_state_dict(
            torch.load(model_path, map_location="cpu", weights_only=True)
        )
        network.eval()

        return {"dqn": lambda seed: DQNStrategy(network, counts, seed)}

    return {
        "random": lambda seed: RandomStrategy(seed),
        "static": lambda seed: StaticStrategy(counts, seed),
        "greedy": lambda seed: GreedyStrategy(counts, seed),
        "thompson": lambda seed: ThompsonStrategy(counts, seed),
    }


# One run until the budget runs out; one trace record per review
def run_policy(policy, environment, seed, name, budget):
    records = []
    observation = environment.observe()

    while not observation.done:
        result = environment.review(policy.select(observation))

        # Pattern strategies log their posterior mean, supervised ones their
        # score
        score = getattr(policy, "last_score", None)

        if hasattr(policy, "score"):
            score = policy.score(result.pattern)

        policy.update(result)
        records.append({
            "seed": seed,
            "strategy": name,
            "budget": budget,
            "step": result.step,
            "address": result.address,
            "pattern": "|".join(result.pattern),
            "label": result.label,
            "cumulative_findings": result.cumulative_findings,
            "remaining_budget": result.remaining_budget,
            "risk_score": score,
            "q_value": getattr(policy, "last_q_value", None),
        })
        observation = environment.observe()

    return records


def worker(project_dir, family):
    project_dir = Path(project_dir)
    out_dir = project_dir / "results/repeated100"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_evaluation_rows(project_dir / "data/processed")
    factories = policy_factories(project_dir, family)
    runs = []

    with gzip.open(out_dir / f"{family}_trace.csv.gz", "wt", newline="") as f:
        writer = None

        for seed in SEEDS:
            for budget in BUDGETS:
                for name, factory in factories.items():
                    policy = factory(seed)
                    environment = environment_from_rows(rows, budget)
                    records = run_policy(
                        policy, environment, seed, name, budget
                    )

                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(records[0]))
                        writer.writeheader()

                    writer.writerows(records)

                    results = environment.results
                    runs.append({
                        "seed": seed,
                        "strategy": name,
                        "budget": budget,
                        "findings": results[-1].cumulative_findings,
                        "reviewed_patterns": len({r.pattern for r in results}),
                    })

            if (seed + 1) % 10 == 0:
                print(f"{family}: {seed + 1}/100 seeds", flush=True)

    with (out_dir / f"{family}_runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0]))
        writer.writeheader()
        writer.writerows(runs)


def aggregate_runs(runs, seeds, budgets, policies):
    summaries = []
    paired = []
    distributions = []

    for budget in budgets:
        findings = runs[runs.budget == budget].pivot(
            index="seed", columns="strategy", values="findings"
        )
        findings = findings.loc[seeds]

        for name in policies:
            values = findings[name].to_numpy()
            difference = values - findings["static"].to_numpy()

            summaries.append({
                "strategy": name,
                "budget": budget,
                "runs": len(values),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "median": float(np.median(values)),
                "minimum": int(values.min()),
                "maximum": int(values.max()),
                "p05": float(np.quantile(values, 0.05)),
                "p95": float(np.quantile(values, 0.95)),
            })

            # Paired by seed against static ranking
            paired.append({
                "strategy": name,
                "budget": budget,
                "mean_difference_vs_static": float(difference.mean()),
                "wins": int((difference > 0).sum()),
                "ties": int((difference == 0).sum()),
                "losses": int((difference < 0).sum()),
                "win_fraction": float((difference > 0).mean()),
                "tie_fraction": float((difference == 0).mean()),
                "loss_fraction": float((difference < 0).mean()),
            })

            for k in range(9):
                distributions.append({
                    "strategy": name,
                    "budget": budget,
                    "findings": k,
                    "runs": int((values == k).sum()),
                })

    summary = pd.DataFrame(summaries)
    paired = pd.DataFrame(paired)
    distribution = pd.DataFrame(distributions)

    return summary, paired, distribution


def summarize(project_dir):
    out_dir = Path(project_dir) / "results/repeated100"
    runs = pd.concat(
        [pd.read_csv(out_dir / f"{family}_runs.csv") for family in FAMILIES]
    )
    summary, paired, distribution = aggregate_runs(
        runs, SEEDS, BUDGETS, POLICIES
    )

    runs = runs.sort_values(["strategy", "budget", "seed"])
    runs.to_csv(out_dir / "all_runs.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    paired.to_csv(out_dir / "paired_vs_static.csv", index=False)
    distribution.to_csv(out_dir / "finding_distribution.csv", index=False)

    means = summary.pivot(index="strategy", columns="budget", values="mean")
    print(means.to_string())

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family", choices=list(FAMILIES), help="run only this family"
    )
    parser.add_argument(
        "--project-dir", type=Path, default=Path(__file__).resolve().parent
    )
    args = parser.parse_args()

    if args.family:
        worker(args.project_dir, args.family)
    else:
        # One process per family, then the summaries
        for family in FAMILIES:
            command = [sys.executable, __file__, "--family", family]
            command += ["--project-dir", str(args.project_dir)]
            subprocess.run(command, check=True)

        summarize(args.project_dir)
