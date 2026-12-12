"""100 fixed selection seeds; frozen data/models; isolated native runtimes.

Stages: prepare, worker --family baseline/supervised/dqn, summarize.
No model training, parameter tuning, seed search, or early stopping.
"""

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import time

from review_environment import ReviewEnvironment, load_review_environment
from strategies import (
    RandomStrategy,
    StaticStrategy,
    GreedyStrategy,
    ThompsonStrategy,
    load_history_counts,
)

FAMILIES = {
    "baseline": ["random", "static", "greedy", "thompson"],
    "supervised": ["logistic_l2", "xgboost"],
    "dqn": ["dqn"],
}
POLICIES = ["random", "static", "greedy", "thompson", "dqn", "logistic_l2", "xgboost"]
TRACE_COLUMNS = [
    "seed",
    "strategy",
    "budget",
    "step",
    "address",
    "pattern",
    "label",
    "cumulative_findings",
    "remaining_budget",
    "risk_score",
    "q_value",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(root):
    root = Path(root)
    out = root / "results/repeated100"
    out.mkdir(parents=True, exist_ok=True)
    # Validate the exact same inputs/models as the completed pilot.
    previous = json.loads((root / "results/supervised/evaluation_metadata.json").read_text())

    for name, expected in previous["prepared_input_checksums"].items():

        if sha(root / "data/processed" / name) != expected:
            raise ValueError("Prepared data differs from pilot")

    for name, expected in previous["supervised_model_checksums"].items():

        if sha(root / "results/supervised" / name) != expected:
            raise ValueError("Supervised model differs from pilot")

    if sha(root / "results/dqn/selected_model.pt") != previous["dqn_model_sha256"]:
        raise ValueError("DQN differs from pilot")

    if (
        sha(root / "results/supervised/training_metadata.json")
        != previous["supervised_training_metadata_sha256"]
    ):
        raise ValueError("Supervised training metadata differs from pilot")

    if sha(root / "results/dqn/training_metadata.json") != previous["dqn_training_metadata_sha256"]:
        raise ValueError("DQN training metadata differs from pilot")

    paths = ["data/processed/" + name for name in previous["prepared_input_checksums"]]
    paths += ["results/supervised/" + name for name in previous["supervised_model_checksums"]]
    paths += [
        "results/supervised/training_metadata.json",
        "results/dqn/selected_model.pt",
        "results/dqn/training_metadata.json",
        "results/supervised/seven_strategy_trace.csv",
        "results/supervised/evaluation_metadata.json",
    ]

    if (
        sha(root / "results/supervised/seven_strategy_trace.csv")
        != previous["output_checksums"]["seven_strategy_trace.csv"]
    ):
        raise ValueError("Pilot trace checksum mismatch")

    paths += [
        "run_repeated.py",
        "review_environment.py",
        "strategies.py",
        "dqn.py",
        "supervised.py",
        "run_supervised.py",
    ]
    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(range(100)),
        "budgets": [25, 50, 100],
        "policies": POLICIES,
        "families": FAMILIES,
        "independent_run_per_budget": True,
        "model_retraining": False,
        "frozen_checksums": {name: sha(root / name) for name in paths},
        "analysis": [
            "Mean, sample standard deviation, median, min/max and seed p05/p95.",
            "Paired difference against static using the same seed ID; win/tie/loss counts.",
            "Empirical finding-count distribution for every strategy/budget.",
        ],
        "interpretation": (
            "Conditional selection randomness on ONE fixed pool with 8 reference positives; not"
            " uncertainty over new data or training seeds."
        ),
        "pairing_note": (
            "Same seed IDs pair runs; algorithms consume random draws differently, so paths are not"
            " identical common random choices."
        ),
        "stopping_rule": (
            "Complete all seeds 0..99 for every policy and budget; never stop or omit based on"
            " findings."
        ),
    }
    write_json(out / "protocol.json", protocol)
    print("Frozen seeds 0..99; 7 policies x 3 budgets x 100 seeds = 2100 episodes.", flush=True)

    return protocol


def verify_frozen(root, protocol):
    for name, expected in protocol["frozen_checksums"].items():

        if sha(Path(root) / name) != expected:
            raise ValueError(f"Frozen input changed: {name}")


def worker(root, family):
    root = Path(root)
    out = root / "results/repeated100"
    protocol = json.loads((out / "protocol.json").read_text())
    verify_frozen(root, protocol)
    started = time.perf_counter()
    counts = load_history_counts(root / "data/processed")
    checked = load_review_environment(root / "data/processed", budget=100)
    candidates = checked.observe().candidates

    # Trusted runner owns the label table; each policy only gets an observation.
    with (root / "data/processed/evaluation_labels.csv").open(newline="") as f:
        labels = {r["address"]: int(r["true_positive"]) for r in csv.DictReader(f)}

    if family == "supervised":
        from run_supervised import load_models
        from supervised import SupervisedStrategy

        models = load_models(root)
        factories = {
            name: (lambda seed, n=name: SupervisedStrategy(models[n], n, seed))
            for name in FAMILIES[family]
        }
    elif family == "dqn":
        import torch
        from dqn import QNetwork, DQNStrategy

        torch.set_num_threads(2)
        network = QNetwork()
        network.load_state_dict(
            torch.load(
                root / "results/dqn/selected_model.pt", map_location="cpu", weights_only=True
            )
        )
        network.eval()
        factories = {"dqn": lambda seed: DQNStrategy(network, counts, seed)}
    else:
        factories = {
            "random": lambda seed: RandomStrategy(seed),
            "static": lambda seed: StaticStrategy(counts, seed),
            "greedy": lambda seed: GreedyStrategy(counts, seed),
            "thompson": lambda seed: ThompsonStrategy(counts, seed),
        }

    summaries = []
    trace_path = out / f"{family}_trace.csv.gz"

    with gzip.open(trace_path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRACE_COLUMNS)
        writer.writeheader()

        for index, seed in enumerate(protocol["seeds"], start=1):
            for budget in protocol["budgets"]:
                for name, factory in factories.items():
                    policy = factory(seed)
                    environment = ReviewEnvironment(candidates, labels, budget)
                    patterns = set()

                    while not (observation := environment.observe()).done:
                        address = policy.select(observation)
                        result = environment.review(address)
                        score = getattr(policy, "last_score", None)

                        if hasattr(policy, "score"):
                            score = policy.score(result.pattern)

                        policy.update(result)
                        patterns.add(result.pattern)
                        writer.writerow(
                            {
                                "seed": seed,
                                "strategy": name,
                                "budget": budget,
                                "step": result.step,
                                "address": address,
                                "pattern": "|".join(result.pattern),
                                "label": result.label,
                                "cumulative_findings": result.cumulative_findings,
                                "remaining_budget": result.remaining_budget,
                                "risk_score": score,
                                "q_value": getattr(policy, "last_q_value", None),
                            }
                        )

                    if len(environment.results) != budget:
                        raise ValueError("Review ended before full budget")

                    summaries.append(
                        {
                            "seed": seed,
                            "strategy": name,
                            "budget": budget,
                            "findings": environment.results[-1].cumulative_findings,
                            "reviewed_patterns": len(patterns),
                        }
                    )

            if index == 1 or index % 10 == 0:
                elapsed = time.perf_counter() - started
                print(
                    f"{family}: {index}/100 seeds; elapsed={elapsed:.1f}s; "
                    f"estimated_remaining={elapsed/index*(100-index):.1f}s",
                    flush=True,
                )

    verify_frozen(root, protocol)
    write_csv(out / f"{family}_runs.csv", summaries)
    write_json(
        out / f"{family}_metadata.json",
        {
            "family": family,
            "elapsed_seconds": time.perf_counter() - started,
            "episodes": len(summaries),
            "protocol_sha256": sha(out / "protocol.json"),
            "output_checksums": {
                path.name: sha(path) for path in [trace_path, out / f"{family}_runs.csv"]
            },
        },
    )


def aggregate_runs(runs, seeds, budgets, policies):
    import numpy as np
    import pandas as pd

    expected = {
        (seed, policy, budget) for seed in seeds for policy in policies for budget in budgets
    }
    keys = list(zip(runs.seed, runs.strategy, runs.budget))

    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Missing, duplicated or unexpected experiment runs")

    if not runs.findings.between(0, 8).all():
        raise ValueError("Invalid finding counts for fixed eight-positive pool")

    summaries, paired, distributions = [], [], []

    for budget in budgets:
        subset = (
            runs[runs.budget == budget]
            .pivot(index="seed", columns="strategy", values="findings")
            .loc[seeds]
        )

        for name in policies:
            values = subset[name].to_numpy()
            difference = values - subset["static"].to_numpy()
            summaries.append(
                {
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
                }
            )
            paired.append(
                {
                    "strategy": name,
                    "budget": budget,
                    "mean_difference_vs_static": float(difference.mean()),
                    "wins": int((difference > 0).sum()),
                    "ties": int((difference == 0).sum()),
                    "losses": int((difference < 0).sum()),
                    "win_fraction": float((difference > 0).mean()),
                    "tie_fraction": float((difference == 0).mean()),
                    "loss_fraction": float((difference < 0).mean()),
                }
            )
            distributions.extend(
                {
                    "strategy": name,
                    "budget": budget,
                    "findings": k,
                    "runs": int((values == k).sum()),
                }
                for k in range(9)
            )

    return pd.DataFrame(summaries), pd.DataFrame(paired), pd.DataFrame(distributions)


def summarize(root):
    import pandas as pd

    root = Path(root)
    out = root / "results/repeated100"
    protocol = json.loads((out / "protocol.json").read_text())
    verify_frozen(root, protocol)
    parts, trace_parts, family_times = [], [], {}

    for family in FAMILIES:
        meta = json.loads((out / f"{family}_metadata.json").read_text())

        if meta["protocol_sha256"] != sha(out / "protocol.json"):
            raise ValueError("Worker used a different protocol")

        for name, expected in meta["output_checksums"].items():

            if sha(out / name) != expected:
                raise ValueError("Worker output checksum mismatch")

        parts.append(pd.read_csv(out / f"{family}_runs.csv"))
        trace_parts.append(pd.read_csv(out / f"{family}_trace.csv.gz"))
        family_times[family] = meta["elapsed_seconds"]

    runs = pd.concat(parts, ignore_index=True)
    traces = pd.concat(trace_parts, ignore_index=True)
    summary, paired, distribution = aggregate_runs(
        runs, protocol["seeds"], protocol["budgets"], protocol["policies"]
    )
    group_columns = ["seed", "strategy", "budget"]

    if traces.duplicated(group_columns + ["address"]).any():
        raise ValueError("Repeated address inside an episode")

    audit = traces.groupby(group_columns).agg(
        reviews=("step", "size"),
        last_step=("step", "max"),
        reward_sum=("label", "sum"),
        last_findings=("cumulative_findings", "last"),
    )
    joined = runs.set_index(group_columns).join(audit)

    if (
        not (joined.reviews == joined.index.get_level_values("budget")).all()
        or not (joined.last_step == joined.reviews).all()
    ):
        raise ValueError("Trace budgets incomplete")

    if not (
        (joined.findings == joined.reward_sum) & (joined.findings == joined.last_findings)
    ).all():
        raise ValueError("Summary differs from actual trace rewards")

    # Seed 42 is an independently reproduced regression check, not a selected winner.
    columns = ["strategy", "budget", "step", "address", "label", "cumulative_findings"]
    order = ["strategy", "budget", "step"]
    old = pd.read_csv(root / "results/supervised/seven_strategy_trace.csv")
    pd.testing.assert_frame_equal(
        traces[traces.seed == 42][columns].sort_values(order).reset_index(drop=True),
        old[columns].sort_values(order).reset_index(drop=True),
    )
    runs.sort_values(["strategy", "budget", "seed"]).to_csv(out / "all_runs.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    paired.to_csv(out / "paired_vs_static.csv", index=False)
    distribution.to_csv(out / "finding_distribution.csv", index=False)
    output_names = [
        "all_runs.csv",
        "summary.csv",
        "paired_vs_static.csv",
        "finding_distribution.csv",
    ]
    write_json(
        out / "analysis_metadata.json",
        {
            "protocol_sha256": sha(out / "protocol.json"),
            "episodes": len(runs),
            "review_steps": len(traces),
            "seed42_full_trace_matches_pilot": True,
            "all_budgets_and_no_duplicate_addresses_verified": True,
            "family_elapsed_seconds": family_times,
            "output_checksums": {name: sha(out / name) for name in output_names},
            "interpretation": protocol["interpretation"],
            "pairing_note": protocol["pairing_note"],
        },
    )
    print(summary.pivot(index="strategy", columns="budget", values="mean").to_string(), flush=True)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "worker", "summarize"])
    parser.add_argument("--family", choices=list(FAMILIES))
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    if args.stage == "prepare":
        prepare(args.project_dir)
    elif args.stage == "worker":

        if args.family is None:
            parser.error("--family is required for worker")

        worker(args.project_dir, args.family)
    else:
        summarize(args.project_dir)
