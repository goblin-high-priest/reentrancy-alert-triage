"""Single-split policy pilot; optionally include Thompson sampling. No tuning."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

from review_environment import load_review_environment
from strategies import (
    RandomStrategy,
    StaticStrategy,
    GreedyStrategy,
    ThompsonStrategy,
    load_history_counts,
)


def run_traced_session(environment, strategy):
    """Diagnostics compare rankings on the SAME remaining pool before review.

    Ranking changes therefore do not merely reflect an exhausted pattern.
    A changed mean-based top set need not change the selected pattern or improve
    findings. For Thompson, a choice outside the initial top can also arise from
    posterior sampling; it must not be attributed solely to feedback.
    """
    records = []

    while not (observation := environment.observe()).done:
        address = strategy.select(observation)
        candidate = next(c for c in observation.candidates if c.address == address)
        diagnostic = {
            "initial_score": None,
            "score_before": None,
            "score_after": None,
            "feedback_changed_top_set": None,
            "selected_outside_initial_top": None,
            "selected_outside_current_mean_top": None,
            "sampled_score": None,
            "posterior_alpha_before": None,
            "posterior_beta_before": None,
        }

        if isinstance(strategy, StaticStrategy):
            initial_best = set(strategy.best_patterns(observation, initial=True))
            current_best = set(strategy.best_patterns(observation))
            diagnostic.update(
                initial_score=strategy.initial_score(candidate.pattern),
                score_before=strategy.score(candidate.pattern),
                feedback_changed_top_set=current_best != initial_best,
                selected_outside_initial_top=candidate.pattern not in initial_best,
                selected_outside_current_mean_top=candidate.pattern not in current_best,
            )
            diagnostic["posterior_alpha_before"], diagnostic["posterior_beta_before"] = (
                strategy.posterior_parameters(candidate.pattern)
            )

        if isinstance(strategy, ThompsonStrategy):
            # Read the original draw; never resample for logging.
            diagnostic["sampled_score"] = strategy.last_draws[candidate.pattern]

        result = environment.review(address)
        strategy.update(result)

        if isinstance(strategy, StaticStrategy):
            diagnostic["score_after"] = strategy.score(candidate.pattern)

        records.append({"strategy": strategy.name, **result.to_record(), **diagnostic})

    return records


def _write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run_baselines(
    project_dir, seed=42, alpha=1.0, beta=1.0, output_dir=None, include_thompson=False
):
    root = Path(project_dir)
    processed = root / "data/processed"
    history = load_history_counts(processed)
    policies = [
        RandomStrategy(seed),
        StaticStrategy(history, seed, alpha, beta),
        GreedyStrategy(history, seed, alpha, beta),
    ]

    if include_thompson:
        policies.append(ThompsonStrategy(history, seed, alpha, beta))

    traces, summaries = [], []

    for policy in policies:
        environment = load_review_environment(processed, budget=100)

        if len(environment.observe().candidates) < 100:
            raise ValueError("Pilot requires at least 100 evaluation candidates")

        trace = run_traced_session(environment, policy)
        traces.extend(trace)

        for budget in (25, 50, 100):
            prefix = trace[:budget]
            summaries.append(
                {
                    "strategy": policy.name,
                    "budget": budget,
                    "findings": prefix[-1]["cumulative_findings"],
                    "reviewed_patterns": len({r["pattern"] for r in prefix}),
                    "feedback_changed_top_set_steps": (
                        sum(r["feedback_changed_top_set"] for r in prefix)
                        if isinstance(policy, StaticStrategy)
                        else None
                    ),
                    "selected_outside_initial_top_steps": (
                        sum(r["selected_outside_initial_top"] for r in prefix)
                        if isinstance(policy, StaticStrategy)
                        else None
                    ),
                    "selected_outside_current_mean_top_steps": (
                        sum(r["selected_outside_current_mean_top"] for r in prefix)
                        if isinstance(policy, StaticStrategy)
                        else None
                    ),
                }
            )

    # Budget-independent policies allow 25/50 prefixes of the same 100-step run.
    out = (
        Path(output_dir)
        if output_dir
        else root / ("results/four_strategies" if include_thompson else "results/baselines")
    )
    out.mkdir(parents=True, exist_ok=True)
    stem = f"pilot_seed{seed}_a{float(alpha):g}_b{float(beta):g}"
    trace_path, summary_path = out / f"{stem}_trace.csv", out / f"{stem}_summary.csv"
    _write_csv(trace_path, traces)
    _write_csv(summary_path, summaries)
    split_path = processed / "split_manifest.json"
    split = json.loads(split_path.read_text())
    metadata = {
        "purpose": "Single fixed split and seed pilot; not evidence of general superiority.",
        "strategy_seed": seed,
        "prior": {"alpha": alpha, "beta": beta},
        "strategies": [policy.name for policy in policies],
        "budgets": [25, 50, 100],
        "budget_evaluation": "Prefixes of one 100-step run per policy.",
        "dataset_commit": split["dataset_commit"],
        "csv_sha256": split["csv_sha256"],
        "split_config": split["config"],
        "split_manifest_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "input_checksums": {
            name: split["output_checksums"][name]
            for name in ["history.csv", "evaluation_features.csv", "evaluation_labels.csv"]
        },
        "code_checksums": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ["strategies.py", "review_environment.py", "run_baselines.py"]
        },
        "output_checksums": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [trace_path, summary_path]
        },
        "python_version": sys.version.split()[0],
        "tie_rule": (
            "Uniform over tied best patterns, then uniform over remaining contracts in the chosen"
            " pattern."
        ),
        "random_rule": "Uniform over all remaining contracts.",
        "thompson_rule": (
            "Draw once from each available pattern posterior Beta(alpha+S,beta+F); choose maximum"
            " draw, then uniform remaining contract. Refresh draws every step."
        ),
        "diagnostic_meaning": (
            "feedback_changed_top_set compares posterior-mean top sets on the same pool. For"
            " Thompson, selection outside the initial mean top may result from both feedback and"
            " sampling. sampled_score is the original draw, not the posterior mean."
        ),
        "label_meaning": "Author reference labels; not independently verified exploits.",
        "limitations": [
            "Only one split and one seed.",
            "Beta(1,1) gives unseen patterns mean 0.5; prior sensitivity remains untested.",
            "A ranking change does not imply improved findings.",
        ],
    }
    (out / f"{stem}_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )

    return traces, summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--include-thompson", action="store_true")
    args = parser.parse_args()
    _, summaries = run_baselines(
        args.project_dir, args.seed, args.alpha, args.beta, include_thompson=args.include_thompson
    )

    for row in summaries:
        print(row)
