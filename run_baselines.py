"""Seed-42 pilot of random, static and greedy.

With --include-thompson, Thompson sampling is added as a fourth strategy.
"""

import argparse
import csv
from pathlib import Path

from review_environment import load_review_environment
from strategies import (
    RandomStrategy,
    StaticStrategy,
    GreedyStrategy,
    ThompsonStrategy,
    load_history_counts,
)

DIAGNOSTICS = [
    "initial_score",
    "score_before",
    "score_after",
    "feedback_changed_top_set",
    "selected_outside_initial_top",
    "selected_outside_current_mean_top",
    "sampled_score",
    "posterior_alpha_before",
    "posterior_beta_before",
]
STEP_COUNTS = [
    "feedback_changed_top_set",
    "selected_outside_initial_top",
    "selected_outside_current_mean_top",
]


# Review until the budget runs out, logging how each choice was made.
# feedback_changed_top_set compares the initial and current top patterns on
# the same remaining pool, so a change is not just an exhausted pattern.
# sampled_score is Thompson sampling's actual draw.
def run_traced_session(environment, strategy):
    records = []
    observation = environment.observe()

    while not observation.done:
        address = strategy.select(observation)
        pattern = next(
            c.pattern for c in observation.candidates if c.address == address
        )
        diagnostic = dict.fromkeys(DIAGNOSTICS)

        # Scores before the review
        if isinstance(strategy, StaticStrategy):
            initial_best = set(
                strategy.best_patterns(observation, initial=True)
            )
            current_best = set(strategy.best_patterns(observation))
            alpha, beta = strategy.posterior_parameters(pattern)

            diagnostic["initial_score"] = strategy.initial_score(pattern)
            diagnostic["score_before"] = strategy.score(pattern)
            diagnostic["feedback_changed_top_set"] = (
                current_best != initial_best
            )
            diagnostic["selected_outside_initial_top"] = (
                pattern not in initial_best
            )
            diagnostic["selected_outside_current_mean_top"] = (
                pattern not in current_best
            )
            diagnostic["posterior_alpha_before"] = alpha
            diagnostic["posterior_beta_before"] = beta

        if isinstance(strategy, ThompsonStrategy):
            diagnostic["sampled_score"] = strategy.last_draws[pattern]

        # Review the contract and update the strategy
        result = environment.review(address)
        strategy.update(result)

        if isinstance(strategy, StaticStrategy):
            diagnostic["score_after"] = strategy.score(pattern)

        records.append({
            "strategy": strategy.name,
            **result.to_record(),
            **diagnostic,
        })
        observation = environment.observe()

    return records


def write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run_baselines(
    project_dir, seed=42, alpha=1.0, beta=1.0, include_thompson=False
):
    project_dir = Path(project_dir)
    processed_dir = project_dir / "data/processed"
    history = load_history_counts(processed_dir)

    policies = [
        RandomStrategy(seed),
        StaticStrategy(history, seed, alpha, beta),
        GreedyStrategy(history, seed, alpha, beta),
    ]

    if include_thompson:
        policies.append(ThompsonStrategy(history, seed, alpha, beta))

    traces = []
    summaries = []

    for policy in policies:
        environment = load_review_environment(processed_dir, budget=100)
        trace = run_traced_session(environment, policy)
        traces.extend(trace)
        static = isinstance(policy, StaticStrategy)

        # These policies ignore the budget, so 25 and 50 are prefixes of the
        # 100-review run
        for budget in (25, 50, 100):
            prefix = trace[:budget]
            summary = {
                "strategy": policy.name,
                "budget": budget,
                "findings": prefix[-1]["cumulative_findings"],
                "reviewed_patterns": len({r["pattern"] for r in prefix}),
            }

            for key in STEP_COUNTS:
                steps = sum(r[key] for r in prefix) if static else None
                summary[f"{key}_steps"] = steps

            summaries.append(summary)

    # Save traces and summaries
    if include_thompson:
        out_dir = project_dir / "results/four_strategies"
    else:
        out_dir = project_dir / "results/baselines"

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"pilot_seed{seed}_a{float(alpha):g}_b{float(beta):g}"
    write_csv(out_dir / f"{stem}_trace.csv", traces)
    write_csv(out_dir / f"{stem}_summary.csv", summaries)

    return traces, summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-dir", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--include-thompson", action="store_true")
    args = parser.parse_args()

    _, summaries = run_baselines(
        args.project_dir,
        args.seed,
        args.alpha,
        args.beta,
        args.include_thompson,
    )

    for row in summaries:
        print(
            f"{row['strategy']}: budget = {row['budget']}, "
            f"findings = {row['findings']}"
        )
