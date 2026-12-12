"""Seed-42 pilot of random, static and greedy, plus Thompson sampling with --include-thompson."""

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


def run_traced_session(environment, strategy):
    """Review until the budget runs out, logging how each choice was made.

    feedback_changed_top_set compares the initial and current top patterns on the same
    remaining pool, so a change is not just an exhausted pattern. sampled_score is
    Thompson sampling's actual draw.
    """
    records = []

    while not (observation := environment.observe()).done:
        address = strategy.select(observation)
        pattern = next(c.pattern for c in observation.candidates if c.address == address)
        diagnostic = dict.fromkeys(
            [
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
        )

        if isinstance(strategy, StaticStrategy):
            initial_best = set(strategy.best_patterns(observation, initial=True))
            current_best = set(strategy.best_patterns(observation))
            diagnostic.update(
                initial_score=strategy.initial_score(pattern),
                score_before=strategy.score(pattern),
                feedback_changed_top_set=current_best != initial_best,
                selected_outside_initial_top=pattern not in initial_best,
                selected_outside_current_mean_top=pattern not in current_best,
            )
            diagnostic["posterior_alpha_before"], diagnostic["posterior_beta_before"] = (
                strategy.posterior_parameters(pattern)
            )

        if isinstance(strategy, ThompsonStrategy):
            diagnostic["sampled_score"] = strategy.last_draws[pattern]

        result = environment.review(address)
        strategy.update(result)

        if isinstance(strategy, StaticStrategy):
            diagnostic["score_after"] = strategy.score(pattern)

        records.append({"strategy": strategy.name, **result.to_record(), **diagnostic})

    return records


def write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run_baselines(project_dir, seed=42, alpha=1.0, beta=1.0, include_thompson=False):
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
        trace = run_traced_session(load_review_environment(processed, budget=100), policy)
        traces.extend(trace)
        static = isinstance(policy, StaticStrategy)

        # These policies ignore the budget, so 25 and 50 are prefixes of the 100-review run.
        for budget in (25, 50, 100):
            prefix = trace[:budget]
            summaries.append(
                {
                    "strategy": policy.name,
                    "budget": budget,
                    "findings": prefix[-1]["cumulative_findings"],
                    "reviewed_patterns": len({r["pattern"] for r in prefix}),
                    **{
                        f"{key}_steps": sum(r[key] for r in prefix) if static else None
                        for key in [
                            "feedback_changed_top_set",
                            "selected_outside_initial_top",
                            "selected_outside_current_mean_top",
                        ]
                    },
                }
            )

    out = root / ("results/four_strategies" if include_thompson else "results/baselines")
    out.mkdir(parents=True, exist_ok=True)
    stem = f"pilot_seed{seed}_a{float(alpha):g}_b{float(beta):g}"
    write_csv(out / f"{stem}_trace.csv", traces)
    write_csv(out / f"{stem}_summary.csv", summaries)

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
        args.project_dir, args.seed, args.alpha, args.beta, args.include_thompson
    )

    for row in summaries:
        print(row)
