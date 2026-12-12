"""Five random reviews, step by step.

A demonstration of the review simulator, not a strategy comparison.
"""

import argparse
import csv
from pathlib import Path

from review_environment import load_review_environment
from strategies import RandomStrategy


def run_session(environment, strategy):
    observation = environment.observe()

    while not observation.done:
        result = environment.review(strategy.select(observation))
        strategy.update(result)
        observation = environment.observe()

    return environment.results


def save_demo(project_dir, results, budget, seed):
    out_dir = Path(project_dir) / "results/demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"random_seed{seed}_budget{budget}.csv"
    records = [result.to_record() for result in results]

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-dir", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    processed_dir = args.project_dir / "data/processed"
    environment = load_review_environment(processed_dir, args.budget)
    results = run_session(environment, RandomStrategy(args.seed))

    for result in results:
        print(
            f"Step {result.step}: {result.address}, label = {result.label}, "
            f"found = {result.cumulative_findings}, "
            f"budget left = {result.remaining_budget}"
        )

    path = save_demo(args.project_dir, results, args.budget, args.seed)
    print(f"Saved demonstration to {path}")
