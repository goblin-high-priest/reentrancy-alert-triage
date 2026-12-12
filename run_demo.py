"""Five random reviews, step by step; a demonstration, not a strategy comparison."""

import argparse
import csv
from pathlib import Path

from review_environment import load_review_environment
from strategies import RandomStrategy


def run_session(environment, strategy):
    while not (observation := environment.observe()).done:
        result = environment.review(strategy.select(observation))
        strategy.update(result)

    return environment.results


def save_demo(project_dir, results, budget, seed):
    out = Path(project_dir) / "results/demo"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"random_seed{seed}_budget{budget}.csv"
    records = [result.to_record() for result in results]

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    environment = load_review_environment(args.project_dir / "data/processed", args.budget)
    results = run_session(environment, RandomStrategy(args.seed))

    for result in results:
        print(
            f"Step {result.step}: {result.address} | label={result.label} | "
            f"found={result.cumulative_findings} | budget_left={result.remaining_budget}"
        )

    print("Saved demonstration to", save_demo(args.project_dir, results, args.budget, args.seed))
