"""Run a small random-review demonstration; not a strategy comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

from review_environment import ReviewEnvironment, load_review_environment
from strategies import RandomStrategy


def run_session(environment: ReviewEnvironment, strategy):
    while True:
        observation = environment.observe()

        if observation.done:
            return environment.results

        address = strategy.select(observation)
        result = environment.review(address)
        strategy.update(result)


def save_demo(project_dir, results, budget, seed, output_dir=None):
    project_dir = Path(project_dir)
    out = Path(output_dir) if output_dir else project_dir / "results/demo"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"random_seed{seed}_budget{budget}"
    csv_path = out / (stem + ".csv")
    records = [result.to_record() for result in results]
    columns = [
        "step",
        "address",
        "pattern",
        "label",
        "cumulative_findings",
        "remaining_budget",
        "remaining_candidates",
        "done",
    ]

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)

    split_path = project_dir / "data/processed/split_manifest.json"
    split = json.loads(split_path.read_text())
    metadata = {
        "purpose": "Teaching demonstration only; no comparative performance conclusion.",
        "strategy": "random",
        "strategy_seed": seed,
        "requested_budget": budget,
        "completed_reviews": len(records),
        "findings": sum(record["label"] for record in records),
        "dataset_commit": split["dataset_commit"],
        "csv_sha256": split["csv_sha256"],
        "split_config": split["config"],
        "prepared_data_checksums": {
            name: split["output_checksums"][name]
            for name in ["evaluation_features.csv", "evaluation_labels.csv"]
        },
        "split_manifest_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "python_version": sys.version.split()[0],
        "source_checksums": {
            name: hashlib.sha256((project_dir / name).read_bytes()).hexdigest()
            for name in ["review_environment.py", "strategies.py", "run_demo.py"]
        },
        "trace_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "label_meaning": "Author-provided reference label, not independent exploit verification.",
        "policy_inputs": (
            "Remaining contract IDs and scanner patterns; already revealed reviews and remaining"
            " budget. No code-group ID or hidden labels."
        ),
    }
    (out / (stem + ".json")).write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")

    return csv_path


def main():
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

    path = save_demo(args.project_dir, results, args.budget, args.seed)
    print(f"Saved demonstration to {path}")


if __name__ == "__main__":
    main()
