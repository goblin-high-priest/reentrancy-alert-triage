"""Tune logistic regression and XGBoost inside history (stage train), then evaluate.

Stage evaluate adds both models to the five DQN-stage strategies. It runs without PyTorch,
so it reads the saved results of `run_dqn.py evaluate` instead of rerunning them.
"""

import argparse
import csv
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from review_environment import environment_from_rows, load_review_environment
from supervised import (
    FEATURE_NAMES,
    SupervisedStrategy,
    build_model,
    training_arrays,
    xgb_classifier,
)

# The earlier candidate wins ties: stronger L2 penalty, shallower trees.
GRIDS = {
    "logistic_l2": [{"C": value} for value in (0.01, 0.1, 1.0, 10.0)],
    "xgboost": [{"max_depth": depth} for depth in (1, 2, 3)],
}
BUDGETS = (25, 50, 100)
VALIDATION_SEEDS = (101, 102, 103)


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def history_partition(rows, seed=498):
    groups = [r["code_group"] for r in rows]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_indices, validation_indices = next(splitter.split(np.zeros(len(rows)), groups=groups))

    return [rows[i] for i in train_indices], [rows[i] for i in validation_indices]


def collect_trace(environment, policy, budget):
    records = []

    while not (observation := environment.observe()).done:
        result = environment.review(policy.select(observation))
        policy.update(result)
        records.append(
            {
                "strategy": policy.name,
                "budget": budget,
                **result.to_record(),
                "risk_score": getattr(policy, "last_score", None),
                "q_value": getattr(policy, "last_q_value", None),
            }
        )

    return records


def train(project_dir, grids=GRIDS, budgets=BUDGETS, validation_seeds=VALIDATION_SEEDS):
    root = Path(project_dir)
    out = root / "results/supervised"
    out.mkdir(parents=True, exist_ok=True)

    with (root / "data/processed/history.csv").open(newline="") as f:
        history = list(csv.DictReader(f))

    train_rows, validation_rows = history_partition(history)
    write_csv(
        out / "inner_split.csv",
        [
            {"address": r["address"], "code_group": r["code_group"], "split": split}
            for split, rows in [("train", train_rows), ("validation", validation_rows)]
            for r in rows
        ],
    )
    x_train, y_train = training_arrays(train_rows)
    x_history, y_history = training_arrays(history)
    started = time.perf_counter()
    logs, details, selections, final_models = [], [], {}, {}

    for name, candidates in grids.items():
        best_score, best_parameters = -float("inf"), None

        for index, parameters in enumerate(candidates):
            model = build_model(name, parameters).fit(x_train, y_train)
            scores = []

            for seed in validation_seeds:
                # Scores are fixed, so smaller budgets are prefixes of the largest run.
                trace = collect_trace(
                    environment_from_rows(validation_rows, max(budgets)),
                    SupervisedStrategy(model, name, seed),
                    max(budgets),
                )

                for budget in budgets:
                    findings = sum(r["label"] for r in trace[:budget])
                    scores.append(findings)
                    details.append(
                        {
                            "strategy": name,
                            "candidate": index,
                            "parameters": json.dumps(parameters),
                            "budget": budget,
                            "seed": seed,
                            "findings": findings,
                        }
                    )

            score = float(np.mean(scores))
            logs.append(
                {
                    "strategy": name,
                    "candidate": index,
                    "parameters": json.dumps(parameters),
                    "validation_mean_findings": score,
                }
            )
            print(f"{name} {parameters}: inner-validation mean findings={score:.4f}", flush=True)

            if score > best_score:
                best_score, best_parameters = score, dict(parameters)

        # Refit the selected setting on the whole history.
        final = build_model(name, best_parameters).fit(x_history, y_history)
        final_models[name] = final

        if name == "logistic_l2":
            joblib.dump(final, out / "logistic_l2.joblib")
        else:
            final.save_model(out / "xgboost.json")

        selections[name] = {"parameters": best_parameters, "validation_mean_findings": best_score}

    write_csv(out / "validation_summary.csv", logs)
    write_csv(out / "validation_details.csv", details)
    write_csv(
        out / "feature_effects.csv",
        [
            {
                "feature": name,
                "logistic_coefficient": float(final_models["logistic_l2"].coef_[0, i]),
                "xgboost_importance": float(final_models["xgboost"].feature_importances_[i]),
            }
            for i, name in enumerate(FEATURE_NAMES)
        ],
    )
    metadata = {
        "grids": grids,
        "selected_models": selections,
        "feature_names": list(FEATURE_NAMES),
        "split_summary": {
            name: {
                "contracts": len(rows),
                "code_groups": len({r["code_group"] for r in rows}),
                "positives": sum(int(r["true_positive"]) for r in rows),
            }
            for name, rows in [
                ("inner_train", train_rows),
                ("inner_validation", validation_rows),
                ("final_refit_history", history),
            ]
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    (out / "training_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    return metadata


def load_models(project_dir):
    out = Path(project_dir) / "results/supervised"
    xgboost = xgb_classifier()()
    xgboost.load_model(out / "xgboost.json")

    return {"logistic_l2": joblib.load(out / "logistic_l2.joblib"), "xgboost": xgboost}


def evaluate(project_dir, seed=42):
    root = Path(project_dir)
    out = root / "results/supervised"
    models = load_models(root)
    dqn_dir = root / "results/dqn"

    with (dqn_dir / "evaluation_summary.csv").open(newline="") as f:
        summaries = [
            {
                "strategy": r["strategy"],
                **{k: int(r[k]) for k in ["budget", "findings", "reviewed_patterns"]},
            }
            for r in csv.DictReader(f)
        ]

    with (dqn_dir / "evaluation_trace.csv").open(newline="") as f:
        traces = []

        for r in csv.DictReader(f):
            q_value = r.pop("q_value")
            traces.append({**r, "risk_score": "", "q_value": q_value})

    for budget in BUDGETS:
        for name in ["logistic_l2", "xgboost"]:
            policy = SupervisedStrategy(models[name], name, seed)
            environment = load_review_environment(root / "data/processed", budget)
            records = collect_trace(environment, policy, budget)
            traces.extend(records)
            summaries.append(
                {
                    "strategy": name,
                    "budget": budget,
                    "findings": sum(r["label"] for r in records),
                    "reviewed_patterns": len({r["pattern"] for r in records}),
                }
            )

    write_csv(out / "seven_strategy_summary.csv", summaries)
    write_csv(out / "seven_strategy_trace.csv", traces)

    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate"])
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    if args.stage == "train":
        result = train(args.project_dir)
        print(
            "Selected:",
            {name: spec["parameters"] for name, spec in result["selected_models"].items()},
        )
    else:
        for row in evaluate(args.project_dir):
            print(row)
