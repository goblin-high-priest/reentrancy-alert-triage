"""Tune logistic regression and XGBoost inside history, then evaluate.

Stage train tunes and refits both models. Stage evaluate adds them to the five
DQN-stage strategies. It runs without PyTorch, so it reads the saved results
of `run_dqn.py evaluate` instead of rerunning them.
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

# The earlier candidate wins ties: stronger L2 penalty, shallower trees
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
    train_idx, validation_idx = next(
        splitter.split(np.zeros(len(rows)), groups=groups)
    )
    train_rows = [rows[i] for i in train_idx]
    validation_rows = [rows[i] for i in validation_idx]

    return train_rows, validation_rows


def split_summary(rows):
    return {
        "contracts": len(rows),
        "code_groups": len({r["code_group"] for r in rows}),
        "positives": sum(int(r["true_positive"]) for r in rows),
    }


def collect_trace(environment, policy, budget):
    records = []
    observation = environment.observe()

    while not observation.done:
        result = environment.review(policy.select(observation))
        policy.update(result)
        records.append({
            "strategy": policy.name,
            "budget": budget,
            **result.to_record(),
            "risk_score": getattr(policy, "last_score", None),
            "q_value": getattr(policy, "last_q_value", None),
        })
        observation = environment.observe()

    return records


def train(
    project_dir,
    grids=GRIDS,
    budgets=BUDGETS,
    validation_seeds=VALIDATION_SEEDS,
):
    project_dir = Path(project_dir)
    out_dir = project_dir / "results/supervised"
    out_dir.mkdir(parents=True, exist_ok=True)

    with (project_dir / "data/processed/history.csv").open(newline="") as f:
        history = list(csv.DictReader(f))

    # Inner split of history by code group
    train_rows, validation_rows = history_partition(history)
    split_rows = []

    for split, rows in [
        ("train", train_rows),
        ("validation", validation_rows),
    ]:
        for r in rows:
            split_rows.append({
                "address": r["address"],
                "code_group": r["code_group"],
                "split": split,
            })

    write_csv(out_dir / "inner_split.csv", split_rows)

    x_train, y_train = training_arrays(train_rows)
    x_history, y_history = training_arrays(history)
    started = time.perf_counter()
    logs = []
    details = []
    selections = {}
    final_models = {}

    for name, candidates in grids.items():
        best_score = -float("inf")
        best_parameters = None

        for index, parameters in enumerate(candidates):
            model = build_model(name, parameters).fit(x_train, y_train)
            scores = []

            for seed in validation_seeds:
                # Scores are fixed, so smaller budgets are prefixes of the
                # largest run
                environment = environment_from_rows(
                    validation_rows, max(budgets)
                )
                policy = SupervisedStrategy(model, name, seed)
                trace = collect_trace(environment, policy, max(budgets))

                for budget in budgets:
                    findings = sum(r["label"] for r in trace[:budget])
                    scores.append(findings)
                    details.append({
                        "strategy": name,
                        "candidate": index,
                        "parameters": json.dumps(parameters),
                        "budget": budget,
                        "seed": seed,
                        "findings": findings,
                    })

            score = float(np.mean(scores))
            logs.append({
                "strategy": name,
                "candidate": index,
                "parameters": json.dumps(parameters),
                "validation_mean_findings": score,
            })
            print(
                f"{name} {parameters}: "
                f"inner-validation mean findings = {score:.4f}",
                flush=True,
            )

            if score > best_score:
                best_score = score
                best_parameters = dict(parameters)

        # Refit the selected setting on the whole history
        final = build_model(name, best_parameters).fit(x_history, y_history)
        final_models[name] = final

        if name == "logistic_l2":
            joblib.dump(final, out_dir / "logistic_l2.joblib")
        else:
            final.save_model(out_dir / "xgboost.json")

        selections[name] = {
            "parameters": best_parameters,
            "validation_mean_findings": best_score,
        }

    write_csv(out_dir / "validation_summary.csv", logs)
    write_csv(out_dir / "validation_details.csv", details)

    # Logistic coefficients and XGBoost importances per feature
    coefficients = final_models["logistic_l2"].coef_[0]
    importances = final_models["xgboost"].feature_importances_
    effects = []

    for i, name in enumerate(FEATURE_NAMES):
        effects.append({
            "feature": name,
            "logistic_coefficient": float(coefficients[i]),
            "xgboost_importance": float(importances[i]),
        })

    write_csv(out_dir / "feature_effects.csv", effects)

    metadata = {
        "grids": grids,
        "selected_models": selections,
        "feature_names": list(FEATURE_NAMES),
        "split_summary": {
            "inner_train": split_summary(train_rows),
            "inner_validation": split_summary(validation_rows),
            "final_refit_history": split_summary(history),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    metadata_path = out_dir / "training_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    return metadata


def load_models(project_dir):
    out_dir = Path(project_dir) / "results/supervised"
    model_lr = joblib.load(out_dir / "logistic_l2.joblib")
    model_xgb = xgb_classifier()()
    model_xgb.load_model(out_dir / "xgboost.json")

    return {"logistic_l2": model_lr, "xgboost": model_xgb}


def evaluate(project_dir, seed=42):
    project_dir = Path(project_dir)
    out_dir = project_dir / "results/supervised"
    dqn_dir = project_dir / "results/dqn"
    models = load_models(project_dir)

    # Saved results of the five DQN-stage strategies
    summaries = []
    traces = []

    with (dqn_dir / "evaluation_summary.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            summaries.append({
                "strategy": r["strategy"],
                "budget": int(r["budget"]),
                "findings": int(r["findings"]),
                "reviewed_patterns": int(r["reviewed_patterns"]),
            })

    with (dqn_dir / "evaluation_trace.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            q_value = r.pop("q_value")
            traces.append({**r, "risk_score": "", "q_value": q_value})

    # Add both supervised models
    for budget in BUDGETS:
        for name in ["logistic_l2", "xgboost"]:
            policy = SupervisedStrategy(models[name], name, seed)
            environment = load_review_environment(
                project_dir / "data/processed", budget
            )
            records = collect_trace(environment, policy, budget)
            traces.extend(records)
            summaries.append({
                "strategy": name,
                "budget": budget,
                "findings": sum(r["label"] for r in records),
                "reviewed_patterns": len({r["pattern"] for r in records}),
            })

    write_csv(out_dir / "seven_strategy_summary.csv", summaries)
    write_csv(out_dir / "seven_strategy_trace.csv", traces)

    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate"])
    parser.add_argument(
        "--project-dir", type=Path, default=Path(__file__).resolve().parent
    )
    args = parser.parse_args()

    if args.stage == "train":
        metadata = train(args.project_dir)

        for name, spec in metadata["selected_models"].items():
            print(f"Selected {name}: {spec['parameters']}")
    else:
        for row in evaluate(args.project_dir):
            print(
                f"{row['strategy']}: budget = {row['budget']}, "
                f"findings = {row['findings']}"
            )
