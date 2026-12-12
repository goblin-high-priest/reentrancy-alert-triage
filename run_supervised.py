"""Select supervised hyperparameters inside history, refit, then evaluate."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupShuffleSplit

from review_environment import Candidate, ReviewEnvironment, load_review_environment
from strategies import load_history_counts
from supervised import (
    FEATURE_NAMES,
    SupervisedStrategy,
    build_model,
    training_arrays,
    xgb_classifier,
)

# Small predeclared grids. Earlier entry wins ties (stronger L2/shallower tree).
DEFAULT_GRIDS = {
    "logistic_l2": [{"C": value} for value in (0.01, 0.1, 1.0, 10.0)],
    "xgboost": [{"max_depth": depth} for depth in (1, 2, 3)],
}
BUDGETS = (25, 50, 100)
VALIDATION_SEEDS = (101, 102, 103)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def environment_from_rows(rows, budget):
    return ReviewEnvironment(
        [Candidate(r["address"], tuple(r["pattern"].split("|"))) for r in rows],
        {r["address"]: int(r["true_positive"]) for r in rows},
        budget,
    )


def collect_trace(environment, policy, budget):
    records = []

    while not (observation := environment.observe()).done:
        address = policy.select(observation)
        result = environment.review(address)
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


def fit_checked(model, x, y):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y)

    return model


def train(project_dir, grids=None, budgets=BUDGETS, validation_seeds=VALIDATION_SEEDS):
    root = Path(project_dir)
    out = root / "results/supervised"
    out.mkdir(parents=True, exist_ok=True)
    processed = root / "data/processed"
    load_history_counts(processed)  # Hash/schema check of history only.

    with (processed / "history.csv").open(newline="") as f:
        history = list(csv.DictReader(f))

    train_rows, validation_rows = history_partition(history)

    if len(validation_rows) < max(budgets):
        raise ValueError("Validation pool is smaller than the requested budget")

    assignments = [
        {"address": r["address"], "code_group": r["code_group"], "split": split}
        for split, rows in [("train", train_rows), ("validation", validation_rows)]
        for r in rows
    ]
    write_csv(out / "inner_split.csv", assignments)
    x_train, y_train = training_arrays(train_rows)
    x_history, y_history = training_arrays(history)
    grids = DEFAULT_GRIDS if grids is None else grids
    started = time.perf_counter()
    logs, details, selections, final_models = [], [], {}, {}

    for name, candidates in grids.items():
        best_score, best_parameters = -float("inf"), None

        for index, parameters in enumerate(candidates):
            model = fit_checked(build_model(name, parameters), x_train, y_train)
            scores = []

            for seed in validation_seeds:
                # Fixed scores do not depend on budget; prefixes are equivalent.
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

        if best_parameters is None:
            raise ValueError("Empty parameter grid")

        # Hyperparameters frozen before refitting on all original historical rows.
        final = fit_checked(build_model(name, best_parameters), x_history, y_history)
        final_models[name] = final
        filename = f"{name}.joblib" if name == "logistic_l2" else f"{name}.json"

        if name == "logistic_l2":
            joblib.dump(final, out / filename)
        else:
            final.save_model(out / filename)

        selections[name] = {
            "parameters": best_parameters,
            "validation_mean_findings": best_score,
            "full_model_parameters": {
                key: (str(value) if isinstance(value, float) and not np.isfinite(value) else value)
                for key, value in final.get_params().items()
            },
            "filename": filename,
            "sha256": sha(out / filename),
        }

    write_csv(out / "validation_summary.csv", logs)
    write_csv(out / "validation_details.csv", details)

    if set(final_models) == {"logistic_l2", "xgboost"}:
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
        "training_seed": 498,
        "split_seed": 498,
        "validation_group_fraction": 0.2,
        "budgets": list(budgets),
        "validation_seeds": list(validation_seeds),
        "selection_rule": (
            "Mean cumulative findings across validation budgets and seeds; first candidate wins"
            " ties."
        ),
        "selected_models": selections,
        "feature_names": list(FEATURE_NAMES),
        "feature_encoding": (
            "Six scanner states, each encoded with three fixed one-hot columns: 0, 1, N/A."
        ),
        "training_input_files": [
            "data/processed/history.csv",
            "data/processed/split_manifest.json",
        ],
        "history_sha256": sha(processed / "history.csv"),
        "inner_split_sha256": sha(out / "inner_split.csv"),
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
        "refit": (
            "After selection, refit each model on the complete original history; no outer labels"
            " used."
        ),
        "imbalance_handling": (
            "No class weighting or oversampling; fixed ranking budget, no 0.5 threshold."
        ),
        "tie_rule": (
            "Uniform over tied highest-score patterns, then uniform within selected pattern; scores"
            " never update."
        ),
        "versions": {
            "sklearn": sklearn.__version__,
            "xgboost": importlib.metadata.version("xgboost"),
            "numpy": np.__version__,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "code_checksums": {
            name: sha(root / name)
            for name in [
                "supervised.py",
                "run_supervised.py",
                "review_environment.py",
                "strategies.py",
            ]
        },
        "limitations": [
            (
                f"Only {sum(int(r['true_positive']) for r in validation_rows)} inner-validation"
                " positives; tuning is fragile."
            ),
            "Probability outputs are used for ranking and are not demonstrated to be calibrated.",
            (
                "Identical six-scanner patterns still have identical scores; within-pattern"
                " ordering remains random."
            ),
            "The outer benchmark was previously inspected; this is not a new blind test.",
        ],
    }
    (out / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )

    return metadata


def load_models(project_dir):
    root = Path(project_dir)
    out = root / "results/supervised"
    metadata = json.loads((out / "training_metadata.json").read_text())

    if sha(root / "data/processed/history.csv") != metadata["history_sha256"]:
        raise ValueError("Historical data changed after training")

    if metadata["feature_names"] != list(FEATURE_NAMES):
        raise ValueError("Model feature schema mismatch")

    models = {}

    for name, spec in metadata["selected_models"].items():
        path = out / spec["filename"]

        if sha(path) != spec["sha256"]:
            raise ValueError("Supervised model checksum mismatch")

        if name == "logistic_l2":
            models[name] = joblib.load(path)  # Only our own checksum-verified artifact.
        elif name == "xgboost":
            model = xgb_classifier()()
            model.load_model(path)
            models[name] = model

    return models


def evaluate(project_dir, seed=42):
    # Keep native XGBoost and PyTorch runtimes in separate processes. Reuse the
    # verified five-policy artifacts rather than import torch into this process.
    root = Path(project_dir)
    out = root / "results/supervised"
    models = load_models(root)

    if set(models) != {"logistic_l2", "xgboost"}:
        raise ValueError("Seven-policy comparison requires both supervised models")

    dqn_dir = root / "results/dqn"
    dqn_metadata = json.loads((dqn_dir / "training_metadata.json").read_text())

    if sha(dqn_dir / "selected_model.pt") != dqn_metadata["model_sha256"]:
        raise ValueError("DQN model checksum mismatch")

    if sha(root / "data/processed/history.csv") != dqn_metadata["history_sha256"]:
        raise ValueError("DQN historical partition mismatch")

    old_meta = json.loads((dqn_dir / "evaluation_metadata.json").read_text())

    if old_meta["seed"] != seed or old_meta["budgets"] != list(BUDGETS):
        raise ValueError("Existing five-policy evaluation uses different seed/budgets")

    if old_meta["model_sha256"] != dqn_metadata["model_sha256"] or old_meta[
        "training_metadata_sha256"
    ] != sha(dqn_dir / "training_metadata.json"):
        raise ValueError("Existing DQN evaluation does not match its selected model")

    for name, expected in old_meta["prepared_input_checksums"].items():

        if sha(root / "data/processed" / name) != expected:
            raise ValueError("Existing comparison used different prepared inputs")

    for name, expected in old_meta["outputs"].items():

        if sha(dqn_dir / name) != expected:
            raise ValueError("Existing comparison output checksum mismatch")

    with (dqn_dir / "evaluation_summary.csv").open(newline="") as f:
        summaries = [
            {
                "strategy": r["strategy"],
                **{k: int(r[k]) for k in ["budget", "findings", "reviewed_patterns"]},
            }
            for r in csv.DictReader(f)
        ]

    with (dqn_dir / "evaluation_trace.csv").open(newline="") as f:
        traces = [
            {
                k: ("" if k == "risk_score" else r[k])
                for k in [
                    "strategy",
                    "budget",
                    "step",
                    "address",
                    "pattern",
                    "label",
                    "cumulative_findings",
                    "remaining_budget",
                    "remaining_candidates",
                    "done",
                    "risk_score",
                    "q_value",
                ]
            }
            for r in csv.DictReader(f)
        ]

    for budget in BUDGETS:
        policies = [
            SupervisedStrategy(models["logistic_l2"], "logistic_l2", seed),
            SupervisedStrategy(models["xgboost"], "xgboost", seed),
        ]

        for policy in policies:
            records = collect_trace(
                load_review_environment(root / "data/processed", budget), policy, budget
            )
            traces.extend(records)
            summaries.append(
                {
                    "strategy": policy.name,
                    "budget": budget,
                    "findings": sum(r["label"] for r in records),
                    "reviewed_patterns": len({r["pattern"] for r in records}),
                }
            )

    write_csv(out / "seven_strategy_summary.csv", summaries)
    write_csv(out / "seven_strategy_trace.csv", traces)
    metadata = {
        "seed": seed,
        "budgets": list(BUDGETS),
        "independent_run_per_budget": True,
        "supervised_training_metadata_sha256": sha(out / "training_metadata.json"),
        "supervised_model_checksums": {
            name: sha(out / name) for name in ["logistic_l2.joblib", "xgboost.json"]
        },
        "dqn_model_sha256": sha(dqn_dir / "selected_model.pt"),
        "dqn_training_metadata_sha256": sha(dqn_dir / "training_metadata.json"),
        "five_policy_evaluation_metadata_sha256": sha(dqn_dir / "evaluation_metadata.json"),
        "execution": (
            "Supervised policies run in an interpreter without torch. Five previous policy traces"
            " reused only after model/data/output/seed/budget checksum checks."
        ),
        "prepared_input_checksums": {
            name: sha(root / "data/processed" / name)
            for name in [
                "history.csv",
                "evaluation_features.csv",
                "evaluation_labels.csv",
                "split_manifest.json",
            ]
        },
        "output_checksums": {
            name: sha(out / name)
            for name in ["seven_strategy_summary.csv", "seven_strategy_trace.csv"]
        },
        "warning": (
            "Single previously inspected outer benchmark and seed; no conclusions of overall"
            " superiority."
        ),
    }
    (out / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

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
