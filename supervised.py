"""Frozen supervised ranking from six scanner outputs, with no label features."""

import math
import random
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

from review_environment import Candidate, SCANNERS

STATES = ("0", "1", "N/A")
FEATURE_NAMES = tuple(f"{scanner}={value}" for scanner in SCANNERS for value in STATES)


def xgb_classifier():

    # These macOS wheels link different OpenMP runtimes. Do not mix training
    # or inference with torch in the same interpreter; use the standalone CLI.
    if sys.platform == "darwin" and "torch" in sys.modules:
        raise RuntimeError(
            "Run XGBoost in a separate process: python run_supervised.py train/evaluate"
        )

    from xgboost import XGBClassifier

    return XGBClassifier


def encode_patterns(patterns):
    """Fixed 18-column schema, including N/A as an explicit categorical state."""
    patterns = list(patterns)
    output = np.zeros((len(patterns), len(FEATURE_NAMES)), dtype=np.float64)

    for row_index, pattern in enumerate(patterns):
        Candidate("feature-validation", pattern)

        for scanner_index, value in enumerate(pattern):
            output[row_index, scanner_index * 3 + STATES.index(value)] = 1.0

    return output


def training_arrays(rows):
    # Deliberately whitelist pattern only: addresses/groups/annotations are excluded.
    x = encode_patterns(tuple(r["pattern"].split("|")) for r in rows)
    labels = [str(r["true_positive"]) for r in rows]

    if any(value not in {"0", "1"} for value in labels):
        raise ValueError("Missing historical label is not a negative")

    y = np.array([int(value) for value in labels], dtype=np.int64)

    if set(y) != {0, 1}:
        raise ValueError("Training requires both label classes")

    return x, y


def build_model(name, parameters, seed=498):

    if name == "logistic_l2":
        # sklearn >=1.8 uses l1_ratio=0 to specify L2 without deprecated penalty.
        return LogisticRegression(
            C=parameters["C"],
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=3000,
            tol=1e-8,
            class_weight=None,
            random_state=seed,
        )

    if name == "xgboost":
        return xgb_classifier()(
            objective="binary:logistic",
            tree_method="hist",
            device="cpu",
            max_depth=parameters["max_depth"],
            n_estimators=100,
            learning_rate=0.05,
            min_child_weight=1.0,
            reg_lambda=10.0,
            reg_alpha=0.0,
            scale_pos_weight=1.0,
            subsample=1.0,
            colsample_bytree=1.0,
            eval_metric="logloss",
            n_jobs=2,
            random_state=seed,
        )

    raise ValueError(f"Unknown supervised model: {name}")


class SupervisedStrategy:
    """Rank by frozen model scores; tied patterns then within-pattern IDs random.

    predict_proba is used as a ranking score, not claimed to be calibrated.
    No fitting or updating occurs on evaluation feedback.
    """

    def __init__(self, model, name, seed=42):

        if name not in {"logistic_l2", "xgboost"}:
            raise ValueError("Unknown strategy name")

        self.model, self.name = model, name
        self._rng = random.Random(seed)
        self._scores = {}
        self.last_score = None

    def select(self, observation):

        if observation.done:
            raise RuntimeError("No review remains")

        patterns = sorted({c.pattern for c in observation.candidates})
        missing = [p for p in patterns if p not in self._scores]

        if missing:
            classes = list(self.model.classes_)

            if classes != [0, 1]:
                raise ValueError("Expected binary model classes 0 and 1")

            probabilities = self.model.predict_proba(encode_patterns(missing))[:, 1]

            if not np.all(np.isfinite(probabilities)) or np.any(
                (probabilities < 0) | (probabilities > 1)
            ):
                raise ValueError("Model produced invalid ranking scores")

            self._scores.update(zip(missing, map(float, probabilities)))

        maximum = max(self._scores[p] for p in patterns)
        best = [
            p
            for p in patterns
            if math.isclose(self._scores[p], maximum, rel_tol=1e-12, abs_tol=0.0)
        ]
        chosen = self._rng.choice(best)
        self.last_score = self._scores[chosen]
        addresses = sorted(c.address for c in observation.candidates if c.pattern == chosen)

        return self._rng.choice(addresses)

    def update(self, result):
        return None
