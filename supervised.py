"""Supervised rankers on the six scanner outputs.

Scores are fixed after training; feedback during evaluation is ignored.
"""

import math
import random

import numpy as np
from sklearn.linear_model import LogisticRegression

from review_environment import SCANNERS

STATES = ("0", "1", "N/A")
FEATURE_NAMES = tuple(
    f"{scanner}={value}" for scanner in SCANNERS for value in STATES
)


def xgb_classifier():
    # Imported here so XGBoost never loads into a process that uses PyTorch:
    # on macOS their OpenMP runtimes conflict
    from xgboost import XGBClassifier

    return XGBClassifier


# 18 one-hot columns: each scanner is 0, 1 or N/A
def encode_patterns(patterns):
    patterns = list(patterns)
    x = np.zeros((len(patterns), len(FEATURE_NAMES)), dtype=np.float64)

    for i, pattern in enumerate(patterns):
        for j, value in enumerate(pattern):
            x[i, j * 3 + STATES.index(value)] = 1.0

    return x


def training_arrays(rows):
    x = encode_patterns(tuple(r["pattern"].split("|")) for r in rows)
    y = np.array([int(r["true_positive"]) for r in rows], dtype=np.int64)

    return x, y


def build_model(name, parameters, seed=498):
    if name == "logistic_l2":
        return LogisticRegression(
            C=parameters["C"],
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=3000,
            tol=1e-8,
            random_state=seed,
        )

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


# Review the pattern with the highest model score; feedback is ignored.
# Ties between patterns, and the contract within the chosen pattern, are
# broken uniformly.
class SupervisedStrategy:
    def __init__(self, model, name, seed=42):
        self.model = model
        self.name = name
        self._rng = random.Random(seed)
        self._scores = {}
        self.last_score = None

    def select(self, observation):
        patterns = sorted({c.pattern for c in observation.candidates})
        missing = [p for p in patterns if p not in self._scores]

        # Score each pattern once, the first time it appears
        if missing:
            x = encode_patterns(missing)
            probabilities = self.model.predict_proba(x)[:, 1]
            self._scores.update(zip(missing, map(float, probabilities)))

        maximum = max(self._scores[p] for p in patterns)
        best = []

        for p in patterns:
            if math.isclose(self._scores[p], maximum, rel_tol=1e-12):
                best.append(p)

        chosen = self._rng.choice(best)
        self.last_score = self._scores[chosen]
        addresses = sorted(
            c.address for c in observation.candidates if c.pattern == chosen
        )

        return self._rng.choice(addresses)

    def update(self, result):
        pass
