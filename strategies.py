"""Review-order strategies.

Each strategy sees only the observation, never hidden labels.
"""

import csv
import math
from pathlib import Path
import random


# Uniform over remaining contracts, not over scanner patterns
class RandomStrategy:
    name = "random"

    def __init__(self, seed=42):
        self.seed = seed
        self._rng = random.Random(seed)

    def select(self, observation):
        return self._rng.choice(observation.candidates).address

    def update(self, result):
        pass


# (positives, negatives) for each scanner pattern
def counts_from_rows(rows):
    counts = {}

    for row in rows:
        pattern = tuple(row["pattern"].split("|"))
        positives, negatives = counts.get(pattern, (0, 0))
        label = int(row["true_positive"])
        counts[pattern] = (positives + label, negatives + 1 - label)

    return counts


# Pattern counts from the history labels; evaluation labels are never read
def load_history_counts(processed_dir):
    with (Path(processed_dir) / "history.csv").open(newline="") as f:
        return counts_from_rows(csv.DictReader(f))


# Rank patterns by the history-only Beta posterior mean and never update.
# Ties between patterns, and the contract within the chosen pattern, are
# broken uniformly.
class StaticStrategy:
    name = "static"

    def __init__(self, history_counts, seed=42, alpha=1.0, beta=1.0):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.seed = seed
        self._history_counts = dict(history_counts)
        self._counts = dict(history_counts)
        self._rng = random.Random(seed)

    def initial_score(self, pattern):
        positives, negatives = self._history_counts.get(pattern, (0, 0))
        total = self.alpha + self.beta + positives + negatives

        return (self.alpha + positives) / total

    def posterior_parameters(self, pattern):
        positives, negatives = self._counts.get(pattern, (0, 0))

        return self.alpha + positives, self.beta + negatives

    def score(self, pattern):
        alpha, beta = self.posterior_parameters(pattern)

        return alpha / (alpha + beta)

    def best_patterns(self, observation, initial=False):
        patterns = sorted({c.pattern for c in observation.candidates})
        scoring = self.initial_score if initial else self.score
        scores = {p: scoring(p) for p in patterns}
        best = max(scores.values())

        return tuple(
            p for p in patterns if math.isclose(scores[p], best, rel_tol=1e-12)
        )

    def select(self, observation):
        pattern = self._rng.choice(self.best_patterns(observation))
        addresses = sorted(
            c.address for c in observation.candidates if c.pattern == pattern
        )

        return self._rng.choice(addresses)

    def update(self, result):
        pass


# Same start as static, but update the reviewed pattern after every review
class GreedyStrategy(StaticStrategy):
    name = "greedy"

    def update(self, result):
        positives, negatives = self._counts.get(result.pattern, (0, 0))
        positives += result.label
        negatives += 1 - result.label
        self._counts[result.pattern] = (positives, negatives)


# Draw once from each pattern's Beta posterior and review the largest draw
class ThompsonStrategy(GreedyStrategy):
    name = "thompson"

    def __init__(self, history_counts, seed=42, alpha=1.0, beta=1.0):
        super().__init__(history_counts, seed, alpha, beta)
        self.last_draws = {}

    def select(self, observation):
        patterns = sorted({c.pattern for c in observation.candidates})
        draws = {}

        for p in patterns:
            draws[p] = self._rng.betavariate(*self.posterior_parameters(p))

        self.last_draws = draws

        # Pick a pattern with the largest draw, then a contract inside it
        maximum = max(draws.values())
        best = [p for p in patterns if draws[p] == maximum]
        pattern = self._rng.choice(best)
        addresses = sorted(
            c.address for c in observation.candidates if c.pattern == pattern
        )

        return self._rng.choice(addresses)
