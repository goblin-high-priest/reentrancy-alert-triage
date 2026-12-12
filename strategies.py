"""Review-order strategies. Each one sees only the observation, never hidden labels."""

import csv
import math
from pathlib import Path
import random


class RandomStrategy:
    """Uniform over remaining contracts, not over scanner patterns."""

    name = "random"

    def __init__(self, seed=42):
        self.seed = seed
        self._rng = random.Random(seed)

    def select(self, observation):
        return self._rng.choice(observation.candidates).address

    def update(self, result):
        pass


def counts_from_rows(rows):
    """(positives, negatives) for each scanner pattern."""
    counts = {}

    for row in rows:
        pattern = tuple(row["pattern"].split("|"))
        positives, negatives = counts.get(pattern, (0, 0))
        label = int(row["true_positive"])
        counts[pattern] = (positives + label, negatives + 1 - label)

    return counts


def load_history_counts(processed_dir):
    """Pattern counts from the history labels; evaluation labels are never read."""

    with (Path(processed_dir) / "history.csv").open(newline="") as f:
        return counts_from_rows(csv.DictReader(f))


class StaticStrategy:
    """Rank patterns by the history-only Beta posterior mean and never update.

    Ties between patterns, and the contract within the chosen pattern, are broken uniformly.
    """

    name = "static"

    def __init__(self, history_counts, seed=42, alpha=1.0, beta=1.0):
        self.alpha, self.beta, self.seed = float(alpha), float(beta), seed
        self._history_counts = dict(history_counts)
        self._counts = dict(history_counts)
        self._rng = random.Random(seed)

    def initial_score(self, pattern):
        positives, negatives = self._history_counts.get(pattern, (0, 0))

        return (self.alpha + positives) / (self.alpha + self.beta + positives + negatives)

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

        return tuple(p for p in patterns if math.isclose(scores[p], best, rel_tol=1e-12))

    def select(self, observation):
        pattern = self._rng.choice(self.best_patterns(observation))
        available = sorted(c.address for c in observation.candidates if c.pattern == pattern)

        return self._rng.choice(available)

    def update(self, result):
        pass


class GreedyStrategy(StaticStrategy):
    """Same start as static, but update the reviewed pattern after every review."""

    name = "greedy"

    def update(self, result):
        positives, negatives = self._counts.get(result.pattern, (0, 0))
        self._counts[result.pattern] = (positives + result.label, negatives + 1 - result.label)


class ThompsonStrategy(GreedyStrategy):
    """Draw once from each pattern's Beta posterior and review the largest draw."""

    name = "thompson"

    def __init__(self, history_counts, seed=42, alpha=1.0, beta=1.0):
        super().__init__(history_counts, seed, alpha, beta)
        self.last_draws = {}

    def select(self, observation):
        patterns = sorted({c.pattern for c in observation.candidates})
        draws = {p: self._rng.betavariate(*self.posterior_parameters(p)) for p in patterns}
        self.last_draws = draws
        maximum = max(draws.values())
        pattern = self._rng.choice([p for p in patterns if draws[p] == maximum])
        available = sorted(c.address for c in observation.candidates if c.pattern == pattern)

        return self._rng.choice(available)
