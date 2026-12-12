"""Selection policies consume observations, never the hidden label table."""

import random
import hashlib
import json
import math
from pathlib import Path

from review_environment import Candidate, SCANNERS, ReviewObservation, ReviewResult, _read_csv


class RandomStrategy:
    """Uniform selection over remaining contracts, not over scanner patterns."""

    name = "random"

    def __init__(self, seed: int = 42):
        self.seed = seed
        self._rng = random.Random(seed)

    def select(self, observation: ReviewObservation) -> str:

        if observation.done:
            raise RuntimeError("No valid review remains: budget or candidate pool exhausted")

        return self._rng.choice(observation.candidates).address

    def update(self, result: ReviewResult):
        """Random selection deliberately does not learn from review outcomes."""
        return None


def load_history_counts(processed_dir):
    """Read ONLY the historical labels; never read evaluation labels here.

    Counts are (positives, negatives) per scanner pattern. All historical
    patterns are retained, including those with zero positives.
    """
    root = Path(processed_dir)
    path = root / "history.csv"
    manifest = json.loads((root / "split_manifest.json").read_text())
    expected = manifest.get("output_checksums", {}).get("history.csv")

    if not expected or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Prepared file checksum mismatch: history.csv")

    rows = _read_csv(path, {"address", *SCANNERS, "pattern", "code_group", "true_positive"})
    counts, seen = {}, set()

    for row in rows:
        pattern = tuple(row[s] for s in SCANNERS)
        Candidate(row["address"], pattern)  # Validate the candidate schema.

        if row["address"] in seen:
            raise ValueError("Duplicate historical address")

        seen.add(row["address"])

        if row["pattern"] != "|".join(pattern):
            raise ValueError("Historical pattern disagrees with scanner columns")

        if row["true_positive"] not in {"0", "1"}:
            raise ValueError("Historical labels must be 0 or 1")

        positives, negatives = counts.get(pattern, (0, 0))
        label = int(row["true_positive"])
        counts[pattern] = (positives + label, negatives + 1 - label)

    return counts


class StaticStrategy:
    """Rank nonempty patterns by a fixed historical Beta posterior mean.

    Tied best patterns are sampled uniformly, then one remaining contract in
    that pattern is sampled uniformly. This differs from RandomStrategy,
    which samples uniformly over all remaining contracts.
    """

    name = "static"

    def __init__(self, history_counts, seed=42, alpha=1.0, beta=1.0):

        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
            for v in (alpha, beta)
        ):
            raise ValueError("Beta prior parameters must be finite and positive")

        self.alpha, self.beta, self.seed = float(alpha), float(beta), seed
        self._history_counts = {}

        for pattern, counts in history_counts.items():
            Candidate("pattern-validation", pattern)

            if len(counts) != 2 or any(type(n) is not int or n < 0 for n in counts):
                raise ValueError(
                    "History counts must be nonnegative integer (positive, negative) pairs"
                )

            self._history_counts[pattern] = tuple(counts)

        self._counts = dict(self._history_counts)
        self._rng = random.Random(seed)

    def initial_score(self, pattern):
        positives, negatives = self._history_counts.get(pattern, (0, 0))

        return (self.alpha + positives) / (self.alpha + self.beta + positives + negatives)

    def score(self, pattern):
        alpha, beta = self.posterior_parameters(pattern)

        return alpha / (alpha + beta)

    def posterior_parameters(self, pattern):
        positives, negatives = self._counts.get(pattern, (0, 0))

        return self.alpha + positives, self.beta + negatives

    def best_patterns(self, observation, initial=False):
        patterns = sorted({c.pattern for c in observation.candidates})

        if observation.done:
            raise RuntimeError("No valid review remains: budget or candidate pool exhausted")

        scoring = self.initial_score if initial else self.score
        scores = {p: scoring(p) for p in patterns}
        best = max(scores.values())

        # Treat only numerical roundoff as a tie, not meaningfully lower scores.
        return tuple(
            p for p in patterns if math.isclose(scores[p], best, rel_tol=1e-12, abs_tol=0.0)
        )

    def select(self, observation):
        pattern = self._rng.choice(self.best_patterns(observation))
        available = sorted((c.address for c in observation.candidates if c.pattern == pattern))

        return self._rng.choice(available)

    def update(self, result):
        """Static estimates remain fixed even after receiving review feedback."""
        return None


class GreedyStrategy(StaticStrategy):
    """Update the selected pattern after each revealed review, then re-rank."""

    name = "greedy"

    def __init__(self, history_counts, seed=42, alpha=1.0, beta=1.0):
        super().__init__(history_counts, seed, alpha, beta)
        self._updated_addresses = set()

    def update(self, result):

        if result.address in self._updated_addresses:
            raise ValueError("This review feedback has already been applied")

        if type(result.label) is not int or result.label not in (0, 1):
            raise ValueError("Review label must be an integer 0 or 1")

        Candidate(result.address, result.pattern)
        positives, negatives = self._counts.get(result.pattern, (0, 0))
        self._counts[result.pattern] = (positives + result.label, negatives + 1 - result.label)
        self._updated_addresses.add(result.address)


class ThompsonStrategy(GreedyStrategy):
    """One independent Beta draw per nonempty pattern, then choose the maximum.

    Posterior updates are identical to greedy, but selection uses a fresh draw
    rather than the posterior mean. The draw is not an observed success rate.
    """

    name = "thompson"

    def __init__(self, history_counts, seed=42, alpha=1.0, beta=1.0):
        super().__init__(history_counts, seed, alpha, beta)
        self._last_draws = {}

    @property
    def last_draws(self):
        """Copy of the most recent selection's draws, for read-only diagnostics."""
        return dict(self._last_draws)

    def select(self, observation):

        if observation.done:
            raise RuntimeError("No valid review remains: budget or candidate pool exhausted")

        patterns = sorted({c.pattern for c in observation.candidates})
        draws = {p: self._rng.betavariate(*self.posterior_parameters(p)) for p in patterns}
        self._last_draws = draws
        maximum = max(draws.values())
        pattern = self._rng.choice([p for p in patterns if draws[p] == maximum])
        available = sorted(c.address for c in observation.candidates if c.pattern == pattern)

        return self._rng.choice(available)
