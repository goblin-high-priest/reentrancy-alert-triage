"""Review simulator.

Strategies see scanner patterns, never unreviewed labels.
"""

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

SCANNERS = (
    "oyente",
    "mythril",
    "securify1",
    "securify2",
    "smartian",
    "sailfish",
)


@dataclass(frozen=True)
class Candidate:
    address: str
    pattern: tuple[str, ...]


@dataclass(frozen=True)
class ReviewResult:
    step: int
    address: str
    pattern: tuple[str, ...]
    label: int
    cumulative_findings: int
    remaining_budget: int
    remaining_candidates: int
    done: bool

    def to_record(self):
        return {**asdict(self), "pattern": "|".join(self.pattern)}


@dataclass(frozen=True)
class ReviewObservation:
    candidates: tuple[Candidate, ...]
    completed_reviews: tuple[ReviewResult, ...]
    total_budget: int
    remaining_budget: int

    @property
    def done(self):
        return self.remaining_budget == 0 or len(self.candidates) == 0


class BudgetExhaustedError(RuntimeError):
    pass


# Each review costs one unit of budget and reveals exactly one label
class ReviewEnvironment:
    def __init__(self, candidates, labels, budget):
        self._labels = dict(labels)
        self._remaining = {
            c.address: c for c in sorted(candidates, key=lambda c: c.address)
        }
        self._budget = budget
        self._results = []
        self._findings = 0

    def observe(self):
        return ReviewObservation(
            candidates=tuple(self._remaining.values()),
            completed_reviews=tuple(self._results),
            total_budget=self._budget,
            remaining_budget=self._budget - len(self._results),
        )

    def review(self, address):
        if address not in self._remaining:
            raise ValueError(f"{address} is not in the remaining pool")

        if len(self._results) >= self._budget:
            raise BudgetExhaustedError("Review budget is exhausted")

        # Reveal the label only for the reviewed contract
        candidate = self._remaining.pop(address)
        label = self._labels.pop(address)
        self._findings += label

        step = len(self._results) + 1
        result = ReviewResult(
            step=step,
            address=address,
            pattern=candidate.pattern,
            label=label,
            cumulative_findings=self._findings,
            remaining_budget=self._budget - step,
            remaining_candidates=len(self._remaining),
            done=step == self._budget or not self._remaining,
        )
        self._results.append(result)

        return result

    @property
    def results(self):
        return tuple(self._results)


# Build a simulator from rows with address, pattern and true_positive columns
def environment_from_rows(rows, budget):
    candidates = [
        Candidate(r["address"], tuple(r["pattern"].split("|"))) for r in rows
    ]
    labels = {r["address"]: int(r["true_positive"]) for r in rows}

    return ReviewEnvironment(candidates, labels, budget)


# Every evaluation contract's address, pattern and label (no code group)
def load_evaluation_rows(processed_dir):
    processed_dir = Path(processed_dir)

    with (processed_dir / "evaluation_features.csv").open(newline="") as f:
        patterns = {r["address"]: r["pattern"] for r in csv.DictReader(f)}

    with (processed_dir / "evaluation_labels.csv").open(newline="") as f:
        return [
            {**r, "pattern": patterns[r["address"]]} for r in csv.DictReader(f)
        ]


def load_review_environment(processed_dir, budget):
    return environment_from_rows(load_evaluation_rows(processed_dir), budget)
