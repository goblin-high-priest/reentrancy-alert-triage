"""A label-hiding API for sequential review of already-flagged contracts.

This is a simulation using author-provided labels, not an exploit verifier.
Python privacy is an API convention, not a security boundary: policies receive
only ReviewObservation, never the environment, label table or dataset paths.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

SCANNERS = ("oyente", "mythril", "securify1", "securify2", "smartian", "sailfish")


@dataclass(frozen=True)
class Candidate:
    """Only the identifier and scanner pattern are visible to a policy."""

    address: str
    pattern: tuple[str, ...]

    def __post_init__(self):

        if not isinstance(self.address, str) or not self.address.strip():
            raise ValueError("Candidate address must be a non-empty string")

        if not isinstance(self.pattern, tuple) or len(self.pattern) != len(SCANNERS):
            raise ValueError("Pattern must be a tuple of six scanner outputs")

        if not all(value in {"0", "1", "N/A"} for value in self.pattern):
            raise ValueError("Scanner outputs must be strings: 0, 1, or N/A")

        if "1" not in self.pattern:
            raise ValueError("The review pool must contain only flagged contracts")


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
        return {
            "step": self.step,
            "address": self.address,
            "pattern": "|".join(self.pattern),
            "label": self.label,
            "cumulative_findings": self.cumulative_findings,
            "remaining_budget": self.remaining_budget,
            "remaining_candidates": self.remaining_candidates,
            "done": self.done,
        }


@dataclass(frozen=True)
class ReviewObservation:
    candidates: tuple[Candidate, ...]
    completed_reviews: tuple[ReviewResult, ...]
    total_budget: int
    remaining_budget: int

    @property
    def done(self):
        return self.remaining_budget == 0 or len(self.candidates) == 0


class DuplicateReviewError(ValueError):
    pass


class UnknownContractError(KeyError):
    pass


class BudgetExhaustedError(RuntimeError):
    pass


class ReviewEnvironment:
    """Each successful review costs one unit and reveals exactly one label."""

    def __init__(self, candidates: Iterable[Candidate], labels: Mapping[str, int], budget: int):

        if type(budget) is not int or budget < 0:
            raise ValueError("Budget must be a non-negative integer")

        candidates = tuple(candidates)

        if not all(isinstance(item, Candidate) for item in candidates):
            raise TypeError("Candidates must be Candidate objects")

        addresses = [item.address for item in candidates]

        if len(set(addresses)) != len(addresses):
            raise ValueError("Duplicate candidate addresses")

        if set(addresses) != set(labels):
            raise ValueError("Candidate and label addresses must match exactly")

        if any(type(value) is not int or value not in (0, 1) for value in labels.values()):
            raise ValueError("Every reference label must be an integer 0 or 1")

        self.__labels = dict(labels)
        self.__remaining = {
            item.address: item for item in sorted(candidates, key=lambda x: x.address)
        }
        self.__all_addresses = frozenset(addresses)
        self.__budget = budget
        self.__results: list[ReviewResult] = []
        self.__findings = 0

    def observe(self):
        return ReviewObservation(
            candidates=tuple(self.__remaining.values()),
            completed_reviews=tuple(self.__results),
            total_budget=self.__budget,
            remaining_budget=self.__budget - len(self.__results),
        )

    def review(self, address: str):

        # Validate before mutating state; rejected requests do not spend budget.
        if address not in self.__all_addresses:
            raise UnknownContractError(address)

        if address not in self.__remaining:
            raise DuplicateReviewError(f"{address} has already been reviewed")

        if len(self.__results) >= self.__budget:
            raise BudgetExhaustedError("Review budget is exhausted")

        candidate = self.__remaining.pop(address)
        label = self.__labels.pop(address)
        self.__findings += label
        step = len(self.__results) + 1
        remaining_budget = self.__budget - step
        result = ReviewResult(
            step=step,
            address=address,
            pattern=candidate.pattern,
            label=label,
            cumulative_findings=self.__findings,
            remaining_budget=remaining_budget,
            remaining_candidates=len(self.__remaining),
            done=remaining_budget == 0 or len(self.__remaining) == 0,
        )
        self.__results.append(result)

        return result

    @property
    def results(self):
        return tuple(self.__results)


def _read_csv(path, expected_columns):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        if (
            reader.fieldnames is None
            or len(reader.fieldnames) != len(expected_columns)
            or set(reader.fieldnames) != set(expected_columns)
        ):
            raise ValueError(f"Unexpected columns in {path.name}")

        rows = list(reader)

        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError(f"Malformed row in {path.name}")

        return rows


def load_review_environment(processed_dir: Path | str, budget: int):
    """Trusted loader; policies do not call this or receive its label table.

    Validate prepared-file hashes and schema, and discard code_group before
    constructing the policy-visible candidates. Raw label annotations and source
    audit metadata never enter the observation.
    """
    processed_dir = Path(processed_dir)
    manifest = json.loads((processed_dir / "split_manifest.json").read_text())

    for name in ("evaluation_features.csv", "evaluation_labels.csv"):
        actual = hashlib.sha256((processed_dir / name).read_bytes()).hexdigest()
        expected = manifest.get("output_checksums", {}).get(name)

        if not expected or actual != expected:
            raise ValueError(f"Prepared file checksum mismatch: {name}")

    feature_rows = _read_csv(
        processed_dir / "evaluation_features.csv", {"address", *SCANNERS, "pattern", "code_group"}
    )
    label_rows = _read_csv(processed_dir / "evaluation_labels.csv", {"address", "true_positive"})
    candidates = []

    for row in feature_rows:
        pattern = tuple(row[scanner] for scanner in SCANNERS)

        if row["pattern"] != "|".join(pattern):
            raise ValueError(f'Pattern disagrees with scanner columns: {row["address"]}')

        candidates.append(Candidate(row["address"], pattern))

    labels = {}

    for row in label_rows:

        if row["address"] in labels:
            raise ValueError("Duplicate label addresses")

        if row["true_positive"] not in {"0", "1"}:
            raise ValueError("Reference labels must be 0 or 1; missing is not negative")

        labels[row["address"]] = int(row["true_positive"])

    return ReviewEnvironment(candidates, labels, budget)
