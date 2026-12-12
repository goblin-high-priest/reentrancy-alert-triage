import csv
from dataclasses import FrozenInstanceError, asdict
import hashlib
import json

import pytest

from review_environment import (
    Candidate,
    ReviewEnvironment,
    SCANNERS,
    load_review_environment,
    DuplicateReviewError,
    UnknownContractError,
    BudgetExhaustedError,
)
from strategies import RandomStrategy
from run_demo import run_session

PATTERN = ("1", "0", "N/A", "0", "0", "0")


def pool():
    return [Candidate(str(i), PATTERN) for i in range(10)]


def environment(budget=5, flip=False):
    return ReviewEnvironment(pool(), {str(i): int((i % 2 == 0) != flip) for i in range(10)}, budget)


def test_observation_hides_unreviewed_labels_and_source_metadata():
    env = environment()
    before = env.observe()
    assert before.completed_reviews == ()
    assert all(set(asdict(c)) == {"address", "pattern"} for c in before.candidates)
    result = env.review("0")
    after = env.observe()
    assert after.completed_reviews == (result,)
    assert result.label == 1
    assert len(after.candidates) == 9
    assert "0" not in {c.address for c in after.candidates}
    # A previously returned snapshot remains unchanged.
    assert len(before.candidates) == 10

    with pytest.raises(FrozenInstanceError):
        before.candidates[0].address = "changed"


def test_invalid_and_duplicate_requests_do_not_spend_budget():
    env = environment()
    before = env.observe()

    with pytest.raises(UnknownContractError):
        env.review("unknown")

    assert env.observe() == before
    env.review("0")
    before = env.observe()

    with pytest.raises(DuplicateReviewError):
        env.review("0")

    assert env.observe() == before


@pytest.mark.parametrize("budget,expected", [(0, 0), (3, 3), (12, 10)])
def test_session_stops_at_budget_or_pool_exhaustion(budget, expected):
    env = environment(budget)
    results = run_session(env, RandomStrategy(42))
    assert len(results) == expected
    assert len({r.address for r in results}) == expected
    assert env.observe().done
    assert env.observe().remaining_budget == budget - expected

    if expected:
        assert results[-1].cumulative_findings == sum(r.label for r in results)

    if env.observe().candidates:
        before = env.observe()

        with pytest.raises(BudgetExhaustedError):
            env.review(before.candidates[0].address)

        assert env.observe() == before


def test_labels_are_copied_and_sessions_are_independent():
    labels = {"0": 1}
    env = ReviewEnvironment([Candidate("0", PATTERN)], labels, 1)
    labels["0"] = 0
    assert env.review("0").label == 1
    first, second = environment(), environment()
    first.review("0")
    assert len(second.observe().candidates) == 10


@pytest.mark.parametrize(
    "labels", [{"0": 1}, {str(i): "1" for i in range(10)}, {str(i): -1 for i in range(10)}]
)
def test_rejects_missing_or_invalid_reference_labels(labels):
    with pytest.raises(ValueError):
        ReviewEnvironment(pool(), labels, 5)


def test_rejects_duplicate_candidates():
    with pytest.raises(ValueError, match="Duplicate"):
        ReviewEnvironment([Candidate("0", PATTERN)] * 2, {"0": 1}, 1)


def test_random_is_reproducible_and_unaffected_by_hidden_outcomes():
    original = run_session(environment(), RandomStrategy(42))
    repeat = run_session(environment(), RandomStrategy(42))
    flipped = run_session(environment(flip=True), RandomStrategy(42))
    assert original == repeat
    assert [r.address for r in original] == [r.address for r in flipped]
    assert all(a.label != b.label for a, b in zip(original, flipped))


def prepared_files(tmp_path, extra_label=False, mismatch=False, missing_label=False):
    features = {
        "address": "0",
        **dict(zip(SCANNERS, PATTERN)),
        "pattern": "|".join(PATTERN),
        "code_group": "group-a",
    }

    if extra_label:
        features["true_positive"] = "1"

    if mismatch:
        features["pattern"] = "1|1|1|1|1|1"

    tables = {
        "evaluation_features.csv": features,
        "evaluation_labels.csv": {
            "address": "other" if missing_label else "0",
            "true_positive": "1",
        },
    }
    checksums = {}

    for name, row in tables.items():
        path = tmp_path / name

        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)

        checksums[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    (tmp_path / "split_manifest.json").write_text(json.dumps({"output_checksums": checksums}))


def test_loader_validates_and_discards_group_id(tmp_path):
    prepared_files(tmp_path)
    env = load_review_environment(tmp_path, 1)
    assert env.observe().candidates == (Candidate("0", PATTERN),)
    assert env.review("0").label == 1


@pytest.mark.parametrize(
    "option,message",
    [
        ("extra_label", "Unexpected columns"),
        ("mismatch", "Pattern disagrees"),
        ("missing_label", "match exactly"),
    ],
)
def test_loader_rejects_bad_schema_even_with_valid_hashes(tmp_path, option, message):
    prepared_files(tmp_path, **{option: True})

    with pytest.raises(ValueError, match=message):
        load_review_environment(tmp_path, 1)


def test_loader_rejects_modified_data(tmp_path):
    prepared_files(tmp_path)

    with (tmp_path / "evaluation_labels.csv").open("a") as f:
        f.write("unexpected,1\n")

    with pytest.raises(ValueError, match="checksum mismatch"):
        load_review_environment(tmp_path, 1)
