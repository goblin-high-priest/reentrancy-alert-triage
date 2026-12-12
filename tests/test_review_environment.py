import csv
from dataclasses import FrozenInstanceError, asdict

import pytest

from review_environment import (
    Candidate,
    ReviewEnvironment,
    SCANNERS,
    load_review_environment,
    BudgetExhaustedError,
)
from strategies import RandomStrategy
from run_demo import run_session

PATTERN = ("1", "0", "N/A", "0", "0", "0")


def pool():
    return [Candidate(str(i), PATTERN) for i in range(10)]


def environment(budget=5, flip=False):
    return ReviewEnvironment(
        pool(), {str(i): int((i % 2 == 0) != flip) for i in range(10)}, budget
    )


def test_observation_hides_unreviewed_labels_and_source_metadata():
    env = environment()
    before = env.observe()
    assert before.completed_reviews == ()
    assert all(
        set(asdict(c)) == {"address", "pattern"} for c in before.candidates
    )
    result = env.review("0")
    after = env.observe()
    assert after.completed_reviews == (result,)
    assert result.label == 1
    assert len(after.candidates) == 9
    assert "0" not in {c.address for c in after.candidates}
    assert len(before.candidates) == 10

    with pytest.raises(FrozenInstanceError):
        before.candidates[0].address = "changed"


def test_a_contract_cannot_be_reviewed_twice():
    env = environment()
    env.review("0")
    before = env.observe()

    with pytest.raises(ValueError):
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
        with pytest.raises(BudgetExhaustedError):
            env.review(env.observe().candidates[0].address)


def test_sessions_are_independent():
    first = environment()
    second = environment()
    first.review("0")
    assert len(second.observe().candidates) == 10


def test_random_is_reproducible_and_unaffected_by_hidden_outcomes():
    original = run_session(environment(), RandomStrategy(42))
    repeat = run_session(environment(), RandomStrategy(42))
    flipped = run_session(environment(flip=True), RandomStrategy(42))
    assert original == repeat
    assert [r.address for r in original] == [r.address for r in flipped]
    assert all(a.label != b.label for a, b in zip(original, flipped))


def test_loader_drops_the_code_group(tmp_path):
    tables = {
        "evaluation_features.csv": {
            "address": "0",
            **dict(zip(SCANNERS, PATTERN)),
            "pattern": "|".join(PATTERN),
            "code_group": "group-a",
        },
        "evaluation_labels.csv": {"address": "0", "true_positive": "1"},
    }

    for name, row in tables.items():
        with (tmp_path / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)

    env = load_review_environment(tmp_path, 1)
    assert env.observe().candidates == (Candidate("0", PATTERN),)
    assert env.review("0").label == 1
