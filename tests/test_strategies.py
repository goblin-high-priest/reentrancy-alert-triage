import csv
import hashlib
import json

import pytest

from review_environment import Candidate, ReviewEnvironment, SCANNERS
from strategies import StaticStrategy, GreedyStrategy, load_history_counts
from run_baselines import run_traced_session

A = ("1", "1", "0", "N/A", "0", "0")
B = ("0", "1", "0", "N/A", "0", "0")
C = ("0", "0", "1", "N/A", "0", "0")
HISTORY = {A: (2, 6), B: (1, 4)}


def env(labels=None, budget=3):
    candidates = [Candidate("a1", A), Candidate("a2", A), Candidate("b1", B)]

    return ReviewEnvironment(candidates, labels or {"a1": 0, "a2": 0, "b1": 1}, budget)


def test_same_initial_estimates_then_negative_feedback_changes_only_greedy():
    static, greedy = StaticStrategy(HISTORY), GreedyStrategy(HISTORY)
    assert static.score(A) == greedy.score(A) == pytest.approx(3 / 10)
    assert static.score(B) == greedy.score(B) == pytest.approx(2 / 7)
    first_env = env()
    observation = first_env.observe()
    assert static.select(observation) == greedy.select(observation)
    review = first_env.review("a1")
    static.update(review)
    greedy.update(review)
    assert static.score(A) == pytest.approx(3 / 10)
    assert greedy.score(A) == pytest.approx(3 / 11)
    assert static.select(first_env.observe()) == "a2"
    assert greedy.select(first_env.observe()) == "b1"
    positive = first_env.review("b1")
    greedy.update(positive)
    assert greedy.score(B) == pytest.approx(3 / 8)
    assert greedy.initial_score(B) == pytest.approx(2 / 7)

    with pytest.raises(ValueError, match="already"):
        greedy.update(positive)


def test_zero_positive_and_unseen_patterns_remain_eligible():
    policy = StaticStrategy({A: (0, 100), B: (0, 2)})
    assert policy.score(A) == pytest.approx(1 / 102)
    assert policy.score(B) == pytest.approx(1 / 4)
    assert policy.score(C) == pytest.approx(1 / 2)
    e = ReviewEnvironment(
        [Candidate("a", A), Candidate("b", B), Candidate("c", C)], {"a": 0, "b": 0, "c": 0}, 3
    )
    trace = run_traced_session(e, policy)
    assert [r["address"] for r in trace] == ["c", "b", "a"]


def test_feedback_diagnostic_separates_reranking_from_pool_exhaustion():
    greedy_trace = run_traced_session(env(), GreedyStrategy(HISTORY))
    static_trace = run_traced_session(env(), StaticStrategy(HISTORY))
    assert greedy_trace[1]["feedback_changed_top_set"]
    assert greedy_trace[1]["selected_outside_initial_top"]
    assert not any(r["feedback_changed_top_set"] for r in static_trace)
    # When A is exhausted, choosing B is a pool change, not feedback reranking.
    assert static_trace[-1]["pattern"] == "|".join(B)
    assert not static_trace[-1]["selected_outside_initial_top"]


@pytest.mark.parametrize("policy_type", [StaticStrategy, GreedyStrategy])
def test_reproducible_ties_independent_state_and_copied_history(policy_type):
    history = {A: [1, 1], B: [1, 1]}
    first, second = policy_type(history, seed=19), policy_type(history, seed=19)
    history[A][0] = 1000
    assert first.score(A) == 0.5
    trace1 = run_traced_session(env(), first)
    assert second.score(A) == 0.5
    trace2 = run_traced_session(env(), second)
    assert trace1 == trace2


def test_static_order_does_not_depend_on_evaluation_outcomes():
    first = run_traced_session(env(), StaticStrategy(HISTORY))
    flipped = run_traced_session(env({"a1": 1, "a2": 1, "b1": 0}), StaticStrategy(HISTORY))
    assert [r["address"] for r in first] == [r["address"] for r in flipped]


@pytest.mark.parametrize("alpha,beta", [(0, 1), (1, -1), (float("nan"), 1), (1, float("inf"))])
def test_invalid_priors_rejected(alpha, beta):
    with pytest.raises(ValueError):
        GreedyStrategy(HISTORY, alpha=alpha, beta=beta)


def test_history_loader_needs_no_evaluation_labels_and_preserves_na(tmp_path):
    path = tmp_path / "history.csv"
    columns = ["address", *SCANNERS, "pattern", "code_group", "true_positive"]

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()

        for address, pattern, label in [("a1", A, "1"), ("a2", A, "0"), ("b1", B, "0")]:
            writer.writerow(
                {
                    "address": address,
                    **dict(zip(SCANNERS, pattern)),
                    "pattern": "|".join(pattern),
                    "code_group": address,
                    "true_positive": label,
                }
            )

    manifest = {"output_checksums": {"history.csv": hashlib.sha256(path.read_bytes()).hexdigest()}}
    (tmp_path / "split_manifest.json").write_text(json.dumps(manifest))
    assert load_history_counts(tmp_path) == {A: (1, 1), B: (0, 1)}
    # Detect modified data before using it to initialize a strategy.
    path.write_text(path.read_text() + "extra\n")

    with pytest.raises(ValueError, match="checksum"):
        load_history_counts(tmp_path)


@pytest.mark.parametrize("policy_type", [StaticStrategy, GreedyStrategy])
def test_checkpoint_prefixes_equal_separate_short_budget_run(policy_type):
    long = run_traced_session(env(budget=3), policy_type(HISTORY))
    short = run_traced_session(env(budget=2), policy_type(HISTORY))
    assert [(r["address"], r["label"]) for r in long[:2]] == [
        (r["address"], r["label"]) for r in short
    ]
