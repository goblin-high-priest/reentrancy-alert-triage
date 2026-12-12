import pytest

from review_environment import Candidate, ReviewEnvironment
from strategies import ThompsonStrategy
from run_baselines import run_traced_session

A = ("1", "0", "0", "N/A", "0", "0")
B = ("0", "1", "0", "N/A", "0", "0")
C = ("0", "0", "1", "N/A", "0", "0")


def environment(budget=4, flip=False):
    return ReviewEnvironment(
        [Candidate("a1", A), Candidate("a2", A), Candidate("b1", B), Candidate("c1", C)],
        {"a1": int(flip), "a2": int(not flip), "b1": int(not flip), "c1": int(flip)},
        budget,
    )


class FixedDraws:
    """Deterministic stand-in that records the exact Beta arguments."""

    def __init__(self, values):
        self.values = values
        self.calls = []

    def betavariate(self, alpha, beta):
        self.calls.append((alpha, beta))

        return self.values[(alpha, beta)]

    def choice(self, sequence):
        return sequence[0]


def test_samples_each_available_posterior_and_selects_draw_not_mean():
    policy = ThompsonStrategy({A: (9, 1), B: (0, 4)})
    rng = FixedDraws({(10.0, 2.0): 0.1, (1.0, 5.0): 0.9, (1.0, 1.0): 0.2})
    policy._rng = rng
    observation = environment().observe()
    assert policy.score(A) > policy.score(B)
    assert policy.select(observation) == "b1"
    assert sorted(rng.calls) == [(1.0, 1.0), (1.0, 5.0), (10.0, 2.0)]
    assert policy.last_draws[B] == 0.9
    assert policy.posterior_parameters(B) == (1.0, 5.0)  # Selection is not feedback.
    external = policy.last_draws
    external[B] = 0
    assert policy.last_draws[B] == 0.9
    policy.select(observation)
    assert len(rng.calls) == 6  # Fresh draws every selection.


def test_updates_only_selected_posterior_and_rejects_duplicate_feedback():
    policy = ThompsonStrategy({A: (2, 6), B: (1, 4)})
    env = environment()
    result = env.review("a1")  # Negative.
    policy.update(result)
    assert policy.posterior_parameters(A) == (3.0, 8.0)
    assert policy.posterior_parameters(B) == (2.0, 5.0)
    assert policy.posterior_parameters(C) == (1.0, 1.0)

    with pytest.raises(ValueError, match="already"):
        policy.update(result)

    policy.update(env.review("b1"))  # Positive.
    assert policy.posterior_parameters(B) == (3.0, 5.0)


def test_exhausted_patterns_not_sampled_and_budget_stops_selection():
    env = environment(budget=2)
    env.review("b1")
    policy = ThompsonStrategy({A: (9, 1), B: (0, 4)})
    rng = FixedDraws({(10.0, 2.0): 0.9, (1.0, 1.0): 0.2})
    policy._rng = rng
    assert policy.select(env.observe()) == "a1"
    assert len(rng.calls) == 2
    assert B not in policy.last_draws
    env.review("a1")

    with pytest.raises(RuntimeError):
        policy.select(env.observe())

    assert len(rng.calls) == 2


def test_trace_logs_actual_draw_without_sampling_again():
    policy = ThompsonStrategy({A: (9, 1), B: (0, 4)})
    rng = FixedDraws({(10.0, 2.0): 0.1, (1.0, 5.0): 0.9, (1.0, 1.0): 0.2})
    policy._rng = rng
    trace = run_traced_session(environment(budget=1), policy)
    assert len(rng.calls) == 3
    row = trace[0]
    assert row["sampled_score"] == 0.9
    assert row["score_before"] == pytest.approx(1 / 6)
    assert row["score_after"] == pytest.approx(2 / 7)
    assert row["selected_outside_current_mean_top"]
    assert not row["feedback_changed_top_set"]  # No feedback existed at selection.


def test_reproducibility_independence_and_budget_prefix():
    history = {A: [2, 6], B: [1, 4]}
    first, second = ThompsonStrategy(history), ThompsonStrategy(history)
    history[A][0] = 999
    full = run_traced_session(environment(), first)
    assert second.posterior_parameters(A) == (3.0, 7.0)
    assert full == run_traced_session(environment(), second)
    short = run_traced_session(environment(budget=2), ThompsonStrategy({A: (2, 6), B: (1, 4)}))
    assert [(r["address"], r["sampled_score"]) for r in full[:2]] == [
        (r["address"], r["sampled_score"]) for r in short
    ]
    assert len({r["address"] for r in full}) == 4


def test_unrevealed_labels_cannot_affect_first_draw_or_selection():
    a, b = ThompsonStrategy({A: (2, 6)}), ThompsonStrategy({A: (2, 6)})
    assert a.select(environment().observe()) == b.select(environment(flip=True).observe())
    assert a.last_draws == b.last_draws
