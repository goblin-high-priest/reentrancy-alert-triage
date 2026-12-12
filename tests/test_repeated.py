import pandas as pd
import pytest

from run_repeated import aggregate_runs


def fixture_runs():
    return pd.DataFrame([
        {"seed": seed, "strategy": name, "budget": 25, "findings": value}
        for name, values in [("static", [2, 3, 4]), ("greedy", [3, 3, 2])]
        for seed, value in enumerate(values)
    ])


def test_summary_and_paired_counts_use_matching_seed_ids():
    runs = fixture_runs().sample(frac=1, random_state=7)
    summary, paired, distribution = aggregate_runs(
        runs, [0, 1, 2], [25], ["static", "greedy"]
    )
    static = summary[summary.strategy == "static"].iloc[0]
    assert static["mean"] == 3 and static["std"] == 1
    greedy = paired[paired.strategy == "greedy"].iloc[0]
    assert greedy.mean_difference_vs_static == pytest.approx(-1 / 3)
    assert (greedy.wins, greedy.ties, greedy.losses) == (1, 1, 1)
    assert distribution.groupby("strategy").runs.sum().to_dict() == {
        "greedy": 3,
        "static": 3,
    }
