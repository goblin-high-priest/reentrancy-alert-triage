import pandas as pd
import pytest

from run_repeated import aggregate_runs, verify_frozen


def fixture_runs():
    return pd.DataFrame(
        [
            {"seed": seed, "strategy": name, "budget": 25, "findings": value}
            for name, values in [("static", [2, 3, 4]), ("greedy", [3, 3, 2])]
            for seed, value in enumerate(values)
        ]
    )


def test_summary_and_paired_counts_use_matching_seed_ids():
    runs = fixture_runs().sample(frac=1, random_state=7)
    summary, paired, distribution = aggregate_runs(runs, [0, 1, 2], [25], ["static", "greedy"])
    static = summary[summary.strategy == "static"].iloc[0]
    assert static["mean"] == 3 and static["std"] == 1
    greedy = paired[paired.strategy == "greedy"].iloc[0]
    assert greedy.mean_difference_vs_static == pytest.approx(-1 / 3)
    assert (greedy.wins, greedy.ties, greedy.losses) == (1, 1, 1)
    assert distribution.groupby("strategy").runs.sum().to_dict() == {"greedy": 3, "static": 3}


@pytest.mark.parametrize("kind", ["missing", "duplicate", "unexpected", "impossible"])
def test_incomplete_or_invalid_runs_cannot_be_reported_as_complete(kind):
    runs = fixture_runs()

    if kind == "missing":
        runs = runs.iloc[:-1]
    elif kind == "duplicate":
        runs = pd.concat([runs, runs.iloc[:1]])
    elif kind == "unexpected":
        runs.loc[0, "seed"] = 999
    else:
        runs.loc[0, "findings"] = 9

    with pytest.raises(ValueError):
        aggregate_runs(runs, [0, 1, 2], [25], ["static", "greedy"])


def test_frozen_inputs_detect_changed_model(tmp_path):
    import hashlib

    path = tmp_path / "model.bin"
    path.write_bytes(b"original")
    protocol = {"frozen_checksums": {"model.bin": hashlib.sha256(path.read_bytes()).hexdigest()}}
    verify_frozen(tmp_path, protocol)
    path.write_bytes(b"changed")

    with pytest.raises(ValueError, match="Frozen input changed"):
        verify_frozen(tmp_path, protocol)
