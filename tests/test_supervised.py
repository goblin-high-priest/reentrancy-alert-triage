import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from review_environment import Candidate, ReviewEnvironment, SCANNERS
from supervised import FEATURE_NAMES, encode_patterns, training_arrays, SupervisedStrategy
from run_supervised import history_partition, collect_trace, train, load_models
from run_dqn import inner_split, TrainConfig

A = ("1", "0", "0", "N/A", "0", "0")
B = ("0", "1", "0", "N/A", "0", "0")


def rows():
    return [
        {
            "address": f"a-{i}",
            "pattern": "|".join(A if i % 2 else B),
            "code_group": f"g-{i//5}",
            "true_positive": str(int(i % 3 == 0)),
        }
        for i in range(100)
    ]


class FixedModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, features):
        assert features.shape[1] == 18
        probabilities = 0.2 + 0.6 * features[:, 1]

        return np.column_stack([1 - probabilities, probabilities])


def test_encoding_distinguishes_na_from_zero_and_excludes_identifiers():
    data = rows()[:4]
    x, y = training_arrays(data)
    assert x.shape == (4, 18)
    np.testing.assert_array_equal(x.sum(axis=1), np.full(4, 6))
    assert x[0, FEATURE_NAMES.index("securify2=N/A")] == 1
    assert x[0, FEATURE_NAMES.index("securify2=0")] == 0
    changed = [
        {
            **r,
            "address": "other-" + r["address"],
            "code_group": "other",
            "annotation": "Reentrancy label",
            "true_positive": str(1 - int(r["true_positive"])),
        }
        for r in data
    ]
    x2, y2 = training_arrays(changed)
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(y, 1 - y2)
    np.testing.assert_array_equal(x[0], x[2])

    with pytest.raises(ValueError):
        encode_patterns([("1", "0", "0", "unknown", "0", "0")])


def test_partition_matches_dqn_and_is_label_blind_group_disjoint():
    data = rows()
    train_rows, validation_rows = history_partition(data)
    assert (train_rows, validation_rows) == inner_split(data, TrainConfig())
    assert set(r["code_group"] for r in train_rows).isdisjoint(
        r["code_group"] for r in validation_rows
    )
    flipped = [{**r, "true_positive": str(1 - int(r["true_positive"]))} for r in data]

    for original, changed in zip((train_rows, validation_rows), history_partition(flipped)):
        assert [r["address"] for r in original] == [r["address"] for r in changed]


def test_frozen_ranking_ignores_feedback_and_stops_at_budget():
    candidates = [Candidate("a1", A), Candidate("a2", A), Candidate("b1", B)]
    traces = []

    for labels in [{"a1": 0, "a2": 0, "b1": 1}, {"a1": 1, "a2": 1, "b1": 0}]:
        env = ReviewEnvironment(candidates, labels, 3)
        policy = SupervisedStrategy(FixedModel(), "logistic_l2", seed=42)
        trace = collect_trace(env, policy, 3)
        traces.append(trace)
        assert [r["pattern"] for r in trace] == ["|".join(A), "|".join(A), "|".join(B)]
        assert trace[0]["risk_score"] == trace[1]["risk_score"] == 0.8

        with pytest.raises(RuntimeError):
            policy.select(env.observe())

    assert [r["address"] for r in traces[0]] == [r["address"] for r in traces[1]]


def test_invalid_model_scores_rejected():
    class BadModel(FixedModel):
        def predict_proba(self, x):
            return np.full((len(x), 2), np.nan)

    observation = ReviewEnvironment([Candidate("a", A)], {"a": 1}, 1).observe()

    with pytest.raises(ValueError, match="invalid"):
        SupervisedStrategy(BadModel(), "xgboost").select(observation)


def test_training_refit_serialization_without_outer_data(tmp_path):
    root = Path(__file__).resolve().parents[1]

    for name in ["supervised.py", "run_supervised.py", "review_environment.py", "strategies.py"]:
        shutil.copyfile(root / name, tmp_path / name)

    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    path = processed / "history.csv"

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["address", *SCANNERS, "pattern", "code_group", "true_positive"]
        )
        writer.writeheader()

        for r in rows():
            writer.writerow({**r, **dict(zip(SCANNERS, r["pattern"].split("|")))})

    (processed / "split_manifest.json").write_text(
        json.dumps(
            {"output_checksums": {"history.csv": hashlib.sha256(path.read_bytes()).hexdigest()}}
        )
    )
    # A fresh interpreter avoids loading incompatible macOS OpenMP runtimes
    # after the DQN tests have imported torch in this process.
    script = """
import sys,json
import numpy as np
from pathlib import Path
from run_supervised import train,load_models
from supervised import encode_patterns
root=Path(sys.argv[1])
train(root, grids={'logistic_l2':[{'C':.1}],'xgboost':[{'max_depth':1}]},
      budgets=(3,5),validation_seeds=(1,))
first,second=load_models(root),load_models(root)
x=encode_patterns([('1','0','0','N/A','0','0'),('0','1','0','N/A','0','0')])
for name in first:
    np.testing.assert_allclose(first[name].predict_proba(x),second[name].predict_proba(x))
model=root/'results/supervised/xgboost.json'
model.write_bytes(model.read_bytes()+b' ')
try:
    load_models(root)
except ValueError as error:
    assert 'checksum' in str(error)
else:
    raise AssertionError('Modified model was accepted')
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    metadata = json.loads((tmp_path / "results/supervised/training_metadata.json").read_text())
    assert metadata["split_summary"]["final_refit_history"]["contracts"] == 100
    assert not (processed / "evaluation_labels.csv").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS native runtime guard")
def test_mixed_native_runtimes_are_rejected_before_xgboost_load():
    from supervised import xgb_classifier

    with pytest.raises(RuntimeError, match="separate process"):
        xgb_classifier()  # run_dqn import above has already loaded torch.
