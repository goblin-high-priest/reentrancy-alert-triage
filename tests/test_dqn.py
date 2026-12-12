import copy
import csv
from pathlib import Path
import random
import shutil

import numpy as np
import pytest
import torch

from dqn import (
    PATTERN_INDEX,
    N_ACTIONS,
    QNetwork,
    StateTracker,
    ReplayBuffer,
    choose_action,
    masked_bootstrap,
    optimize_dqn,
    episode_partition,
    DQNStrategy,
)
from run_dqn import TrainConfig, inner_split, train
from review_environment import SCANNERS, environment_from_rows

torch.set_num_threads(2)
A = ("1", "0", "0", "N/A", "0", "0")
B = ("0", "1", "0", "N/A", "0", "0")


def rows():
    return [
        {
            "address": f"address-{i}",
            "pattern": "|".join(A if i % 2 else B),
            "code_group": f"group-{i//5}",
            "true_positive": str(int(i % 7 == 0)),
        }
        for i in range(100)
    ]


def test_group_partitions_are_disjoint_label_blind_and_reproducible():
    data = rows()
    changed = [
        {**r, "true_positive": str(1 - int(r["true_positive"]))} for r in data
    ]

    for split in [
        lambda x: inner_split(x, TrainConfig()),
        lambda x: episode_partition(x, 12),
    ]:
        support, query = split(data)
        flipped_support, flipped_query = split(changed)
        assert {r["code_group"] for r in support}.isdisjoint(
            r["code_group"] for r in query
        )
        assert (
            [r["address"] for r in support]
            == [r["address"] for r in flipped_support]
        )
        assert (
            [r["address"] for r in query]
            == [r["address"] for r in flipped_query]
        )
        assert len(support) + len(query) == len(data)


def test_state_hides_query_labels_until_selected_and_encodes_budget():
    data = rows()[:3]
    flipped = [
        {**r, "true_positive": str(1 - int(r["true_positive"]))} for r in data
    ]
    env = environment_from_rows(data, 2)
    tracker = StateTracker({A: (2, 3)})
    state = tracker.encode(env.observe())
    np.testing.assert_array_equal(
        state, tracker.encode(environment_from_rows(flipped, 2).observe())
    )
    assert state.shape == (665, 5)
    assert state[PATTERN_INDEX[A], 2] == pytest.approx(3 / 7)
    assert state[0, 4] == pytest.approx(0.02)
    result = env.review("address-0")
    tracker.update(result)
    after = tracker.encode(env.observe())
    assert after[0, 4] == pytest.approx(0.01)
    assert after[PATTERN_INDEX[B], 2] == pytest.approx(2 / 3)


def test_invalid_actions_masked_in_selection_and_bellman_target():
    state = StateTracker({}).encode(
        environment_from_rows(rows()[:3], 2).observe()
    )

    class Scores(torch.nn.Module):
        def forward(self, x):
            result = torch.full((len(x), N_ACTIONS), 1000.0)
            result[:, PATTERN_INDEX[A]] = 1.0
            result[:, PATTERN_INDEX[B]] = 2.0

            return result

    action, value = choose_action(Scores(), state, random.Random(42))
    assert action == PATTERN_INDEX[B] and value == 2.0
    next_states = torch.from_numpy(
        np.stack([state, state, np.zeros_like(state)])
    )
    values = Scores()(next_states)
    bootstrap = masked_bootstrap(
        values, next_states, torch.tensor([False, True, False])
    )
    torch.testing.assert_close(bootstrap, torch.tensor([2.0, 0.0, 0.0]))

    for _ in range(10):
        action, _ = choose_action(
            Scores(), state, random.Random(_), epsilon=1.0
        )
        assert action in (PATTERN_INDEX[A], PATTERN_INDEX[B])


def test_replay_copies_states_and_optimizer_changes_online_only():
    torch.manual_seed(1)
    online = QNetwork()
    replay = ReplayBuffer(2)
    target = copy.deepcopy(online)
    frozen = copy.deepcopy(target.state_dict())
    before = copy.deepcopy(online.state_dict())
    state = StateTracker({}).encode(
        environment_from_rows(rows()[:3], 2).observe()
    )
    replay.add(state, PATTERN_INDEX[A], 1, state, True)
    state[:] = 0
    assert replay.items[0][0][:, 3].sum() > 0
    loss = optimize_dqn(
        online,
        target,
        torch.optim.Adam(online.parameters(), lr=0.001),
        replay.sample(1, random.Random(1)),
    )
    assert np.isfinite(loss)
    assert any(
        not torch.equal(before[k], online.state_dict()[k]) for k in before
    )
    assert all(torch.equal(frozen[k], target.state_dict()[k]) for k in frozen)


def test_evaluation_updates_state_without_training_network():
    torch.manual_seed(2)
    network = QNetwork()
    before = copy.deepcopy(network.state_dict())
    policy = DQNStrategy(network, {}, seed=42)
    env = environment_from_rows(rows()[:5], 3)
    selected = []

    while not env.observe().done:
        address = policy.select(env.observe())
        selected.append(address)
        policy.update(env.review(address))

    assert len(set(selected)) == 3
    assert all(torch.equal(before[k], network.state_dict()[k]) for k in before)


def test_training_end_to_end_needs_no_outer_evaluation_files(tmp_path):
    root = Path(__file__).resolve().parents[1]

    for name in [
        "dqn.py",
        "run_dqn.py",
        "review_environment.py",
        "strategies.py",
    ]:
        shutil.copyfile(root / name, tmp_path / name)

    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    history = processed / "history.csv"
    columns = ["address", *SCANNERS, "pattern", "code_group", "true_positive"]

    with history.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()

        for r in rows():
            writer.writerow(
                {**r, **dict(zip(SCANNERS, r["pattern"].split("|")))}
            )

    config = TrainConfig(
        episodes=2,
        validate_every=1,
        replay_capacity=16,
        batch_size=2,
        learning_starts=2,
        train_every=1,
        target_update_every=2,
        budgets=(3,),
        validation_seeds=(1,),
    )
    metadata = train(tmp_path, config)
    assert metadata["gradient_updates"] > 0
    assert metadata["selected_episode"] in (1, 2)
    assert metadata["training_steps"] == 6
    assert (tmp_path / "results/dqn/selected_model.pt").is_file()
    assert not (processed / "evaluation_labels.csv").exists()
