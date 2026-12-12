"""Train the DQN on history only (stage train), then compare five strategies (stage evaluate).

Training never opens the evaluation files; the checkpoint is chosen on an inner validation
split of history.
"""

import argparse
import copy
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit

from dqn import (
    PATTERNS,
    QNetwork,
    StateTracker,
    ReplayBuffer,
    choose_action,
    episode_partition,
    optimize_dqn,
    evaluate_episode,
    DQNStrategy,
)
from review_environment import environment_from_rows, load_review_environment
from strategies import (
    counts_from_rows,
    load_history_counts,
    RandomStrategy,
    StaticStrategy,
    GreedyStrategy,
    ThompsonStrategy,
)


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 498
    episodes: int = 200
    validate_every: int = 40
    validation_fraction: float = 0.2
    replay_capacity: int = 2000
    batch_size: int = 32
    learning_starts: int = 256
    train_every: int = 4
    target_update_every: int = 100
    learning_rate: float = 0.0003
    gamma: float = 1.0
    budgets: tuple = (25, 50, 100)
    validation_seeds: tuple = (101, 102, 103)


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inner_split(rows, config):
    groups = [r["code_group"] for r in rows]
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=config.validation_fraction, random_state=config.seed
    )
    train_idx, validation_idx = next(splitter.split(np.zeros(len(rows)), groups=groups))

    return [rows[i] for i in train_idx], [rows[i] for i in validation_idx]


def validation_score(network, train_rows, validation_rows, config):
    scores = []

    for budget in config.budgets:
        for seed in config.validation_seeds:
            trace = evaluate_episode(network, train_rows, validation_rows, budget, seed)
            scores.append(
                {"budget": budget, "seed": seed, "findings": sum(r["label"] for r in trace)}
            )

    return float(np.mean([r["findings"] for r in scores])), scores


def train(project_dir, config=TrainConfig()):
    root = Path(project_dir)
    out = root / "results/dqn"
    out.mkdir(parents=True, exist_ok=True)

    with (root / "data/processed/history.csv").open(newline="") as f:
        history = list(csv.DictReader(f))

    train_rows, validation_rows = inner_split(history, config)
    write_csv(
        out / "inner_split.csv",
        [
            {"address": r["address"], "code_group": r["code_group"], "split": name}
            for name, rows in [("train", train_rows), ("validation", validation_rows)]
            for r in rows
        ],
    )
    split_summary = {
        name: {
            "contracts": len(rows),
            "code_groups": len({r["code_group"] for r in rows}),
            "positives": sum(int(r["true_positive"]) for r in rows),
        }
        for name, rows in [("train", train_rows), ("validation", validation_rows)]
    }
    torch.set_num_threads(2)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    rng, replay_rng = random.Random(config.seed), random.Random(config.seed + 1)
    network = QNetwork()
    target = copy.deepcopy(network).eval()
    optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate)
    replay = ReplayBuffer(config.replay_capacity)
    log, validation_log = [], []
    steps, updates, best_score, best_episode, best_state = 0, 0, -float("inf"), None, None
    started = time.perf_counter()
    print("Inner split:", split_summary, flush=True)

    for episode in range(1, config.episodes + 1):
        # A fresh support/query split of the inner training groups; query labels stay hidden.
        support, query = episode_partition(train_rows, seed=config.seed * 100000 + episode)
        budget = rng.choice(config.budgets)
        environment = environment_from_rows(query, budget)
        tracker = StateTracker(counts_from_rows(support))
        epsilon = 1.0 - 0.9 * min(1.0, (episode - 1) / max(1.0, 0.7 * config.episodes))
        rewards, losses = 0, []
        state = tracker.encode(environment.observe())

        while not (observation := environment.observe()).done:
            action, _ = choose_action(network, state, rng, epsilon)
            addresses = sorted(
                c.address for c in observation.candidates if c.pattern == PATTERNS[action]
            )
            result = environment.review(rng.choice(addresses))
            tracker.update(result)
            next_state = tracker.encode(environment.observe())
            replay.add(state, action, result.label, next_state, result.done)
            steps += 1
            rewards += result.label
            state = next_state

            if (
                steps >= config.learning_starts
                and steps % config.train_every == 0
                and len(replay.items) >= config.batch_size
            ):
                batch = replay.sample(config.batch_size, replay_rng)
                losses.append(optimize_dqn(network, target, optimizer, batch, config.gamma))
                updates += 1

                if updates % config.target_update_every == 0:
                    target.load_state_dict(network.state_dict())

        log.append(
            {
                "episode": episode,
                "budget": budget,
                "epsilon": epsilon,
                "findings": rewards,
                "mean_loss": float(np.mean(losses)) if losses else None,
                "steps": steps,
                "gradient_updates": updates,
            }
        )

        if episode % 20 == 0:
            print(
                f"Episode {episode}/{config.episodes}: steps={steps}, return={rewards}, "
                f"epsilon={epsilon:.3f}, elapsed={time.perf_counter()-started:.1f}s",
                flush=True,
            )

        if episode % config.validate_every == 0 or episode == config.episodes:
            score, detail = validation_score(network, train_rows, validation_rows, config)
            validation_log.extend({"episode": episode, **r} for r in detail)

            # The earliest checkpoint wins ties.
            if score > best_score:
                best_score, best_episode = score, episode
                best_state = copy.deepcopy(network.state_dict())

            print(
                f"Validation episode={episode}: mean findings={score:.4f}; selected={best_episode}",
                flush=True,
            )

    torch.save(best_state, out / "selected_model.pt")
    write_csv(out / "training_log.csv", log)
    write_csv(out / "validation_log.csv", validation_log)
    metadata = {
        "config": asdict(config),
        "selected_episode": best_episode,
        "best_validation_score": best_score,
        "split_summary": split_summary,
        "training_steps": steps,
        "gradient_updates": updates,
        "elapsed_seconds": time.perf_counter() - started,
        "model_parameters": sum(p.numel() for p in network.parameters()),
        "device": "cpu",
    }
    (out / "training_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    return metadata


def evaluate(project_dir, seed=42):
    root = Path(project_dir)
    out = root / "results/dqn"
    torch.set_num_threads(2)
    network = QNetwork()
    network.load_state_dict(
        torch.load(out / "selected_model.pt", map_location="cpu", weights_only=True)
    )
    network.eval()
    counts = load_history_counts(root / "data/processed")
    summaries, traces = [], []

    for budget in (25, 50, 100):
        # The DQN sees the remaining budget, so every budget is a separate run.
        policies = [
            RandomStrategy(seed),
            StaticStrategy(counts, seed),
            GreedyStrategy(counts, seed),
            ThompsonStrategy(counts, seed),
            DQNStrategy(network, counts, seed),
        ]

        for policy in policies:
            env = load_review_environment(root / "data/processed", budget)
            records = []

            while not (observation := env.observe()).done:
                result = env.review(policy.select(observation))
                policy.update(result)
                records.append(
                    {
                        "strategy": policy.name,
                        "budget": budget,
                        **result.to_record(),
                        "q_value": getattr(policy, "last_q_value", None),
                    }
                )

            summaries.append(
                {
                    "strategy": policy.name,
                    "budget": budget,
                    "findings": sum(r["label"] for r in records),
                    "reviewed_patterns": len({r["pattern"] for r in records}),
                }
            )
            traces.extend(records)

    write_csv(out / "evaluation_summary.csv", summaries)
    write_csv(out / "evaluation_trace.csv", traces)

    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate"])
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()

    if args.stage == "train":
        print(json.dumps(train(args.project_dir, TrainConfig(episodes=args.episodes)), indent=2))
    else:
        for row in evaluate(args.project_dir):
            print(row)
