"""Train a small CPU DQN on historical groups, select on inner validation only.

Training never opens the outer evaluation labels. Evaluation is an explicit
second stage after saving the selected checkpoint and its checksum.
"""

import argparse
import copy
import csv
from dataclasses import asdict, dataclass
import hashlib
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
    make_environment,
    counts_from_rows,
    episode_partition,
    optimize_dqn,
    evaluate_episode,
    DQNStrategy,
)
from review_environment import load_review_environment
from strategies import (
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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

    if config.episodes < 1 or config.validate_every < 1:
        raise ValueError("episodes and validate_every must be positive")

    out = root / "results/dqn"
    out.mkdir(parents=True, exist_ok=True)
    processed = root / "data/processed"
    load_history_counts(processed)  # Verify hash, schema and labels; no eval file access.

    with (processed / "history.csv").open(newline="") as f:
        history = list(csv.DictReader(f))

    train_rows, validation_rows = inner_split(history, config)
    assignments = [
        {"address": r["address"], "code_group": r["code_group"], "split": name}
        for name, rows in [("train", train_rows), ("validation", validation_rows)]
        for r in rows
    ]
    write_csv(out / "inner_split.csv", assignments)
    split_summary = {
        name: {
            "contracts": len(rows),
            "code_groups": len({r["code_group"] for r in rows}),
            "positives": sum(int(r["true_positive"]) for r in rows),
        }
        for name, rows in [("train", train_rows), ("validation", validation_rows)]
    }
    assert set(r["code_group"] for r in train_rows).isdisjoint(
        r["code_group"] for r in validation_rows
    )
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
        # Each episode's query labels must be excluded from its initial history.
        support, query = episode_partition(train_rows, seed=config.seed * 100000 + episode)
        budget = rng.choice(config.budgets)
        environment = make_environment(query, budget)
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
                losses.append(
                    optimize_dqn(
                        network,
                        target,
                        optimizer,
                        replay.sample(config.batch_size, replay_rng),
                        config.gamma,
                    )
                )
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

            # Earliest trained checkpoint wins ties. No outer evaluation feedback.
            if score > best_score:
                best_score, best_episode = score, episode
                best_state = copy.deepcopy(network.state_dict())

            print(
                f"Validation episode={episode}: mean findings={score:.4f}; selected={best_episode}",
                flush=True,
            )

    model_path = out / "selected_model.pt"
    torch.save(best_state, model_path)
    write_csv(out / "training_log.csv", log)
    write_csv(out / "validation_log.csv", validation_log)
    metadata = {
        "algorithm": "Masked DQN with shared per-pattern MLP and pooled context",
        "config": asdict(config),
        "selected_episode": best_episode,
        "selection_metric": (
            "Mean validation findings across 25/50/100 budgets and seeds 101/102/103; earliest"
            " checkpoint on ties."
        ),
        "best_validation_score": best_score,
        "split_summary": split_summary,
        "training_steps": steps,
        "gradient_updates": updates,
        "observed_training_positive_transitions": sum(r["findings"] for r in log),
        "elapsed_seconds": time.perf_counter() - started,
        "model_parameters": sum(p.numel() for p in network.parameters()),
        "device": "cpu",
        "torch_version": torch.__version__,
        "history_sha256": sha(processed / "history.csv"),
        "inner_split_sha256": sha(out / "inner_split.csv"),
        "model_sha256": sha(model_path),
        "code_checksums": {
            name: sha(root / name)
            for name in ["dqn.py", "run_dqn.py", "review_environment.py", "strategies.py"]
        },
        "reward": "1 for selected author-positive, 0 otherwise; no shaping or positive resampling.",
        "episode_protocol": (
            "Only inner-train groups; fresh 50/50 support/query group partition each episode."
            " Support labels initialize counts; query labels only revealed when selected. Groups"
            " can change roles across training episodes."
        ),
        "training_input_files": [
            "data/processed/history.csv",
            "data/processed/split_manifest.json",
        ],
        "limitations": [
            (
                f"Only {split_summary['validation']['positives']} inner-validation positives;"
                " checkpoint selection is noisy."
            ),
            "Repeated training episodes reuse the same contracts; they are not independent data.",
            (
                "The outer evaluation pool was already explored with baselines, so it is not a"
                " pristine blind test."
            ),
            (
                "State is an approximate belief summary; pattern/source correlations may violate"
                " exchangeability."
            ),
            "An initial DQN pilot, not proof of convergence or superiority.",
        ],
        "method_reference": (
            "https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html"
        ),
    }
    (out / "training_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    return metadata


def evaluate(project_dir, seed=42):
    root = Path(project_dir)
    out = root / "results/dqn"
    metadata = json.loads((out / "training_metadata.json").read_text())

    if sha(out / "selected_model.pt") != metadata["model_sha256"]:
        raise ValueError("Model checksum mismatch")

    if sha(root / "data/processed/history.csv") != metadata["history_sha256"]:
        raise ValueError("History changed after training")

    torch.set_num_threads(2)
    network = QNetwork()
    network.load_state_dict(
        torch.load(out / "selected_model.pt", map_location="cpu", weights_only=True)
    )
    network.eval()
    counts = load_history_counts(root / "data/processed")
    summaries, traces = [], []

    for budget in (25, 50, 100):
        # DQN observes remaining budget: DO NOT reuse prefixes of a 100-step run.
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
                address = policy.select(observation)
                result = env.review(address)
                policy.update(result)
                records.append(
                    {
                        "strategy": policy.name,
                        "budget": budget,
                        **result.to_record(),
                        "q_value": policy.last_q_value if isinstance(policy, DQNStrategy) else None,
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
    eval_metadata = {
        "seed": seed,
        "budgets": [25, 50, 100],
        "separate_run_per_budget": True,
        "model_sha256": metadata["model_sha256"],
        "training_metadata_sha256": sha(out / "training_metadata.json"),
        "model_frozen": True,
        "history_for_all_policies": (
            "Full original historical partition, including inner validation labels."
        ),
        "prepared_input_checksums": {
            name: sha(root / "data/processed" / name)
            for name in [
                "history.csv",
                "evaluation_features.csv",
                "evaluation_labels.csv",
                "split_manifest.json",
            ]
        },
        "outputs": {
            name: sha(out / name) for name in ["evaluation_summary.csv", "evaluation_trace.csv"]
        },
        "warning": (
            "Previously inspected outer benchmark; not a new blind test. No tuning from these"
            " scores."
        ),
    }
    (out / "evaluation_metadata.json").write_text(json.dumps(eval_metadata, indent=2) + "\n")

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
