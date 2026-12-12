"""Masked DQN for finite-budget alert review, with shared action encoding.

The network sees scanner patterns, observed counts, available pool sizes and
remaining budget. It never sees addresses, source groups or unreviewed labels.
"""

from collections import Counter
import itertools
import random

import numpy as np
import torch
from torch import nn

from review_environment import Candidate, ReviewEnvironment
from strategies import GreedyStrategy

# All logically possible flagged patterns, declared without looking at test data.
PATTERNS = tuple(p for p in itertools.product(("0", "1", "N/A"), repeat=6) if "1" in p)
PATTERN_INDEX = {p: i for i, p in enumerate(PATTERNS)}
N_ACTIONS = len(PATTERNS)  # 3**6 - 2**6 = 665
STATE_FEATURES = 5


def counts_from_rows(rows):
    counts = {}

    for row in rows:
        pattern = tuple(row["pattern"].split("|"))
        positive, negative = counts.get(pattern, (0, 0))
        label = int(row["true_positive"])
        counts[pattern] = (positive + label, negative + 1 - label)

    return counts


def make_environment(rows, budget):
    return ReviewEnvironment(
        [Candidate(r["address"], tuple(r["pattern"].split("|"))) for r in rows],
        {r["address"]: int(r["true_positive"]) for r in rows},
        budget,
    )


def episode_partition(rows, seed, query_fraction=0.5):
    """Choose support/query by code group, without consulting labels."""

    if not 0 < query_fraction < 1:
        raise ValueError("query_fraction must be between 0 and 1")

    groups = sorted({r["code_group"] for r in rows})

    if len(groups) < 2:
        raise ValueError("At least two source groups are required")

    random.Random(seed).shuffle(groups)
    count = min(len(groups) - 1, max(1, round(len(groups) * query_fraction)))
    query_groups = set(groups[:count])

    return (
        [r for r in rows if r["code_group"] not in query_groups],
        [r for r in rows if r["code_group"] in query_groups],
    )


class StateTracker:
    """Encode only policy-visible information; label access occurs via update."""

    def __init__(self, history_counts, alpha=1.0, beta=1.0):
        self.posterior = GreedyStrategy(history_counts, alpha=alpha, beta=beta)

    def encode(self, observation):
        remaining = Counter(c.pattern for c in observation.candidates)
        state = np.zeros((N_ACTIONS, STATE_FEATURES), dtype=np.float32)

        for pattern, i in PATTERN_INDEX.items():
            alpha, beta = self.posterior.posterior_parameters(pattern)
            state[i] = (
                np.log1p(alpha) / 10.0,
                np.log1p(beta) / 10.0,
                alpha / (alpha + beta),
                np.log1p(remaining[pattern]) / 10.0,
                observation.remaining_budget / 100.0,
            )

        return state

    def update(self, result):
        self.posterior.update(result)


class QNetwork(nn.Module):
    """Shared MLP per pattern plus pooled global context; output Q(s,a).

    Shared weights can score patterns absent in training without allocating
    an untrained output head for each unseen pattern. Q is not a probability.
    """

    def __init__(self):
        super().__init__()
        codes = np.array([[("0", "1", "N/A").index(v) for v in p] for p in PATTERNS])
        onehot = np.eye(3, dtype=np.float32)[codes].reshape(N_ACTIONS, 18)
        self.register_buffer("pattern_encoding", torch.from_numpy(onehot))
        self.encoder = nn.Sequential(nn.Linear(23, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(96, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, state):
        mask = state[:, :, 3] > 0
        patterns = self.pattern_encoding.unsqueeze(0).expand(state.shape[0], -1, -1)
        local = self.encoder(torch.cat([state, patterns], dim=-1))
        weights = mask.unsqueeze(-1)
        pooled_mean = (local * weights).sum(1) / weights.sum(1).clamp(min=1)
        pooled_max = local.masked_fill(~weights, -1e9).max(1).values
        pooled_max = torch.where(
            mask.any(1, keepdim=True), pooled_max, torch.zeros_like(pooled_max)
        )
        context = torch.cat([pooled_mean, pooled_max], dim=-1)
        context = context.unsqueeze(1).expand(-1, N_ACTIONS, -1)

        return self.head(torch.cat([local, context], dim=-1)).squeeze(-1)


def choose_action(network, state, rng, epsilon=0.0):
    valid = np.flatnonzero(state[:, 3] > 0)

    if not len(valid):
        raise RuntimeError("No available action")

    if rng.random() < epsilon:
        return int(rng.choice(valid)), None

    with torch.no_grad():
        values = network(torch.from_numpy(state).unsqueeze(0))[0].cpu().numpy()

    best = values[valid].max()
    action = int(rng.choice(valid[values[valid] == best]))

    return action, float(values[action])


def masked_bootstrap(values, next_states, dones):
    valid = next_states[:, :, 3] > 0
    best = values.masked_fill(~valid, -1e9).max(1).values

    return torch.where(dones | ~valid.any(1), torch.zeros_like(best), best)


class ReplayBuffer:
    def __init__(self, capacity=2000):
        self.capacity, self.items, self.position = capacity, [], 0

    def add(self, state, action, reward, next_state, done):
        item = (state.copy(), action, float(reward), next_state.copy(), bool(done))

        if len(self.items) < self.capacity:
            self.items.append(item)
        else:
            self.items[self.position] = item

        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size, rng):
        rows = rng.sample(self.items, batch_size)
        state, action, reward, next_state, done = zip(*rows)

        return (
            torch.from_numpy(np.stack(state)),
            torch.tensor(action, dtype=torch.long),
            torch.tensor(reward, dtype=torch.float32),
            torch.from_numpy(np.stack(next_state)),
            torch.tensor(done, dtype=torch.bool),
        )


def optimize_dqn(network, target, optimizer, batch, gamma=1.0):
    states, actions, rewards, next_states, dones = batch
    predicted = network(states).gather(1, actions[:, None]).squeeze(1)

    with torch.no_grad():
        expected = rewards + gamma * masked_bootstrap(target(next_states), next_states, dones)

    loss = nn.functional.smooth_l1_loss(predicted, expected)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(network.parameters(), 10.0)
    optimizer.step()

    return float(loss.detach())


class DQNStrategy:
    name = "dqn"

    def __init__(self, network, history_counts, seed=42):
        self.network = network.eval()
        self.tracker = StateTracker(history_counts)
        self._rng = random.Random(seed)
        self.last_q_value = None

    def select(self, observation):

        if observation.done:
            raise RuntimeError("Review episode has ended")

        action, value = choose_action(self.network, self.tracker.encode(observation), self._rng)
        self.last_q_value = value
        pattern = PATTERNS[action]
        addresses = sorted(c.address for c in observation.candidates if c.pattern == pattern)

        return self._rng.choice(addresses)

    def update(self, result):
        # Evaluation updates observed state only, never network parameters.
        self.tracker.update(result)


def evaluate_episode(network, support, query, budget, seed):
    env = make_environment(query, budget)
    policy = DQNStrategy(network, counts_from_rows(support), seed)
    trace = []

    while not (observation := env.observe()).done:
        address = policy.select(observation)
        result = env.review(address)
        policy.update(result)
        trace.append({**result.to_record(), "q_value": policy.last_q_value})

    return trace
