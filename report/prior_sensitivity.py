"""Post-hoc prior sensitivity for static, greedy and Thompson sampling.

Runs on the fixed split. The four priors were fixed before these runs.
Writes report/prior_sensitivity_runs.csv.
"""

from multiprocessing import Pool
from pathlib import Path
import sys

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from review_environment import load_review_environment
from strategies import (
    GreedyStrategy,
    StaticStrategy,
    ThompsonStrategy,
    load_history_counts,
)

PROCESSED_DIR = PROJECT_DIR / "data/processed"
HISTORY = load_history_counts(PROCESSED_DIR)

# History base rate of positives
HISTORY_POSITIVES = sum(p for p, n in HISTORY.values())
HISTORY_CONTRACTS = sum(p + n for p, n in HISTORY.values())
P0 = HISTORY_POSITIVES / HISTORY_CONTRACTS
PRIORS = {
    "beta_1_1": (1.0, 1.0),
    "jeffreys_0.5_0.5": (0.5, 0.5),
    "base_rate_n2": (2 * P0, 2 * (1 - P0)),
    "base_rate_n20": (20 * P0, 20 * (1 - P0)),
}
STRATEGIES = {
    "static": StaticStrategy,
    "greedy": GreedyStrategy,
    "thompson": ThompsonStrategy,
}
NEAR_CLONES = {
    "0x85179ac15aa94e3ca32dd1cc04664e9bb0062115",
    "0x941d225236464a25eb18076df7da6a91d0f95e9e",
    "0x96edbe868531bd23a6c05e9d0c424ea64fb1b78b",
}


def run(job):
    prior, name, seed = job
    alpha, beta = PRIORS[prior]
    policy = STRATEGIES[name](HISTORY, seed, alpha, beta)
    environment = load_review_environment(PROCESSED_DIR, 100)
    rows = []
    found = 0
    other = 0
    observation = environment.observe()

    while not observation.done:
        result = environment.review(policy.select(observation))
        policy.update(result)

        # All positives, and positives that are not near-clones
        found += result.label
        other += result.label and result.address not in NEAR_CLONES

        if result.step in (25, 50, 100):
            rows.append({
                "prior": prior,
                "strategy": name,
                "seed": seed,
                "budget": result.step,
                "found": found,
                "other": other,
            })

        observation = environment.observe()

    return rows


def main():
    jobs = []

    for prior in PRIORS:
        for name in STRATEGIES:
            for seed in range(100):
                jobs.append((prior, name, seed))

    with Pool(2) as pool:
        parts = pool.map(run, jobs, chunksize=20)

    rows = [row for part in parts for row in part]
    out_path = PROJECT_DIR / "report/prior_sensitivity_runs.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"{len(jobs)} runs written to {out_path}")
    print(f"History base rate = {P0:.6f}")


if __name__ == "__main__":
    main()
