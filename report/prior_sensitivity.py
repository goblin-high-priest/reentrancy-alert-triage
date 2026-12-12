"""Post-hoc prior sensitivity for static, greedy and Thompson sampling on the fixed split.

The four priors were fixed before these runs. Writes report/prior_sensitivity_runs.csv.
"""

from multiprocessing import Pool
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from review_environment import load_review_environment
from strategies import GreedyStrategy, StaticStrategy, ThompsonStrategy, load_history_counts

PROCESSED = ROOT / "data/processed"
HISTORY = load_history_counts(PROCESSED)
P0 = sum(p for p, n in HISTORY.values()) / sum(p + n for p, n in HISTORY.values())
PRIORS = {
    "beta_1_1": (1.0, 1.0),
    "jeffreys_0.5_0.5": (0.5, 0.5),
    "base_rate_n2": (2 * P0, 2 * (1 - P0)),
    "base_rate_n20": (20 * P0, 20 * (1 - P0)),
}
STRATEGIES = {"static": StaticStrategy, "greedy": GreedyStrategy, "thompson": ThompsonStrategy}
NEAR_CLONES = {
    "0x85179ac15aa94e3ca32dd1cc04664e9bb0062115",
    "0x941d225236464a25eb18076df7da6a91d0f95e9e",
    "0x96edbe868531bd23a6c05e9d0c424ea64fb1b78b",
}


def run(job):
    prior, name, seed = job
    alpha, beta = PRIORS[prior]
    policy = STRATEGIES[name](HISTORY, seed, alpha, beta)
    env = load_review_environment(PROCESSED, 100)
    rows, found, other = [], 0, 0

    while not (obs := env.observe()).done:
        r = env.review(policy.select(obs))
        policy.update(r)
        found += r.label
        other += r.label and r.address not in NEAR_CLONES

        if r.step in (25, 50, 100):
            rows.append(
                dict(prior=prior, strategy=name, seed=seed, budget=r.step, found=found, other=other)
            )

    return rows


def main():
    jobs = [(p, s, seed) for p in PRIORS for s in STRATEGIES for seed in range(100)]

    with Pool(2) as pool:
        rows = [row for part in pool.map(run, jobs, chunksize=20) for row in part]

    out = ROOT / "report/prior_sensitivity_runs.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(jobs)} runs written to {out}; history base rate {P0:.6f}")


if __name__ == "__main__":
    main()
