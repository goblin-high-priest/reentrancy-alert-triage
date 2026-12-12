# Four-strategy pilot comparison

Run `python run_baselines.py --include-thompson` from the project root in the `ie498` environment, or run section 9 of `analysis.ipynb` (it depends on the earlier cells). Result files with the same name are overwritten.

Defaults: seed 42, Beta(1,1), the fixed code-group split. The 25- and 50-review metrics are prefixes of the 100-step trace of these budget-independent strategies.

- `trace.csv`: 100 steps per strategy, with revealed labels, cumulative findings and selection diagnostics.
- `summary.csv`: totals at 25/50/100 reviews.
- `metadata.json`: versions, split, prior, seed, and input/output/code checksums.
- `curve.png`: single-run curve made by the notebook; no confidence interval.

At each step Thompson sampling draws one Beta sample for every available pattern, picks the largest, then picks a contract uniformly within that pattern. A positive updates alpha and a negative updates beta. `sampled_score` is the actual draw for that step; `score_before`/`score_after` are posterior means. Posterior parameters are stored in `posterior_alpha_before`/`posterior_beta_before`.

`selected_outside_current_mean_top` means the chosen pattern was not in the current top set by posterior mean; it does not mean exploration helped. For Thompson sampling, `selected_outside_initial_top` reflects both sampling and feedback. `feedback_changed_top_set` refers only to changes in the mean-based ranking.

Findings at 25/50/100 reviews: random 0/0/0, static 3/6/6, greedy 4/5/5, thompson 3/5/6. This is a single pilot run. A finding is an author positive label, not an exploit we verified. Repeated splits, seeds and prior sensitivity were not part of this run.
