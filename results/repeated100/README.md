# Fixed split and models: 100 selection seeds

Seeds 0-99 were fixed in advance. Each of the seven strategies was run from scratch at budgets 25, 50 and 100. No model was retrained and no parameter was changed: 2,100 runs and 122,500 review steps in total.

```bash
python run_repeated.py prepare
python run_repeated.py worker --family baseline
python run_repeated.py worker --family supervised
python run_repeated.py worker --family dqn
python run_repeated.py summarize
```

The three workers can run as separate processes in parallel; run `summarize` after all of them finish. Do not rerun `prepare` while workers are running. Each stage overwrites this run's files with the same names; it does not change the earlier single-run results or the models.

## Files

- `protocol.json`: seeds, budgets, analysis plan and frozen data/model/code hashes, recorded before the runs.
- `baseline/supervised/dqn_trace.csv.gz`: every review step. `pandas.read_csv` reads the compressed files directly.
- `*_runs.csv` and `*_metadata.json` for each family: per-run results, timing and checksums.
- `all_runs.csv`: 2,100 rows, one per run.
- `summary.csv`: mean, sample standard deviation, median, range and empirical seed percentiles.
- `paired_vs_static.csv`: mean difference and wins/ties/losses against static at the same budget and seed ID.
- `finding_distribution.csv`: number of runs that found 0-8 positives, per method and budget.
- `trajectory_variation.csv`: shows that each strategy/budget has 100 distinct address orders, so identical results are not just the same run repeated.
- `analysis_metadata.json`: integrity checks, the seed-42 regression check and output checksums.
- `selection_variability.png`: made in notebook section 12. Points are means; lines span the empirical 5th-95th seed percentiles. They are not confidence intervals for generalization.

## Results

Mean findings (25/50/100): random 0/.01/.05, static 3.26/6/6, greedy 4.03/5.34/5.75, Thompson 3.07/5.32/5.83, DQN 5/5/6, LR 4/4/6, XGBoost 4/4/5.07.

At budget 25, DQN beat static in 99 runs and tied in 1. At budget 50, static has the highest mean. At budget 100, static, DQN and LR each found 6 in every run. Thompson sampling at budget 100 found 7 in 9 runs, 6 in 65 and 5 in 26, a mean below static.

## Interpretation limits

This measures only selection randomness with fixed models on one evaluation pool that has 8 author positives. Neither the data split nor the DQN training seed was changed, so these are not 100 independent data sets. We report no confidence interval for generalization and no overall ranking of algorithms. A shared seed ID only pairs runs; the algorithms consume random numbers differently.

The theoretical expectation for random selection is budget x 8 / 7,255. The lower empirical mean here comes from a finite number of repetitions; do not read it as a risk-free baseline.

On the Mac, the compute processes took about 34.1, 22.4 and 34.7 seconds; run in parallel, the main work took about 35 seconds, not counting coding, checks and plotting.

## Refresh after the code restyle (2026-12-11)

After the formatting-only restyle, `prepare`, the three workers and `summarize` were rerun with the restyled code on a cloud Linux x86-64 machine, using the same package versions as `environment-resolved.yml` (Python 3.11.18, NumPy 2.4.6, pandas 3.1.0, scikit-learn 1.9.1, PyTorch 2.15.0, XGBoost 3.2.0). Every selected address, label and finding count is identical to the original Mac run, and every summary table is unchanged. What changed: the frozen code hashes in `protocol.json`, timestamps, run times (about 2 minutes on that machine) and the console logs (`*_console.log`, kept locally, not in Git). In `dqn_trace.csv.gz`, 8,029 DQN Q-values differ from the Mac run by at most 2.4e-7, which is float32 rounding across CPU architectures; no choice changed.
