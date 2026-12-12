# Fixed split and models: 100 selection seeds

Seeds 0-99 were fixed in advance. Each of the seven strategies was run from scratch at budgets 25, 50 and 100. No model was retrained and no parameter was changed: 2,100 runs and 122,500 review steps in total.

```bash
python run_repeated.py
```

This runs the basic, supervised and DQN strategies in three separate processes (PyTorch and XGBoost cannot share one on macOS), then writes the summaries. `--family baseline` (or `supervised`, `dqn`) runs one group only. The command overwrites this run's files with the same names; it does not change the earlier single-run results or the models.

## Files

- `baseline/supervised/dqn_trace.csv.gz`: every review step. `pandas.read_csv` reads the compressed files directly.
- `baseline/supervised/dqn_runs.csv`: one row per run with its findings.
- `all_runs.csv`: 2,100 rows, one per run.
- `summary.csv`: mean, sample standard deviation, median, range and empirical seed percentiles.
- `paired_vs_static.csv`: mean difference and wins/ties/losses against static at the same budget and seed ID.
- `finding_distribution.csv`: number of runs that found 0-8 positives, per method and budget.
- `selection_variability.png`: made in notebook section 12. Points are means; lines span the empirical 5th-95th seed percentiles. They are not confidence intervals for generalization.

## Results

Mean findings (25/50/100): random 0/.01/.05, static 3.26/6/6, greedy 4.03/5.34/5.75, Thompson 3.07/5.32/5.83, DQN 5/5/6, LR 4/4/6, XGBoost 4/4/5.07.

At budget 25, DQN beat static in 99 runs and tied in 1. At budget 50, static has the highest mean. At budget 100, static, DQN and LR each found 6 in every run. Thompson sampling at budget 100 found 7 in 9 runs, 6 in 65 and 5 in 26, a mean below static.

## Interpretation limits

This measures only selection randomness with fixed models on one evaluation pool that has 8 author positives. Neither the data split nor the DQN training seed was changed, so these are not 100 independent data sets. We report no confidence interval for generalization and no overall ranking of algorithms. A shared seed ID only pairs runs; the algorithms consume random numbers differently.

The theoretical expectation for random selection is budget x 8 / 7,255. The lower empirical mean here comes from a finite number of repetitions; do not read it as a risk-free baseline.

## How these files were produced

The traces and tables were produced on a cloud Linux x86-64 machine with the package versions in `environment-resolved.yml`. Every selected address, label and finding count is identical to the original Mac run; in `dqn_trace.csv.gz`, DQN Q-values differ from the Mac run by at most 2.4e-7 (float32 rounding across CPU architectures). After the code was simplified on 2026-12-11 (hash checks and metadata files removed), rerunning `python run_repeated.py` reproduced every file here exactly.
