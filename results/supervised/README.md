# L2 logistic regression, XGBoost and the seven-strategy pilot

Run from the project root in the `ie498` environment:

```bash
python run_supervised.py train
python run_supervised.py evaluate
```

**Mac compatibility: do not train or run XGBoost and PyTorch in the same process.** The installed builds link different OpenMP runtimes, and mixing them has caused crashes, so this project runs them in separate script processes. Notebook section 11 only reads files.

## Training protocol

Each of the six scanners' 0/1/N/A outputs becomes three one-hot columns, 18 columns in total, in a fixed order (`feature_names` in the metadata). The models have no address or code-group features. N/A is its own state, never treated as 0 or as a numeric value.

The inner group split matches the DQN: 11,394 training contracts (36 positives) and 2,563 validation contracts (2 positives). L2 LR compares C = .01/.1/1/10. XGBoost fixes 100 trees, learning rate .05 and reg_lambda = 10, and compares only depth 1/2/3. Parameters are chosen by mean validation findings over three review budgets and three preset seeds; ties go to the first entry in the list. All candidates tied, so C = .01 and depth 1 were selected. This does not show that the optimal parameters were found.

Every candidate scored exactly 1.0 because of how the 2 validation positives fall: one is the only contract in a pattern whose inner-training contracts are 2/2 positive, and the other is in a pattern with 0/39 training positives.

After selection, each model is refit on the full original history set (13,957 contracts, 38 positives) and frozen; training never reads the outer evaluation data. There is no class weighting, oversampling or 0.5 threshold. Predicted probabilities are used as fixed ranking scores; their calibration has not been checked. Among tied patterns, a pattern is chosen uniformly, then a contract uniformly within it.

## Files

- `inner_split.csv`: group-wise split inside history.
- `logistic_l2.joblib`, `xgboost.json`: final models refit on all history.
- `training_metadata.json`: feature order, parameter grids, selected parameters and split statistics.
- `validation_summary.csv`, `validation_details.csv`: inner validation results.
- `feature_effects.csv`: LR coefficients and XGBoost feature importances; these are not causal effects.
- `seven_strategy_trace.csv`, `seven_strategy_summary.csv`: actual records and totals for all seven strategies.
- `seven_strategy_comparison.png`: seven-strategy figure made by the notebook.

To avoid mixing native libraries, the evaluation script runs only the two supervised models and reuses the five-strategy traces in `results/dqn/`, so run `python run_dqn.py evaluate` first. It does not regenerate or modify the earlier strategies' scores.

Findings at 25/50/100 reviews in this run: random 0/0/0, static 3/6/6, greedy 4/5/5, thompson 3/5/6, dqn 5/5/6, logistic_l2 4/4/6, xgboost 4/4/5. This is a single run on an outer benchmark that had already been examined, so it cannot decide overall superiority. Depth-1 XGBoost is an additive stump model; it does not demonstrate gains from higher-order interactions.

Training overwrites the model files, after which evaluation must be rerun. Only load joblib files you created yourself.
