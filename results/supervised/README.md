# L2 logistic regression, XGBoost and the seven-strategy pilot

Run from the project root in the `ie498` environment:

```bash
python run_supervised.py train
python run_supervised.py evaluate
```

**Mac compatibility: do not train or run XGBoost and PyTorch in the same process.** The installed builds link different OpenMP runtimes, and mixing them has caused crashes. This project uses separate script processes; trying to load XGBoost in a process that has loaded torch raises a clear error first. Notebook section 11 only reads files.

## Training protocol

Each of the six scanners' 0/1/N/A outputs becomes three one-hot columns, 18 columns in total, in a fixed order stored in the metadata. The models have no address or code-group features. N/A is its own state, never treated as 0 or as a numeric value.

The inner group split matches the DQN: 11,394 training contracts (36 positives) and 2,563 validation contracts (2 positives). L2 LR compares C = .01/.1/1/10. XGBoost fixes 100 trees, learning rate .05 and reg_lambda = 10, and compares only depth 1/2/3. Parameters are chosen by mean validation findings over three review budgets and three preset seeds; ties go to the first entry in the list. All candidates tied, so C = .01 and depth 1 were selected. This does not show that the optimal parameters were found.

Every candidate scored exactly 1.0 because of how the 2 validation positives fall: one is the only contract in a pattern whose inner-training contracts are 2/2 positive, and the other is in a pattern with 0/39 training positives.

After selection, each model is refit on the full original history set (13,957 contracts, 38 positives) and frozen; training never reads the outer evaluation data. There is no class weighting, oversampling or 0.5 threshold. Predicted probabilities are used as fixed ranking scores; their calibration has not been checked. Among tied patterns, a pattern is chosen uniformly, then a contract uniformly within it.

## Files

- `inner_split.csv`: group-wise split inside history.
- `logistic_l2.joblib`, `xgboost.json`: final models refit on all history.
- `training_metadata.json`: feature order, parameter grids, selected parameters, versions, and model/data/code hashes.
- `validation_summary.csv`, `validation_details.csv`: inner validation results.
- `feature_effects.csv`: LR coefficients and XGBoost feature importances; these are not causal effects.
- `seven_strategy_trace.csv`, `seven_strategy_summary.csv`: actual records and totals for all seven strategies.
- `evaluation_metadata.json`: checksums of the reused five-strategy data/models/results, of the two new models, and of the merged results.
- `seven_strategy_comparison.png`: seven-strategy figure made by the notebook.

To avoid mixing native libraries, the evaluation script runs only the two supervised models and reuses the verified five-strategy traces in `results/dqn/`. It merges them only if the history/evaluation inputs, DQN model, seed, budgets and output checksums all match; it does not regenerate or modify the earlier strategies' scores.

Findings at 25/50/100 reviews in this run: random 0/0/0, static 3/6/6, greedy 4/5/5, thompson 3/5/6, dqn 5/5/6, logistic_l2 4/4/6, xgboost 4/4/5. This is a single run on an outer benchmark that had already been examined, so it cannot decide overall superiority. Depth-1 XGBoost is an additive stump model; it does not demonstrate gains from higher-order interactions.

Training overwrites the model files, after which evaluation must be rerun. Do not replace the locally verified models with untrusted joblib files from elsewhere.

## Code version

The code checksums in `training_metadata.json` refer to the code before the 2026-12-11 restyle (Git commit `8582504`). The restyle changed formatting only; the syntax tree of every file is unchanged, so the saved model and results still correspond to the current code.
