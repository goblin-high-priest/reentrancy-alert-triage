# DQN pilot

Entry point: section 10 of `analysis.ipynb`. Core code in `dqn.py`; training and evaluation entry point `run_dqn.py`.

```bash
conda activate ie498
python run_dqn.py train --episodes 200
python run_dqn.py evaluate
```

CPU only, PyTorch 2.15.0. An action is a scanner pattern; a contract is then chosen uniformly within it. The reward is the author label revealed after selection. All 665 possible flagged patterns are encoded by a shared network with 3,905 parameters in total. The state contains observable statistics and the remaining budget; addresses, source code and unreviewed labels are never network inputs. Exhausted patterns are masked both when choosing actions and when computing target Q values.

Inside the original history set, a fixed group split (seed 498) gives 11,394 training contracts (36 positives) and 2,563 validation contracts (2 positives). Each training episode further splits the training groups 50/50 into support and query sets; query labels are not counted in that episode's initial statistics. Episodes reuse the same training contracts, so they add no independent samples.

The DQN uses experience replay, a target network, Huber loss, Adam, epsilon-greedy exploration and gradient clipping, with gamma = 1. Training runs for a fixed 200 episodes with validation every 40 episodes; the checkpoint is chosen by mean findings over three budgets and three validation seeds, and ties go to the earliest checkpoint. The training stage never reads the outer evaluation files.

## Outputs

- `inner_split.csv`: the group-wise train/validation split inside history.
- `selected_model.pt`: network weights only; no optimizer or replay state, so interrupted training cannot be resumed.
- `training_log.csv`, `validation_log.csv`: per-episode training and checkpoint validation.
- `training_metadata.json`: training config, split statistics, model-selection rule, run time, and input/code/model hashes.
- `evaluation_summary.csv`, `evaluation_trace.csv`: five-strategy runs at budgets 25, 50 and 100, each run separately. For DQN, a prefix of the 100-step trace cannot replace an independent run with a smaller budget.
- `evaluation_metadata.json`: model, input and output checksums, so results can be matched to the selected model.
- `training_curve.png`, `five_strategy_comparison.png`: made by the notebook.

During evaluation the weights are frozen; only the revealed statistics are updated. All strategies may use label statistics from the full original history set. The evaluation pool had already been examined in the baseline work, so it is a project benchmark, not a fresh blind test. Validation has only 2 positives and training seeds were not repeated, so this run does not show convergence or superiority.

Training and evaluation each overwrite files with the same name. After retraining, rerun evaluation so old scores are never mixed with a new model.

Reference: https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html

## This run

200 episodes, 11,550 steps and 2,824 gradient updates, about 59 seconds on CPU. Validation selected the episode-40 model with a mean of 1.0 validation findings; under the preset rule, ties go to the earliest checkpoint. In the independent 25/50/100-budget runs, DQN found 5/5/6 author positives. The 1,717 positive rewards seen in training are transitions across repeated episodes, not 1,717 independent positives.

Every checkpoint scored exactly 1.0 at every budget and seed, so validation did not distinguish between them. Of the 2 validation positives, one is the only contract in a pattern whose inner-training contracts are 2/2 positive (any non-random policy picks it first), and the other sits in a pattern with 0/39 training positives.

## Code version

The code checksums in `training_metadata.json` refer to the code before the 2026-12-11 restyle (Git commit `8582504`). The restyle changed formatting only; the syntax tree of every file is unchanged, so the saved model and results still correspond to the current code.
