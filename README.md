# reentrancy-alert-triage

Simulating budget-limited review of reentrancy alerts on Ethereum smart contracts.
An analyst can review only 25–100 of the 21,212 contracts flagged by at least one
scanner. This project compares ways to choose the review order: random, static
historical ranking, greedy, Thompson sampling, DQN, L2 logistic regression and
XGBoost.

A "finding" means a contract labeled reentrant by the dataset authors. It is not an
exploit that this project verified independently.

IE498 course project, UIUC, Fall 2026. Two-page report:
[`report/IE498MM_Fall2026_Liangqi Chen_project.pdf`](report/IE498MM_Fall2026_Liangqi%20Chen_project.pdf).

- [Results](#results)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Step 0: Get the dataset](#step-0-get-the-dataset)
- [Steps 1-6: Reproduce the experiments](#steps-1-6-reproduce-the-experiments)
- [Tests](#tests)
- [Limitations](#limitations)
- [Data source](#data-source)

## Results

Mean number of author-labeled positives found over 100 selection seeds. The evaluation
pool has 7,255 contracts, 8 of them positive.

| Strategy | 25 reviews | 50 reviews | 100 reviews |
|---|---:|---:|---:|
| Random | 0.00 | 0.01 | 0.05 |
| Static historical ranking | 3.26 | **6.00** | **6.00** |
| Greedy | 4.03 | 5.34 | 5.75 |
| Thompson sampling | 3.07 | 5.32 | 5.83 |
| DQN | **5.00** | 5.00 | **6.00** |
| L2 logistic regression | 4.00 | 4.00 | **6.00** |
| XGBoost | 4.00 | 4.00 | 5.07 |

![Mean findings and the 5th to 95th percentile over 100 seeds at each budget](results/repeated100/selection_variability.png)

What the numbers show:

- **Ranking by scanner pattern works.** Every non-random method finds 5 to 6 of the
  8 positives within 100 reviews. Random selection is expected to find 0.11.
- **The Beta(1,1) prior does the exploring.** It rates a pattern never seen in history
  at 0.5, far above the 0.27% base rate, so the static ranking already reviews rare
  patterns first. Under a prior centered on the base rate, static and greedy find only
  2 positives at every budget, while Thompson sampling finds 4.41 at 100 reviews
  (`report/prior_sensitivity.py`).
- **The learned methods' early lead comes from near-clones.** Three evaluation positives
  have a history positive at Jaccard similarity 0.79–0.84, just under the 0.90 grouping
  threshold, and the DQN, logistic regression and XGBoost find all three in every run.
  Without them, at 100 reviews static (4.00), greedy (3.75) and Thompson sampling (3.65)
  are ahead of the DQN (3.00), logistic regression (3.00) and XGBoost (2.07).
- **The differences are small.** This is one split with 8 positives, and the seeds vary
  only the selection randomness, not the data or the trained models.

The prior and near-clone analyses were added after the main runs had been examined;
the report discusses both.

## How it works

1. **Candidates.** The 21,212 contracts flagged by at least one of six scanners
   (Oyente, Mythril, Securify 1 and 2, Smartian, Sailfish). A contract's *scanner
   pattern* is its six outputs (`1`, `0` or `N/A`); the pool has 212 patterns.
2. **Code groups and split.** Contracts with identical or near-identical source code
   (comment-free tokens; 5-token shingles, MinHash, Jaccard ≥ 0.90) form 9,970 groups.
   A label-blind 30% of the groups (seed 42) is the evaluation set: 7,255 contracts,
   8 positives. The rest is history: 13,957 contracts, 38 positives. No group spans both.
3. **Review simulator.** `review_environment.py` holds the evaluation labels and reveals
   one per review. Strategies see only addresses, scanner patterns, their own past
   reviews and the remaining budget. Reviewing a contract twice or going over the budget
   raises an error.
4. **Strategies.** Random; static, greedy and Thompson sampling, which put a Beta(1,1)
   prior on each pattern's positive rate and update it with history counts; a DQN whose
   actions are patterns; and L2 logistic regression and XGBoost on 18 one-hot scanner
   features. The learned models are tuned on an inner split of history only.
5. **Evaluation.** Every strategy reviews the same pool at budgets 25, 50 and 100 with
   selection seeds 0–99. The metric is the number of author-labeled positives found.

## Repository layout

| Path | Contents |
|---|---|
| `dataset_walkthrough.ipynb` | Step-by-step tour of the dataset: candidate pool, labels, scanner patterns, code grouping and the split |
| `analysis.ipynb` | Experiment notebook: simulator demo, every strategy and the 100-seed results |
| `prepare_data.py` | Source normalization, code grouping and the fixed split |
| `review_environment.py` | Review simulator |
| `strategies.py` | Random, static, greedy and Thompson sampling |
| `dqn.py`, `run_dqn.py` | DQN model, training and evaluation |
| `supervised.py`, `run_supervised.py` | Logistic regression and XGBoost, training and evaluation |
| `run_demo.py`, `run_baselines.py` | Five-review demo; seed-42 pilot of the pattern strategies |
| `run_repeated.py` | 100-seed experiment |
| `tests/` | 60 automated tests |
| `data/processed/` | Prepared history and evaluation files (evaluation features and labels are stored apart) |
| `data/provenance/` | Pinned dataset version, checksums, extraction script and label-version audit |
| `results/` | Trained models, step-by-step traces and summaries; each folder has its own README |
| `report/` | Report PDF and LaTeX source, prior-sensitivity analysis and figure script |
| `PAPER_READING_NOTES.md` | Notes on the dataset paper and its label history |

## Setup

```bash
conda env create -f environment.yml
conda activate ie498
```

`environment.yml` lists the direct dependencies (Python 3.11, PyTorch 2.15.0, XGBoost
3.2.0 and the usual scientific stack). `environment-resolved.yml` pins the exact versions
used for the reported results. Everything runs on a CPU.

On macOS, PyTorch and XGBoost ship different OpenMP runtimes that conflict when both are
loaded in one process. The scripts keep them in separate processes; do the same in your
own code.

## Step 0: Get the dataset

The raw data is not stored in this repository. Download it from the upstream
[ReentrancyStudy-Data](https://github.com/InPlusLab/ReentrancyStudy-Data) repository
at the pinned commit below. The archive is 696 MB and the extracted files take about
354 MB, so plan for about 1.05 GB of disk space. You can delete the archive after
step 5; nothing later in the pipeline needs it.

You need this step to run the notebooks and to rebuild `data/processed/`.
The strategy experiments only read the files already committed in `data/processed/`.

Run from the repository root (macOS or Linux, Python 3.9+, no extra packages):

```bash
COMMIT=e3e089c4d119ac4de1398345c525f06dc4f2ef96
ARCHIVE=data/downloads/ReentrancyStudy-Data-e3e089c4d119.tar.gz
mkdir -p data/downloads data/raw/ReentrancyStudy-Data

# 1. Download the pinned snapshot (696 MB)
curl -L -o "$ARCHIVE" \
  "https://codeload.github.com/InPlusLab/ReentrancyStudy-Data/tar.gz/$COMMIT"

# 2. Check the download (on Linux, use sha256sum instead)
shasum -a 256 "$ARCHIVE"
# expected: 1a2d6a70ae1903094d54da3fa7f00295d28fb4c2e75f3187b4c87ebbc7a93e45

# 3. Unpack the main CSV first; the next script uses it to select files
tar -xzf "$ARCHIVE" -C data/raw/ReentrancyStudy-Data --strip-components=1 \
  "ReentrancyStudy-Data-$COMMIT/reentrancy_information.csv"

# 4. Extract the subset this project uses
python3 data/provenance/prepare_download.py

# 5. Confirm that every extracted file matches the recorded checksums
git diff --exit-code data/provenance/file_checksums.json && echo "Data OK"
```

After these steps, `data/raw/ReentrancyStudy-Data/` holds 21,266 files (about 354 MB):

| Path | Contents |
|---|---|
| `reentrancy_information.csv` | 139,424 contracts: the author label `true_positive` and six scanner outputs (`1` = alert, `0` = no alert, `N/A` = analysis failed) |
| `deduplicated_smart_contracts/` | Source code for the 21,212 flagged contracts only |
| `reentrant_contracts/` | Source code for the 46 author-labeled reentrant contracts |
| `paper/`, `materials_to_reentrancy.pdf` | The ICSE 2023 paper and its supplementary material |
| `hash_to_address.json`, `contract_information_etherscan.csv` | The authors' deduplication map and Etherscan metadata |
| `README.md`, `LICENSE`, `load_reentrancy_information.py` | Upstream documentation, license and loader |

Notes:

- Step 4 rewrites `data/provenance/download_manifest.json` and `data/provenance/file_checksums.json`.
  When the data matches, only the `download_verified_at` timestamp in the manifest changes.
  Restore it with `git checkout -- data/provenance/download_manifest.json`.
- If step 2 prints a different value, continue only if step 5 still prints `Data OK`.
  GitHub can re-compress its archives, which changes the archive hash without changing the files inside.
- Do not edit the raw files. `prepare_data.py` checks the CSV's SHA-256
  (`42c3b98ccd77f51dbb561ab7178425ea69e10abbfe10a8dad3133bbb018e0073`) and stops if it differs.
- In the scanner columns, `N/A` is not `0`. With pandas, read the CSV with
  `dtype=str, keep_default_na=False`.
- At this commit the CSV has 46 positive labels among flagged contracts. The paper PDF in
  the upstream repository reports 34, and the version on the authors' website reports 31.
  The CSV history shows the authors revised labels 34 -> 41 -> 46 after publication;
  see `PAPER_READING_NOTES.md`.

## Steps 1-6: Reproduce the experiments

Run every command from the repository root with the `ie498` environment active. The
prepared data, trained models and results are already committed, so each step is
optional: run the ones you want to check. Later steps check the SHA-256 hashes recorded
by earlier ones and stop if they do not match, so after you rerun a step, rerun the
steps after it too. Times are for a laptop CPU.

**Step 1: Code groups and the split** (needs Step 0; about 2 minutes)

```bash
python prepare_data.py
```

Writes `data/processed/`. Grouping runs in 4 processes (change with `--workers`) and
caches the near-duplicate pairs in `data/processed/grouping_edges.csv` (125 MB, not in
Git); `--force` rebuilds the cache.

**Step 2: Demo and pilot** (seconds)

```bash
python run_demo.py                          # 5 random reviews, step by step -> results/demo/
python run_baselines.py --include-thompson  # seed-42 pilot of the 4 pattern strategies -> results/four_strategies/
```

**Step 3: DQN** (training takes about 1 minute)

```bash
python run_dqn.py train      # overwrites the committed model in results/dqn/
python run_dqn.py evaluate   # -> results/dqn/
```

**Step 4: Logistic regression and XGBoost** (seconds)

```bash
python run_supervised.py train
python run_supervised.py evaluate   # also merges all seven strategies -> results/supervised/
```

**Step 5: 100-seed experiment** (about 5 minutes in total)

```bash
python run_repeated.py prepare                      # records the frozen inputs and their hashes
python run_repeated.py worker --family baseline     # random, static, greedy, Thompson sampling
python run_repeated.py worker --family supervised   # logistic regression, XGBoost
python run_repeated.py worker --family dqn
python run_repeated.py summarize                    # -> results/repeated100/summary.csv and other tables
```

The results figure above is drawn in `analysis.ipynb`, section 12.

**Step 6: Report analyses**

```bash
python report/prior_sensitivity.py   # 1,200 runs under four priors -> report/prior_sensitivity_runs.csv
python report/figures.py             # supplementary figures -> report/fig/
cd report && pdflatex report.tex     # needs a LaTeX installation
```

Retraining (the `train` stages of steps 3 and 4) can give slightly different models on
other hardware. To reproduce the reported numbers exactly, skip those stages and use the
committed models.

## Tests

```bash
pytest tests
```

The 60 tests cover label isolation, budget and duplicate-review checks, reproducibility,
data preparation, both learned models and the 100-seed pipeline. They use the committed
`data/processed/` files and do not need the raw dataset. One supervised test runs only on
macOS.

## Limitations

- One fixed split with 8 evaluation positives, so results move in steps of one finding.
  The 100 seeds vary only the selection randomness; variation across splits is not measured.
- Labels are the dataset authors' judgments, not verified exploits. Most negatives were
  checked by students only, and 12 labels changed after publication.
- Grouping at Jaccard 0.90 left three near-clones on opposite sides of the split.
- Strategies see only scanner patterns, not source code, and every review is assumed to
  cost the same.
- The evaluation set was inspected during development, so the near-clone and prior
  analyses describe this benchmark rather than serve as a blind test.
- Not done yet: several pre-registered splits, a stricter grouping threshold, and a local
  demonstration of the reentrancy mechanism.

## Data source

Zibin Zheng, Neng Zhang, Jianzhong Su, Zhijie Zhong, Mingxi Ye and Jiachi Chen,
"Turn the Rudder: A Beacon of Reentrancy Detection for Smart Contracts on Ethereum,"
ICSE 2023. Dataset: https://github.com/InPlusLab/ReentrancyStudy-Data (Apache License 2.0).
