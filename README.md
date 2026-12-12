# reentrancy-alert-triage

Simulating budget-limited review of reentrancy alerts on Ethereum smart contracts.
An analyst can review only 25–100 of the 21,212 contracts flagged by at least one
scanner. This project compares ways to choose the review order: random, static
historical ranking, greedy, Thompson sampling, DQN, L2 logistic regression and
XGBoost.

A "finding" means a contract labeled reentrant by the dataset authors. It is not an
exploit that this project verified independently.

IE498 course project, UIUC, Fall 2026.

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

## Data source

Zibin Zheng, Neng Zhang, Jianzhong Su, Zhijie Zhong, Mingxi Ye and Jiachi Chen,
"Turn the Rudder: A Beacon of Reentrancy Detection for Smart Contracts on Ethereum,"
ICSE 2023. Dataset: https://github.com/InPlusLab/ReentrancyStudy-Data (Apache License 2.0).
