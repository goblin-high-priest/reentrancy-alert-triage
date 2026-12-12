IE498 project dataset

Source: https://github.com/InPlusLab/ReentrancyStudy-Data
Paper: "Turn the Rudder: A Beacon of Reentrancy Detection for Smart Contracts on Ethereum" (ICSE 2023)
Pinned commit: e3e089c4d119ac4de1398345c525f06dc4f2ef96
How to download: see "Step 0: Get the dataset" in the top-level README.md.


1. Files to start with

raw/ReentrancyStudy-Data/reentrancy_information.csv
  Main table: address, true_positive and the outputs of six scanners
  (oyente, mythril, securify1, securify2, smartian, sailfish).
  In the scanner columns, 1 = alert, 0 = no alert, N/A = analysis result missing.
  Keep the raw strings; never convert N/A to 0.

raw/ReentrancyStudy-Data/hash_to_address.json
  The authors' deduplication hash -> contract address map, for checking duplicate relations.

raw/ReentrancyStudy-Data/contract_information_etherscan.csv
  Etherscan contract metadata collected by the authors.

raw/ReentrancyStudy-Data/deduplicated_smart_contracts/
  Source code for the 21,212 candidates in the main table flagged by at least one scanner.
  This is the subset the project needs, not the whole upstream source folder.
  data/processed/ groups these sources by code similarity (see processed/README.txt).

raw/ReentrancyStudy-Data/reentrant_contracts/
  The upstream folder of labeled reentrant contracts, kept as is.
  Its 46 file-name addresses match the 46 positive addresses in the CSV exactly.

raw/ReentrancyStudy-Data/paper/
  The upstream paper.

raw/ReentrancyStudy-Data/materials_to_reentrancy.pdf
  Upstream supplementary material.

README.md, LICENSE, load_reentrancy_information.py
  Upstream documentation, license (Apache-2.0) and loader example, kept as is.
  The upstream script was not run.


2. Full raw snapshot

downloads/ReentrancyStudy-Data-e3e089c4d119.tar.gz
  The complete repository archive at the pinned commit.
  Sources of unflagged contracts and the raw tools_output files remain inside the archive;
  extract them only if needed. The review-order simulation uses the main table and does
  not require rerunning the six scanners.


3. Version and checksum records

provenance/download_manifest.json : download time, pinned commit, archive checksum and data counts.
provenance/file_checksums.json    : size and SHA-256 of every extracted file.
provenance/github_commit.json     : GitHub commit metadata (local only, not in Git).
provenance/github_root_tree.json  : upstream root file list with Git object hashes (local only, not in Git).
provenance/label_version_audit.json : history of label revisions in the CSV.
provenance/prepare_download.py    : extracts the project subset from the archive.


4. How to interpret the data

The main table has 139,424 rows; 21,212 contracts received at least one scanner alert.
In the flagged subset, true_positive = 1 for 46 contracts and 0 for 21,166.

Label history (verified): the first CSV had 34 positives, matching the paper in the
repository. On 2023-06-05 seven negative labels were changed to positive, and on 2024-10-28
five more, giving the current 46. Addresses and scanner outputs did not change. How the
31-positive version of the paper on the authors' website relates to the 34-positive version
is still unresolved. See provenance/label_version_audit.json and ../PAPER_READING_NOTES.md.

In the review simulation, a success means finding an author-provided positive label.
It does not mean this project verified that the contract is exploitable.

Five candidate source files contain manually added "// <yes> Reentrancy" comments.
These must never be used as prediction features; code grouping strips comments so the
annotations cannot affect it.
