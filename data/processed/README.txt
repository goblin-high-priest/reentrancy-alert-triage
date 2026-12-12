IE498 data preparation outputs

These files are derived from the pinned raw data by prepare_data.py. The raw data is not modified.

Main files:
1. history.csv             : 13,957 history contracts with 38 author positives; may be used to initialize strategies.
2. evaluation_features.csv : observable features of the 7,255 evaluation contracts; no labels.
3. evaluation_labels.csv   : the matching labels (8 positives, 7,247 negatives); only the review
                             simulator reads them, revealing one label per selected contract.
4. split_summary.csv       : full summary table.

Traceability and audit:
source_groups.csv      : code group and source-audit fields for all 21,212 contracts. Fields such as
                         the annotation-marker count must never be used as prediction features.
grouping_edges.csv     : evidence for exact and near matches (125 MB). Not stored in the Git
                         repository; regenerate it with prepare_data.py.
grouping_manifest.json : grouping rules, raw version, hashes, encodings and limitations.
split_assignments.csv  : address -> code group -> split.
split_manifest.json    : fixed seed, split statistics, output checksums and notes.
grouping_spotcheck.json: similarity recomputed for a few source pairs, with example differences;
                         not a full semantic check (local only, not in Git).

Rules used:
- Strip comments and whitespace; keep code tokens, strings and constants.
- 5-token shingles; 128 MinHash values in 16 bands; connect a candidate pair when the true
  shingle Jaccard similarity is >= 0.90.
- Code groups are connected components. Vulnerability labels play no part in grouping.
- Fixed seed 42; about 70% / 30% of code groups go to history / evaluation. Row counts need
  not follow 70% / 30%.
- The seed was not chosen by looking at labels; groups with mixed labels are never split.

Results:
- Exact code groups after ignoring comments/whitespace: 19,622.
- Code groups after adding near matches: 9,970; the largest has 1,046 contracts.
- The 46 author positives fall in 23 code groups: 16 positive groups in history, 7 in evaluation.
- 3 code groups contain both positive and negative labels; the original labels are kept.
- The evaluation set has 12 scanner patterns unseen in history, covering 17 contracts.
- 37 source files are not strict UTF-8; they are decoded with a reversible byte mapping and
  no characters are dropped.

Limitations:
MinHash can miss near-duplicate pairs, and shared libraries or transitive links can create wide
groups. This is a reproducible approximate code grouping, not a full identification of semantic
families. The check that no group crosses splits does not prove that every possible leak is gone.
In particular, 3 of the 8 evaluation positives have a history positive with shingle Jaccard
0.79-0.84, just under the 0.90 threshold, so they sit in different groups.
The evaluation set has only 8 positives, so single runs are unstable. This is one fixed split;
a proper comparison needs several group splits and repeated runs, with variation reported.
This folder contains no strategy results.

Reproduce:
conda activate ie498
python prepare_data.py

By default the program reuses the verified grouping cache. Use --force to rebuild. If the
extracted source files are unavailable, pass --source-archive with the pinned full archive; its
SHA-256 is checked against the value recorded in the program and in data/provenance/, so no other
version is accepted.
