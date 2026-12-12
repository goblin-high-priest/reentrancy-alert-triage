# Original paper reading and data-version audit

Reading date: 2026-12-02. These notes separate three things: what the paper says, facts we verified, and our inferences for this project.

## 1. Scope and sources

- Main version read: `data/raw/ReentrancyStudy-Data/paper/Turn_the_Rudder_A_Beacon_of_Reentrancy_Detection_for_Smart_Contracts_on_Ethereum.pdf`. All 12 pages were read, including methods, results, limitations and references, and key pages and tables were rendered and checked. Page numbers below count PDF pages from 1.
- Comparison version: the [PDF on the authors' website](https://nengz.github.io/papers/ICSE2023.pdf), 11 pages. Compared mainly on the abstract, manual labeling, Table IV, discussion and limitations.
- The supplementary material `materials_to_reentrancy.pdf` was skimmed for structure and topics. It mainly explains how each tool's alert categories map to reentrancy-related issues; it is not a per-contract log of label changes.
- The commit history of the CSV in the public repository was read, and three historical CSVs were downloaded and compared address by address. Results are in `data/provenance/label_version_audit.json`; the downloaded evidence is in `.paper-review/` (not included in the Git repository).
- The raw data was not modified, and this reading did not verify whether any contract is actually exploitable.

## 2. What the paper studies

Title: *Turn the Rudder: A Beacon of Reentrancy Detection for Smart Contracts on Ethereum*, Zibin Zheng et al., ICSE 2023.

It is an empirical study of existing reentrancy detection tools: their analysis coverage, alert reliability, causes of false alarms, and the gap between traditional detection patterns and real, complex attacks.

The paper does not train ranking strategies like ours, and it does not study Thompson sampling, a fixed manual-review budget or deep reinforcement learning. Our project is a new experiment on the authors' public data. It must not be described as reproducing a ranking algorithm from the paper.

## 3. How the data was built (pages 3-4, Tables I-III)

1. On 2021-10-13 the authors collected 230,548 contracts with verified source code from Etherscan, plus their ABIs and bytecode.
2. Deduplicating by identical bytecode left 139,424 contracts. "Verified" here means the published source matches the deployed code; it does not mean security-audited or vulnerability-free.
3. Five tool families were used: Oyente, Mythril, Securify, Smartian and Sailfish. Securify was run as both V1 and V2, so the CSV has six scanner columns.
4. Each tool had a two-minute budget per contract. Compiler-version support and timeouts limit which contracts were analyzed successfully, so N/A does not mean safe.
5. 21,212 contracts were reported by at least one tool as having a reentrancy-related issue, with 31,720 suspicious functions located in total.
6. Manual review started from the suspicious functions the tools located. It was not a full security audit of all functions in all 139,424 contracts.

The authors merged the reentrancy-related alert categories of different tools. Their meanings are not identical, so the six columns must not be treated as six homogeneous, independent detectors.

**Implications for us:** this project evaluates ranking only within the flagged candidate pool. For unflagged contracts with label 0, the value alone does not show that they went through the same manual process and were confirmed safe. Issues that no scanner found cannot be recovered by the ranking experiment.

## 4. How the manual labels were made (pages 4-5, Section III-D)

### Initial review by trained students

- The authors recruited students, trained them, gave them two weeks of self-study, then screened participants with 15 test contracts.
- The 48 students who passed were 27 undergraduates and 21 master's students.
- They formed 24 pairs; the two members of a pair checked their assigned contracts independently.
- Initial results: both positive for 97 contracts, both negative for 20,626, and disagreement on 489.

### Review by two PhD researchers

- 377 of the 20,626 both-negative contracts were sampled at random and checked independently by the PhD researchers; no positives were found. **This is not a PhD re-check of all 20,626.**
- The 97 both-positive contracts were re-checked; both PhD researchers judged 83 of them negative.
- The 97 + 489 = 586 suspected-positive or disputed contracts were re-examined independently, and the remaining disagreements were discussed.
- The paper in the repository reports 34 positives and 21,178 negatives in the end.

On page 10 the paper states that participants might miss forms of reentrancy they were unfamiliar with or not trained on. There is no evidence that every positive comes with a reproducible attack test.

**Implications for us:** use "author-labeled positive" or "finding confirmed by the dataset label". The simulator returns a reference label; it does not perform a new vulnerability verification. Labeling noise can affect both positives and negatives.

## 5. Core results and interpretation limits

### Scanner alert performance (page 7, Table IV)

| Tool configuration | Alerts in paper | Positives in paper | Positives in current CSV |
|---|---:|---:|---:|
| Oyente | 513 | 25 | 37 |
| Mythril | 15,500 | 26 | 35 |
| Securify V1 | 2,387 | 15 | 22 |
| Securify V2 | 2,492 | 3 | 3 |
| Smartian | 22 | 7 | 7 |
| Sailfish | 2,289 | 19 | 26 |
| Distinct contracts, combined | 21,212 | 34 | 46 |

The tools' alert sets overlap, so per-tool positive counts cannot be added. In the paper's data, 7 of Smartian's 22 alerts are positive (about 31.8%), but that covers only 7 positives in total.

The authors report that more than 99.8% of flagged contracts are false positives. Strictly, given the denominator, this is the false discovery proportion among alerts, `FP/(TP+FP)`, not the false positive rate `FP/(FP+TN)` used in classification.

With the current 46-positive CSV the proportion is `21,166/21,212 ≈ 99.783%`, so "more than 99.8%" from the paper should not be quoted as the result for the current version.

### Causes of false alarms (pages 5-9, Sections III-E and IV-C/D, Table V)

The authors analyzed all 34 positives and 392 sampled or added negatives: the 377 sampled negatives plus 15 Smartian negatives.

The eight causes are: caller permission restrictions, fixed call addresses, reentrancy locks, no state change after the external call, state changes without the financial risk discussed in the paper, special transfer amounts, transfer/send cases, and functions that cannot be called.

These classify specific cases in the paper. They must not be generalized into rules such as "onlyOwner, internal, a fixed address or transfer means safe". These notes do not independently prove those cases safe either. Several causes can apply to the same contract, so the category proportions are not a mutually exclusive pie chart.

Table V does not cover all 21,178 negatives and adds Smartian negatives, so without qualification it is not an unbiased distribution of causes over the whole candidate pool.

### Link to real attacks (pages 9-10, Sections V-A/B, Table VI)

- All 34 positives in the paper involve classic `call.value()` reentrancy.
- The authors separately discuss eight attacks between April 2020 and April 2022, recorded in their sources, involving token callbacks, flash loans and business logic.
- The abstract and conclusion report that the tested tools did not find the issues in these attack contracts. The text focuses on cases and mechanisms, so it cannot be used to build a complete per-case, per-tool test matrix that the paper does not provide.
- The eight attacks are a separate set of cases. They do not explain the 12 extra positives between 34 and 46, and they do not mean there were only eight reentrancy attacks worldwide at the time.
- Remix warned on 20 of the paper's 34 positives (58.8%). This is not an attack-reproduction success rate.

## 6. 34 -> 41 -> 46: the public label updates we traced

| CSV commit | Date (commit record, UTC) | Positives | Change from previous version |
|---|---|---:|---|
| `46793d23e68b4db4b997506dd9d0c8e0c043f1e6` | 2023-01-30 | 34 | Initial data; the per-tool positive counts for all six columns match Table IV of the repository paper exactly |
| `2974f40254a65677205eec1699a23f7e2224ec4a` | 2023-06-05 | 41 | Labels of 7 existing contracts changed from 0 to 1 |
| `5b6be0f6be24591f1455e3467d956c397357abd3` | 2024-10-28 | 46 | Labels of 5 more existing contracts changed from 0 to 1 |

Findings: all three versions have 139,424 addresses and 21,212 candidates. Neither update added or removed addresses or changed scanner outputs; only the author labels changed. The 2024 CSV is byte-identical to the local CSV at our pinned commit.

Direct evidence: [the 2023 commit adding 7 positives](https://github.com/InPlusLab/ReentrancyStudy-Data/commit/2974f40254a65677205eec1699a23f7e2224ec4a) and [the 2024 data-update commit](https://github.com/InPlusLab/ReentrancyStudy-Data/commit/5b6be0f6be24591f1455e3467d956c397357abd3).

**The difference between 34 and 46 is therefore explained by the label revision history; it is no longer a guess.** These records do not independently verify that the new positives are exploitable, and they do not fully explain why each label was changed.

The PDF on the authors' website still says 31. The CSV history we obtained has only the 34, 41 and 46 versions; we found no full label snapshot or explicit change note matching 31. Do not claim that those 31 are necessarily a subset of the 34.

## 7. New finding: manual label comments inside source files

The paper says participants added reentrancy markers to functions. The 2024 commit diff confirms that five files in `deduplicated_smart_contracts/` gained `// <yes> Reentrancy` comments.

So the folder used for code analysis can also contain label information; `reentrant_contracts/` is not the only place answers appear.

Requirements for later work:

- No source model, keyword count, text embedding or graph representation may use these label comments or a file's location in the positives folder.
- Code-similarity grouping must also stop annotation comments from splitting identical code apart, which needs reliable comment handling and source-format parsing first.
- Do not use a simple global regex replacement that ignores strings, URLs, JSON wrappers and similar cases.
- The six-scanner patterns used now do not read source comments, so this finding does not by itself leak labels; the risk is in future source processing and feature engineering.

## 8. Our judgments and recommendations for the project

The following are this project's methodological judgments, not conclusions verified by the paper.

1. **The topic is still justified.** The paper shows that a large number of alerts need manual triage, which motivates review ranking.
2. **Conclusions must be narrow.** We study prioritization of alerts produced by these scanner configurations on this set of historical contracts, not the discovery of arbitrary modern reentrancy attacks.
3. **The main experiment keeps the current 46-label CSV.** Record its commit and hash; do not silently revert to 34 or delete the later-revised positives.
4. **Add a label-version sensitivity analysis.** Compare the original 34 labels with the updated 46 using the same code-group split and random conditions paired as far as possible. Use the full historical label vector; do not just delete the new positives. Not yet implemented.
5. **Rare positives remain a limitation.** 212 patterns and 46 positives may become even sparser after the code-group split. Start with feasibility experiments; do not promise that Thompson sampling wins.
6. **Check the prior.** `Beta(1,1)` gives unseen patterns a mean of 0.5, which can trigger a lot of exploration when positives are extremely rare. It is acceptable as a transparent baseline setting, but a sensitivity analysis with a prior set from history data alone should be considered. Never tune the prior on evaluation labels.
7. **Review cost is our simplification.** The paper's two minutes per contract is the scanner run budget, not human review time. "One contract costs one review" is our additional assumption.
8. **Labels are not error-free truth.** Manual review has limits, and there is direct evidence of later negative-to-positive changes. Results should be read as the number of findings under the given reference labels.
9. **Source deduplication must handle the manual comments.** Unique addresses, exact bytecode deduplication and isolation of near-duplicate code families are checks at different levels.

## 9. Open questions

- The address-level changes between the 31-positive version on the authors' website and the 34-positive repository version.
- Per-contract technical reasons for the 12 later-revised positives, and independent verification of their exploitability.
- A first lexical near-duplicate grouping is done: the 46 author positives fall in 23 code groups; the fixed split has 38 positives in 16 groups in history and 8 positives in 7 groups in evaluation. Code groups are not independently confirmed semantic families, so more thorough grouping checks are possible.
- The actual effect of the prior, the grouping and the label version on the strategy comparison.

These open questions are separate from the now-resolved 34 -> 46 version change. Strategy experiments were run after these notes were written; see `analysis.ipynb` and `results/`.
