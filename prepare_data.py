"""Group contracts by source-code similarity, then split the groups.

Grouping never looks at labels. Contracts with the same comment-free tokens
form exact groups; MinHash then proposes near-duplicate pairs, whose
token-shingle Jaccard similarity is computed exactly. Linked contracts form
one code group. 30% of the code groups go to evaluation, the rest to history.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import multiprocessing
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SCANNERS = [
    "oyente",
    "mythril",
    "securify1",
    "securify2",
    "smartian",
    "sailfish",
]
TOKEN_RE = re.compile(
    r"""(?P<space>\s+)|(?P<line>//[^\r\n]*)|(?P<block>/\*[\s\S]*?\*/)|"""
    r"""(?P<string>"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*')|"""
    r"""(?P<identifier>[A-Za-z_$][A-Za-z0-9_$]*)|"""
    r"""(?P<number>0[xX][0-9a-fA-F]+|"""
    r"""(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)|"""
    r"""(?P<operator>>>=|<<=|>>=|\*\*=|=>|==|!=|<=|>=|&&|\|\||\+\+|--|"""
    r"""\+=|-=|\*=|/=|%=|\|=|&=|\^=|<<|>>|\*\*)|(?P<other>[^\s])"""
)
SKIPPED_TOKENS = {"space", "line", "block"}


@dataclass(frozen=True)
class PrepConfig:
    shingle_size: int = 5
    similarity_threshold: float = 0.90
    num_perm: int = 128
    bands: int = 16
    minhash_seed: int = 498
    evaluation_group_fraction: float = 0.30
    split_seed: int = 42


def source_tokens(text):
    # Strings are whole tokens, so the // in "https://..." is not a comment
    tokens = []

    for m in TOKEN_RE.finditer(text):
        if m.lastgroup not in SKIPPED_TOKENS:
            tokens.append(m.group())

    return tokens


def to_json(tokens):
    return json.dumps(tokens, ensure_ascii=False, separators=(",", ":"))


def token_hash(tokens):
    payload = to_json(tokens).encode()

    return hashlib.sha256(payload).hexdigest()


def token_shingles(tokens, k):
    width = min(k, len(tokens))
    shingles = set()

    for start in range(len(tokens) - width + 1):
        payload = to_json(tokens[start:start+width]).encode()
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        shingles.add(int.from_bytes(digest, "little"))

    return np.array(sorted(shingles), dtype=np.uint64)


def analyze_source(task):
    address, path, k = task
    data = path.read_bytes()

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        # 37 files are not UTF-8; Latin-1 maps every byte, so no literal is
        # lost
        text = data.decode("latin-1")

    tokens = source_tokens(text.lstrip("﻿").strip())

    # Counted for the data audit only; never a feature
    markers = len(re.findall(r"<yes>\s*Reentrancy", text, re.I))

    return {
        "address": address,
        "normalized_sha256": token_hash([tokens]),
        "token_count": len(tokens),
        "annotation_markers": markers,
        "shingles": token_shingles(tokens, k),
    }


def minhash(task):
    values, num_perm, seed = task
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2**32, num_perm, dtype=np.uint64)
    b = rng.integers(0, 2**32, num_perm, dtype=np.uint64)
    prime = np.uint64(2**61 - 1)
    signature = np.full(num_perm, prime, dtype=np.uint64)
    low_bits = values & np.uint64(2**32 - 1)

    for start in range(0, len(low_bits), 512):
        # Both factors are below 2**32, so the products fit in uint64
        block = (low_bits[start:start+512, None] * a + b) % prime
        signature = np.minimum(signature, block.min(axis=0))

    return signature


def shingle_jaccard(a, b):
    shared = np.intersect1d(a, b, assume_unique=True).size

    return float(shared / (len(a) + len(b) - shared))


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, i):
        while i != self.parent[i]:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]

        return i

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        self.parent[max(a, b)] = min(a, b)


# Contracts flagged by at least one scanner, with their scanner pattern
def load_candidates(project_dir):
    data_dir = Path(project_dir) / "data/raw/ReentrancyStudy-Data"
    df = pd.read_csv(
        data_dir / "reentrancy_information.csv",
        dtype=str,
        keep_default_na=False,
    )
    df["address"] = df["address"].str.lower()

    candidates = df.loc[df[SCANNERS].eq("1").any(axis=1)].copy()
    candidates["pattern"] = candidates[SCANNERS].agg("|".join, axis=1)

    return candidates.sort_values("address").reset_index(drop=True)


def build_source_groups(
    project_dir, candidates, config=PrepConfig(), workers=4
):
    project_dir = Path(project_dir)
    data_dir = project_dir / "data/raw/ReentrancyStudy-Data"
    source_dir = data_dir / "deduplicated_smart_contracts"
    out_dir = project_dir / "data/processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = []

    for address in sorted(candidates["address"]):
        path = source_dir / f"{address}.sol"
        tasks.append((address, path, config.shingle_size))

    context = multiprocessing.get_context("spawn")

    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        records = list(pool.map(analyze_source, tasks, chunksize=32))
        print(f"Tokenized {len(records):,} source files", flush=True)

        # Exact groups: identical comment-free tokens
        union_find = UnionFind(len(records))
        representatives = {}
        edges = []

        for i, record in enumerate(records):
            digest = record["normalized_sha256"]

            if digest in representatives:
                j = representatives[digest]
                union_find.union(i, j)
                edges.append((
                    records[j]["address"],
                    record["address"],
                    "exact_tokens",
                    1.0,
                ))
            else:
                representatives[digest] = i

        rep_ids = sorted(representatives.values())
        print(f"Exact token groups: {len(rep_ids):,}", flush=True)

        # One MinHash signature per exact group
        minhash_tasks = [
            (records[i]["shingles"], config.num_perm, config.minhash_seed)
            for i in rep_ids
        ]
        signatures = list(pool.map(minhash, minhash_tasks, chunksize=32))

    # Near groups: LSH buckets propose pairs, then exact Jaccard decides
    rows_per_band = config.num_perm // config.bands
    buckets = defaultdict(list)
    pairs_checked = 0

    for i, signature in zip(rep_ids, signatures):
        keys = []

        for band in range(config.bands):
            start = band * rows_per_band
            end = (band + 1) * rows_per_band
            keys.append((band, signature[start:end].tobytes()))

        possible = set()

        for key in keys:
            possible.update(buckets[key])

        for j in sorted(possible):
            a, b = records[i]["shingles"], records[j]["shingles"]

            # Jaccard can never exceed the size ratio, so skip pairs that
            # cannot pass
            size_ratio = min(len(a), len(b)) / max(len(a), len(b))

            if size_ratio < config.similarity_threshold:
                continue

            pairs_checked += 1
            similarity = shingle_jaccard(a, b)

            if similarity >= config.similarity_threshold:
                union_find.union(i, j)
                edges.append((
                    records[j]["address"],
                    records[i]["address"],
                    "near_tokens",
                    similarity,
                ))

        for key in keys:
            buckets[key].append(i)

    # Save groups, edges and the manifest
    group_rows = []

    for i, record in enumerate(records):
        row = {k: v for k, v in record.items() if k != "shingles"}
        root = records[union_find.find(i)]["address"]
        row["code_group"] = "cg_" + root[2:]
        group_rows.append(row)

    groups = pd.DataFrame(group_rows)
    groups.to_csv(out_dir / "source_groups.csv", index=False)

    edge_columns = ["address_a", "address_b", "relation", "similarity"]
    edge_table = pd.DataFrame(edges, columns=edge_columns)
    edge_table.to_csv(out_dir / "grouping_edges.csv", index=False)

    manifest = {
        "source_files": len(groups),
        "files_with_annotation_markers": int(
            groups.annotation_markers.gt(0).sum()
        ),
        "exact_normalized_groups": len(rep_ids),
        "code_groups": groups.code_group.nunique(),
        "near_pairs_checked": pairs_checked,
        "near_edges": sum(e[2] == "near_tokens" for e in edges),
        "largest_group": int(groups.code_group.value_counts().max()),
    }
    manifest_path = out_dir / "grouping_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Built {manifest['code_groups']:,} code groups.", flush=True)

    return groups, manifest


# Send 30% of the code groups to evaluation, without looking at labels
def split_candidates(candidates, groups, config=PrepConfig()):
    data = candidates.merge(
        groups[["address", "code_group"]], on="address", how="left"
    )
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=config.evaluation_group_fraction,
        random_state=config.split_seed,
    )
    history_idx, evaluation_idx = next(
        splitter.split(data, groups=data.code_group)
    )

    data["split"] = ""
    data.loc[history_idx, "split"] = "history"
    data.loc[evaluation_idx, "split"] = "evaluation"

    history = data.loc[data.split.eq("history")].copy()
    evaluation = data.loc[data.split.eq("evaluation")].copy()

    return data, history, evaluation


def export_split(project_dir, data, history, evaluation, config=PrepConfig()):
    out_dir = Path(project_dir) / "data/processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Evaluation features and labels go to separate files; strategies only
    # get the features
    feature_columns = ["address", *SCANNERS, "pattern", "code_group"]
    history[feature_columns + ["true_positive"]].to_csv(
        out_dir / "history.csv", index=False
    )
    evaluation[feature_columns].to_csv(
        out_dir / "evaluation_features.csv", index=False
    )
    evaluation[["address", "true_positive"]].to_csv(
        out_dir / "evaluation_labels.csv", index=False
    )
    data[["address", "code_group", "split"]].to_csv(
        out_dir / "split_assignments.csv", index=False
    )

    # Contracts, groups and positives per split
    summary_rows = []
    splits = [("all", data), ("history", history), ("evaluation", evaluation)]

    for name, frame in splits:
        positives = frame.true_positive.eq("1")
        positive_groups = frame.loc[positives, "code_group"].nunique()
        summary_rows.append({
            "split": name,
            "contracts": len(frame),
            "code_groups": frame.code_group.nunique(),
            "patterns": frame.pattern.nunique(),
            "positive_contracts": int(positives.sum()),
            "negative_contracts": int((~positives).sum()),
            "positive_code_groups": positive_groups,
            "positive_rate": positives.mean(),
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "split_summary.csv", index=False)

    labels_per_group = data.groupby("code_group").true_positive.nunique()
    unseen = ~evaluation.pattern.isin(history.pattern)
    manifest = {
        "config": asdict(config),
        "mixed_label_code_groups": int(labels_per_group.gt(1).sum()),
        "evaluation_patterns_unseen_in_history": len(
            set(evaluation.pattern) - set(history.pattern)
        ),
        "evaluation_contracts_in_unseen_patterns": int(unseen.sum()),
        "summary": summary_rows,
    }
    manifest_path = out_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    return summary, manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-dir", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    candidates = load_candidates(args.project_dir)
    groups, _ = build_source_groups(
        args.project_dir, candidates, workers=args.workers
    )
    data, history, evaluation = split_candidates(candidates, groups)
    summary, _ = export_split(args.project_dir, data, history, evaluation)
    print(summary.to_string(index=False))
