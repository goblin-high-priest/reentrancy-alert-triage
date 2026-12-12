"""Reproducible data preparation; no strategy training or evaluation.

Groups are built without labels: comment-free tokens, then verified token-shingle
similarity among MinHash LSH candidates. LSH is approximate candidate retrieval,
not a guarantee that all similar pairs have been found.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import tarfile
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SCANNERS = ["oyente", "mythril", "securify1", "securify2", "smartian", "sailfish"]
COMMIT = "e3e089c4d119ac4de1398345c525f06dc4f2ef96"
CSV_SHA = "42c3b98ccd77f51dbb561ab7178425ea69e10abbfe10a8dad3133bbb018e0073"
ARCHIVE_SHA = "1a2d6a70ae1903094d54da3fa7f00295d28fb4c2e75f3187b4c87ebbc7a93e45"
TOKEN_RE = re.compile(
    r"""(?P<space>\s+)|(?P<line>//[^\r\n]*)|(?P<block>/\*[\s\S]*?\*/)|"""
    r"""(?P<string>"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*')|"""
    r"""(?P<identifier>[A-Za-z_$][A-Za-z0-9_$]*)|"""
    r"""(?P<number>0[xX][0-9a-fA-F]+|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)|"""
    r"""(?P<operator>>>=|<<=|>>=|\*\*=|=>|==|!=|<=|>=|&&|\|\||\+\+|--|"""
    r"""\+=|-=|\*=|/=|%=|\|=|&=|\^=|<<|>>|\*\*)|(?P<other>[^\s])"""
)


@dataclass(frozen=True)
class PrepConfig:
    shingle_size: int = 5
    similarity_threshold: float = 0.90
    num_perm: int = 128
    bands: int = 16
    minhash_seed: int = 498
    evaluation_group_fraction: float = 0.30
    split_seed: int = 42


def file_sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def parse_sources(text):
    """Accept plain Solidity, quoted source, and Etherscan standard JSON wrappers.

    Only source contents enter tokenization. ABI, compiler settings, paths and
    metadata do not become model features. Unknown JSON is rejected, not treated
    as Solidity text.
    """
    text = text.lstrip("\ufeff").strip()

    if not text:
        raise ValueError("Empty source")

    wrapped = text.startswith("{{") and text.endswith("}}")
    candidate = text[1:-1] if wrapped else text

    if candidate.startswith(("{", '"')):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError as exc:
            raise ValueError("Unrecognized JSON-like source wrapper") from exc

        if isinstance(obj, str):
            units, _ = parse_sources(obj)

            return units, "json_string"

        if not isinstance(obj, dict):
            raise ValueError("Unsupported source JSON")

        if "SourceCode" in obj:
            units, _ = parse_sources(obj["SourceCode"])

            return units, "etherscan_record"

        sources = obj.get("sources", obj)

        if (
            isinstance(sources, dict)
            and sources
            and all(
                isinstance(v, dict) and isinstance(v.get("content"), str) for v in sources.values()
            )
        ):
            return [v["content"] for _, v in sorted(sources.items())], (
                "etherscan_double_brace" if wrapped else "standard_json"
            )

        raise ValueError("Source JSON contains no supported content mapping")

    return [text], "solidity_text"


def source_tokens(text):
    # Match quoted strings as whole tokens; // inside "https://..." is not a comment.
    return [
        m.group() for m in TOKEN_RE.finditer(text) if m.lastgroup not in {"space", "line", "block"}
    ]


def canonical_source(text):
    units, fmt = parse_sources(text)
    token_units = [source_tokens(unit) for unit in units]
    # Source-file ordering is not a semantic feature. Preserve duplicate units.
    token_units.sort(key=lambda ts: json.dumps(ts, ensure_ascii=False))

    if not any(token_units):
        raise ValueError("Source contains no code tokens")

    payload = json.dumps(token_units, ensure_ascii=False, separators=(",", ":")).encode()

    return token_units, hashlib.sha256(payload).hexdigest(), fmt


def token_shingles(token_units, k):
    result = set()

    for tokens in token_units:

        if not tokens:
            continue

        width = min(k, len(tokens))

        for start in range(len(tokens) - width + 1):
            # JSON preserves boundaries even for strings containing unusual characters.
            payload = json.dumps(
                tokens[start:start+width], ensure_ascii=False, separators=(",", ":")
            ).encode()
            result.add(int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little"))

    return np.array(sorted(result), dtype=np.uint64)


def _analyze_source(task):
    address, data, k = task

    try:
        try:
            text = data.decode("utf-8-sig")
            encoding = "utf-8-sig"
        except UnicodeDecodeError:
            # Lossless byte mapping, not a guess that all such files use Latin-1.
            # Never replace undecodable bytes, which could merge distinct literals.
            text = data.decode("latin-1")
            encoding = "latin-1-byte-preserving-fallback"

        units, normalized_sha, fmt = canonical_source(text)

        return {
            "address": address,
            "raw_source_sha256": hashlib.sha256(data).hexdigest(),
            "normalized_sha256": normalized_sha,
            "source_format": fmt,
            "source_encoding": encoding,
            "source_units": len(units),
            "token_count": sum(map(len, units)),
            # Audit only: never included in history/evaluation features.
            "annotation_markers": len(re.findall(r"<yes>\s*Reentrancy", text, re.I)),
            "shingles": token_shingles(units, k),
        }
    except Exception as exc:
        raise ValueError(f"Cannot normalize {address}: {exc}") from exc


def _minhash(task):
    values, num_perm, seed = task
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2**32, num_perm, dtype=np.uint64)
    b = rng.integers(0, 2**32, num_perm, dtype=np.uint64)
    prime = np.uint64(2**61 - 1)
    signature = np.full(num_perm, prime, dtype=np.uint64)
    low_bits = values & np.uint64(2**32 - 1)

    for start in range(0, len(low_bits), 512):
        # Products fit uint64: both factors are at most 2**32-1.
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


def load_candidates(project_dir):
    path = Path(project_dir) / "data/raw/ReentrancyStudy-Data/reentrancy_information.csv"

    if file_sha(path) != CSV_SHA:
        raise ValueError("CSV differs from the pinned snapshot; audit it before continuing")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["address"] = df["address"].str.lower()

    if df["address"].duplicated().any():
        raise ValueError("Duplicate addresses")

    for column in ["true_positive", *SCANNERS]:

        if not set(df[column]).issubset({"0", "1", "N/A"}):
            raise ValueError(f"Unexpected values in {column}")

    candidates = df.loc[df[SCANNERS].eq("1").any(axis=1)].copy()

    if not candidates["true_positive"].isin(["0", "1"]).all():
        raise ValueError("Candidate labels missing; define a policy before splitting")

    candidates["pattern"] = candidates[SCANNERS].agg("|".join, axis=1)

    return candidates.sort_values("address").reset_index(drop=True)


def _source_tasks(raw_dir, addresses, k, archive):
    seen = set()

    if archive:

        if file_sha(archive) != ARCHIVE_SHA:
            raise ValueError("Archive checksum mismatch")

        print("Pinned archive SHA-256 verified.", flush=True)

        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                path = Path(member.name)

                if not member.isfile() or path.parent.name != "deduplicated_smart_contracts":
                    continue

                address = path.stem.lower()

                if address in addresses and path.suffix == ".sol":

                    if address in seen:
                        raise ValueError(f"Duplicate source address {address}")

                    seen.add(address)
                    yield address, tar.extractfile(member).read(), k
    else:
        for path in sorted((raw_dir / "deduplicated_smart_contracts").rglob("*.sol")):
            address = path.stem.lower()

            if address in addresses:

                if address in seen:
                    raise ValueError(f"Duplicate source address {address}")

                seen.add(address)
                yield address, path.read_bytes(), k

    if seen != addresses:
        raise ValueError(f"Missing source addresses: {sorted(addresses-seen)[:10]}")


def source_inventory(raw_dir):
    """Cache freshness check, not a substitute for the recorded content hashes."""
    h = hashlib.sha256()

    for path in sorted((raw_dir / "deduplicated_smart_contracts").rglob("*.sol")):
        st = path.stat()
        h.update(f"{path.name}:{st.st_size}:{st.st_mtime_ns}\n".encode())

    return h.hexdigest()


def build_source_groups(
    project_dir, candidates, config=PrepConfig(), archive=None, workers=4, force=False
):
    project_dir = Path(project_dir)
    raw_dir = project_dir / "data/raw/ReentrancyStudy-Data"
    out = project_dir / "data/processed"
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "grouping_manifest.json"
    cache_key = {
        "csv_sha256": CSV_SHA,
        "config": asdict(config),
        "preparation_code_sha256": file_sha(__file__),
        "source_inventory_stamp": source_inventory(raw_dir),
    }

    if not force and meta_path.exists():
        manifest = json.loads(meta_path.read_text())

        if (
            manifest.get("cache_key") == cache_key
            and all(
                (out / name).exists() and file_sha(out / name) == checksum
                for name, checksum in manifest.get("output_checksums", {}).items()
            )
            and manifest.get("output_checksums")
        ):
            print("Loaded verified cached source groups.", flush=True)

            return pd.read_csv(out / "source_groups.csv", keep_default_na=False), manifest

    if config.num_perm % config.bands:
        raise ValueError("num_perm must be divisible by bands")

    start_time = time.monotonic()
    addresses = set(candidates["address"])
    tasks = _source_tasks(raw_dir, addresses, config.shingle_size, archive)
    # map uses input order; results are sorted by address before grouping.
    context = multiprocessing.get_context("spawn")

    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        records = []

        for i, record in enumerate(pool.map(_analyze_source, tasks, chunksize=32), 1):
            records.append(record)

            if i % 2000 == 0:
                print(f"Normalized {i:,}/{len(addresses):,} source files", flush=True)

        records.sort(key=lambda r: r["address"])

        if len(records) != len(addresses):
            raise ValueError("Source coverage mismatch")

        checksum_file = project_dir / "data/provenance/file_checksums.json"

        if checksum_file.exists():
            expected = {
                Path(item["path"]).stem.lower(): item["sha256"]
                for item in json.loads(checksum_file.read_text())
                if item["path"].startswith("deduplicated_smart_contracts/")
            }

            for record in records:

                if expected.get(record["address"]) != record["raw_source_sha256"]:
                    raise ValueError(f'Source differs from download record: {record["address"]}')

            print("All candidate source checksums match the download record.", flush=True)

        uf = UnionFind(len(records))
        representatives = {}
        edges = []

        for i, record in enumerate(records):
            digest = record["normalized_sha256"]

            if digest in representatives:
                j = representatives[digest]
                uf.union(i, j)
                edges.append((records[j]["address"], record["address"], "exact_tokens", 1.0))
            else:
                representatives[digest] = i

        reps = sorted(representatives.values())
        print(f"Exact normalized source groups: {len(reps):,}", flush=True)
        signatures = list(
            pool.map(
                _minhash,
                ((records[i]["shingles"], config.num_perm, config.minhash_seed) for i in reps),
                chunksize=32,
            )
        )

    rows_per_band = config.num_perm // config.bands
    buckets = defaultdict(list)
    pairs_checked = 0

    for position, (i, signature) in enumerate(zip(reps, signatures), 1):
        keys = [
            (band, signature[band * rows_per_band : (band + 1) * rows_per_band].tobytes())
            for band in range(config.bands)
        ]
        possible = set()

        for key in keys:
            possible.update(buckets[key])

        for j in sorted(possible):
            a, b = records[i]["shingles"], records[j]["shingles"]

            if min(len(a), len(b)) / max(len(a), len(b)) < config.similarity_threshold:
                continue  # Necessary size bound on Jaccard similarity.

            pairs_checked += 1
            similarity = shingle_jaccard(a, b)

            if similarity >= config.similarity_threshold:
                uf.union(i, j)
                edges.append(
                    (records[j]["address"], records[i]["address"], "near_tokens", similarity)
                )

        for key in keys:
            buckets[key].append(i)

        if position % 2000 == 0:
            print(f"Compared {position:,}/{len(reps):,} representatives", flush=True)

    group_rows = []

    for i, record in enumerate(records):
        group_rows.append(
            {k: v for k, v in record.items() if k != "shingles"}
            | {"code_group": "cg_" + records[uf.find(i)]["address"][2:]}
        )

    groups = pd.DataFrame(group_rows)
    groups.to_csv(out / "source_groups.csv", index=False)
    pd.DataFrame(edges, columns=["address_a", "address_b", "relation", "similarity"]).to_csv(
        out / "grouping_edges.csv", index=False
    )
    manifest = {
        "cache_key": cache_key,
        "dataset_commit": COMMIT,
        "source_input": "verified_pinned_archive" if archive else "local_source_files",
        "source_files": len(groups),
        "source_formats": dict(Counter(groups.source_format)),
        "source_encodings": dict(Counter(groups.source_encoding)),
        "files_with_annotation_markers": int(groups.annotation_markers.gt(0).sum()),
        "exact_normalized_groups": len(reps),
        "code_groups": groups.code_group.nunique(),
        "near_pairs_checked": pairs_checked,
        "near_edges": sum(e[2] == "near_tokens" for e in edges),
        "largest_group": int(groups.code_group.value_counts().max()),
        "elapsed_seconds": round(time.monotonic() - start_time, 2),
        "limitations": [
            "Lexical similarity, not semantic equivalence or an independent vulnerability audit.",
            (
                "MinHash LSH can miss similar pairs. Only retrieved pairs receive full"
                " 64-bit-shingle Jaccard verification."
            ),
            (
                "Groups are connected components; endpoints of a transitive chain may have"
                " similarity below the threshold."
            ),
            (
                "Shared libraries may merge distinct projects; renamed or rewritten clones may"
                " remain separate."
            ),
            (
                "Labels and annotation markers are excluded from grouping decisions. Annotation"
                " counts are audit-only."
            ),
            (
                "Cache checks source names/sizes/mtime plus code/config and generated-file"
                " checksums; use force to rehash source content."
            ),
        ],
    }
    manifest["output_checksums"] = {
        name: file_sha(out / name) for name in ["source_groups.csv", "grouping_edges.csv"]
    }
    meta_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f'Built {manifest["code_groups"]:,} code groups.', flush=True)

    return groups, manifest


def split_candidates(candidates, groups, config=PrepConfig()):
    data = candidates.merge(
        groups[["address", "code_group"]], on="address", how="left", validate="one_to_one"
    )

    if data.code_group.isna().any():
        raise ValueError("Some candidates have no code group")

    # No label stratification, seed search, or positive-count acceptance rule.
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=config.evaluation_group_fraction, random_state=config.split_seed
    )
    history_idx, evaluation_idx = next(splitter.split(data, groups=data.code_group))
    data["split"] = ""
    data.loc[history_idx, "split"] = "history"
    data.loc[evaluation_idx, "split"] = "evaluation"
    history = data.loc[data.split.eq("history")].copy()
    evaluation = data.loc[data.split.eq("evaluation")].copy()
    assert set(history.code_group).isdisjoint(evaluation.code_group)
    assert set(history.address).isdisjoint(evaluation.address)
    assert len(history) + len(evaluation) == len(candidates)

    return data, history, evaluation


def export_split(project_dir, data, history, evaluation, groups, config=PrepConfig()):
    out = Path(project_dir) / "data/processed"
    out.mkdir(parents=True, exist_ok=True)
    # Explicit feature whitelist prevents audit fields or labels entering policies.
    feature_columns = ["address", *SCANNERS, "pattern", "code_group"]
    history[feature_columns + ["true_positive"]].to_csv(out / "history.csv", index=False)
    evaluation[feature_columns].to_csv(out / "evaluation_features.csv", index=False)
    evaluation[["address", "true_positive"]].to_csv(out / "evaluation_labels.csv", index=False)
    data[["address", "code_group", "split"]].to_csv(out / "split_assignments.csv", index=False)
    summary_rows = []

    for name, frame in [("all", data), ("history", history), ("evaluation", evaluation)]:
        pos = int(frame.true_positive.eq("1").sum())
        summary_rows.append(
            {
                "split": name,
                "contracts": len(frame),
                "code_groups": frame.code_group.nunique(),
                "patterns": frame.pattern.nunique(),
                "positive_contracts": pos,
                "negative_contracts": len(frame) - pos,
                "positive_code_groups": frame.loc[
                    frame.true_positive.eq("1"), "code_group"
                ].nunique(),
                "positive_rate": pos / len(frame) if len(frame) else None,
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "split_summary.csv", index=False)
    label_diversity = data.groupby("code_group").true_positive.nunique()
    manifest = {
        "dataset_commit": COMMIT,
        "csv_sha256": CSV_SHA,
        "config": asdict(config),
        "split_method": "GroupShuffleSplit; 30% of groups, not necessarily 30% of rows",
        "label_stratified": False,
        "seed_selected_using_labels": False,
        "mixed_label_code_groups": int(label_diversity.gt(1).sum()),
        "evaluation_patterns_unseen_in_history": len(
            set(evaluation.pattern) - set(history.pattern)
        ),
        "evaluation_contracts_in_unseen_patterns": int(
            (~evaluation.pattern.isin(history.pattern)).sum()
        ),
        "budgets_feasible": {str(b): len(evaluation) >= b for b in [25, 50, 100]},
        "summary": summary_rows,
        "status": "One fixed data-preparation split; repeated strategy experiments have not run.",
        "warnings": [
            (
                "Label file separation is an API boundary, not access-control security. The"
                " simulator must hide unrevealed labels."
            ),
            "Keep mixed-label groups intact. Do not relabel or discard them to improve results.",
            (
                "No validation split exists yet. Any tuning needs a group-aware split inside"
                " history, not the evaluation set."
            ),
            (
                "Physical raw-source annotations and source audit counts must never become strategy"
                " inputs."
            ),
        ],
    }

    if not history.true_positive.eq("1").any() or not evaluation.true_positive.eq("1").any():
        manifest["warnings"].append(
            "One partition has no positive labels; report this without silently searching for"
            " another seed."
        )

    names = [
        "history.csv",
        "evaluation_features.csv",
        "evaluation_labels.csv",
        "split_assignments.csv",
        "split_summary.csv",
    ]
    manifest["output_checksums"] = {name: file_sha(out / name) for name in names}
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    return summary, manifest


def choose_archive(project_dir):
    temp = Path("/private/tmp/ie498-e3e089c4d119.tar.gz")

    if temp.exists() and temp.stat().st_size == 696420900:
        return temp

    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--source-archive", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = PrepConfig()
    candidates = load_candidates(args.project_dir)
    groups, _ = build_source_groups(
        args.project_dir,
        candidates,
        config,
        archive=args.source_archive or choose_archive(args.project_dir),
        workers=args.workers,
        force=args.force,
    )
    data, history, evaluation = split_candidates(candidates, groups, config)
    summary, _ = export_split(args.project_dir, data, history, evaluation, groups, config)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
