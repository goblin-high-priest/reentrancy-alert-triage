"""Extract the project subset from the pinned repository archive.

The archive itself is never modified.
"""

from pathlib import Path, PurePosixPath
from datetime import datetime
from zoneinfo import ZoneInfo
import collections
import csv
import hashlib
import json
import shutil
import tarfile

DATA_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = DATA_DIR / "raw" / "ReentrancyStudy-Data"
COMMIT = "e3e089c4d119ac4de1398345c525f06dc4f2ef96"
ARCHIVE = DATA_DIR / "downloads" / f"ReentrancyStudy-Data-{COMMIT[:12]}.tar.gz"
TOOLS = ["oyente", "mythril", "securify1", "securify2", "smartian", "sailfish"]


def sha256(path):
    hasher = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(block)

    return hasher.hexdigest()


# The CSV unpacked in Step 0 tells us which source files to extract
csv_path = RAW_DIR / "reentrancy_information.csv"

if not csv_path.exists():
    raise FileNotFoundError(
        f"{csv_path} is missing. Unpack it from the archive first "
        "(README, Step 0, step 3)."
    )

with csv_path.open(newline="") as f:
    rows = list(csv.DictReader(f))

selected = [r for r in rows if any(r[t] == "1" for t in TOOLS)]
flagged = {r["address"].lower() for r in selected}
root_files = {
    "LICENSE",
    "README.md",
    "contract_information_etherscan.csv",
    "hash_to_address.json",
    "load_reentrancy_information.py",
    "materials_to_reentrancy.pdf",
    "reentrancy_information.csv",
}
counts = collections.Counter()
inventory = []
source_addresses = set()
archive_members = 0

# Stream through the archive and keep only the files the project uses
with tarfile.open(ARCHIVE, "r|gz") as archive:
    for member in archive:
        archive_members += 1
        parts = PurePosixPath(member.name).parts

        if len(parts) < 2 or not member.isfile():
            continue

        relative = PurePosixPath(*parts[1:])

        if ".." in relative.parts or relative.is_absolute():
            raise ValueError("Unsafe archive path")

        top = relative.parts[0]
        candidate_source = (
            top == "deduplicated_smart_contracts"
            and relative.suffix == ".sol"
            and relative.stem.lower() in flagged
        )
        keep = (
            str(relative) in root_files
            or top in {"paper", "reentrant_contracts"}
            or candidate_source
        )

        if not keep:
            continue

        target = RAW_DIR / str(relative)
        target.parent.mkdir(parents=True, exist_ok=True)

        with archive.extractfile(member) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)

        digest = sha256(target)
        inventory.append({
            "path": str(relative),
            "bytes": target.stat().st_size,
            "sha256": digest,
        })
        counts[top if len(relative.parts) > 1 else "root_files"] += 1

        if candidate_source:
            source_addresses.add(relative.stem.lower())

missing = sorted(flagged - source_addresses)
mapping = json.loads((RAW_DIR / "hash_to_address.json").read_text())

with (RAW_DIR / "contract_information_etherscan.csv").open(newline="") as f:
    meta = csv.reader(f)
    meta_columns = next(meta)
    meta_rows = sum(1 for _ in meta)

all_labels = collections.Counter(r["true_positive"] for r in rows)
flagged_labels = collections.Counter(r["true_positive"] for r in selected)
manifest = {
    "repository": "https://github.com/InPlusLab/ReentrancyStudy-Data",
    "commit": COMMIT,
    "archive_url": (
        "https://codeload.github.com/InPlusLab/ReentrancyStudy-Data/tar.gz/"
        f"{COMMIT}"
    ),
    "download_verified_at": (
        datetime.now(ZoneInfo("America/Chicago")).isoformat()
    ),
    "archive_bytes": ARCHIVE.stat().st_size,
    "archive_sha256": sha256(ARCHIVE),
    "archive_members": archive_members,
    "extracted_files_by_category": dict(counts),
    "extracted_bytes": sum(x["bytes"] for x in inventory),
    "csv_rows": len(rows),
    "unique_addresses": len({r["address"].lower() for r in rows}),
    "scanner_columns": TOOLS,
    "all_label_counts": dict(all_labels),
    "flagged_contracts": len(selected),
    "flagged_label_counts": dict(flagged_labels),
    "flagged_source_files": len(source_addresses),
    "missing_flagged_sources": missing,
    "hash_mapping_entries": len(mapping),
    "contract_metadata_rows": meta_rows,
    "contract_metadata_columns": meta_columns,
    "scope": (
        "Full repository retained in archive. Extracted all root files, "
        "paper and labeled reentrant contracts, plus source files for all "
        "flagged candidates. Other source files and raw scanner outputs "
        "remain in archive."
    ),
    "caveats": [
        (
            "The CSV at this commit has 46 positive labels in the flagged "
            "subset. The paper PDF in this repository reports 34 and the "
            "version on the authors' website reports 31; the CSV history "
            "shows labels revised 34 -> 41 -> 46 (see "
            "label_version_audit.json). Do not conflate these counts."
        ),
        (
            "A positive label is an author-provided annotation, not "
            "independent exploit verification by this project."
        ),
        (
            "N/A scanner output is missing analysis and must not be treated "
            "as a zero."
        ),
        (
            "This manifest covers download and extraction only; splits and "
            "experiments are recorded under data/processed/ and results/."
        ),
    ],
}

provenance_dir = DATA_DIR / "provenance"
(provenance_dir / "download_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)
(provenance_dir / "file_checksums.json").write_text(
    json.dumps(inventory, indent=2) + "\n"
)
print(json.dumps(manifest, indent=2), flush=True)
