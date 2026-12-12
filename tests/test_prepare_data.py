import json

import pandas as pd
import pytest

from prepare_data import (
    SCANNERS,
    PrepConfig,
    canonical_source,
    parse_sources,
    source_tokens,
    split_candidates,
    export_split,
    _analyze_source,
    build_source_groups,
)


def test_comments_cannot_leak_labels_but_string_contents_are_preserved():
    clean = 'contract A { string constant x = "https://x/y/*literal*/"; }'
    annotated = (
        "// <yes> Reentrancy\ncontract A /* arbitrary */ {\n string constant x ="
        ' "https://x/y/*literal*/";\n}'
    )
    assert canonical_source(clean)[1] == canonical_source(annotated)[1]
    tokens = source_tokens(annotated)
    assert '"https://x/y/*literal*/"' in tokens
    assert "Reentrancy" not in tokens
    different_literal = clean.replace("https://x/y", "https://x/z")
    assert canonical_source(clean)[1] != canonical_source(different_literal)[1]


def test_multi_file_wrappers_extract_only_code_and_ignore_metadata():
    sources = {"a.sol": {"content": "contract A {}"}, "b.sol": {"content": "contract B {}"}}
    one = json.dumps(
        {"language": "Solidity", "sources": sources, "settings": {"metadata": "<yes> Reentrancy"}}
    )
    two = json.dumps({"sources": dict(reversed(list(sources.items())))})
    assert canonical_source(one)[1] == canonical_source(two)[1]
    assert canonical_source("{" + one + "}")[1] == canonical_source(one)[1]

    with pytest.raises(ValueError):
        parse_sources('{"abi": []}')


def test_operator_boundaries_are_not_erased_by_normalization():
    assert source_tokens("a >= b") != source_tokens("a > = b")
    assert source_tokens('x = "// <yes> Reentrancy";')[-2] == '"// <yes> Reentrancy"'


def test_non_utf8_comments_are_handled_without_replacing_literal_bytes():
    a = _analyze_source(("a", b"// currency \xa3\ncontract A {}", 5))
    b = _analyze_source(("b", b"contract A {}", 5))
    assert a["normalized_sha256"] == b["normalized_sha256"]
    assert a["source_encoding"] == "latin-1-byte-preserving-fallback"
    x = _analyze_source(("x", b'contract A { string x="\xa3"; }', 5))
    y = _analyze_source(("y", b'contract A { string x="\xa4"; }', 5))
    assert x["normalized_sha256"] != y["normalized_sha256"]


def fixture_data():
    rows = [
        {
            "address": f"address_{i:02d}",
            **{s: "1" if s == "oyente" else "0" for s in SCANNERS},
            "pattern": "1|0|0|0|0|0",
            "true_positive": str(i % 3 == 0).replace("True", "1").replace("False", "0"),
        }
        for i in range(30)
    ]
    candidates = pd.DataFrame(rows)
    groups = pd.DataFrame(
        {
            "address": candidates.address,
            "code_group": [f"family_{i//3}" for i in range(30)],
            "annotation_markers": [99] * 30,
        }
    )

    return candidates, groups


def test_split_is_group_disjoint_reproducible_and_does_not_consult_labels():
    candidates, groups = fixture_data()
    first, history, evaluation = split_candidates(candidates, groups)
    changed = candidates.copy()
    changed["true_positive"] = "0"
    second, _, _ = split_candidates(changed, groups)
    assert first[["address", "split"]].equals(second[["address", "split"]])
    assert set(history.code_group).isdisjoint(evaluation.code_group)
    assert len(first) == len(candidates)
    assert first.groupby("code_group").split.nunique().eq(1).all()


def test_export_feature_whitelist_excludes_labels_and_annotation_metadata(tmp_path):
    candidates, groups = fixture_data()
    data, history, evaluation = split_candidates(candidates, groups)
    export_split(tmp_path, data, history, evaluation, groups, PrepConfig())
    out = tmp_path / "data/processed"
    features = pd.read_csv(out / "evaluation_features.csv", keep_default_na=False)
    labels = pd.read_csv(out / "evaluation_labels.csv", dtype=str)
    assert "true_positive" not in features
    assert "annotation_markers" not in features
    assert set(labels.address) == set(features.address)
    assert len(features) == len(evaluation)


def test_end_to_end_groups_exact_and_near_clones_without_consulting_labels(tmp_path):
    source_dir = tmp_path / "data/raw/ReentrancyStudy-Data/deduplicated_smart_contracts"
    source_dir.mkdir(parents=True)
    original = "contract A {" + "".join(f"uint v{i} = {i};" for i in range(100)) + "}"
    sources = [
        original,
        "// <yes> Reentrancy\n" + original,
        original.replace("v50 = 50", "v50 = 999"),
        'contract Other { function say() public pure returns(string memory) { return "hello"; } }',
    ]
    addresses = ["0x" + str(i).zfill(40) for i in range(4)]

    for address, source in zip(addresses, sources):
        (source_dir / (address + ".sol")).write_text(source)

    candidates = pd.DataFrame({"address": addresses, "true_positive": ["0", "1", "0", "1"]})
    groups, manifest = build_source_groups(tmp_path, candidates, workers=1)
    by_address = groups.set_index("address").code_group
    assert by_address[addresses[0]] == by_address[addresses[1]] == by_address[addresses[2]]
    assert by_address[addresses[0]] != by_address[addresses[3]]
    assert manifest["exact_normalized_groups"] == 3
    assert manifest["near_edges"] >= 1
    candidates["true_positive"] = "0"
    groups_again, _ = build_source_groups(tmp_path, candidates, workers=1, force=True)
    assert groups[["address", "code_group"]].equals(groups_again[["address", "code_group"]])
