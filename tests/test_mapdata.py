"""The examples of the mapping dataset (mapdata.build_examples). No GPU."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from bioparser_ft.mapdata import build_examples, main
from bioparser_ft.maprun import silver_scores_of_predictions, silver_set

HTML = (
    "<table><tr><td></td><td>M. ater</td><td>M. nigra</td></tr>"
    "<tr><td>FA</td><td>40.1</td><td>41.5</td></tr><tr><td>GLS</td><td>15.2</td><td>15.9</td></tr></table>"
)
BLOCK = {"type": "table", "bbox": [0, 0, 1, 1], "content": HTML, "captions": [], "footnotes": []}
MAPPING: dict[str, Any] = {
    "table": "T1",
    "traits_in": "rows",
    "fields": {"unit": "mm"},
    "groups": [{"lines": [1, 2], "from": {"taxon": 0}}],
    "traits": [{"index": 1}, {"index": 2}],
}


def write_inputs(tmp_path: Path, mapping: dict[str, Any], *, target: bool = True) -> tuple[Path, Path, Path]:
    zip_path = tmp_path / "x1.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("structured_content.json", json.dumps({"pages": [{"page_idx": "0", "blocks": [BLOCK]}]}))
    link = {"article": "x1", "path": str(zip_path), "evidence": {"kind": "table", "table": "T1"}}
    links = tmp_path / "links.jsonl"
    links.write_text(json.dumps(link) + "\n")
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"per_article": {"x1": {"excluded": None, "found_values": 1.0}}}))
    mappings = tmp_path / "mappings.jsonl"
    item = {"article": "x1", "table": "T1", "mapping": mapping, "reproduced": 4, "rows": 4}
    if target:  # bioparser-induce writes the target in the words of the article
        item.update({"target": mapping, "target_error": ""})
    mappings.write_text(json.dumps(item) + "\n")
    return links, report, mappings


@pytest.mark.parametrize(
    ("mapping", "reason"),
    [
        (MAPPING, "mapping"),
        ({**MAPPING, "groups": [{"index": 9}]}, "skipped: the code refuses the mapping"),  # No line 9
        ({**MAPPING, "template": "{mean} " * 9}, "skipped: the code refuses the mapping"),  # Too many slots
    ],
)
def test_a_target_mapping_must_be_valid_for_the_code(
    tmp_path: Path, mapping: dict[str, Any], reason: str
) -> None:
    examples, counts = build_examples(*write_inputs(tmp_path, mapping))
    assert counts == {reason: 1}
    assert len(examples["x1"]) == (1 if reason == "mapping" else 0)


def test_no_example_without_a_target(tmp_path: Path) -> None:
    examples, counts = build_examples(*write_inputs(tmp_path, MAPPING, target=False))
    assert counts == {"skipped: no target (no target in the file)": 1} and examples["x1"] == []


def test_variants_are_for_the_train_split_only(tmp_path: Path) -> None:
    inputs = write_inputs(tmp_path, MAPPING)
    examples, counts = build_examples(*inputs, variants=2)
    assert counts == {"mapping": 1, "variants": 2}
    rows = examples["x1"]
    assert [r["variant"] for r in rows] == [False, True, True]
    assert len({r["messages"][1]["content"] for r in rows}) == 3  # Three different tables
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps({"folds": [["x1"], [], [], [], []]}))
    links, report, mappings = inputs
    out = tmp_path / "v"
    args = [
        "--links",
        str(links),
        "--report",
        str(report),
        "--mappings",
        str(mappings),
        "--folds",
        str(folds),
    ]
    main([*args, "--out-dir", str(out), "--variants", "2"])
    test = (tmp_path / "v_f0" / "test.jsonl").read_text().splitlines()
    train = (tmp_path / "v_f1" / "train.jsonl").read_text().splitlines()
    assert [json.loads(r)["id"] for r in test] == ["x1#T1"]
    assert [json.loads(r)["id"] for r in train] == ["x1#T1", "x1#T1#v1", "x1#T1#v2"]


def test_the_silver_records_of_the_tables_with_a_target(tmp_path: Path) -> None:
    links, _, mappings = write_inputs(tmp_path, MAPPING)
    records, tables = silver_set(mappings, ["x1"], links_path=links)
    assert tables == {"x1": {"T1"}}
    assert sorted(
        (r["verbatimScientificName"], r["verbatimTraitName"], r["verbatimTraitValue"]) for r in records["x1"]
    ) == [
        ("M. ater", "FA", "40.1"),
        ("M. ater", "GLS", "15.2"),
        ("M. nigra", "FA", "41.5"),
        ("M. nigra", "GLS", "15.9"),
    ]
    assert silver_set(mappings, ["x1"], min_reproduced=1.1, links_path=links) == ({}, {})


def test_the_block_model_against_the_silver_targets(tmp_path: Path) -> None:
    links, _, mappings = write_inputs(tmp_path, MAPPING)

    def rec(taxon: str, trait: str, value: str) -> dict[str, str]:
        return {
            "verbatimScientificName": taxon,
            "verbatimTraitName": trait,
            "verbatimTraitValue": value,
            "verbatimTraitUnit": "mm",
        }

    # The form of the delivered labels: the abbreviation of the table with a definition
    run = [
        rec("M. ater", "FA - forearm length", "40.1"),
        rec("M. nigra", "GLS - greatest length of skull", "15.9"),
    ]
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(json.dumps({"run": "r", "fold": 0, "article": "x1", "records": run}) + "\n")
    scores, same = silver_scores_of_predictions(predictions, "r", mappings, links_path=links)
    assert same == dict.fromkeys(
        ("verbatimScientificName", "scientificName", "verbatimTraitName", "traitName"), 1.0
    )
    tp, n_pred, n_gold = scores["x1"]["value"]
    assert tp == n_pred > 0 and n_gold > n_pred  # All the values of the run are correct; two are missing
