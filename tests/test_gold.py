"""Unit tests for gold.py (review sheets, drafts, numeric table ordering, checked flag, CLI)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from bioparser_ft.document import build_document
from bioparser_ft.gold import draft, gold_records, main, review_sheet


def _table_block(i: int, base: int = 30) -> dict[str, object]:
    return {
        "type": "table",
        "bbox": [0.1, 0.1, 0.9, 0.4],
        "captions": [{"bbox": [0, 0, 1, 1], "content": f"Table {i}."}],
        "footnotes": [],
        "content": (
            f"<table><tr><td>Species</td><td>FA (mm)</td></tr>"
            f"<tr><td>Myotis ater</td><td>{base + i}.0</td></tr></table>"
        ),
    }


def _structured_zip(path: Path) -> None:
    payload = {"pages": [{"page_idx": "0", "blocks": [_table_block(i, 30) for i in range(1, 11)]}]}
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("structured_content.json", json.dumps(payload))
        zf.writestr("markdown.md", "# Test\n")


def test_gold_records_sorts_tables_numerically_t2_before_t10() -> None:
    doc = build_document(
        {"pages": [{"page_idx": "0", "blocks": [_table_block(i, 40) for i in range(1, 11)]}]}, key="014"
    )
    mapping = {
        "records": True,
        "traits_in": "columns",
        "template": "{mean}",
        "traits": [{"index": 1, "unit": "mm"}],
        "groups": [{"index": 1, "from": {"taxon": 0}}],
    }
    gold = {
        "article": "014",
        "checked": True,
        "tables": {"T10": {"mapping": mapping}, "T2": {"mapping": mapping}},
        "text_records": [{"record": {"verbatimScientificName": "Myotis ater", "verbatimTraitValue": "5.5"}}],
    }
    recs = gold_records(gold, doc, references="Doe, 2020")
    assert [r["table"] for r in recs if "table" in r] == ["T2", "T10"]
    assert recs[0]["record"]["verbatimTraitValue"] == "42.0"
    assert recs[1]["record"]["verbatimTraitValue"] == "50.0"
    assert all(r["record"]["references"] == "Doe, 2020" for r in recs)


def test_gold_review_sheet_draft_and_cli_skip_unchecked_and_missing_links(tmp_path: Path) -> None:
    zip_path = tmp_path / "014.zip"
    _structured_zip(zip_path)
    links_path = tmp_path / "links.jsonl"
    mappings_path = tmp_path / "mappings.jsonl"
    link_item = {
        "article": "014",
        "path": str(zip_path),
        "row": 0,
        "excluded": None,
        "record": {
            "references": "Doe, 2020",
            "verbatimScientificName": "Myotis ater",
            "verbatimTraitName": "FA",
            "verbatimTraitValue": "31.0",
        },
        "evidence": {"kind": "table", "table": "T1", "page": 1, "cells": [[1, 1]], "values": ["31.0"]},
    }
    links_path.write_text(json.dumps(link_item) + "\n", encoding="utf-8")
    mappings_path.write_text("", encoding="utf-8")

    out_dir = tmp_path / "gold"
    # Missing article "999" in links must NOT crash with IndexError
    main(
        [
            "sheets",
            "--links",
            str(links_path),
            "--mappings",
            str(mappings_path),
            "--out-dir",
            str(out_dir),
            "--articles",
            "014",
            "999",
        ]
    )
    assert (out_dir / "014" / "review.md").is_file()
    assert not (out_dir / "999").exists()

    main(
        [
            "draft",
            "--links",
            str(links_path),
            "--mappings",
            str(mappings_path),
            "--out-dir",
            str(out_dir),
            "--articles",
            "014",
            "999",
        ]
    )
    draft_data = json.loads((out_dir / "014" / "gold_draft.json").read_text(encoding="utf-8"))
    assert draft_data["checked"] is False

    # gold.json with checked=false MUST be skipped by `records`
    (out_dir / "014" / "gold.json").write_text(json.dumps(draft_data), encoding="utf-8")
    main(
        [
            "records",
            "--links",
            str(links_path),
            "--mappings",
            str(mappings_path),
            "--out-dir",
            str(out_dir),
            "--articles",
            "014",
        ]
    )
    assert not (out_dir / "014" / "gold_records.jsonl").exists()

    # Once checked=true, `records` writes gold_records.jsonl
    draft_data["checked"] = True
    draft_data["tables"] = {
        "T1": {
            "mapping": {
                "records": True,
                "traits_in": "columns",
                "template": "{mean}",
                "traits": [{"index": 1, "unit": "mm"}],
                "groups": [{"index": 1, "from": {"taxon": 0}}],
            }
        }
    }
    (out_dir / "014" / "gold.json").write_text(json.dumps(draft_data), encoding="utf-8")
    main(
        [
            "records",
            "--links",
            str(links_path),
            "--mappings",
            str(mappings_path),
            "--out-dir",
            str(out_dir),
            "--articles",
            "014",
        ]
    )
    lines = (out_dir / "014" / "gold_records.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["record"]["verbatimTraitValue"] == "31.0"

    # Also exercise review_sheet & draft directly
    from bioparser_ft.document import load_document

    doc = load_document(zip_path, key="014")
    md = review_sheet(doc, [link_item], {})
    assert "# Gold review: 014" in md and "Table 1." in md
    d = draft(doc, [link_item], {})
    assert d["article"] == "014" and "T1" in d["tables"]
