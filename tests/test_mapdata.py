"""The examples of the mapping dataset (mapdata.build_examples). No GPU."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from bioparser_ft.mapdata import build_examples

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


def write_inputs(tmp_path: Path, mapping: dict[str, Any]) -> tuple[Path, Path, Path]:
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
