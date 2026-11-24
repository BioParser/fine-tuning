"""Targets with the names of the article (article_targets.py)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from bioparser_ft.article_targets import main
from bioparser_ft.rowformat import parse_model_text, to_model_text

TABLE_HTML = (
    "<table><tr><td>Species</td><td>FA (mm)</td></tr>"
    "<tr><td>M. ater</td><td>40.1</td></tr><tr><td>M. nigra</td><td>41.5</td></tr></table>"
)


def curator_target(*rows: tuple[str, str]) -> str:
    """A target in the form of the delivered labels."""
    records = [
        {
            "verbatimScientificName": taxon,
            "taxonRank": "Species",
            "verbatimTraitName": "FA - forearm length",
            "verbatimTraitUnit": "mm",
            "verbatimTraitValue": value,
        }
        for taxon, value in rows
    ]
    return to_model_text(records, "keyed")


def example(block_id: str, target: str, **extra: object) -> dict[str, object]:
    return {
        "id": block_id,
        "task": "records",
        "article_id": "x1",
        "output_format": "keyed",
        **extra,
        "messages": [
            {"role": "system", "content": "Extract."},
            {"role": "user", "content": "Table 1. Forearm length (FA).\n" + TABLE_HTML},
            {"role": "assistant", "content": target},
        ],
    }


def test_the_targets_get_the_names_of_the_article(tmp_path: Path) -> None:
    zip_path = tmp_path / "x1.zip"
    block = {"type": "table", "bbox": [0, 0, 1, 1], "content": TABLE_HTML, "captions": [], "footnotes": []}
    text = {
        "type": "text",
        "bbox": [0, 0, 1, 1],
        "content": "We measured the forearm length (FA) of Myotis ater.",
    }
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "structured_content.json", json.dumps({"pages": [{"page_idx": "0", "blocks": [text, block]}]})
        )
    links = tmp_path / "links.jsonl"
    links.write_text(json.dumps({"article": "x1", "path": str(zip_path)}) + "\n")
    data = tmp_path / "data"
    data.mkdir()
    real = example(
        "x1", curator_target(("Myotis ater", "40.1"), ("Myotis nigra", "41.5"), ("Myotis alba", "77.7"))
    )
    simulated = example("x1~1", curator_target(("Myotis ater", "39.0")), augment="values")
    (data / "train.jsonl").write_text(json.dumps(real) + "\n" + json.dumps(simulated) + "\n")
    (data / "build_report.json").write_text("{}")
    out = tmp_path / "out"
    main(["--dataset-dir", str(data), "--out-dir", str(out), "--links", str(links)])
    rows = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    records = parse_model_text(rows[0]["messages"][-1]["content"]).records
    assert [(r["verbatimScientificName"], r["verbatimTraitName"]) for r in records] == [
        ("M. ater", "FA"),
        ("M. nigra", "FA"),
        ("Myotis alba", "FA - forearm length"),  # 77.7 has no evidence: the names stay
    ]
    assert rows[0]["targets"] == "article-names"
    assert rows[1] == simulated  # A simulated example keeps its target
    assert (out / "build_report.json").is_file()
