"""Strict PDF-only local-evidence target purification (ets_targets.py) & joint exclusion rules."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from conftest import ets_row, write_ets

from bioparser_ft.build_dataset import build, exclusion_reason
from bioparser_ft.coverage import Coverage
from bioparser_ft.document import build_document
from bioparser_ft.ets_targets import assign_rows_with_evidence, purify_article_records
from bioparser_ft.pairing import exclusion_reason as pairing_exclusion_reason
from bioparser_ft.rowformat import parse_model_text


def _sample_doc() -> Any:
    html = (
        "<table>"
        "<tr><td>Species</td><td>Sex</td><td>FA (mm)</td></tr>"
        "<tr><td>M. ater</td><td>Males</td><td>37.42 ± 0.83 (n = 12)</td></tr>"
        "<tr><td>M. nigra</td><td></td><td>41.50</td></tr>"
        "</table>"
    )
    return build_document(
        {
            "pages": [
                {
                    "page_idx": "0",
                    "blocks": [
                        {"type": "doc_title", "bbox": [0, 0, 1, 1], "content": "Bats of Kumbira", "level": 1},
                        {"type": "paragraph_title", "bbox": [0, 0, 1, 1], "content": "Methods", "level": 2},
                        {
                            "type": "text",
                            "bbox": [0, 0, 1, 1],
                            "content": "We measured adults of Myotis ater and Myotis nigra. Means and SD are reported in mm.",
                        },
                        {
                            "type": "table",
                            "bbox": [0, 0, 1, 1],
                            "content": html,
                            "captions": [{"bbox": [0, 0, 1, 1], "content": "Table 1. Forearm length (FA)."}],
                            "footnotes": [],
                        },
                    ],
                }
            ]
        },
        "x1",
    )


def test_purify_article_records_strips_non_pdf_client_columns_and_ungrounded_rows() -> None:
    doc = _sample_doc()
    records = [
        {
            "references": "Doe, J., 2020. Bats of Kumbira.",
            "verbatimScientificName": "Myotis ater",
            "taxonRank": "Species",
            "verbatimTraitName": "Forearm length (FA)",
            "verbatimTraitUnit": "mm",
            "individualCount": "12",
            "verbatimTraitValue": "37.42",
            "dispersion": "0.83",
            "statisticalMethod": "SD",
            "sex": "Male",
            "lifeStage": "Adult",  # Stated only in Methods prose, NOT locally at Table 1!
            "measurementDeterminedBy": "J. Doe",  # Curator-added: always emptied
            "verbatimLocality": "Kumbira",  # In title: kept
            "associatedReferences": "Original study",
        },
        {
            "references": "Doe, J., 2020. Bats of Kumbira.",
            "verbatimScientificName": "Myotis nigra",
            "taxonRank": "Species",
            "verbatimTraitName": "Forearm length (FA)",
            "verbatimTraitUnit": "cm",  # Absent from PDF!
            "individualCount": "1",  # Curator-added n=1 not stated locally!
            "verbatimTraitValue": "41.50",
            "dispersion": "",
            "statisticalMethod": "SD",  # No dispersion!
            "sex": "Unknown",  # Not stated locally!
            "lifeStage": "Adult",
            "measurementDeterminedBy": "J. Doe",
            "verbatimLocality": "Secret External Site",  # Absent from PDF!
            "associatedReferences": "Original study",
        },
        {
            "references": "Doe, J., 2020. Bats of Kumbira.",
            "verbatimScientificName": "Myotis ater",
            "verbatimTraitName": "Body mass",
            "verbatimTraitValue": "99.99",  # Not in PDF: dropped
        },
    ]
    kept, evs, stats = purify_article_records(doc, records, drop_references=True)
    assert len(kept) == len(evs) == 2
    assert stats.dropped_no_evidence == 1
    first, second = kept
    # First row: keeps clean ETS name/trait (no align overwrite), sex=Male, n=12, SD, mm, Kumbira; drops Adult/by/ref
    assert first["verbatimScientificName"] == "Myotis ater"
    assert first["verbatimTraitName"] == "Forearm length (FA)"
    assert first["sex"] == "Male" and first["individualCount"] == "12"
    assert first["statisticalMethod"] == "SD" and first["verbatimTraitUnit"] == "mm"
    assert first["verbatimLocality"] == "Kumbira"
    assert first["lifeStage"] == "" and first["measurementDeterminedBy"] == "" and first["references"] == ""
    # Second row: single-specimen n=1 kept; strips absent unit cm, SD without dispersion, Unknown sex, Adult, external locality
    assert second["verbatimTraitUnit"] == ""
    assert second["individualCount"] == "1"
    assert second["statisticalMethod"] == ""
    assert second["sex"] == "" and second["lifeStage"] == ""
    assert second["verbatimLocality"] == "" and second["measurementDeterminedBy"] == ""

    # Explicit align_names=True, align_traits=True still aligns to table wording when requested
    aligned, _, _ = purify_article_records(doc, records[:1], align_names=True, align_traits=True)
    assert aligned[0]["verbatimScientificName"] == "M. ater"
    assert aligned[0]["verbatimTraitName"] == "FA"

    # Non-destructive column-only mode keeps unlinked rows while stripping measurementDeterminedBy
    kept_nd, _, _ = purify_article_records(doc, records, keep_unlinked_rows=True)
    assert len(kept_nd) == 3
    assert all(r.get("measurementDeterminedBy", "") == "" for r in kept_nd)


def test_exclusion_reason_enforces_joint_name_and_evidence_coverage() -> None:
    recs = [{"verbatimScientificName": "A b", "verbatimTraitValue": "10.5"}]
    # Supplement article 006 pattern: val_cov=0.68 >= 0.50, values_total=100, but name_cov=0.04!
    cov_006 = Coverage(values_total=100, values_found=68, names_total=50, names_found=2)
    assert exclusion_reason(recs, cov_006, 0.5, 0.5) == "name coverage 4% < 50%"
    assert pairing_exclusion_reason(recs, cov_006, 0.5, 0.5) == "name coverage 4% < 50%"
    # Low evidence coverage (028/054/011 pattern)
    cov_ok = Coverage(values_total=20, values_found=15, names_total=5, names_found=5)
    assert (
        exclusion_reason(recs, cov_ok, 0.5, 0.5, evidence_ratio=0.31, min_evidence_coverage=0.65)
        == "evidence coverage 31% < 65%"
    )
    assert exclusion_reason(recs, cov_ok, 0.5, 0.5, evidence_ratio=0.80, min_evidence_coverage=0.65) is None


def test_build_ets_targets_preserves_split_with_drop_references(tmp_path: Path) -> None:
    ets_dir, parsed_dir = tmp_path / "ets", tmp_path / "parsed"
    ets_dir.mkdir()
    parsed_dir.mkdir()
    doc_json = {
        "pages": [
            {
                "page_idx": "0",
                "blocks": [
                    {"type": "doc_title", "bbox": [0, 0, 1, 1], "content": "Bats of Cave X", "level": 1},
                    {
                        "type": "table",
                        "bbox": [0, 0, 1, 1],
                        "content": "<table><tr><td>Species</td><td>FA (mm)</td></tr><tr><td>M. ater</td><td>37.42</td></tr></table>",
                        "captions": [{"bbox": [0, 0, 1, 1], "content": "Table 1. Forearm of Myotis ater."}],
                        "footnotes": [],
                    },
                ],
            }
        ]
    }
    md = "# Bats of Cave X\n\nTable 1. Forearm of Myotis ater.\n\n<table><tr><td>Species</td><td>FA (mm)</td></tr><tr><td>M. ater</td><td>37.42</td></tr></table>"
    with zipfile.ZipFile(parsed_dir / "Doe, 2020.zip", "w") as zf:
        zf.writestr("markdown.md", md)
        zf.writestr("structured_content.json", json.dumps(doc_json))
    row = ets_row(
        references="Doe, J., 2020. Bats of Cave X.",
        verbatimScientificName="Myotis ater",
        verbatimTraitName="Forearm length (FA)",
        verbatimTraitUnit="mm",
        verbatimTraitValue="37.42",
        measurementDeterminedBy="Curator X",
        lifeStage="Adult",
    )
    write_ets(ets_dir / "ETS_Doe, 2020.tsv", [row])
    report = build(
        ets_dir,
        parsed_dir,
        tmp_path / "out",
        val_fraction=0.0,
        test_fraction=0.0,
        ets_targets=True,
        align_names=True,
        drop_references=True,
        min_evidence_coverage=0.65,
    )
    assert (
        report["counts"]["train"] == 1 and report["ets_targets"] is True and report["drop_references"] is True
    )
    [ex] = [
        json.loads(line)
        for line in (tmp_path / "out" / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    [rec] = parse_model_text(ex["messages"][-1]["content"]).records
    assert rec["verbatimScientificName"] == "M. ater" and rec["verbatimTraitName"] == "Forearm length (FA)"
    assert rec["measurementDeterminedBy"] == "" and rec["lifeStage"] == "" and rec["references"] == ""
    # Evidence-assisted block assignment prefers the block containing both the table value AND taxon
    doc = _sample_doc()
    kept, evs, _ = purify_article_records(
        doc,
        [{"verbatimScientificName": "Myotis ater", "verbatimTraitName": "FA", "verbatimTraitValue": "37.42"}],
    )
    blocks = [
        "<table><tr><td>Other species</td><td>37.42</td></tr></table>",
        "Table 1. Forearm length (FA).\n\n<table><tr><td>M. ater</td><td>37.42</td></tr></table>",
    ]
    assert assign_rows_with_evidence(blocks, kept, evs, doc) == [1]
