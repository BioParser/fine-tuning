from __future__ import annotations

from pathlib import Path

from conftest import paper_a_rows, write_ets

from bioparser_ft.schema import (
    DOCUMENT_COLUMNS,
    MODEL_COLUMNS,
)
from bioparser_ft.tsv import normalize_cell, read_ets_tsv, to_ets_tsv


def test_normalize_cell() -> None:
    assert normalize_cell("mm ") == "mm"
    assert normalize_cell(" 0.1 mm") == "0.1 mm"
    assert normalize_cell("a\tb") == "a b"
    assert normalize_cell("Ref A\r\nRef B\r\n") == "Ref A | Ref B"
    assert normalize_cell("x​y") == "xy"
    assert normalize_cell("mm²") == "mm²"  # no NFKC
    assert normalize_cell(None) == ""


def test_read_ets_handles_excel_quoting(tmp_path: Path) -> None:
    table = read_ets_tsv(write_ets(tmp_path / "a.tsv", paper_a_rows()))
    assert not table.warnings
    r0, r1, r2 = table.records
    assert r0["verbatimTraitUnit"] == "mm"  # trailing space stripped
    assert r0["taxonRank"] == "Species" and r0["sex"] == "Male" and r0["lifeStage"] == "Adult"
    assert r0["statisticalMethod"] == "SD"
    assert r0["verbatimLocality"] == "Cave X, Region Y"  # NBSP
    assert r1["verbatimTraitName"] == "Greatest Length of Skull /Breadth Across Molars"  # quoted TAB
    assert r1["associatedReferences"] == "Darwin et al., 1830 | Wallace, 1858"  # quoted CRLF
    assert r1["sex"] == "Female"  # "Famale" typo
    assert r2["sex"] == "Mixed" and r2["measurementAccuracy"] == "0.1 g"


def test_ets_export_has_all_columns(tmp_path: Path) -> None:
    records = read_ets_tsv(write_ets(tmp_path / "a.tsv", paper_a_rows())).records
    lines = to_ets_tsv(records).splitlines()
    assert len(lines) == 4 and lines[0].split("\t")[-2] == "author"


def _tsv(*rows: list[str]) -> str:
    return "\n".join("\t".join(r) for r in rows)


def _row(**cells: str) -> list[str]:
    return [cells.get(c, "") for c in MODEL_COLUMNS]


def test_document_columns_are_known() -> None:
    assert set(DOCUMENT_COLUMNS) <= set(MODEL_COLUMNS)
