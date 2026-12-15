"""Tests for Section 5 architectural simplifications, deduplication, and clean module boundaries."""

from __future__ import annotations

import ast
import json
from decimal import Decimal
from pathlib import Path

import pytest

from bioparser_ft import (
    blocks,
    build_dataset,
    contextfields,
    coverage,
    decision,
    ensemble,
    evaluate,
    evidence,
    gold,
    io_utils,
    linking,
    maprun,
    maptask,
    names,
    pairing,
    postprocess,
    records,
    schema,
    selection,
    tableform,
    tables,
    traitnames,
    validate,
)
from bioparser_ft.document import Block, Table, build_grid, html_rows
from bioparser_ft.fetch.citations import _stem_key
from bioparser_ft.fetch.link import read_pages
from bioparser_ft.fetch.pdfcheck import extract_pdf_pages


def _imported_submodules(module_path: Path) -> set[str]:
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module.split(".")[0])
    return out


def test_no_circular_import_between_ensemble_and_selection() -> None:
    src = Path(ensemble.__file__).resolve()
    assert "selection" not in _imported_submodules(src)
    assert selection.vote_context is ensemble.vote_context
    assert selection.CONTEXT_COLUMNS is ensemble.CONTEXT_COLUMNS


def test_production_modules_decoupled_from_table_mapping_subsystem() -> None:
    prod_modules = [
        names,
        records,
        evaluate,
        validate,
        ensemble,
        traitnames,
        contextfields,
        tableform,
    ]
    for mod in prod_modules:
        assert mod.__file__ is not None
        mod_file = Path(mod.__file__).resolve()
        deps = _imported_submodules(mod_file)
        assert "maptask" not in deps, f"{mod.__name__} still imports maptask"
        assert "tables" not in deps, f"{mod.__name__} still imports tables"
        assert "maprun" not in deps, f"{mod.__name__} still imports maprun"


def test_single_source_of_truth_exports_and_backwards_compat() -> None:
    assert validate.VOCABULARIES is schema.ETS_VOCABULARIES
    assert tables.CELL_CODES is schema.CELL_CODES
    assert tables.STATISTIC_WORDS is schema.STATISTIC_WORDS
    assert postprocess.is_own_study is schema.is_own_study
    assert names.NEW_NAME is schema.NEW_SPECIES_SUFFIX
    assert maptask.NEW_NAME is names.NEW_NAME
    assert maptask.accepted_name is names.accepted_name
    assert maptask.defined_trait_name is names.defined_trait_name
    assert maptask.article_text is names.article_text
    assert maptask.derive_fields is names.derive_fields
    assert tables.CellRecord is records.CellRecord
    assert tables.pool_records is records.pool_records
    assert tables.canonical_field is records.canonical_field
    assert maprun.GOLD_ARTICLES is gold.GOLD_ARTICLES
    assert build_dataset.exclusion_reason is pairing.exclusion_reason
    assert build_dataset.read_article_records is pairing.read_article_records
    assert build_dataset.join_by_citation is pairing.join_by_citation


def test_unified_numeric_parsing_and_normalization() -> None:
    # parse_decimal preserves exponent for specimen pooling while rejecting scientific & underscores
    d = coverage.parse_decimal("12,50")
    assert d == Decimal("12.50") and d.as_tuple().exponent == -2
    assert coverage.parse_decimal("1,234.5") == Decimal("1234.5")
    assert coverage.parse_decimal("−0.30") == Decimal("-0.30")
    assert coverage.parse_decimal("1e3") is None
    assert coverage.parse_decimal("+5") is None
    assert coverage.parse_decimal("1_000") is None
    assert coverage.parse_decimal("1" * 65) is None

    # normalize_number handles scientific and strips trailing zeros
    assert coverage.normalize_number("5.20") == "5.2"
    assert coverage.normalize_number("5.0") == "5"
    assert coverage.normalize_number("1,234.50") == "1234.5"
    assert coverage.normalize_number("1e-3") == "0.001"
    assert coverage.normalize_number("1e1000000") is None
    assert coverage.normalize_number("1_000") is None
    assert coverage.normalize_number("NaN") is None
    assert evaluate._norm("5.20") == "5.2"
    assert records.number_value("12,50") == Decimal("12.50")


def test_io_utils_atomic_write_and_safe_child_path(tmp_path: Path) -> None:
    target = tmp_path / "sub" / "data.json"
    io_utils.write_atomic(target, '{"ok": true}\n')
    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert io_utils.safe_child_path(tmp_path, "001", ".json") == (tmp_path / "001.json").resolve()
    for bad in ("", ".", "..", "../x", "a/b", "a\\b", "001\x00x"):
        with pytest.raises(ValueError):
            io_utils.safe_child_path(tmp_path, bad, ".json")


def test_table_index_shared_by_traitnames_and_tableform() -> None:
    html = (
        "<table>"
        "<tr><th>Trait</th><th colspan='2'>Myotis</th></tr>"
        "<tr><th></th><th>Male</th><th>Female</th></tr>"
        "<tr><td>FA</td><td>40.1</td><td>41.2</td></tr>"
        "</table>"
    )
    grid = build_grid(html_rows(html))
    tbl = Table(
        id="T0", block=Block(0, 0, "table", (), html), caption="", footnotes=(), grid=grid, kind="html"
    )
    idx1 = traitnames.table_index(tbl)
    idx2 = traitnames.table_index(tbl)
    assert idx1 is idx2
    assert idx1.first_value_row == 2
    assert idx1.row_has_value == (False, False, True)
    assert idx1.row_value_cols(2) == [1, 2]
    assert idx1.column_header_texts(2, 1) == ["Myotis", "Male"]
    col_labels, row_labels = traitnames.cell_lines(tbl, 2, 1)
    assert col_labels == ["Myotis", "Male"]
    assert row_labels == ["FA"]
    labeled = tableform.labeled_table(html)
    assert "Myotis / Male = 40.1" in labeled
    assert "Myotis / Female = 41.2" in labeled


def test_pairing_citation_key_skips_leading_empty_references() -> None:
    recs = [{"references": ""}, {"references": "  Smith, 2024. Paper.  "}]
    assert pairing.citation_key(recs) == "smith, 2024. paper."


def test_label_blocks_custom_assigner() -> None:
    md = ("A " * 400 + "Myotis ater 41.2\n\n") + ("B " * 400 + "Myotis ater 42.3")
    rows = [
        {"verbatimScientificName": "Myotis ater", "verbatimTraitName": "FA", "verbatimTraitValue": "41.2"},
        {"verbatimScientificName": "Myotis ater", "verbatimTraitName": "FA", "verbatimTraitValue": "42.3"},
    ]
    called: list[int] = []

    def custom_assigner(blks: object, recs: object, _head: str) -> list[int]:
        assert isinstance(blks, list) and isinstance(recs, list)
        called.append(len(blks))
        return [0, len(blks) - 1]

    labelled = blocks.label_blocks(md, rows, block_chars=1_100, assigner=custom_assigner)
    assert called == [len(labelled.blocks)]
    assert len(labelled.blocks) == 2
    assert len(labelled.records) == 2
    assert [r["verbatimTraitValue"] for r in labelled.rows[0]] == ["41.2"]
    assert [r["verbatimTraitValue"] for r in labelled.rows[1]] == ["42.3"]


def test_build_config_validation_and_build_from_config(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown prompt"):
        build_dataset.BuildConfig(tmp_path, tmp_path, tmp_path, prompt="bad").validate()
    with pytest.raises(ValueError, match="unknown output format"):
        build_dataset.BuildConfig(tmp_path, tmp_path, tmp_path, output_format="xml").validate()
    with pytest.raises(ValueError, match="unknown table form"):
        build_dataset.BuildConfig(tmp_path, tmp_path, tmp_path, table_form="bogus").validate()

    tsv_dir = tmp_path / "tsv"
    md_dir = tmp_path / "md"
    tsv_dir.mkdir()
    md_dir.mkdir()
    header = "\t".join(schema.ETS_COLUMNS)
    row = [""] * len(schema.ETS_COLUMNS)
    row[schema.ETS_COLUMNS.index("references")] = "Smith, 2024. Study."
    row[schema.ETS_COLUMNS.index("verbatimScientificName")] = "Myotis ater"
    row[schema.ETS_COLUMNS.index("taxonRank")] = "Species"
    row[schema.ETS_COLUMNS.index("verbatimTraitName")] = "FA"
    row[schema.ETS_COLUMNS.index("verbatimTraitUnit")] = "mm"
    row[schema.ETS_COLUMNS.index("verbatimTraitValue")] = "41.2"
    (tsv_dir / "ETS_Smith, 2024.tsv").write_text(header + "\n" + "\t".join(row) + "\n", encoding="utf-8")
    (md_dir / "Smith, 2024.md").write_text("Myotis ater forearm length (FA) is 41.2 mm.\n", encoding="utf-8")

    cfg = build_dataset.BuildConfig(tsv_dir=tsv_dir, markdown_dir=md_dir, out_dir=tmp_path / "out")
    report = build_dataset.build_from_config(cfg)
    assert report["counts"]["train"] + report["counts"]["val"] + report["counts"]["test"] == 1
    assert (tmp_path / "out" / "build_report.json").is_file()


def test_decision_calibrate_adapter_atomic_write(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    dataset = tmp_path / "dataset"
    adapter.mkdir()
    dataset.mkdir()
    (adapter / "bioparser_ft.json").write_text(json.dumps({"prompt_version": "ets-v6"}), encoding="utf-8")
    train_rows = [
        {
            "id": "a#1",
            "messages": [
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": schema.NO_RECORDS},
            ],
        },
        {
            "id": "a#2",
            "messages": [
                {"role": "user", "content": "y"},
                {"role": "assistant", "content": "ref=A\ttaxon=M"},
            ],
        },
        {
            "id": "a#3",
            "augment": "value",
            "messages": [{"role": "user", "content": "z"}, {"role": "assistant", "content": "ref=A"}],
        },
    ]
    (dataset / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train_rows), encoding="utf-8")
    threshold, info = decision.calibrate_adapter(
        adapter,
        dataset,
        lambda rows: [0.95 if r["id"] == "a#1" else 0.05 for r in rows],
        engine="vllm",
    )
    assert info["blocks"] == 2  # augmented row skipped
    assert info["empty_blocks"] == 1
    assert info["engine"] == "vllm"
    assert 0.5 <= threshold <= 1.0
    saved = json.loads((adapter / "bioparser_ft.json").read_text(encoding="utf-8"))
    assert saved["decision"]["threshold"] == threshold


def test_load_article_paths_and_fetch_shared_helpers(tmp_path: Path) -> None:
    links = tmp_path / "links.jsonl"
    links.write_text(
        json.dumps({"article": "001", "path": "/tmp/001.zip"})
        + "\n"
        + json.dumps({"article": "001", "path": "/tmp/001_other.zip"})
        + "\n"
        + json.dumps({"article": "002", "path": "/tmp/002.zip"})
        + "\n",
        encoding="utf-8",
    )
    paths = evidence.load_article_paths(links)
    assert paths == {"001": Path("/tmp/001.zip"), "002": Path("/tmp/002.zip")}
    assert maprun.article_paths(links) == paths

    # Citations stem key matches linking.paper_key (including Unicode hyphens)
    assert _stem_key("ETS_López\u2010Aguirre, 2022.tsv") == linking.paper_key("ETS_López-Aguirre, 2022")
    # Damaged PDF returns ([], 0) via read_pages while extract_pdf_pages raises
    from pypdf.errors import PdfReadError

    assert read_pages(b"not a pdf") == ([], 0)
    with pytest.raises(PdfReadError):
        extract_pdf_pages(b"not a pdf")
