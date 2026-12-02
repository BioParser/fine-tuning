"""The simulated training examples (augment.py): each method, its checks, and the build."""

from __future__ import annotations

import json
import random
import re
from decimal import Decimal
from pathlib import Path

import pytest

from bioparser_ft import augment
from bioparser_ft.augment import (
    NEGATIVE_SHARE,
    Article,
    Block,
    Genus,
    Variant,
    _select,
    cut_blocks,
    finish,
    negative_variant,
    simulate,
    species_pool,
    taxon_variant,
    value_variant,
)
from bioparser_ft.blocks import LabelledBlocks, label_blocks
from bioparser_ft.build_dataset import build
from bioparser_ft.coverage import VALUE_COLUMNS, numbers_in
from bioparser_ft.rowformat import parse_model_text

ROW = {
    "references": "Doe, J., 2020. Bats of Somewhere. J. Mammal. 1, 1-2.",
    "verbatimScientificName": "Myotis ater",
    "taxonRank": "Species",
    "verbatimTraitName": "Forearm length (FA)",
    "verbatimTraitUnit": "mm",
    "individualCount": "12",
    "measurementValue_min": "36.5",
    "measurementValue_max": "39.1",
    "verbatimTraitValue": "37.42",
    "dispersion": "0.83",
    "statisticalMethod": "SD",
}
PROSE = "Myotis ater was collected in Cave X. M. ater has a short forearm. " * 8
TABLE = (
    "<table><tr><td>Species</td><td>FA</td></tr>"
    "<tr><td>M. ater</td><td>37.42 ± 0.83 (36.5–39.1), n = 12</td></tr></table>"
)
POOL = {
    "Kerivoula": Genus(("hardwickii", "papillosa"), frozenset({"forearm"})),
    "Mus": Genus(("musculus",), frozenset({"tail"})),
}


def block(text: str, rows: tuple[dict[str, str], ...] = (ROW,), head: str = "") -> Block:
    return Block("a", 1, 1, text, head, rows)


def test_finish_passes_a_real_example_and_rejects_a_value_that_is_not_in_the_input() -> None:
    src = block(PROSE + TABLE)
    assert finish(src, src.rows) == src
    assert finish(src, [{**ROW, "verbatimTraitValue": "38.11"}]) == "a cell of the target is not in the input"


def test_value_variant_changes_the_values_in_the_text_and_the_rows() -> None:
    ratio_row = {**ROW, "verbatimTraitName": "Ratio", "verbatimTraitValue": "2.3"}
    for col in ("measurementValue_min", "measurementValue_max", "dispersion", "statisticalMethod"):
        ratio_row[col] = ""
    # "<sup>2,3</sup>" are the affiliations of the authors, not the value 2.3 with a decimal comma
    src = block(
        f"Authors<sup>2,3</sup>.\n\n{PROSE} The ratio of M. ater is 2.3.\n\n{TABLE}", (ROW, ratio_row)
    )
    out = value_variant(src, random.Random(1))
    assert isinstance(out, Block)
    new = out.rows[0]
    ratio = Decimal(new["verbatimTraitValue"]) / Decimal("37.42")
    assert Decimal("0.84") <= ratio <= Decimal("1.16") and abs(ratio - 1) >= Decimal("0.02")
    assert (
        len(new["verbatimTraitValue"].split(".")[1]) == 2
        and len(new["measurementValue_min"].split(".")[1]) == 1
    )
    assert new["individualCount"] == "12"  # Integers do not change
    assert (
        Decimal(new["measurementValue_min"])
        <= Decimal(new["verbatimTraitValue"])
        <= Decimal(new["measurementValue_max"])
    )
    for col in ("verbatimTraitValue", "measurementValue_min", "measurementValue_max", "dispersion"):
        assert new[col] in out.text
    assert out.rows[1]["verbatimTraitValue"] in out.text and "37.42" not in out.text
    assert "<sup>2,3</sup>" in out.text
    assert value_variant(src, random.Random(1)) == out  # The same seed gives the same example


def test_value_variant_drops_rows_without_decimals_and_rows_out_of_order() -> None:
    whole = {
        **ROW,
        "verbatimTraitValue": "37",
        "measurementValue_min": "",
        "measurementValue_max": "",
        "dispersion": "",
    }
    assert (
        value_variant(block(PROSE + " 37 mm, n = 12.", (whole,)), random.Random(0))
        == "no decimal value in the rows"
    )
    # The integers 37 and 38 do not change, so the new mean is out of the range
    mixed = {**ROW, "measurementValue_min": "37", "measurementValue_max": "38", "dispersion": ""}
    text = PROSE + " M. ater: 37.42 (37–38), n = 12."
    assert value_variant(block(text, (mixed,)), random.Random(0)) == "min, value and max out of order"


def test_taxon_variant_replaces_all_forms_of_the_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(augment, "TAXON_CHOICES", 1)  # Only the genus with the most trait words
    text = f"{PROSE}\n\n## MYOTIS ATER\n\nThe genus Myotis is large.\n\n{TABLE}"
    rows = ({**ROW, "references": "Doe, J., 2020. Myotis ater in Cave X. J. Mammal. 1, 1-2."},)
    out = taxon_variant(block(text, rows), POOL, {"Myotis"}, random.Random(0))
    assert isinstance(out, Block)
    name = out.rows[0]["verbatimScientificName"]
    genus, epithet = name.split()
    assert genus == "Kerivoula" and epithet in POOL["Kerivoula"].epithets  # "forearm" as in the block
    assert re.search(r"Myotis|MYOTIS|\bater\b|ATER", out.text) is None
    assert name in out.text and f"K. {epithet}" in out.text and name.upper() in out.text
    assert out.rows[0]["references"] == f"Doe, J., 2020. {name} in Cave X. J. Mammal. 1, 1-2."


def test_taxon_variant_drops_other_name_forms_and_lower_case_genus_words() -> None:
    cf = ({**ROW, "verbatimScientificName": "Myotis cf. ater"},)
    reason = taxon_variant(block(PROSE, cf), POOL, {"Myotis"}, random.Random(0))
    assert reason == "a name that is not 'Genus' or 'Genus epithet'"
    # "molossus" is the epithet of Molossus molossus: it does not change, and the old genus stays
    rows = ({**ROW, "verbatimScientificName": "Molossus coibensis"},)
    text = PROSE.replace("Myotis ater", "Molossus coibensis").replace("M. ater", "M. coibensis")
    text += " Molossus molossus was also seen.\n\n" + TABLE.replace("M. ater", "M. coibensis")
    reason = taxon_variant(block(text, rows), POOL, {"Molossus"}, random.Random(0))
    assert reason == "an old genus or epithet stays in the text or the citation"


def test_species_pool_uses_the_names_of_the_text_only() -> None:
    records = (
        {**ROW, "verbatimScientificName": "Kerivoula hardwickii"},
        {**ROW, "verbatimScientificName": "Gerbilus nanus"},  # A typo: "Gerbillus" in the text
        {**ROW, "verbatimScientificName": "Myotis cf. ater"},
    )
    markdown = "Kerivoula hardwickii, K. hardwickii and the genus Kerivoula. Kerivoula. Gerbillus nanus."
    pool = species_pool([Article("x", markdown, records, LabelledBlocks([], "", [], []))])
    assert pool == {"Kerivoula": Genus(("hardwickii",), frozenset({"forearm"}))}


def test_negative_variant_removes_the_table_and_its_rows() -> None:
    out = negative_variant(block(PROSE + "\n\n" + TABLE))
    assert isinstance(out, Block) and out.rows == () and "<table" not in out.text
    # The text has 16, 17 and 19 with another meaning: the row came from the table, so it goes
    ear = {**ROW, "verbatimTraitName": "Ear length", "verbatimTraitValue": "17.0", "dispersion": ""}
    ear |= {"measurementValue_min": "16.0", "measurementValue_max": "19.0", "statisticalMethod": ""}
    table = "<table><tr><td>M. ater</td><td>17.0 (16.0–19.0), n = 12</td></tr></table>"
    out = negative_variant(block(PROSE + " Part 2 of 4, 16 May to 19 May, 17 nights.\n\n" + table, (ear,)))
    assert isinstance(out, Block) and out.rows == ()
    # A row with all its values in the text stays
    mass = {**ROW, "verbatimTraitName": "Body mass", "verbatimTraitValue": "5.85", "individualCount": ""}
    mass |= {
        "measurementValue_min": "",
        "measurementValue_max": "",
        "dispersion": "",
        "statisticalMethod": "",
    }
    out = negative_variant(block(PROSE + " M. ater had a body mass of 5.85 g.\n\n" + TABLE, (ROW, mass)))
    assert isinstance(out, Block) and [r["verbatimTraitName"] for r in out.rows] == ["Body mass"]


def test_negative_variant_keeps_a_row_that_a_kept_sentence_states_again() -> None:
    # Review (097#4~negative): a footnote outside the removed table states the row again
    note = " Note: M. ater had a forearm length of 37.42 ± 0.83 (36.5–39.1) in the second sample."
    out = negative_variant(block(PROSE + note + "\n\n" + TABLE))
    assert isinstance(out, Block) and len(out.rows) == 1
    kept = out.rows[0]
    assert (kept["verbatimTraitValue"], kept["dispersion"], kept["measurementValue_max"]) == (
        "37.42",
        "0.83",
        "39.1",
    )
    assert kept["individualCount"] == ""  # n = 12 was only in the removed table: the target does not have it
    # Only some values of the row in the sentence without units/±: empty; with ± measurements: rejected!
    out = negative_variant(block(PROSE + " Note: the mean was 37.42 in the second sample.\n\n" + TABLE))
    assert isinstance(out, Block) and out.rows == ()
    leaked = negative_variant(block(PROSE + " Note: 37.42 ± 0.83 (36.5–39.1) was measured.\n\n" + TABLE))
    assert leaked == "remaining text still contains measurements"
    leaked_unit = negative_variant(block(PROSE + " Forearm measured 37.42 mm in males.\n\n" + TABLE))
    assert leaked_unit == "remaining text still contains measurements"


def test_negative_table_table_permute_trinomial_and_caps() -> None:
    from bioparser_ft.augment import is_non_measurement_table, table_permute_variant

    # Hard-negative non-measurement table classifier
    pca_block = "Table 2. PCA loadings and eigenvalues.\n\n<table><tr><td>Trait</td><td>PC1</td><td>p-value</td></tr><tr><td>X</td><td>0.45</td><td>0.01</td></tr></table>"
    meas_block = "Table 1. Forearm length (mm).\n\n<table><tr><td>Species</td><td>FA (mm)</td></tr><tr><td>M. ater</td><td>37.4 ± 0.8</td></tr></table>"
    assert is_non_measurement_table(pca_block)
    assert not is_non_measurement_table(meas_block)

    # HTML row permutation preserves targets and changes row order
    multi_table = (
        "<table><tr><td>Species</td><td>FA</td></tr>"
        "<tr><td>M. ater</td><td>37.42 ± 0.83 (36.5–39.1), n = 12</td></tr>"
        "<tr><td>M. nigra</td><td>40.10 ± 0.50 (39.0–41.0), n = 8</td></tr>"
        "<tr><td>M. alba</td><td>35.20 ± 0.40 (34.0–36.0), n = 5</td></tr></table>"
    )
    perm = table_permute_variant(block(PROSE + "\n\n" + multi_table), random.Random(3))
    assert isinstance(perm, Block) and perm.text != PROSE + "\n\n" + multi_table
    assert perm.rows == (ROW,)

    # Trinomial + sp. nov. support in taxon_variant
    tri_row = {**ROW, "verbatimScientificName": "Myotis ater ater sp. nov."}
    tri_text = (
        PROSE.replace("Myotis ater", "Myotis ater ater").replace("M. ater", "M. ater ater")
        + "\n\n"
        + TABLE.replace("M. ater", "M. ater ater")
    )
    tri_out = taxon_variant(block(tri_text, (tri_row,)), POOL, {"Myotis"}, random.Random(0))
    assert isinstance(tri_out, Block)
    assert tri_out.rows[0]["verbatimScientificName"].endswith(" sp. nov.")
    assert len(tri_out.rows[0]["verbatimScientificName"].removesuffix(" sp. nov.").split()) == 3

    # Percentage values are not scaled past bounds
    pct_row = {
        **ROW,
        "verbatimTraitUnit": "%",
        "verbatimTraitValue": "95.5",
        "measurementValue_min": "",
        "measurementValue_max": "",
        "dispersion": "",
        "statisticalMethod": "",
    }
    assert (
        value_variant(block(PROSE + " 95.5 %, n = 12.", (pct_row,)), random.Random(0))
        == "no decimal value in the rows"
    )

    # Per-article cap in _select prevents one article from monopolizing variants
    cands = {
        "cut": [
            *[Variant(f"big{i}", "big", "cut", Block("big", 1, 1, "t", "", (ROW,))) for i in range(10)],
            *[Variant(f"a{i}", f"a{i}", "cut", Block(f"a{i}", 1, 1, "t", "", (ROW,))) for i in range(8)],
        ]
    }
    chosen = _select(cands, 10, "s", max_per_article=2)
    assert sum(v.block.article_id == "big" for v in chosen) == 2


def test_negative_variant_drops_blocks_with_other_tables_or_little_text() -> None:
    other = "<table><tr><td>Site</td><td>Altitude 1200 m</td></tr></table>"
    assert negative_variant(block(f"{PROSE}\n\n{TABLE}\n\n{other}")) == "a table without rows"
    assert negative_variant(block("Short text.\n\n" + TABLE)) == "the block is too short without the tables"
    assert (
        negative_variant(block(PROSE + " 37.42 ± 0.83 (36.5–39.1), n = 12."))
        == "no table with the values of the rows"
    )


def test_cut_blocks_give_other_block_boundaries() -> None:
    sections = [
        f"## Section {i}\n\n" + "Myotis ater is common in the caves of the region. " * 200 for i in range(5)
    ]
    sections[1] += "\n\n" + TABLE
    markdown = "# Bats\n\n" + "\n\n".join(sections)
    real = label_blocks(markdown, [ROW])
    cuts = cut_blocks(Article("a", markdown, (ROW,), real), 24_000)
    assert len(real.blocks) == 2 and len(cuts) == 3
    assert all(b.text not in real.blocks and b.parts == 3 for _, b in cuts)
    assert sum(len(b.rows) for _, b in cuts) == 1  # The row is in one cut block
    assert [i for i, _ in cuts] == ["a~cut#1", "a~cut#2", "a~cut#3"]


def test_select_limits_the_examples_without_rows() -> None:
    empty, full = Block("a", 1, 1, "t", "", ()), Block("a", 1, 1, "t", "", (ROW,))
    candidates = {
        "cut": [Variant(f"c{i}", "a", "cut", empty) for i in range(10)],
        "value": [Variant(f"v{i}", "a", "value", full) for i in range(10)],
    }
    chosen = _select(candidates, 10, "s")
    assert len(chosen) == 10 and sum(not v.block.rows for v in chosen) == int(NEGATIVE_SHARE * 10)
    assert _select(candidates, 10, "s") == chosen
    with pytest.raises(ValueError, match="unknown augment methods"):
        simulate([], real_examples=1, factor=2.0, methods=["shuffle"])


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_build_with_simulated_examples(
    ets_dir: Path, parsed_dir: Path, manifest: Path, tmp_path: Path
) -> None:
    common = {"manifest": manifest, "val_fraction": 0.0, "folds": 2, "fold": 0}
    build(ets_dir, parsed_dir, tmp_path / "real", **common)  # type: ignore[arg-type]
    report = build(ets_dir, parsed_dir, tmp_path / "sim", augment_factor=2.0, **common)  # type: ignore[arg-type]
    for split in ("val", "test"):  # Only the train split changes
        assert (tmp_path / "real" / f"{split}.jsonl").read_bytes() == (
            tmp_path / "sim" / f"{split}.jsonl"
        ).read_bytes()
    real, sim = _jsonl(tmp_path / "real" / "train.jsonl"), _jsonl(tmp_path / "sim" / "train.jsonl")
    simulated = [r for r in sim if "augment" in r]
    assert [r for r in sim if "augment" not in r] == real
    assert len(simulated) == report["counts"]["simulated"] == report["augment"]["simulated"] == len(real) >= 1
    for row in simulated:
        assert row["article_id"] in {r["article_id"] for r in real} and row["source_id"] in {
            r["id"] for r in real
        }
        messages = row["messages"]
        assert isinstance(messages, list)
        records = parse_model_text(messages[2]["content"]).records
        allowed = numbers_in(messages[1]["content"], min_value=0)
        assert all(numbers_in(r.get(c, ""), min_value=0) <= allowed for r in records for c in VALUE_COLUMNS)
    build(ets_dir, parsed_dir, tmp_path / "sim2", augment_factor=2.0, **common)  # type: ignore[arg-type]
    assert (tmp_path / "sim" / "train.jsonl").read_bytes() == (tmp_path / "sim2" / "train.jsonl").read_bytes()
    with pytest.raises(ValueError, match="not available with two_step"):
        build(ets_dir, parsed_dir, tmp_path / "x", augment_factor=2.0, two_step=True)
