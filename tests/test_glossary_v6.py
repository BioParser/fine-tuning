"""ets-v6: the glossary of a block, DITTO only for the long text columns, and the label rules."""

from __future__ import annotations

import json
from pathlib import Path

from conftest import CITATION_A, ets_row, write_ets

from bioparser_ft.abbreviations import definitions, is_abbreviation
from bioparser_ft.blocks import block_glossary, prune_cells
from bioparser_ft.build_dataset import build
from bioparser_ft.infer import prompt_settings
from bioparser_ft.rowformat import parse_model_text, to_model_text
from bioparser_ft.schema import (
    DITTO,
    DITTO_COLUMNS,
    SYSTEM_PROMPT,
    article_blocks,
    block_messages,
    user_message,
)
from bioparser_ft.tsv import canonicalize

FILLER = " ".join(["the bats were caught with mist nets near the river and released after the work."] * 12)
METHODS = "We measured the forearm length (FA) and the condylobasal length (CBL) with calipers."
TABLE = "| Taxon | FA | CBL |\n|---|---|---|\n| Myotis ater | 37.42 | 14.1 |"


def _article() -> str:
    parts = ["# Bats of Somewhere", "Doe, J. and Roe, R. Journal of Mammalogy 101.", "## Methods", METHODS]
    parts += [FILLER] * 6 + ["## Results", TABLE, FILLER]
    return "\n\n".join(parts)


def test_is_abbreviation() -> None:
    assert all(is_abbreviation(t) for t in ("FA", "CBL", "E", "M3M3", "Cm3", "FmaxE", "C1"))
    assert not any(is_abbreviation(t) for t in ("Table", "Mean", "bats", "a", "toolongabbreviation1"))


def test_definitions_finds_both_forms() -> None:
    text = "We took the forearm length (FA). Table 1.\nHB - head and body length; E: ear length\n| FA | 37 |"
    found = definitions(text)
    assert found["FA"] == ["We took the forearm length (FA)."]
    assert found["HB"] == ["HB - head and body length;"] and found["E"] == ["E: ear length"]
    assert "Table" not in found


def test_block_glossary_gives_the_definitions_of_other_blocks() -> None:
    cbl = "The CBL is defined here: condylobasal length (CBL)."
    blocks = [f"# Title\n\n{METHODS}", f"Results: {TABLE}", cbl]
    # FA and CBL of the table: all their definitions in other blocks, in the sequence of the article
    assert block_glossary(blocks, 1) == f"{METHODS}\n{cbl}"
    assert block_glossary(blocks, 1, max_chars=len(METHODS) + 1) == METHODS  # It defines 2 abbreviations
    assert block_glossary(blocks, 2) == ""  # The block defines CBL itself, and uses no other abbreviation
    assert block_glossary(blocks, 1, head=f"# Title\n\n{METHODS}") == cbl  # The model gets the head
    assert block_glossary(blocks, 1, max_chars=10) == ""  # The sentences are longer than the limit
    assert block_glossary(["no abbreviations here", "forearm length (FA)"], 0) == ""


def test_user_message_with_a_glossary() -> None:
    old = user_message("block text", part=2, parts=3, head="# Title")
    assert old == '<article part="2/3">\n# Title\n\n[...]\n\nblock text\n</article>'  # As in ets-v5
    assert user_message("block text", part=2, parts=3, head="# Title", glossary="") == old
    new = user_message("block text", part=2, parts=3, head="# Title", glossary="FA: forearm")
    assert new == (
        '<article part="2/3">\n# Title\n\n[...]\n\n<definitions>\nFA: forearm\n</definitions>'
        "\n\n[...]\n\nblock text\n</article>"
    )
    first = user_message("block text", part=1, parts=3, head="# Title", glossary="FA: forearm")
    assert first.startswith('<article part="1/3">\n<definitions>')  # Part 1 has the head in its text
    assert user_message("whole article", glossary="FA: forearm") == "<article>\nwhole article\n</article>"
    assert "<definitions>" in SYSTEM_PROMPT


def test_build_and_inference_make_the_same_glossary(tmp_path: Path) -> None:
    ets_dir, parsed = tmp_path / "ets", tmp_path / "parsed"
    ets_dir.mkdir()
    parsed.mkdir()
    (parsed / "Doe and Roe, 2020.md").write_text(_article(), encoding="utf-8")
    row = ets_row(references=CITATION_A, verbatimScientificName="Myotis ater",
                  verbatimTraitName="forearm length (FA)", verbatimTraitValue="37.42")  # fmt: skip
    write_ets(ets_dir / "ETS_Doe and Roe, 2020.tsv", [row])
    out = tmp_path / "out"
    report = build(ets_dir, parsed, out, val_fraction=0, test_fraction=0, block_chars=5_000, glossary=True)
    examples = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    table_example = next(e for e in examples if e["n_rows"])
    assert table_example["glossary"] is True and report["glossary"] is True
    assert f"<definitions>\n{METHODS}\n</definitions>" in table_example["messages"][1]["content"]
    assert report["counts"]["blocks_with_glossary"] >= 1
    by_part = {
        m[1]["content"]: m
        for m in (block_messages(**b) for b in article_blocks(_article(), block_chars=5_000, glossary=True))
    }
    for e in examples:
        assert e["messages"][:2] == by_part[e["messages"][1]["content"]]
    # Without --glossary: no definitions, and the setting is False
    build(ets_dir, parsed, out, val_fraction=0, test_fraction=0, block_chars=5_000)
    plain = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(e["glossary"] is False and "<definitions>" not in e["messages"][1]["content"] for e in plain)


def test_inference_reads_the_glossary_setting(tmp_path: Path) -> None:
    (tmp_path / "bioparser_ft.json").write_text(json.dumps({"glossary": True}), encoding="utf-8")
    assert prompt_settings(tmp_path)["glossary"] is True
    (tmp_path / "bioparser_ft.json").write_text(json.dumps({"prompt": "full"}), encoding="utf-8")
    assert prompt_settings(tmp_path)["glossary"] is False  # A model of ets-v5 has no glossary


def test_prune_cells_label_rules() -> None:
    block = "Myotis ater adults: forearm 37.42 ± 0.8 mm"
    assert prune_cells({"lifeStage": "55"}, block) == ({"lifeStage": ""}, ["lifeStage"])
    no_dispersion = {"verbatimTraitValue": "37.42", "statisticalMethod": "SD"}
    assert prune_cells(no_dispersion, block)[0]["statisticalMethod"] == ""
    with_dispersion = {"verbatimTraitValue": "37.42", "dispersion": "0.8", "statisticalMethod": "SD"}
    assert prune_cells(with_dispersion, block) == (with_dispersion, [])


def test_unitless_has_one_form() -> None:
    assert canonicalize("verbatimTraitUnit", "unitless") == "UNITLESS"
    assert canonicalize("verbatimTraitUnit", "NA") == "NA"  # A trait without a number: another value
    assert canonicalize("verbatimTraitUnit", "mm") == "mm"


def test_ditto_only_for_long_text_but_read_in_all_text_columns() -> None:
    rows = [
        {"verbatimScientificName": "Myotis ater", "taxonRank": "Species", "verbatimTraitName": "FA",
         "verbatimTraitUnit": "mm", "verbatimTraitValue": "37.4", "sex": "Male"},
        {"verbatimScientificName": "Myotis ater", "taxonRank": "Species", "verbatimTraitName": "FA",
         "verbatimTraitUnit": "mm", "verbatimTraitValue": "38.1", "sex": "Male"},
    ]  # fmt: skip
    second = to_model_text(rows).split("\n")[1]
    assert f"taxon={DITTO}" in second and f"trait={DITTO}" in second
    assert "rank=Species" in second and "unit=mm" in second and "sex=Male" in second
    assert set(DITTO_COLUMNS) == {
        "verbatimScientificName",
        "verbatimTraitName",
        "measurementDeterminedBy",
        "verbatimLocality",
        "associatedReferences",
    }
    # The output of a model of ets-v5 has unit=DITTO: the parser still reads it
    old = f"taxon=Myotis ater\tunit=mm\tvalue=37.4\ntaxon={DITTO}\tunit={DITTO}\tvalue=38.1"
    assert [r["verbatimTraitUnit"] for r in parse_model_text(old).records] == ["mm", "mm"]
    assert parse_model_text(to_model_text(rows)).records[1]["sex"] == "Male"


def test_keyed_taxon_writes_the_taxon_on_each_line() -> None:
    import pytest

    from bioparser_ft.schema import ditto_columns, system_prompt

    rows = [
        {"verbatimScientificName": "Trichosurus caninus", "taxonRank": "Species", "verbatimTraitName": "Body mass",
         "verbatimTraitUnit": "kg", "measurementValue_min": "2.5"},
        {"verbatimScientificName": "Trichosurus caninus", "taxonRank": "Species", "verbatimTraitName": "Body mass",
         "verbatimTraitUnit": "kg", "measurementValue_min": "1.2"},
    ]  # fmt: skip
    second = to_model_text(rows, "keyed_taxon").split("\n")[1]
    assert "taxon=Trichosurus caninus" in second and f"trait={DITTO}" in second
    assert (
        parse_model_text(to_model_text(rows, "keyed_taxon")).records
        == parse_model_text(to_model_text(rows)).records
    )
    assert ditto_columns("keyed_taxon") == tuple(c for c in DITTO_COLUMNS if c != "verbatimScientificName")
    assert ditto_columns("json") == ()
    with pytest.raises(ValueError):
        ditto_columns("tsv")
    # The prompt of keyed stays the same; keyed_taxon leaves taxon out of the DITTO rule
    assert "When taxon, trait, by, locality, source has the same value" in system_prompt(
        output_format="keyed"
    )
    assert "When trait, by, locality, source has the same value" in system_prompt(output_format="keyed_taxon")
