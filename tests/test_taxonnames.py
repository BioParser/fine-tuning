"""The taxon names of the block model in the ETS form (taxonnames.py)."""

from __future__ import annotations

from typing import Any

import pytest

from bioparser_ft.document import Document, build_document
from bioparser_ft.taxonnames import (
    article_taxon_names,
    name_pattern,
    name_words,
    table_taxon_name,
    text_taxon_name,
)


def document(html: str, text: str = "", caption: str = "") -> Document:
    captions = [{"bbox": [0, 0, 1, 1], "content": caption}] if caption else []
    table = {"type": "table", "bbox": [0, 0, 1, 1], "content": html, "captions": captions, "footnotes": []}
    blocks = [{"type": "text", "bbox": [0, 0, 1, 1], "content": text}] if text else []
    return build_document({"pages": [{"page_idx": "0", "blocks": [*blocks, table]}]}, "x")


def rec(taxon: str, value: str, trait: str = "FA") -> dict[str, str]:
    return {"verbatimScientificName": taxon, "verbatimTraitName": trait, "verbatimTraitValue": value}


def form(name: str, text: str, *, subspecies: bool = False) -> str:
    pattern = name_pattern(name, subspecies=subspecies)
    match = pattern.search(text) if pattern else None
    return match.group(0) if match else ""


def test_the_words_of_a_name() -> None:
    assert name_words("Myotis (Chrysopteron) ater Peters, 1866") == ["Myotis", "ater"]
    assert name_words("Oecomys  jamari sp. nov.") == ["Oecomys", "jamari"]
    assert name_words("Myotis cf. nigricans") == ["Myotis", "cf.", "nigricans"]
    assert name_words("") == []


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("S. uralensis", "S. uralensis"),
        ("Sylvaemus uralensis", "Sylvaemus uralensis"),
        ("S uralensis", "S uralensis"),
        ("Sy. uralensis", "Sy. uralensis"),
        ("Sylvaemus (Sylvaemus) uralensis", "Sylvaemus (Sylvaemus) uralensis"),
        ("S. cf. uralensis", "S. cf. uralensis"),
        ("Apodemus uralensis", ""),  # Another genus
        ("S. uralensisoides", ""),  # Another epithet
    ],
)
def test_the_forms_of_a_name(text: str, found: str) -> None:
    assert form("Sylvaemus uralensis sp. nov.", text) == found


def test_the_forms_of_other_names() -> None:
    assert form("Oreoryzomys jumandi sp. nov.", "O.jumandi") == "O.jumandi"
    assert form("T. indica", "Tatera indica") == "Tatera indica"  # The model abbreviated the genus
    assert form("Myotis", "Myotis sp. 1") == "Myotis"  # A genus
    assert name_pattern("12 specimens") is None


def test_a_subspecies_at_the_end_of_a_label() -> None:
    assert form("Trachops cirrhosus", "T. cirrhosus cirrhosus (N = 202)", subspecies=True) == (
        "T. cirrhosus cirrhosus"
    )
    assert form("Trachops cirrhosus", "T. cirrhosus cirrhosus (N = 202)") == "T. cirrhosus"
    assert form("Nyctinomops heran", "N. heran holotype", subspecies=True) == "N. heran"
    assert form("Tatera indica", "T. indica having 12 young", subspecies=True) == "T. indica"


def test_the_form_in_the_labels_of_the_value_cells() -> None:
    rows = document(
        "<table><tr><td>Species</td><td>n</td><td>FA</td></tr>"
        "<tr><td>S. uralensis^a</td><td>12</td><td>40.1</td></tr></table>"
    ).tables[0]
    assert table_taxon_name(rec("Sylvaemus uralensis", "40.1"), rows, [(1, 1), (1, 2)]) == "S. uralensis"
    columns = document(
        "<table><tr><td></td><td>B. gabbii n = 13</td><td>B. medius n = 36</td></tr>"
        "<tr><td>TL</td><td>873 ± 54.8</td><td>819 ± 60.5</td></tr></table>"
    ).tables[0]
    assert table_taxon_name(rec("Bassaricyon medius", "819"), columns, [(1, 2)]) == "B. medius"
    assert table_taxon_name(rec("Bassaricyon alleni", "819"), columns, [(1, 2)]) == ""  # Not there


def test_the_form_in_the_caption_and_in_the_sentence() -> None:
    weeks = document(
        "<table><tr><td>Week</td><td>Body weight (g)</td></tr><tr><td>1</td><td>8.2</td></tr></table>",
        caption="Table 1. Body weight of male T. indica having twelve young.",
    ).tables[0]
    assert table_taxon_name(rec("Tatera indica", "8.2", "Body weight"), weeks, [(1, 1)]) == "T. indica"
    assert text_taxon_name(rec("Myotis ater", "40.1"), "The FA of M.  ater was 40.1 mm.") == "M. ater"
    assert text_taxon_name(rec("Myotis ater", "40.1"), "The FA was 40.1 mm.") == ""


def test_article_taxon_names_keeps_the_name_without_a_form() -> None:
    doc = document(
        "<table><tr><td>Species</td><td>FA</td></tr><tr><td>M. ater</td><td>40.1</td></tr></table>"
    )
    items: list[dict[str, Any]] = [
        {"record": rec("Myotis ater", "40.1"), "table": "T1", "cells": ((1, 1),), "text": "40.1"},
        {"record": rec("Myotis nigra", "41.5"), "table": "", "cells": (), "text": "It was 41.5 mm."},
    ]
    article_taxon_names(items, doc)
    assert [item["record"]["verbatimScientificName"] for item in items] == ["M. ater", "Myotis nigra"]


def test_extract_writes_the_name_of_the_table_and_the_full_name_of_the_article() -> None:
    from bioparser_ft.ensemble import article_items

    doc = document(
        "<table><tr><td>Species</td><td>FA (mm)</td></tr><tr><td>M. ater</td><td>40.1</td></tr></table>",
        text="Myotis ater sp. nov. is a new species.",
    )
    [item] = article_items(doc, [[rec("Myotis ater sp. nov.", "40.1")]], min_votes=1)
    record = item["record"]
    assert (record["verbatimScientificName"], record["scientificName"]) == ("M. ater", "Myotis ater")
    assert record["taxonRank"] == "Species"  # postprocess.ets_dataset writes it in lowercase
