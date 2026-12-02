"""The taxon names of the block model in the ETS form (taxonnames.py)."""

from __future__ import annotations

from typing import Any

import pytest

from bioparser_ft.document import Document, build_document
from bioparser_ft.taxonnames import (
    article_taxon_names,
    correct_table_taxa,
    label_taxa,
    name_pattern,
    name_words,
    table_taxon,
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


# A table of specimens: the taxa in a header over the specimen columns (as gold article 014)
SPECIMENS = (
    "<table><tr><td>Sex</td><td colspan='2'>N. macrotis</td><td colspan='2'>N. laticaudatus</td></tr>"
    "<tr><td></td><td>CML1404</td><td>CML1802</td><td>CML1913</td><td>CML7074</td></tr>"
    "<tr><td>PC</td><td>3.9</td><td>4.1</td><td>3.5</td><td>3.9</td></tr>"
    "<tr><td>PL</td><td>8.5</td><td>9.5</td><td>7.1</td><td>7.4</td></tr></table>"
)


def test_the_taxon_names_in_labels() -> None:
    genera = {"Nyctinomops", "Myotis"}
    assert label_taxa(["N. macrotis", "CML1404"], genera) == ["N. macrotis"]
    assert label_taxa(["Nyctinomops laticaudatus (n = 4)"], genera) == ["Nyctinomops laticaudatus"]
    assert label_taxa(["N. macrotis females"], genera) == ["N. macrotis"]  # "females" is not an epithet
    assert label_taxa(["M. ater ater"], genera) == ["M. ater ater"]  # A subspecies at the end
    assert label_taxa(["Nasal length", "N length"], genera) == []  # No dot after the initial: no name
    assert label_taxa(["P. pipistrellus"], genera) == []  # Not a genus of the article


def test_the_taxon_of_the_labels_of_a_value_cell() -> None:
    table = document(SPECIMENS).tables[0]
    genera = {"Nyctinomops"}
    wrong = rec("Nyctinomops femorosaccus", "8.5", trait="PL")
    assert table_taxon(wrong, table, [(3, 1)], genera) == "N. macrotis"
    assert table_taxon(rec("N. macrotis", "8.5", trait="PL"), table, [(3, 1)], genera) == ""  # Right already
    # A name of the table in another column stays: the grid of the parse can be wrong, the model can be right
    assert table_taxon(rec("N. laticaudatus", "8.5", trait="PL"), table, [(3, 1)], genera) == ""
    # 3.9 is in a column of each taxon in the row of PC: the value does not tell its taxon
    assert table_taxon(rec("Nyctinomops femorosaccus", "3.9", trait="PC"), table, [(2, 1)], genera) == ""


def test_correct_table_taxa_changes_only_the_wrong_taxa() -> None:
    doc = document(SPECIMENS)
    items: list[dict[str, Any]] = [
        {
            "record": {
                **rec("Nyctinomops femorosaccus", "7.1", trait="PL"),
                "scientificName": "Nyctinomops femorosaccus",
            },
            "table": "T1",
            "cells": [(3, 3)],
            "text": "7.1",
        },
        {"record": rec("N. macrotis", "9.5", trait="PL"), "table": "T1", "cells": [(3, 2)], "text": "9.5"},
        {"record": rec("Nyctinomops femorosaccus", "7.1"), "table": "", "cells": [], "text": "FA 7.1"},
    ]
    assert correct_table_taxa(items, doc) == 1
    assert items[0]["record"]["verbatimScientificName"] == "N. laticaudatus"
    assert "scientificName" not in items[0]["record"]  # derive_fields gives it again for the new name
    assert items[1]["record"]["verbatimScientificName"] == "N. macrotis"
    assert items[2]["record"]["verbatimScientificName"] == "Nyctinomops femorosaccus"  # A sentence: no change


def test_a_morphospecies_keeps_its_designation() -> None:
    assert name_words("Rattus sp. 1") == ["Rattus", "sp.", "1"]
    assert name_words("Oligoryzomys sp1") == ["Oligoryzomys", "sp1"]
    assert name_words("Myotis sp. A") == ["Myotis", "sp.", "A"]
    assert name_words("Myotis ater 1866") == [
        "Myotis",
        "ater",
    ]  # A year after an epithet is not a designation
    one = name_pattern("Soriculus sp. 1")
    assert one is not None and one.search("S. sp. 1 (n = 4)") and not one.search("Soriculus sp. 2")


def test_a_glued_abbreviation_gives_the_full_name_and_the_rank() -> None:
    from bioparser_ft.maptask import derive_fields

    items: list[dict[str, Any]] = [
        {"record": {"verbatimScientificName": "V.foramena", "verbatimTraitName": "FA"}}
    ]
    derive_fields(items, "We studied Vernaya foramena in the forest.")
    record = items[0]["record"]
    assert record["verbatimScientificName"] == "V.foramena"  # As the table writes it
    assert record["scientificName"] == "Vernaya foramena" and record["taxonRank"] == "Species"


def test_full_genus_requires_space_against_ocr_glue() -> None:
    # Regression (article 101): OCR dropped the space between full genus and epithet
    assert form("Hylomyscus walterverheyeni", "Hylomyscuswalterverheyeni") == ""
    assert form("Hylomyscus walterverheyeni", "Hylomyscus walterverheyeni") == "Hylomyscus walterverheyeni"
    assert form("Hylomyscus walterverheyeni", "H.walterverheyeni") == "H.walterverheyeni"
    assert label_taxa(["Hylomyscuswalterverheyeni"], {"Hylomyscus"}) == []
    doc = document(
        "<table><tr><td>Species</td><td>FA</td></tr>"
        "<tr><td>Hylomyscuswalterverheyeni</td><td>40.1</td></tr></table>"
    )
    items: list[dict[str, Any]] = [
        {
            "record": rec("Hylomyscus walterverheyeni", "40.1"),
            "table": "T1",
            "cells": ((1, 1),),
            "text": "40.1",
        }
    ]
    hints = article_taxon_names(items, doc)
    assert items[0]["record"]["verbatimScientificName"] == "Hylomyscus walterverheyeni"
    assert hints == {}
