"""The trait names of the block model in the ETS form (traitnames.py)."""

from __future__ import annotations

from typing import Any

from bioparser_ft.document import Document, build_document
from bioparser_ft.traitnames import (
    _is_value,
    article_trait_names,
    name_parts,
    table_trait_name,
    text_trait_name,
)


def table_block(html: str, caption: str = "") -> dict[str, Any]:
    captions = [{"bbox": [0, 0, 1, 1], "content": caption}] if caption else []
    return {"type": "table", "bbox": [0, 0, 1, 1], "content": html, "captions": captions, "footnotes": []}


def document(html: str, text: str = "", caption: str = "") -> Document:
    blocks = [{"type": "text", "bbox": [0, 0, 1, 1], "content": text}] if text else []
    return build_document(
        {"pages": [{"page_idx": "0", "blocks": [*blocks, table_block(html, caption)]}]}, "x"
    )


def table(html: str) -> Any:
    return document(html).tables[0]


def rec(trait: str, value: str, taxon: str = "Myotis ater", **more: str) -> dict[str, str]:
    return {"verbatimScientificName": taxon, "verbatimTraitName": trait, "verbatimTraitValue": value, **more}


def no_definitions(label: str) -> str:
    return ""


def test_the_parts_of_a_name_with_a_definition() -> None:
    assert name_parts("HB - head and body length") == [
        "HB - head and body length",
        "HB",
        "head and body length",
    ]
    assert name_parts("FA: forearm length")[1:] == ["FA", "forearm length"]
    assert name_parts("BM = body mass in grams")[1:] == ["BM", "body mass in grams"]
    assert name_parts("zygomatic width (ZYW)")[1:] == ["zygomatic width", "ZYW"]
    assert name_parts("Ear  length") == ["Ear length"]
    assert name_parts("") == []


TAXA_IN_ROWS = table(
    "<table><tr><td>Species</td><td>N</td><td>HB (mm)</td><td>Wing CS (cm)</td></tr>"
    "<tr><td>Myotis ater</td><td>19</td><td>109.49</td><td>13.058</td></tr></table>"
)


def test_the_label_of_the_value_cell_without_the_unit() -> None:
    # The cells of the evidence have the n cell first: the label comes from the cell of the value
    hb = rec("Head and body length (HB)", "109.49", individualCount="19")
    assert table_trait_name(hb, TAXA_IN_ROWS, [(1, 1), (1, 2)], no_definitions) == "HB"
    cs = rec("Wing centroid size (CS)", "13.058", individualCount="19")
    assert table_trait_name(cs, TAXA_IN_ROWS, [(1, 1), (1, 3)], no_definitions) == "Wing CS"


def test_the_last_label_of_a_header_with_two_rows() -> None:
    two_rows = table(
        '<table><tr><td rowspan="2">Species</td><td colspan="2">Length</td></tr>'
        "<tr><td>Forearm</td><td>Ear</td></tr>"
        "<tr><td>Myotis ater</td><td>45.4 (22)</td><td>18.1 (22)</td></tr></table>"
    )
    assert table_trait_name(rec("Forearm length", "45.4"), two_rows, [(2, 1)], no_definitions) == "Forearm"
    assert table_trait_name(rec("Ear length", "18.1"), two_rows, [(2, 2)], no_definitions) == "Ear"


def test_a_trait_with_its_label_in_its_second_row() -> None:
    rows = table(
        "<table><tr><td>Index</td><td>Item</td><td>C. tanakae</td></tr>"
        "<tr><td></td><td>Mean ± SD</td><td>76.31 ± 6.60</td></tr>"
        "<tr><td>HB</td><td>Range</td><td>64.00~95.00</td></tr></table>"
    )
    hb = rec(
        "HB - head and body length",
        "76.31",
        "C. tanakae",
        dispersion="6.60",
        measurementValue_min="64.00",
        measurementValue_max="95.00",
    )
    assert table_trait_name(hb, rows, [(1, 2), (2, 2)], no_definitions) == "HB"


def test_a_trait_in_a_row_over_its_values() -> None:
    sections = table(
        "<table><tr><td>C. medellinius</td><td>C. thomasi</td></tr>"
        '<tr><td colspan="2">Length of upper toothrow (TR)</td></tr>'
        "<tr><td>8.7 ± 0.3</td><td>8.2 ± 0.2</td></tr>"
        '<tr><td colspan="2">Length of dentary (ML)</td></tr>'
        "<tr><td>12.1 ± 0.4</td><td>11.9 ± 0.3</td></tr></table>"
    )
    first = rec("Length of upper toothrow (TR)", "8.2", "C. thomasi", dispersion="0.2")
    assert table_trait_name(first, sections, [(2, 1)], no_definitions) == "Length of upper toothrow (TR)"
    # The model gave the name of the first trait to a value of the second trait: the cell decides
    second = rec("Length of upper toothrow (TR)", "11.9", "C. thomasi", dispersion="0.3")
    assert table_trait_name(second, sections, [(4, 1)], no_definitions) == "Length of dentary (ML)"


def test_a_label_that_the_article_defines_with_the_name_of_the_model() -> None:
    # The taxon is not in the table (it is in the caption), and the row tells only the life stage
    abbreviations = table(
        "<table><tr><td>Group</td><td>GSL</td></tr><tr><td>Adults</td><td>1.63±0.06</td></tr></table>"
    )
    gsl = rec("Greatest Skull Length", "1.63", "Lasiurus cinereus", dispersion="0.06")
    assert table_trait_name(gsl, abbreviations, [(1, 1)], no_definitions) == ""
    defined = {"GSL": "greatest skull length"}
    assert table_trait_name(gsl, abbreviations, [(1, 1)], lambda label: defined.get(label, "")) == "GSL"


def test_the_trait_line_by_the_place_of_the_taxon() -> None:
    cited = table(
        "<table><tr><td>Species</td><td>Source</td><td>T</td></tr>"
        "<tr><td>Myotis ater</td><td>Doe et al. 2001</td><td>45.1</td></tr></table>"
    )
    assert table_trait_name(rec("Tail length (TL)", "45.1"), cited, [(1, 2)], no_definitions) == "T"
    no_header = table("<table><tr><td>Myotis ater</td><td>45.1</td></tr></table>")
    assert table_trait_name(rec("Tail length (TL)", "45.1"), no_header, [(0, 1)], no_definitions) == ""


def test_the_label_of_a_sentence() -> None:
    fa = rec("FA - forearm length", "45.3")
    assert text_trait_name(fa, "The Forearm  length was 45.3 mm.") == "Forearm length"
    assert text_trait_name(fa, "FA 45.3 mm.") == "FA"
    assert text_trait_name(fa, "It was 45.3 mm.") == ""


def test_article_trait_names_keeps_the_name_without_a_fitting_label() -> None:
    doc = document(
        "<table><tr><td>Species</td><td>FA (mm)</td></tr><tr><td>Myotis ater</td><td>40.1</td></tr></table>"
    )
    items: list[dict[str, Any]] = [
        {"record": rec("FA - facial length", "40.1"), "table": "T1", "cells": ((1, 1),), "text": "40.1"},
        {"record": rec("Mass (M)", "8.5"), "table": "", "cells": (), "text": "It weighed 8.5 g."},
    ]
    article_trait_names(items, doc, "")
    assert [item["record"]["verbatimTraitName"] for item in items] == ["FA", "Mass (M)"]


def test_extract_takes_the_definition_of_the_article_not_of_the_model() -> None:
    from bioparser_ft.ensemble import article_items

    doc = document(
        "<table><tr><td>Species</td><td>FA (mm)</td></tr><tr><td>Myotis ater</td><td>40.1</td></tr></table>",
        text="We measured the forearm length (FA) of each bat.",
    )
    [item] = article_items(doc, [[rec("FA - facial length", "40.1")]], min_votes=1)
    assert (item["record"]["verbatimTraitName"], item["record"]["traitName"]) == ("FA", "forearm length")


def test_units_and_other_range_marks_are_not_labels() -> None:
    units = table(
        '<table><tr><td rowspan="2">Species</td><td>Body mass</td></tr><tr><td>kg min</td></tr>'
        "<tr><td>A. latidens</td><td>0.12</td></tr></table>"
    )
    assert (
        table_trait_name(rec("Body mass", "0.12", "A. latidens"), units, [(2, 1)], no_definitions)
        == "Body mass"
    )
    ranges = table(
        "<table><tr><td>Index</td><td>Item</td><td>C. tanakae</td><td>C. dong</td></tr>"
        "<tr><td>PW1</td><td>Mean ± SD</td><td>6.10 ± 0.20</td><td>6.30 ± 0.20</td></tr>"
        "<tr><td></td><td>Range</td><td>5.76~6.70</td><td>5.90~6.80</td></tr></table>"
    )
    pw1 = rec(
        "PW1: breadth of palate", "6.30", "C. dong", measurementValue_min="5.90", measurementValue_max="6.80"
    )
    assert table_trait_name(pw1, ranges, [(1, 3), (2, 3)], no_definitions) == "PW1"


def test_the_forms_of_a_value_cell() -> None:
    for text in ("154 ± 4.24(151 to 157)", "41.2‡", "$41.2 \\pm 1.3$", "1.63±0.06^A", "5.76~6.70"):
        assert _is_value(text), text
    for text in ("total length (TL)", "Toothrow to M3", "N. macrotis", "CML1404"):
        assert not _is_value(text), text


def test_a_value_with_a_range_word_is_not_the_trait_name_of_the_next_value() -> None:
    # Article 114 (review): the second taxon got "154 ± 4.24(151 to 157)" as its trait name
    html = (
        "<table><tr><td></td><td>C. barapi</td><td>C. other</td></tr>"
        "<tr><td>total length (TL)</td><td>154 ± 4.24(151 to 157)</td><td>111.23 ± 5.21(102 to 122)</td></tr></table>"
    )
    doc = document(html)
    items: list[dict[str, Any]] = [
        {"record": rec("TL", "111.23", taxon="C. other"), "table": "T1", "cells": [(1, 2)], "text": "111.23"}
    ]
    article_trait_names(items, doc, "")
    assert items[0]["record"]["verbatimTraitName"] == "total length (TL)"


def test_a_unit_is_not_the_trait_name_of_a_sentence() -> None:
    # Review: "Mass (g)" with the sentence "It weighed 8.5 g." gave the trait name "g"
    assert text_trait_name({"verbatimTraitName": "Mass (g)"}, "It weighed 8.5 g.") == ""
    assert text_trait_name({"verbatimTraitName": "Mass (g)"}, "The mass was 8.5 g.") == "mass"


def test_step3_fallback_refuses_unrelated_headers_and_keeps_compatible_abbreviations() -> None:
    # Compatible abbreviation: "W" for "Weight", "GSL" for "Greatest skull length"
    compat = table(
        "<table><tr><td>Species</td><td>W</td><td>GSL</td></tr>"
        "<tr><td>Myotis ater</td><td>12.5</td><td>15.2</td></tr></table>"
    )
    assert table_trait_name(rec("Weight", "12.5"), compat, [(1, 1)], no_definitions) == "W"
    assert table_trait_name(rec("Greatest skull length", "15.2"), compat, [(1, 2)], no_definitions) == "GSL"

    # Unrelated headers must NOT overwrite a valid model trait name
    unrelated = table(
        "<table><tr><td>Species</td><td>SN</td><td>Amazonian rainforest</td><td>GLS</td></tr>"
        "<tr><td>Myotis ater</td><td>12.5</td><td>14.0</td><td>15.2</td></tr></table>"
    )
    assert table_trait_name(rec("Body mass", "12.5"), unrelated, [(1, 1)], no_definitions) == ""
    assert table_trait_name(rec("Ear length", "14.0"), unrelated, [(1, 2)], no_definitions) == ""
    assert (
        table_trait_name(rec("condylocanine length (CCL)", "15.2"), unrelated, [(1, 3)], no_definitions) == ""
    )
