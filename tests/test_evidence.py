"""The evidence links (evidence.py): each label row to its cells or sentence in the document model."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from conftest import paper_a_markdown, paper_a_rows, write_ets

from bioparser_ft.document import Document, build_document
from bioparser_ft.evidence import (
    DocumentIndex,
    Evidence,
    _row_candidates,
    article_kind,
    header_rows,
    index_document,
    is_number_cell,
    link_articles,
    link_records,
    linked_records,
    name_form,
    report,
    trait_in,
    trait_parts,
    value_kind,
    write_links,
)


def link_row(record: Mapping[str, str], index: DocumentIndex) -> Evidence:
    """The evidence of one label row, alone (link_records also uses the other rows)."""
    found = _row_candidates(record, index)
    return found if isinstance(found, Evidence) else max(found, key=lambda c: c.key).evidence


def link_rows(doc: Document, records: Sequence[Mapping[str, str]]) -> list[Evidence]:
    """The evidence of the rows in a document (evidence.link_records with the index of the document)."""
    return link_records(records, index_document(doc))


def block(kind: str, content: str = "", **extra: Any) -> dict[str, Any]:
    return {"type": kind, "bbox": [0.1, 0.2, 0.9, 0.3], "content": content, **extra}


def table(html: str, caption: str = "") -> dict[str, Any]:
    captions = [{"bbox": [0, 0, 1, 1], "content": caption}] if caption else []
    return block("table", html, captions=captions, footnotes=[])


def doc_of(*blocks: dict[str, Any]) -> Any:
    return build_document({"pages": [{"page_idx": "0", "blocks": list(blocks)}]}, "x")


def row(**cells: str) -> dict[str, str]:
    base = {"verbatimScientificName": "Myotis ater", "verbatimTraitName": "Forearm length (FA)"}
    return {**base, **cells}


ROWS_TABLE = (
    "<table><tr><td>Species</td><td>FA (mm)</td><td>SD</td><td>Diet</td></tr>"
    "<tr><td>Myotis ater</td><td>40.1</td><td>1.2</td><td>Insectivore</td></tr>"
    "<tr><td>Myotis nigra</td><td>40.1</td><td>1.5</td><td>No</td></tr></table>"
)
COLUMNS_TABLE = (
    "<table><tr><td></td><td>Myotis ater</td><td>Myotis nigra</td></tr>"
    "<tr><td>FA</td><td>40.1 ± 1.2 (38.0-42.3)</td><td>41.5 ± 1.1 (39.9-43.0)</td></tr>"
    "<tr><td>GLS</td><td>15.2 ± 0.4</td><td>15.9 ± 0.3</td></tr></table>"
)
SUBROWS_TABLE = (
    "<table><tr><td>Trait</td><td></td><td>Myotis ater</td></tr>"
    "<tr><td>FA</td><td>mean</td><td>40.1</td></tr>"
    "<tr><td></td><td>SD</td><td>1.2</td></tr>"
    "<tr><td>GLS</td><td>mean</td><td>15.2</td></tr></table>"
)


def test_number_cells_and_header_rows() -> None:
    assert is_number_cell("40.1 ± 1.2") and is_number_cell("n = 5") and is_number_cell("41.3^a")
    assert not is_number_cell("Males (n = 5)") and not is_number_cell("FA (mm)")
    for code in (
        "PC1",
        "PC 2",
        "PC1(19.65%)",
        "CM3",
        "M2-M2",
        "M1L",
        "C-M3",
        "ND2",
        "G09248",
        "2n",
        "DF1",
        "CF 1",
    ):
        assert not is_number_cell(code), code
    doc = doc_of(table(ROWS_TABLE))
    assert header_rows(doc.tables[0]) == 1
    tooth_table = doc_of(
        table(
            "<table><tr><td>Species</td><td>CM3</td><td>M2-M2</td><td>PC1</td></tr>"
            "<tr><td>Myotis ater</td><td>6.2</td><td>5.4</td><td>0.45</td></tr></table>"
        )
    ).tables[0]
    assert header_rows(tooth_table) == 1


def test_values_in_the_cells_of_one_row() -> None:
    doc = doc_of(block("paragraph_title", "Results"), table(ROWS_TABLE, "Table 1. Bats."))
    ev = link_rows(doc, [row(verbatimTraitValue="40.1", dispersion="1.2")])[0]
    assert (ev.kind, ev.values, ev.taxon, ev.trait, ev.table) == ("table", "all", "line", True, "T1")
    assert ev.cells == ((1, 1), (1, 2)) and ev.quote == "40.1 | 1.2"
    assert (ev.page, ev.section, ev.header, ev.row_label) == (
        1,
        "Results",
        "FA (mm)",
        "Myotis ater Insectivore",
    )


def test_the_taxon_decides_between_rows_with_the_same_value() -> None:
    doc = doc_of(table(ROWS_TABLE))
    ev = link_rows(doc, [row(verbatimScientificName="Myotis nigra", verbatimTraitValue="40.1")])[0]
    assert ev.cells == ((2, 1),) and ev.taxon == "line"


def test_taxa_in_the_columns() -> None:
    doc = doc_of(table(COLUMNS_TABLE))
    rec = row(
        verbatimScientificName="Myotis nigra",
        verbatimTraitValue="41.5",
        dispersion="1.1",
        measurementValue_min="39.9",
        measurementValue_max="43.0",
    )
    ev = link_rows(doc, [rec])[0]
    assert (ev.cells, ev.values, ev.taxon, ev.trait) == (((1, 2),), "all", "line", True)
    assert ev.header == "Myotis nigra" and ev.row_label == "FA"


def test_values_under_each_other_in_one_column() -> None:
    doc = doc_of(table(SUBROWS_TABLE))
    ev = link_rows(doc, [row(verbatimTraitValue="40.1", dispersion="1.2")])[0]
    assert (ev.kind, ev.values, ev.cells, ev.taxon) == ("table", "all", ((1, 2), (2, 2)), "line")


def test_values_in_a_sentence() -> None:
    doc = doc_of(
        block("text", "We caught bats in 2019. The forearm length of M. ater was 40.1 ± 1.2 mm (n = 12)."),
    )
    ev = link_rows(doc, [row(verbatimTraitValue="40.1", dispersion="1.2", individualCount="12")])[0]
    assert (ev.kind, ev.values, ev.taxon, ev.trait) == ("text", "all", "line", True)
    assert ev.quote.startswith("The forearm length of M. ater")


def test_a_sentence_over_a_page_break() -> None:
    doc = build_document(
        {
            "pages": [
                {"page_idx": "0", "blocks": [block("text", "The mean length of the 5th digit")]},
                {
                    "page_idx": "1",
                    "blocks": [block("text", "of M. ater was 40.5 mm (40-41.4).", continues_prev=True)],
                },
            ]
        },
        "x",
    )
    rec = row(
        verbatimTraitName="D5 = 5th Digit length",
        verbatimTraitValue="40.5",
        measurementValue_min="40",
        measurementValue_max="41.4",
    )
    ev = link_rows(doc, [rec])[0]
    assert (ev.kind, ev.page, ev.values) == ("text", 1, "all")  # The page of the first block
    assert ev.quote == "The mean length of the 5th digit of M. ater was 40.5 mm (40-41.4)."


def test_a_sentence_on_the_next_page_has_the_page_of_its_start() -> None:
    # Review (gold 001): a sentence wholly on page 2 got page 1, the page of the first joined block
    doc = build_document(
        {
            "pages": [
                {"page_idx": "0", "blocks": [block("text", "We caught bats in the cave. The bats were")]},
                {
                    "page_idx": "1",
                    "blocks": [
                        block(
                            "text",
                            "released. The forearm length of M. ater was 55.1 mm.",
                            continues_prev=True,
                        )
                    ],
                },
            ]
        },
        "x",
    )
    ev = link_rows(doc, [row(verbatimTraitValue="55.1")])[0]
    assert (ev.kind, ev.page) == ("text", 2)
    assert ev.quote == "The forearm length of M. ater was 55.1 mm."


def test_some_values_and_no_values() -> None:
    doc = doc_of(table(ROWS_TABLE))
    some = link_rows(doc, [row(verbatimTraitValue="40.1", dispersion="9.9")])[0]
    assert some.values == "some"
    none = link_rows(doc, [row(verbatimTraitValue="77.7")])[0]
    assert (none.kind, none.reason) == ("none", "values not in the PDF")
    count_only = link_rows(doc, [row(individualCount="12")])[0]
    assert (count_only.kind, count_only.reason) == ("none", "no value")


def test_the_fewest_and_purest_cells() -> None:
    html = (
        "<table><tr><td></td><td>Bolivia</td><td>Brazil</td></tr>"
        "<tr><td>TL</td><td>62</td><td>64.8 (62 - 73) 5</td></tr></table>"
    )
    doc = doc_of(table(html, "Table 1. Myotis ater."))
    ev = link_rows(doc, [row(verbatimTraitName="total length (TL)", verbatimTraitValue="62")])[0]
    assert ev.cells == ((1, 1),) and ev.quote == "62"
    both = link_rows(
        doc, [row(verbatimTraitValue="64.8", measurementValue_min="62", measurementValue_max="73")]
    )[0]
    assert both.cells == ((1, 2),)


def test_one_cell_belongs_to_one_row() -> None:
    html = (
        "<table><tr><td>Species</td><td>GNB</td><td>ZB</td><td>A</td><td>B</td></tr>"
        "<tr><td>Myotis ater</td><td>10</td><td>10</td><td>12.5</td><td>12.5</td></tr></table>"
    )
    doc = doc_of(table(html))
    rows = [
        row(verbatimTraitName="zygomatic breadth (ZB)", verbatimTraitValue="10"),
        row(verbatimTraitName="greatest neurocranium breadth (GNB)", verbatimTraitValue="10"),
        row(verbatimTraitName="trait x", verbatimTraitValue="12.5"),
        row(verbatimTraitName="trait y", verbatimTraitValue="12.5"),
    ]
    alone = [link_row(r, index_document(doc)).cells for r in rows]
    assert alone[2] == alone[3] == ((1, 3),)  # Alone, both rows take the first cell
    linked = [e.cells for e in link_rows(doc, rows)]
    assert linked == [((1, 2),), ((1, 1),), ((1, 3),), ((1, 4),)]


def test_decimals_with_zeros_are_values() -> None:
    doc = doc_of(
        table(
            "<table><tr><td>Species</td><td>P2 width</td></tr><tr><td>Myotis ater</td><td>2.0</td></tr></table>"
        )
    )
    ev = link_rows(doc, [row(verbatimTraitName="P2 width", verbatimTraitValue="2.0")])[0]
    assert (ev.kind, ev.cells, ev.values) == ("table", ((1, 1),), "all")


def test_text_values_need_their_taxon_on_the_line() -> None:
    doc = doc_of(table(ROWS_TABLE))
    index = index_document(doc)
    diet = link_row(row(verbatimTraitName="Diet", verbatimTraitValue="Insectivore"), index)
    assert (diet.kind, diet.cells, diet.taxon) == ("table", ((1, 3),), "line")
    no = link_row(
        row(verbatimScientificName="Myotis nigra", verbatimTraitName="Diet", verbatimTraitValue="No"), index
    )
    assert no.cells == ((2, 3),)
    other = link_row(row(verbatimScientificName="Eptesicus fuscus", verbatimTraitValue="No"), index)
    assert (other.kind, other.reason) == ("none", "text value not found")


def test_the_reference_list_is_not_evidence() -> None:
    doc = doc_of(
        block("paragraph_title", "Literature Cited"),
        block("ref_text", "Doe, J., 2020. Myotis ater forearm 40.1 mm. J. Mammal. 1, 1-2."),
        block("text", "Myotis ater, forearm 40.1 mm (Doe 2020)."),
    )
    assert link_rows(doc, [row(verbatimTraitValue="40.1")])[0].kind == "none"
    # A table after the reference list (an appendix) is article text again
    doc = doc_of(block("paragraph_title", "References"), table(ROWS_TABLE))
    assert link_rows(doc, [row(verbatimTraitValue="40.1")])[0].kind == "table"


def test_trait_parts_and_matches() -> None:
    assert trait_parts("Ear height - EH") == (frozenset({"eh"}), "ear height")
    assert trait_parts("GLS: greatest length of skull (mm)") == (
        frozenset({"gls"}),
        "greatest length of skull",
    )
    assert trait_in({"verbatimTraitName": "Tr - Tragus"}, "Tr (mm)")
    assert not trait_in({"verbatimTraitName": "Tr - Tragus"}, "HF (mm)")
    assert trait_in({"verbatimTraitName": "greatest length of skull"}, "Greatest length of skull, mm")
    assert not trait_in({"verbatimTraitName": "tail length (TL)"}, "Ear length")


def test_value_kind_name_form_and_article_kind() -> None:
    assert value_kind({"dispersion": "1"}) == "mean with dispersion"
    assert value_kind({"measurementValue_min": "1", "measurementValue_max": "2"}) == "range"
    assert value_kind({"verbatimTraitValue": "3.5"}) == "one number"
    assert value_kind({"verbatimTraitValue": "Insectivore"}) == "category or text"
    text = "Myotis ater is common. M. nigra is rare. Bats of the species fuscus."
    words = set(text.casefold().replace(".", " ").split())
    assert name_form({"verbatimScientificName": "Myotis ater"}, text, words) == "as-is"
    assert name_form({"verbatimScientificName": "Myotis nigra"}, text, words) == "abbreviated genus"
    assert (
        name_form({"verbatimScientificName": "Eptesicus fuscus"}, text, words) == "other form (epithet found)"
    )
    assert name_form({"verbatimScientificName": "Mus musculus"}, text, words) == "not in the PDF"
    own = {"associatedReferences": "Original study"}
    assert article_kind([own, own, {"associatedReferences": "Smith 2001"}]) == "original study"
    assert article_kind([own, {"associatedReferences": "Smith 2001"}, {}]) == "compilation"


def paper_a_structured() -> dict[str, Any]:
    html = (
        "<table><tr><td>Species</td><td>FA</td><td>GLS/BAM</td><td>Mass</td></tr>"
        "<tr><td>M. ater</td><td>37.42 ± 0.83 (36.5–39.1), n = 12</td><td>2.31</td><td></td></tr>"
        "<tr><td>M. cf. muricola</td><td></td><td></td><td>5.85</td></tr></table>"
    )
    return {
        "pages": [
            {
                "page_idx": "0",
                "blocks": [
                    block("doc_title", "Bats of Somewhere", level=1),
                    block("text", "Myotis ater and Myotis cf. muricola were collected in Cave X."),
                    table(html),
                ],
            }
        ]
    }


def test_link_articles_report_and_links_file(tmp_path: Path) -> None:
    ets = tmp_path / "ets_tsv"
    ets.mkdir()
    write_ets(ets / "ETS_Doe and Roe, 2020.tsv", paper_a_rows())
    parsed = tmp_path / "parsed"
    parsed.mkdir()
    with zipfile.ZipFile(parsed / "Doe and Roe, 2020.zip", "w") as zf:
        zf.writestr("markdown.md", paper_a_markdown())
        zf.writestr("structured_content.json", json.dumps(paper_a_structured()))
    articles = link_articles(ets, parsed)
    assert len(articles) == 1
    a = articles[0]
    assert a.excluded is None and a.kind == "original study" and len(a.rows) == 3
    assert [e.kind for e in a.evidence] == ["table", "table", "table"]
    assert a.evidence[0].cells == ((1, 1),) and a.evidence[0].values == "all"
    assert a.evidence[2].quote == "5.85"
    result = report(articles)
    assert result["per_article"][a.id]["found"] == 1.0
    write_links(articles, tmp_path / "links.jsonl")
    lines = [json.loads(line) for line in (tmp_path / "links.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [line["row"] for line in lines] == [0, 1, 2]
    assert (
        lines[0]["evidence"]["table"] == "T1"
        and lines[0]["record"]["verbatimScientificName"] == "Myotis ater"
    )


def test_only_the_records_with_evidence_stay() -> None:
    doc = doc_of(table(ROWS_TABLE, "Table 1. Bats."))
    found = row(verbatimTraitValue="40.1", dispersion="1.2")
    invented = row(verbatimScientificName="Myotis alba", verbatimTraitValue="77.7")
    kept = linked_records([found, invented], index_document(doc))
    assert [r for r, _ in kept] == [found] and kept[0][1].cells == ((1, 1), (1, 2))


def test_a_fact_written_two_times_shares_its_place() -> None:
    # Review (gold 165): the second copy of a fact took a cell with the same number of another taxon
    doc = doc_of(
        table(
            "<table><tr><td>Species</td><td>Body weight (kg)</td></tr>"
            "<tr><td>Myotis ater</td><td>2.70</td></tr><tr><td>Myotis nigra</td><td>2.70</td></tr></table>"
        )
    )
    first = row(verbatimTraitName="Body weight (kg)", verbatimTraitValue="2.70")
    second = row(verbatimTraitName="Body mass", verbatimTraitValue="2.70")
    a, b = link_rows(doc, [first, second])
    assert a.cells == ((1, 1),) and b.cells == ((1, 1),)  # Not (2, 1): the row of Myotis nigra
    # A row of the other taxon still gets its own cell
    c, d = link_rows(doc, [first, row(verbatimScientificName="Myotis nigra", verbatimTraitValue="2.70")])
    assert c.cells == ((1, 1),) and d.cells == ((2, 1),)
