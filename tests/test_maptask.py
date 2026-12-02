"""The mapping task (maptask.py): the prompt, the output parser, continued tables and map_article."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pytest

from bioparser_ft.document import build_document
from bioparser_ft.maptask import (
    EXAMPLES,
    accepted_name,
    continued_mapping,
    defined_trait_name,
    derive_fields,
    map_article,
    mapping_messages,
    parse_output,
    read_mapping,
    result_records,
    table_message,
)
from bioparser_ft.tables import expand, mapping_from_json


def table_block(html: str, caption: str = "", **extra: Any) -> dict[str, Any]:
    captions = [{"bbox": [0, 0, 1, 1], "content": caption}] if caption else []
    return {
        "type": "table",
        "bbox": [0, 0, 1, 1],
        "content": html,
        "captions": captions,
        "footnotes": [],
        **extra,
    }


def html_of(text: str) -> str:
    """An HTML table from the example text of a prompt ("r0 | a | b" lines)."""
    rows = [line.split(" | ")[1:] for line in text.splitlines() if line[:1] == "r" and line[1:2].isdigit()]
    return (
        "<table>"
        + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
        + "</table>"
    )


@pytest.mark.parametrize(("user", "answer"), EXAMPLES)
def test_each_example_is_a_mapping_of_its_table(user: str, answer: dict[str, Any]) -> None:
    table_id = answer["table"]
    blocks = [table_block("<table><tr><td>x</td></tr></table>") for _ in range(int(table_id[1:]) - 1)]
    blocks.append(table_block(html_of(user)))
    doc = build_document({"pages": [{"page_idx": "0", "blocks": blocks}]}, "x")
    table = doc.table(table_id)
    mapping, error = read_mapping(answer, table)
    assert error == "" and mapping is not None
    x = expand(mapping, table)
    assert not x.failed
    if answer.get("records", True):
        assert x.records


def article() -> Any:
    return build_document(
        {
            "pages": [
                {
                    "page_idx": "0",
                    "blocks": [
                        {
                            "type": "doc_title",
                            "bbox": [0, 0, 1, 1],
                            "content": "Bats of Somewhere",
                            "level": 1,
                        },
                        {"type": "paragraph_title", "bbox": [0, 0, 1, 1], "content": "Results", "level": 2},
                        {
                            "type": "text",
                            "bbox": [0, 0, 1, 1],
                            "content": "Forearm length (FA) was measured.",
                        },
                        table_block(
                            "<table><tr><td>Species</td><td>FA</td></tr>"
                            "<tr><td>Myotis ater</td><td>40.1</td></tr></table>",
                            "Table 1. Forearm.",
                        ),
                    ],
                },
                {
                    "page_idx": "1",
                    "blocks": [
                        table_block(
                            "<table><tr><td>Species</td><td>FA</td></tr>"
                            "<tr><td>Myotis nigra</td><td>41.5</td></tr><tr><td>Myotis alba</td><td>39.9</td></tr></table>",
                            continues_prev=True,
                        )
                    ],
                },
            ]
        },
        "x",
    )


def test_table_message() -> None:
    doc = article()
    text = table_message(doc, doc.tables[0])
    assert text.startswith(
        "Article: Bats of Somewhere\nTable T1 (page 1), section: Results\nCaption: Table 1. Forearm."
    )
    assert "Definitions: Forearm length (FA) was measured." in text
    assert text.endswith("r0 | Species | FA\nr1 | Myotis ater | 40.1")
    messages = mapping_messages(doc, doc.tables[0])
    assert [m["role"] for m in messages] == ["system"] + ["user", "assistant"] * len(EXAMPLES) + ["user"]
    assert json.loads(messages[2]["content"]) == EXAMPLES[0][1]


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ('{"table": "T1", "records": false}', True),
        ('```json\n{"records": false}\n```', True),
        ('The mapping is {"traits_in": "rows"} and more text {', True),
        ("no json here", False),
        ('{"table": "T1", "traits_in": ', False),
        ("[1, 2]", False),
    ],
)
def test_parse_output(text: str, ok: bool) -> None:
    data, error = parse_output(text, "T1")
    assert (data is not None) == ok and (error == "") == ok
    if data is not None:
        assert data["table"] == "T1"


MAPPING = {
    "table": "T1",
    "traits_in": "columns",
    "groups": [{"lines": [1, 1], "from": {"taxon": 0}}],
    "traits": [{"index": 1, "trait": "forearm length (FA)", "unit": "mm"}],
}


def test_continued_mapping() -> None:
    doc = article()
    first, second = doc.tables
    mapping = mapping_from_json(MAPPING)
    cont = continued_mapping(mapping, first, second)
    assert cont is not None and [g.index for g in cont.groups] == [1, 2]  # The header row is not a group
    taxa = [r.record["verbatimScientificName"] for r in expand(cont, second).records]
    assert taxa == ["Myotis nigra", "Myotis alba"]
    literal = mapping_from_json({**MAPPING, "groups": [{"index": 1, "taxon": "Myotis ater"}]})
    assert continued_mapping(literal, first, second) is None  # The taxon of the new rows is not known


@dataclass
class FakeGeneration:
    text: str
    seconds: float = 0.1
    new_tokens: int = 20


def test_map_article_with_a_continued_table() -> None:
    calls: list[list[dict[str, str]]] = []

    def generate(messages: list[dict[str, str]], max_new_tokens: int) -> FakeGeneration:
        calls.append(messages)
        return FakeGeneration(json.dumps(MAPPING))

    results = map_article(article(), generate)
    assert len(calls) == 1  # The continued table gets the mapping of the first table
    assert [(r.table, r.from_table, r.error) for r in results] == [("T1", "", ""), ("T2", "T1", "")]
    records = [rec["record"] for r in results for rec in r.records]
    assert [r["verbatimScientificName"] for r in records] == ["Myotis ater", "Myotis nigra", "Myotis alba"]
    assert all(r["taxonRank"] == "Species" for r in records)
    assert results[0].records[0]["cells"] == ((1, 1),)


def test_map_article_with_a_bad_output() -> None:
    results = map_article(article(), lambda messages, n: FakeGeneration('{"traits_in": "diagonal"}'))
    assert results[0].error.startswith("traits_in") and results[0].records == []
    assert results[1].from_table == "" and results[1].error  # No mapping to continue: the model maps it


def test_normalize_model_json() -> None:
    from bioparser_ft.maptask import normalize_model_json

    data = {
        "table": "T1",
        "fields": [{"unit": "mm", "sex": "N/A"}, {"unit": "cm", "stat": "SD"}],
        "groups": {"index": "c1", "taxon": "Myotis ater", "n": None},
        "traits": [{"index": "r2", "trait": "FA", "unit": "null"}, "bad"],
    }
    assert normalize_model_json(data) == {
        "table": "T1",
        "fields": {"unit": "mm", "stat": "SD"},
        "groups": [{"index": 1, "taxon": "Myotis ater"}],
        "traits": [{"index": 2, "trait": "FA"}],
    }


def test_a_long_chain_without_a_mapping_stops() -> None:
    from bioparser_ft.maptask import MAX_CHAIN_CALLS

    pages = [
        {
            "page_idx": "0",
            "blocks": [
                table_block(
                    "<table><tr><td>Species</td><td>FA</td></tr><tr><td>Myotis ater</td><td>40.1</td></tr></table>"
                )
            ],
        }
    ]
    for i in range(1, 9):
        pages.append(
            {
                "page_idx": str(i),
                "blocks": [
                    table_block(
                        f"<table><tr><td>Myotis x{i}</td><td>4{i}.0</td></tr></table>", continues_prev=True
                    )
                ],
            }
        )
    doc = build_document({"pages": pages}, "x")
    calls: list[int] = []

    def generate(messages: list[dict[str, str]], max_new_tokens: int) -> FakeGeneration:
        calls.append(1)
        return FakeGeneration("not json")

    results = map_article(doc, generate, retry=False)
    assert len(results) == 9 and len(calls) == 1 + MAX_CHAIN_CALLS
    assert results[-1].error.startswith("no mapping to continue")
    calls.clear()
    map_article(doc, generate)  # Each table of the chain that the model maps can get a second call
    assert len(calls) == 2 * (1 + MAX_CHAIN_CALLS)


def test_accepted_name() -> None:
    text = "We caught Myotis ater and Neacomys pictus. Chlorocebus aethiops and Chlorocebus pygerythrus live here."
    assert accepted_name("M. ater", text) == "Myotis ater"
    assert accepted_name("N. cf. pictus", text) == "Neacomys cf. pictus"  # Open nomenclature stays
    assert accepted_name("Ch. p. hilgerti", text) == "Chlorocebus pygerythrus hilgerti"
    assert accepted_name("Myotis nigricans sp. nov.", text) == "Myotis nigricans"
    assert accepted_name("X. ater", text) == ""  # No full form in the text
    assert accepted_name("M. ater", text + " Mormopterus ater is a name too.") == ""  # Equal tie stays empty
    # Regression (article 027): hint or >=3x dominance disambiguates an historical synonymy mention
    assert (
        accepted_name("M. ater", text + " Mormopterus ater is a name too.", hint="Myotis ater")
        == "Myotis ater"
    )
    synonym_text = " ".join(["Trachops cirrhosus"] * 10) + " (syn. Trachyops cirrhosus)."
    assert accepted_name("T. cirrhosus cirrhosus", synonym_text) == "Trachops cirrhosus cirrhosus"
    assert (
        accepted_name(
            "T. cirrhosus cirrhosus", "Trachops cirrhosus and Trachyops cirrhosus.", hint="Trachops cirrhosus"
        )
        == "Trachops cirrhosus cirrhosus"
    )


def test_defined_trait_name() -> None:
    text = (
        "External measurements (including W: weight; HB, head and body length; FA – forearm length). "
        "We measured the greatest length of skull (GLS) and the hindfoot length excluding the claw (HF)."
    )
    assert defined_trait_name("W", text) == "weight"
    assert defined_trait_name("HB", text) == "head and body length"
    assert defined_trait_name("FA", text) == "forearm length"
    assert defined_trait_name("GLS", text) == "greatest length of skull"
    assert defined_trait_name("HF", text) == "hindfoot length excluding the claw"
    assert defined_trait_name("Body weight", text) == "Body weight"  # A full name
    assert defined_trait_name("CBL", text) == ""  # Not defined
    # Multi-word full measurement phrases must not be rewritten by prose parentheticals
    prose = "Two-dimensional (area) or three-dimensional (body mass) parameters; Body mass (average)."
    assert defined_trait_name("body mass", prose) == "body mass"
    assert defined_trait_name("Body mass", prose) == "Body mass"


def test_verbatim_records_get_the_label_and_the_derived_fields() -> None:
    html = (
        "<table><tr><td></td><td>M. ater</td></tr><tr><td>FA (mm)</td><td>40.1</td></tr>"
        "<tr><td>CM<sup>3</sup>L</td><td>6.2</td></tr></table>"
    )
    table = build_document({"pages": [{"page_idx": "0", "blocks": [table_block(html)]}]}, "x").tables[0]
    mapping = mapping_from_json(
        {"table": "T1", "groups": [{"index": 1, "taxon": "M. ater"}], "traits": [{"index": 1}, {"index": 2}]}
    )
    items = result_records(mapping, table)
    assert [i["record"]["verbatimTraitName"] for i in items] == ["FA", "CM³L"]  # The labels, without the unit
    derive_fields(items, "Myotis ater was caught. FA = forearm length.")
    fa, cm = (i["record"] for i in items)
    assert (fa["scientificName"], fa["taxonRank"], fa["traitName"]) == (
        "Myotis ater",
        "Species",
        "forearm length",
    )
    assert "traitName" not in cm  # The article does not define it
    assert "verbatimTraitName" not in expand(mapping, table).records[0].record  # The client form: no label


def rows_article(second_page: str) -> Any:
    """A table with the traits in its rows, on two pages."""
    first = (
        "<table><tr><td></td><td>M. ater</td><td>M. nigra</td></tr>"
        "<tr><td>FA (mm)</td><td>40.1</td><td>41.5</td></tr><tr><td>GLS (mm)</td><td>15.2</td><td>15.9</td></tr></table>"
    )
    pages = [
        {"page_idx": "0", "blocks": [table_block(first, "Table 1. Measurements.")]},
        {"page_idx": "1", "blocks": [table_block(second_page, continues_prev=True)]},
    ]
    return build_document({"pages": pages}, "x")


ROWS_MAPPING: dict[str, Any] = {
    "table": "T1",
    "traits_in": "rows",
    "fields": {"unit": "mm"},
    "groups": [{"lines": [1, 2], "from": {"taxon": 0}}],
    "traits": [{"index": 1}, {"index": 2}],
}


def test_continued_mapping_with_the_traits_in_rows() -> None:
    doc = rows_article(
        "<table><tr><td>CBL (mm)</td><td>14.0</td><td>15.1</td></tr><tr><td>ZB (mm)</td><td>9.0</td><td>9.5</td></tr></table>"
    )
    first, second = doc.tables
    cont = continued_mapping(mapping_from_json(ROWS_MAPPING), first, second)
    assert cont is not None and [t.cells[0][0] for t in cont.traits] == [0, 1]
    records = [r.record for r in expand(cont, second, verbatim=True).records]
    assert sorted(
        (r["verbatimTraitName"], r["verbatimScientificName"], r["verbatimTraitValue"]) for r in records
    ) == [
        ("CBL", "M. ater", "14.0"),
        ("CBL", "M. nigra", "15.1"),
        ("ZB", "M. ater", "9.0"),
        ("ZB", "M. nigra", "9.5"),
    ]
    assert all(r["verbatimTraitUnit"] == "mm" for r in records)
    two_rows = {**ROWS_MAPPING, "traits": [{"cells": [[1, "{mean}"], [2, "{sd}"]]}]}  # One trait in two rows
    assert continued_mapping(mapping_from_json(two_rows), first, second) is None
    other = rows_article("<table><tr><td>CBL</td><td>14.0</td></tr></table>").tables  # Other columns
    assert continued_mapping(mapping_from_json(ROWS_MAPPING), other[0], other[1]) is None


def test_normalize_a_trait_with_an_offset() -> None:
    from bioparser_ft.maptask import normalize_model_json

    data = normalize_model_json({"traits": [{"index": 2, "template": "{min}", "offset": 1, "trait": "M1"}]})
    assert data["traits"] == [{"trait": "M1", "cells": [[2, "{min}", 1]]}]


def test_map_article_makes_one_more_call_with_the_error() -> None:
    bad = json.dumps({**MAPPING, "groups": [{"index": 9, "from": {"taxon": 0}}]})  # Line 9 is not in T1
    outputs = [bad, json.dumps(MAPPING)]
    calls: list[list[dict[str, str]]] = []

    def generate(messages: list[dict[str, str]], max_new_tokens: int) -> FakeGeneration:
        calls.append(messages)
        return FakeGeneration(outputs[min(len(calls) - 1, 1)])

    results = map_article(article(), generate)
    assert len(calls) == 2 and results[0].error == "" and "group line 9" in results[0].first_error
    assert calls[1][-2] == {"role": "assistant", "content": bad} and "group line 9" in calls[1][-1]["content"]
    assert results[1].from_table == "T1"  # The continued table gets the corrected mapping
    calls.clear()
    no_retry = map_article(article(), generate, retry=False)
    assert len(calls) == 2 and no_retry[0].error and no_retry[0].first_error == ""  # T1 and T2: one call each
    cut = map_article(article(), lambda messages, n: FakeGeneration(bad, new_tokens=n))
    assert cut[0].first_error == ""  # The token limit cut the output: no second call


def test_the_examples_of_the_prompt_agree_with_their_tables() -> None:
    from bioparser_ft.maptask import read_mapping

    records = {}
    for text, answer in EXAMPLES:
        doc = build_document({"pages": [{"page_idx": "0", "blocks": [table_block(html_of(text))]}]}, "x")
        mapping, error = read_mapping({**answer, "table": "T1"}, doc.tables[0])
        assert mapping is not None and error == "", (answer["table"], error)
        records[answer["table"]] = [r["record"] for r in result_records(mapping, doc.tables[0])]
    first = records["T2"][0]
    assert (first["verbatimScientificName"], first["verbatimTraitName"], first["individualCount"]) == (
        "M. ater",
        "FA",
        "12",
    )
    assert {(r["verbatimTraitName"], r["sex"]) for r in records["T1"]} == {
        ("Body mass", "female"),
        ("Body mass", "male"),
    }
    pooled = [r for r in records["T4"] if r.get("warnings")]
    assert [(r["verbatimTraitName"], r["sex"], r["individualCount"]) for r in pooled] == [
        ("FA", "male", "2"),
        ("GLS", "male", "2"),
    ]
    assert records["T3"] == []
