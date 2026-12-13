"""The context fields of a record from its evidence (contextfields.py)."""

from __future__ import annotations

from typing import Any

from bioparser_ft.contextfields import article_context_fields, ground_locality_fields
from bioparser_ft.document import Document, build_document


def document(html: str, caption: str = "", footnotes: tuple[str, ...] = ()) -> Document:
    captions = [{"bbox": [0, 0, 1, 1], "content": caption}] if caption else []
    notes = [{"bbox": [0, 0, 1, 1], "content": f} for f in footnotes]
    table = {"type": "table", "bbox": [0, 0, 1, 1], "content": html, "captions": captions, "footnotes": notes}
    return build_document({"pages": [{"page_idx": "0", "blocks": [table]}]}, "x")


def item(value: str, cell: tuple[int, int], **record: str) -> dict[str, Any]:
    base = {"verbatimScientificName": "Myotis ater", "verbatimTraitName": "FA", "verbatimTraitValue": value}
    return {"record": {**base, **record}, "table": "T1", "cells": [cell], "text": value}


SEX_ROW = (
    "<table><tr><td>Sex</td><td>F</td><td>M</td><td>H</td></tr>"
    "<tr><td>FA</td><td>40.1</td><td>41.2</td><td>39.9</td></tr></table>"
)


def test_sex_and_life_stage_from_the_labels_and_the_caption() -> None:
    doc = document(SEX_ROW, caption="Table 1. Measurements (mm) of adults of Myotis ater.")
    items = [
        item("40.1", (1, 1), sex="Male", lifeStage="Juvenile"),  # The labels say F, the caption adults
        item("41.2", (1, 2)),
        item("39.9", (1, 3), sex="Female"),  # "H" is not a code of a sex: no place states the sex
    ]
    article_context_fields(items, doc)
    assert [i["record"].get("sex", "") for i in items] == ["Female", "Male", ""]
    assert [i["record"].get("lifeStage", "") for i in items] == ["Adult", "Adult", "Adult"]


def test_no_place_states_the_field_so_it_is_empty() -> None:
    doc = document(
        "<table><tr><td>Taxon</td><td>FA</td></tr><tr><td>Myotis ater</td><td>40.1</td></tr></table>"
    )
    items = [item("40.1", (1, 1), sex="Male", lifeStage="Adult")]  # Guessed from the delivered labels
    article_context_fields(items, doc)
    assert "sex" not in items[0]["record"] and "lifeStage" not in items[0]["record"]


def test_a_caption_with_both_sexes_and_the_value_of_the_model() -> None:
    doc = document(
        "<table><tr><td>Taxon</td><td>FA</td></tr><tr><td>Myotis ater</td><td>40.1</td></tr></table>",
        caption="Table 2. Males and females of Myotis ater (subadults excluded).",
    )
    keep = [item("40.1", (1, 1), sex="Male")]
    article_context_fields(keep, doc)
    assert keep[0]["record"]["sex"] == "Male"  # One of the sexes of the caption: the model can be right
    mixed = [item("40.1", (1, 1))]
    article_context_fields(mixed, doc)
    assert mixed[0]["record"]["sex"] == "Mixed"  # One value for both sexes
    assert mixed[0]["record"]["lifeStage"] == "Subadult"  # "subadults" is not also "adults"


def test_a_sentence_and_the_statistic() -> None:
    doc = document(SEX_ROW, caption="Table 1. Values are mean ± standard deviation.")
    items = [item("40.1", (1, 1), dispersion="1.2", statisticalMethod="SD")]
    article_context_fields(items, doc)
    assert items[0]["record"]["statisticalMethod"] == "standard deviation"  # The words of the article
    unstated = [item("40.1", (1, 1), dispersion="1.2", statisticalMethod="SE")]
    article_context_fields(unstated, document(SEX_ROW))
    assert unstated[0]["record"]["statisticalMethod"] == "SE"  # No place states it: the methods can
    text: list[dict[str, Any]] = [
        {
            "record": {"verbatimTraitName": "FA", "sex": "Female"},
            "table": "",
            "cells": [],
            "text": "Adult males had FA 40.1 mm.",
        }
    ]
    article_context_fields(text, doc)
    assert text[0]["record"]["sex"] == "Male" and text[0]["record"]["lifeStage"] == "Adult"


def test_ground_locality_fields_prunes_hallucinated_localities() -> None:
    article = "Straße am Wald: specimens were collected in Santa\nCatarina, Brazil and Panama."
    items = [
        item("40.1", (1, 1), verbatimLocality="Santa Catarina, Brazil"),  # flexible whitespace: kept
        item("40.2", (1, 1), verbatimLocality="panama"),  # case-insensitive bounded after ß->ss: kept
        item("40.3", (1, 1), verbatimLocality="an"),  # inside "Panama", not bounded: dropped
        item("40.4", (1, 1), verbatimLocality="Secret External Site"),  # absent: dropped
    ]
    changed = ground_locality_fields(items, article)
    assert changed == 2
    assert [i["record"].get("verbatimLocality", "") for i in items] == [
        "Santa Catarina, Brazil",
        "panama",
        "",
        "",
    ]


def test_article_context_fields_grounds_locality_against_document_text() -> None:
    doc = document(SEX_ROW, caption="Table 1. Specimens from Kumbira Forest, Angola.")
    items = [
        item("40.1", (1, 1), verbatimLocality="Kumbira Forest"),
        item("41.2", (1, 2), verbatimLocality="Not In This Paper"),
    ]
    article_context_fields(items, doc)
    assert items[0]["record"].get("verbatimLocality") == "Kumbira Forest"
    assert "verbatimLocality" not in items[1]["record"]
