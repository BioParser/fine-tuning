"""The warnings of the records (validate.py)."""

from __future__ import annotations

from typing import Any

from bioparser_ft.validate import add_warnings, normalized_text, record_warnings

ARTICLE = normalized_text("Myotis ater from Kumbira. FA and CM^3L of males; GLS 15.2.")


def item(text: str = "40.1 (38.0-42.3) 12", **record: str) -> dict[str, Any]:
    base = {
        "verbatimScientificName": "Myotis ater",
        "taxonRank": "Species",
        "verbatimTraitName": "FA",
        "verbatimTraitValue": "40.1",
        "measurementValue_min": "38.0",
        "measurementValue_max": "42.3",
        "individualCount": "12",
    }
    base.update(record)
    return {"record": {k: v for k, v in base.items() if v}, "text": text}


def test_a_good_record_has_no_warning() -> None:
    assert record_warnings(item(sex="Males", lifeStage="adults", verbatimLocality="Kumbira"), ARTICLE) == []
    assert record_warnings(item(verbatimTraitName="CM³L"), ARTICLE) == []  # "CM^3L" in the article


def test_vocabulary_and_rank() -> None:
    assert record_warnings(item(sex="both sexes"), ARTICLE) == [
        "sex 'both sexes' is not in the ETS vocabulary"
    ]
    assert record_warnings(item(lifeStage="age class 3"), ARTICLE) == [
        "lifeStage 'age class 3' is not in the ETS vocabulary"
    ]
    assert record_warnings(item(taxonRank=""), ARTICLE) == ["the name gives no taxonRank"]


def test_numbers_that_do_not_agree() -> None:
    swapped = item("42.3 38.0 40.1", measurementValue_min="42.3", measurementValue_max="38.0")
    assert "the minimum is larger than the maximum" in record_warnings(swapped, ARTICLE)
    outside = item("50.1 (38.0-42.3)", verbatimTraitValue="50.1")
    assert record_warnings(outside, ARTICLE) == ["the value is outside its range"]
    for n in ("0", "2.5", "12a", "12¹"):
        assert record_warnings(item(individualCount=n), ARTICLE) == [
            f"individualCount {n!r} is not a whole number of 1 or more"
        ]
    negative = item("40.1 -1.2", measurementValue_min="", measurementValue_max="", dispersion="-1.2")
    assert record_warnings(negative, ARTICLE) == ["the dispersion is negative"]


def test_evidence_and_the_article() -> None:
    assert record_warnings(item("41.0 (38.0-42.3)"), ARTICLE) == [
        "verbatimTraitValue '40.1' is not in its evidence"
    ]
    pooled = item("38.0 | 42.3", warnings="calculated from 2 specimen values", dispersion="3.0")
    assert record_warnings(pooled, ARTICLE) == []  # A calculated mean and SD are not in the cells
    assert record_warnings(item(verbatimLocality="Luanda"), ARTICLE) == [
        "verbatimLocality 'Luanda' is not in the article"
    ]


def test_add_warnings_keeps_the_warning_of_the_record() -> None:
    items = [item(sex="H", warnings="calculated from 2 specimen values")]
    add_warnings(items, "Myotis ater, FA, Kumbira")
    add_warnings(items, "Myotis ater, FA, Kumbira")  # A second time adds nothing
    assert items[0]["record"]["warnings"] == (
        "calculated from 2 specimen values | sex 'H' is not in the ETS vocabulary"
    )
