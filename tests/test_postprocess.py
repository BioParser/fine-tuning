from __future__ import annotations

import json

import pytest

from bioparser_ft.postprocess import (
    delivered_tsv_records,
    ets_dataset,
    ets_record,
    expand_abbreviated_genera,
    infer_taxon_rank,
    records_from_json,
    to_ets_records,
)
from bioparser_ft.rowformat import to_model_text
from bioparser_ft.schema import ETS_COLUMNS, ETS_RECORD_COLUMNS
from bioparser_ft.tsv import to_ets_tsv


@pytest.mark.parametrize(
    ("name", "rank"),
    [
        ("Canis", "Genus"),
        ("Canis lupus", "Species"),
        ("Canis lupus familiaris", "Subspecies"),
        ("Myotis cf. ater", "Species"),
        ("Rhinolophus sp. nov.", "Species"),
        ("Calomyscus darvishi sp. nov.", "Species"),
        ("Pudella carlae n. sp.", "Species"),
        ("Soriculus sp. 3", "Species"),
        ("Oligoryzomys sp1", "Species"),
        ("Berylmys sp.", "Genus"),
        ("Genetta sp", "Genus"),
        ("Pipistrellus kuhlii Cretzschmar, 1830", "Species"),
        ("Panthera leo (Linnaeus, 1758)", "Species"),
        ("Mus (Coelomys) mayori", "Species"),
        ("Vespertilionidae", "Family"),
        ("Murinae", "Subfamily"),
        ("Muroidea", "Superfamily"),
        ("Blarina", "Genus"),  # -ina genus, not a subtribe
        ("", ""),
    ],
)
def test_infer_taxon_rank(name: str, rank: str) -> None:
    assert infer_taxon_rank(name) == rank


CITATION = "Smith, A., 2020. A title. Journal, 1(2), pp.3-4."


def _pipeline_record(**kw: str) -> dict[str, str]:
    """A record of the table pipeline: the column names of the delivered files and three new columns."""
    record = {
        "references": CITATION,
        "verbatimScientificName": "M. ater",
        "scientificName": "Myotis ater",
        "taxonRank": "Species",
        "verbatimTraitName": "FA",
        "traitName": "forearm length",
        "verbatimTraitUnit": "mm",
        "verbatimTraitValue": "40.1",
        "sex": "males",
        "associatedReferences": "Original study",
        "warnings": "sex: males is not in the ETS vocabulary",
    }
    record.update(kw)
    return record


def test_ets_record_uses_the_ets_terms() -> None:
    rec = ets_record(_pipeline_record())
    assert tuple(rec) == ETS_RECORD_COLUMNS
    assert rec["references"] == ""  # The measurements of the study cite no source
    assert rec["taxonRank"] == "species" and rec["sex"] == "males"
    assert (rec["verbatimScientificName"], rec["scientificName"]) == ("M. ater", "Myotis ater")
    assert (
        ets_record(_pipeline_record(associatedReferences="Lim et al. 2003"))["references"]
        == "Lim et al. 2003"
    )


def test_ets_dataset_has_the_citation_once_and_the_evidence_of_each_record() -> None:
    items = [
        {"record": _pipeline_record(), "table": "T2", "page": 4, "cells": ((1, 2),), "text": "40.1"},
        {"record": _pipeline_record(verbatimTraitValue="12.5"), "page": 5, "text": "FA was 12.5 mm"},
    ]
    data = ets_dataset(items)
    assert (data["bibliographicCitation"], data["author"]) == (CITATION, "BioParser")
    assert [r["evidence"] for r in data["records"]] == [
        {"page": 4, "table": "T2", "text": "40.1", "cells": [[1, 2]]},
        {"page": 5, "text": "FA was 12.5 mm"},
    ]
    assert all("author" not in r and "bibliographicCitation" not in r for r in data["records"])
    assert json.loads(json.dumps(data)) == data
    assert ets_dataset(items, citation="Other, 2021.")["bibliographicCitation"] == "Other, 2021."


def test_delivered_tsv_records_keep_the_20_columns() -> None:
    rows = delivered_tsv_records([_pipeline_record()], citation="X, 2021. T. J, 1, pp.1-2.")
    assert tuple(rows[0]) == ETS_COLUMNS
    assert (rows[0]["references"], rows[0]["author"]) == ("X, 2021. T. J, 1, pp.1-2.", "BioParser")
    assert (rows[0]["associatedReferences"], rows[0]["taxonRank"]) == ("Original study", "species")
    assert delivered_tsv_records([_pipeline_record()])[0]["references"] == CITATION
    assert to_ets_tsv(rows).splitlines()[0] == "\t".join(ETS_COLUMNS)


def test_expand_abbreviated_genera() -> None:
    recs = [{"verbatimScientificName": n} for n in ("Myotis ater", "M. ater", "Murina sp.", "R. ferrum")]
    # "M." is ambiguous (Myotis, Murina) -> untouched; "R." has no spelled-out genus
    assert expand_abbreviated_genera(recs) == 0
    recs = [{"verbatimScientificName": n} for n in ("Homo sapiens", "H. neanderthalensis")]
    assert expand_abbreviated_genera(recs) == 1
    assert recs[1]["verbatimScientificName"] == "Homo neanderthalensis"


def _model_output(*rows: dict[str, str]) -> str:
    return to_model_text(rows)


def test_to_ets_records_fills_deterministic_columns() -> None:
    text = _model_output(
        {
            "references": "Cit.",
            "verbatimScientificName": "Homo sapiens",
            "taxonRank": "species",
            "sex": "males",
        },
        {"verbatimScientificName": "H. erectus", "verbatimTraitValue": "1.2"},
    )
    res = to_ets_records(text)
    assert [list(r) for r in res.records] == [list(ETS_COLUMNS)] * 2  # full layout, ordered
    a, b = res.records
    assert a["author"] == b["author"] == "BioParser"
    assert b["references"] == "Cit."  # forward-filled
    assert a["taxonRank"] == "Species" and a["sex"] == "Male"  # canonicalised
    assert (
        b["verbatimScientificName"] == "Homo erectus" and b["taxonRank"] == "Species"
    )  # expanded + inferred
    assert res.complete

    override = to_ets_records(text, references="Verified citation.")
    assert {r["references"] for r in override.records} == {"Verified citation."}


def test_to_ets_records_bad_output_never_raises() -> None:
    res = to_ets_records("I could not find any traits.", complete=False)
    assert isinstance(res.records, list)
    assert res.warnings and not res.complete


def test_json_round_trip() -> None:
    res = to_ets_records(_model_output({"references": "C.", "verbatimScientificName": "Mus spretus"}))
    payload = json.loads(res.to_json())
    assert payload["complete"] is True and payload["records"][0]["author"] == "BioParser"
    assert records_from_json(res.to_json()) == res.records


def test_the_study_itself_has_no_references_in_the_ets_form() -> None:
    from bioparser_ft.postprocess import ets_record, is_own_study

    for own in ("Original study", "This study", '"Original study"', " this study. ", "(Present study)"):
        assert is_own_study(own), own
        assert ets_record({"associatedReferences": own})["references"] == "", own
    assert ets_record({"associatedReferences": "Smith 1990"})["references"] == "Smith 1990"
    both = ets_record({"associatedReferences": "Smith 1990 | This study"})
    assert both["references"] == "Smith 1990"  # In a list, only the other sources stay
    assert not is_own_study("Smith 1990 (this study area)")
