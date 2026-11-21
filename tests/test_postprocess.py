from __future__ import annotations

import json

import pytest

from bioparser_ft.postprocess import (
    delivered_tsv_records,
    ets_dataset,
    ets_record,
    infer_taxon_rank,
)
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
