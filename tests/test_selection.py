from __future__ import annotations

import pytest

from bioparser_ft.rowformat import parse_model_text, to_model_text
from bioparser_ft.schema import NO_RECORDS
from bioparser_ft.selection import agreement, mbr_index, select_text


def rec(taxon: str, trait: str, value: str) -> dict[str, str]:
    return {
        "verbatimScientificName": taxon,
        "verbatimTraitName": trait,
        "verbatimTraitUnit": "mm",
        "verbatimTraitValue": value,
    }


A = [rec("Myotis alpha", "FA", "40.1"), rec("Myotis alpha", "HB", "50.2")]
B = [rec("Myotis alpha", "FA", "40.1"), rec("Myotis alpha", "HB", "51.0")]  # one value is other
C = [rec("Myotis beta", "FA", "40.1"), rec("Myotis beta", "HB", "50.2")]  # other taxon


def test_agreement() -> None:
    assert agreement(A, A) == 1.0
    assert agreement(A, C) == 0.0
    assert agreement([], []) == 1.0
    assert agreement(A, []) == 0.0
    assert agreement(A, B) == agreement(B, A)
    assert 0.0 < agreement(A, B) < 1.0


def test_mbr_index_selects_the_consensus() -> None:
    # Two outputs agree (A), one has the other taxon: MBR selects an A, the first of the two.
    assert mbr_index([C, A, A]) == 1
    # A tie goes to the first output.
    assert mbr_index([A, A]) == 0
    assert mbr_index([A]) == 0
    with pytest.raises(ValueError):
        mbr_index([])


def test_mbr_index_does_not_select_a_cut_output() -> None:
    assert mbr_index([A, A, B], complete=[False, True, True]) == 1
    # All the outputs are cut: the selection is as without the flags.
    assert mbr_index([C, A, A], complete=[False, False, False]) == 1
    with pytest.raises(ValueError):
        mbr_index([A, B], complete=[True])


def test_select_text() -> None:
    texts = [to_model_text(x) for x in (C, A, A)]
    assert select_text(texts, [True] * 3, "mbr") == texts[1]
    voted = parse_model_text(select_text(texts, [True] * 3, "vote", min_votes=2)).records
    assert [r["verbatimTraitValue"] for r in voted] == ["40.1", "50.2"]
    assert {r["verbatimScientificName"] for r in voted} == {"Myotis alpha"}
    assert select_text([to_model_text(A), to_model_text(C)], [True, True], "vote", min_votes=2) == NO_RECORDS
    with pytest.raises(ValueError):
        select_text(texts, [True] * 3, "best")


def test_vote_context_takes_the_field_of_most_outputs() -> None:
    from bioparser_ft.selection import vote_context

    def r(sex: str) -> dict[str, str]:
        return {**rec("Myotis alpha", "FA", "40.1"), "sex": sex}

    kept = [r("Male")]
    outputs = [[r("Male")], [r("Female")], [r("Female")]]
    assert vote_context(kept, outputs)[0]["sex"] == "Female"
    # A tie keeps the value of the record; other taxa do not count
    assert vote_context(kept, [[r("Male")], [r("Female")]])[0]["sex"] == "Male"
    other = [{**rec("Myotis beta", "FA", "40.1"), "sex": "Female"}]
    assert vote_context(kept, [[r("Male")], other, other])[0]["sex"] == "Male"
    # An empty field counts as a value
    plain = rec("Myotis alpha", "FA", "40.1")
    assert "sex" not in vote_context(kept, [[r("Male")], [plain], [plain]])[0]
