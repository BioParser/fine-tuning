"""The abbreviations of an article and their definitions (abbreviations.py)."""

from __future__ import annotations

from bioparser_ft.abbreviations import definitions, is_abbreviation


def test_is_abbreviation() -> None:
    for token in ("CBL", "FA", "E", "M3M3", "Cm3", "FmaxE"):
        assert is_abbreviation(token), token
    for token in ("Table", "Mean", "length", "TooLongAbbreviationX"):
        assert not is_abbreviation(token), token


def test_definitions_of_sentences_and_lists() -> None:
    text = (
        "We measured the condylobasal length (CBL) and the forearm (FA).\n"
        "GLS - greatest length of skull; ZB: zygomatic breadth\n"
        "| CBL | 12.1 |\n"
        "The Table (Table 2) has the values."
    )
    found = definitions(text)
    assert set(found) == {"CBL", "FA", "GLS", "ZB"}  # "Table" is not an abbreviation
    assert found["CBL"] == ["We measured the condylobasal length (CBL) and the forearm (FA)."]
    assert all("|" not in sentence for sentences in found.values() for sentence in sentences)  # No table row
