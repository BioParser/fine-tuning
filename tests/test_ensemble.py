"""The vote over the records of more runs (ensemble.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bioparser_ft.ensemble import main, vote_values


def rec(taxon: str, value: str, **more: str) -> dict[str, str]:
    return {"verbatimScientificName": taxon, "verbatimTraitName": "FA", "verbatimTraitValue": value, **more}


def test_a_value_stays_only_with_enough_votes() -> None:
    a = [rec("M. ater", "40.1", individualCount="12"), rec("M. nigra", "41.5")]
    b = [rec("M. ater", "40.1"), rec("M. nigra", "44.0")]
    c = [rec("M. nigra", "41.5")]
    out = vote_values([a, b, c], min_votes=2)
    # 40.1 (a, b) and 41.5 (a, c) stay; n 12 (only a) and 44.0 (only b) do not
    assert out == [rec("M. ater", "40.1"), rec("M. nigra", "41.5")]
    assert vote_values([a, b, c], min_votes=1)[0] == a[0]  # One vote: all the values of the first run
    assert vote_values([a, b], min_votes=2) == [rec("M. ater", "40.1")]


def test_the_votes_count_the_copies_and_the_accepted_name() -> None:
    a = [rec("M. ater", "40.1", scientificName="Myotis ater")] * 2
    b = [rec("M. ater", "40.1", scientificName="Myotis ater")]
    c = [rec("Myotis ater", "40.1"), rec("Myotis ater", "40.1")]
    # Two copies in a and c, one in b: the second largest count is 2. "M. ater" with the accepted name
    # "Myotis ater" is the same taxon as "Myotis ater" (evaluate._taxon)
    assert len(vote_values([a, b, c], min_votes=2)) == 2
    assert len(vote_values([a, b, c], min_votes=3)) == 1


def test_a_value_of_a_later_run_stays_when_the_first_run_has_none() -> None:
    a: list[dict[str, str]] = []
    b = [rec("M. ater", "40.1", verbatimTraitUnit="mm")]
    c = [rec("M. ater", "40.1")]
    assert vote_values([a, b, c], min_votes=2) == [b[0]]
    with pytest.raises(ValueError, match="min_votes"):
        vote_values([a, b], min_votes=3)


def test_the_command_writes_the_vote_of_the_runs(tmp_path: Path) -> None:
    lines = [
        {"run": "s1", "fold": 0, "article": "x1", "records": [rec("M. ater", "40.1"), rec("M. ater", "9.9")]},
        {"run": "s2", "fold": 0, "article": "x1", "records": [rec("M. ater", "40.1")]},
    ]
    predictions = tmp_path / "p.jsonl"
    predictions.write_text("".join(json.dumps(x) + "\n" for x in lines))
    out = tmp_path / "vote.jsonl"
    main(["--predictions", str(predictions), "--runs", "s1", "s2", "--name", "vote", "--out", str(out)])
    [item] = [json.loads(line) for line in out.read_text().splitlines()]
    assert (item["run"], item["fold"], item["article"]) == ("vote", 0, "x1")
    assert item["records"] == [rec("M. ater", "40.1")]
