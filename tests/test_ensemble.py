"""The vote over the records of more runs (ensemble.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bioparser_ft.ensemble import drop_repeated_items, main, pool_specimen_items, vote_values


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
    [item] = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert (item["run"], item["fold"], item["article"]) == ("vote", 0, "x1")
    assert item["records"] == [rec("M. ater", "40.1")]


TABLE_HTML = (
    "<table><tr><td>Species</td><td>FA (mm)</td></tr>"
    "<tr><td>Myotis ater</td><td>40.1</td></tr><tr><td>Myotis nigra</td><td>41.5</td></tr></table>"
)


def parsed_article(tmp_path: Path) -> Path:
    """A parsed article: a MinerU zip with the markdown and the structured content of one table."""
    import zipfile

    block = {"type": "table", "bbox": [0, 0, 1, 1], "content": TABLE_HTML, "captions": [], "footnotes": []}
    path = tmp_path / "x1.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("markdown.md", "# Bats\n\n" + TABLE_HTML + "\n")
        zf.writestr("structured_content.json", json.dumps({"pages": [{"page_idx": "0", "blocks": [block]}]}))
    return path


def fa(taxon: str, value: str) -> dict[str, str]:
    return {"verbatimScientificName": taxon, "verbatimTraitName": "FA", "verbatimTraitValue": value}


def test_article_items_and_ets_dataset_give_the_ets_form_with_evidence(tmp_path: Path) -> None:
    from bioparser_ft.document import load_document
    from bioparser_ft.ensemble import article_items
    from bioparser_ft.postprocess import ets_dataset

    doc = load_document(parsed_article(tmp_path), key="x1")
    a = [fa("Myotis ater", "40.1"), fa("Myotis nigra", "41.5"), fa("Myotis alba", "77.7")]
    b = [fa("Myotis ater", "40.1"), fa("Myotis alba", "77.7")]
    out = ets_dataset(article_items(doc, [a, b], min_votes=2), citation="Doe, J., 2020. Bats.")
    assert out["bibliographicCitation"] == "Doe, J., 2020. Bats." and out["author"] == "BioParser"
    # 41.5 has one vote; 77.7 has two votes, but no place in the article
    [record] = out["records"]
    assert (record["verbatimScientificName"], record["verbatimTraitValue"]) == ("Myotis ater", "40.1")
    assert record["evidence"]["table"] == "T1" and record["evidence"]["cells"] == [[1, 1]]
    assert record["taxonRank"] == "species"


def test_the_extract_command_votes_over_the_adapters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from bioparser_ft import infer
    from bioparser_ft.rowformat import to_model_text

    outputs = {
        "m1": [fa("Myotis ater", "40.1"), fa("Myotis nigra", "41.5")],
        "m2": [fa("Myotis ater", "40.1")],
    }
    monkeypatch.setattr(infer, "load_for_inference", lambda path, **kw: (path, None))
    monkeypatch.setattr(infer, "prompt_settings", lambda path: {})

    def generate(model: str, processor: object, markdown: str, **kw: object) -> list[infer.Generation]:
        assert "Myotis ater" in markdown
        return [infer.Generation(to_model_text(outputs[model]), True, 10, 5, 0.1)]

    monkeypatch.setattr(infer, "generate_article", generate)
    out, predictions = tmp_path / "out", tmp_path / "predictions.jsonl"
    args = ["--articles", str(parsed_article(tmp_path)), "--models", "m1", "m2"]
    infer.extract_main([*args, "--out-dir", str(out), "--predictions", str(predictions)])
    records = json.loads((out / "x1.json").read_text(encoding="utf-8"))["records"]
    assert [(r["verbatimScientificName"], r["verbatimTraitValue"]) for r in records] == [
        ("Myotis ater", "40.1")
    ]
    [line] = [json.loads(x) for x in predictions.read_text(encoding="utf-8").splitlines()]
    assert (line["run"], line["article"], len(line["records"])) == ("extract", "x1", 1)

    # With a cache, a second run uses the outputs again and does not load the adapters
    cache = tmp_path / "cache"
    infer.extract_main([*args, "--out-dir", str(out), "--cache-dir", str(cache)])
    monkeypatch.setattr(infer, "load_for_inference", lambda path, **kw: pytest.fail("the adapter loads"))
    infer.extract_main([*args, "--out-dir", str(tmp_path / "again"), "--cache-dir", str(cache)])
    assert (tmp_path / "again" / "x1.json").read_text(encoding="utf-8") == (out / "x1.json").read_text(
        encoding="utf-8"
    )


def test_the_extract_cache_follows_the_article_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import zipfile

    from bioparser_ft import infer
    from bioparser_ft.rowformat import to_model_text

    loads: list[str] = []

    def load(path: str, **kw: object) -> tuple[str, None]:
        loads.append(path)
        return path, None

    def generate(model: str, processor: object, markdown: str, **kw: object) -> list[infer.Generation]:
        return [infer.Generation(to_model_text([fa("Myotis ater", "40.1")]), True, 10, 5, 0.1)]

    monkeypatch.setattr(infer, "load_for_inference", load)
    monkeypatch.setattr(infer, "prompt_settings", lambda path: {})
    monkeypatch.setattr(infer, "generate_article", generate)
    article = parsed_article(tmp_path)
    cache = tmp_path / "cache"
    args = [
        "--articles",
        str(article),
        "--models",
        "m1",
        "--min-votes",
        "1",
        "--out-dir",
        str(tmp_path / "out"),
    ]
    infer.extract_main([*args, "--cache-dir", str(cache)])
    infer.extract_main([*args, "--cache-dir", str(cache)])
    assert loads == ["m1"]  # The second run uses the cached outputs
    with zipfile.ZipFile(article, "w") as zf:  # A new parse of the article: other text
        zf.writestr("markdown.md", "# Bats\n\n" + TABLE_HTML.replace("40.1", "40.2") + "\n")
        zf.writestr("structured_content.json", json.dumps({"pages": []}))
    infer.extract_main([*args, "--cache-dir", str(cache)])
    assert loads == ["m1", "m1"]  # The old outputs are not for this text
    assert len(list(cache.rglob("*.json"))) == 2 and not list(cache.rglob("*.tmp"))


def test_the_command_writes_the_extract_form(tmp_path: Path) -> None:
    zip_path = parsed_article(tmp_path)
    links = tmp_path / "links.jsonl"
    links.write_text(json.dumps({"article": "x1", "path": str(zip_path)}) + "\n")

    def curator(taxon: str, value: str) -> dict[str, str]:  # The form of the delivered labels
        return {
            "verbatimScientificName": taxon,
            "verbatimTraitName": "FA - forearm length",
            "verbatimTraitValue": value,
        }

    lines = [
        {
            "run": "s1",
            "fold": 0,
            "article": "x1",
            "records": [curator("Myotis ater", "40.1"), curator("Myotis alba", "77.7")],
        }
    ]
    predictions = tmp_path / "p.jsonl"
    predictions.write_text("".join(json.dumps(x) + "\n" for x in lines))
    out = tmp_path / "extract.jsonl"
    args = [
        "--predictions",
        str(predictions),
        "--runs",
        "s1",
        "--min-votes",
        "1",
        "--name",
        "x",
        "--out",
        str(out),
    ]
    main([*args, "--extract-form", "--links", str(links)])
    [item] = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    [record] = item["records"]  # 77.7 has no place in the article
    assert (record["verbatimScientificName"], record["verbatimTraitName"], record["scientificName"]) == (
        "Myotis ater",
        "FA",
        "Myotis ater",
    )


def test_the_vote_counts_the_forms_of_one_taxon_together() -> None:
    from bioparser_ft.ensemble import drop_taxon_keys, with_taxon_keys

    text = "Sylvaemus uralensis was common. Table 1: S. uralensis 40.1."
    article_form = [rec("S. uralensis", "40.1")]
    label_form = [rec("Sylvaemus uralensis", "40.1")]
    keyed = with_taxon_keys([article_form, label_form], text)
    assert [r[0]["scientificName"] for r in keyed] == ["Sylvaemus uralensis", "Sylvaemus uralensis"]
    [voted] = drop_taxon_keys(vote_values(keyed, 2))  # Without the keys, no value has two votes
    assert voted == rec("S. uralensis", "40.1")  # The key is gone after the vote
    assert vote_values([article_form, label_form], 2) == []


def _item(
    value: str, n: str = "1", table: str = "T2", cell: tuple[int, int] = (1, 1), **extra: str
) -> dict[str, Any]:
    record = {"verbatimScientificName": "N. macrotis", "verbatimTraitName": "PC", "sex": "female", **extra}
    record.update({"verbatimTraitValue": value, "individualCount": n})
    return {"record": record, "page": 7, "table": table, "cells": [list(cell)], "text": value}


def test_the_specimens_of_a_group_become_one_summary_record() -> None:
    items = [
        _item("3.9", cell=(12, 1)),
        _item("12.5", n="4", cell=(3, 1)),  # A summary of the article: it does not change
        _item("4.0", cell=(12, 2)),
        _item("4.1", cell=(12, 3)),
        _item("4.4", table="T3", cell=(2, 2)),  # Another table: another group
        _item("5.0", cell=(13, 1), sex="male"),  # A group of one specimen stays as it is
    ]
    out = pool_specimen_items(items)
    assert [i["record"]["verbatimTraitValue"] for i in out] == ["4.0", "12.5", "4.4", "5.0"]
    pooled = out[0]["record"]
    assert pooled["individualCount"] == "3" and pooled["dispersion"] == "0.1"
    assert pooled["measurementValue_min"] == "3.9" and pooled["measurementValue_max"] == "4.1"
    assert pooled["statisticalMethod"] == "SD" and pooled["warnings"] == "calculated from 3 specimen values"
    assert list(out[0]["cells"]) == [(12, 1), (12, 2), (12, 3)]  # All the specimen cells as evidence
    assert out[1]["record"]["individualCount"] == "4" and out[3]["record"]["individualCount"] == "1"
    assert items[0]["record"]["verbatimTraitValue"] == "3.9"  # The input does not change


def test_records_with_a_range_or_without_n_1_are_not_specimens() -> None:
    items = [
        _item("3.9", n=""),
        _item("4.0", n=""),  # No n: not a specimen record of the model
        _item("4.1", cell=(1, 2), measurementValue_min="3.9"),
        _item("4.2", cell=(1, 3), measurementValue_min="3.9"),  # A range: a summary, not a specimen
    ]
    assert [i["record"] for i in pool_specimen_items(items)] == [i["record"] for i in items]


def test_a_record_two_times_at_one_place_stays_one_time() -> None:
    record = {"verbatimScientificName": "N. macrotis", "verbatimTraitName": "PC", "verbatimTraitValue": "3.9"}
    items = [
        {"record": dict(record), "table": "T2", "cells": [(12, 1)], "text": "3.9"},
        {"record": dict(record), "table": "T2", "cells": [(12, 1)], "text": "3.9"},  # The same fact again
        {"record": dict(record), "table": "T2", "cells": [(12, 2)], "text": "3.9"},  # Another specimen
    ]
    out = drop_repeated_items(items)
    assert [i["cells"] for i in out] == [[(12, 1)], [(12, 2)]]


def test_two_traits_with_the_same_label_are_not_one_summary() -> None:
    # Review: the specimens of two traits with the label "L" (rows 3 and 7 of one table) became one record
    items = [
        _item("3.9", cell=(3, 1)),
        _item("4.1", cell=(3, 2)),
        _item("9.0", cell=(7, 1)),
        _item("9.4", cell=(7, 2)),
    ]
    out = pool_specimen_items(items)
    assert [i["record"]["verbatimTraitValue"] for i in out] == ["4.0", "9.2"]
    assert all(i["record"]["individualCount"] == "2" for i in out)
    # The traits in the columns: the specimens of one trait are in one column
    columns = [_item("3.9", cell=(2, 4)), _item("4.1", cell=(3, 4)), _item("4.3", cell=(4, 4))]
    (pooled,) = pool_specimen_items(columns)
    assert pooled["record"]["individualCount"] == "3" and pooled["record"]["verbatimTraitValue"] == "4.1"


def test_the_extract_command_refuses_a_path_two_times(tmp_path: Path) -> None:
    from bioparser_ft import infer

    article = str(parsed_article(tmp_path))
    out = str(tmp_path / "out")
    with pytest.raises(SystemExit):  # The vote would count the same adapter two times
        infer.extract_main(["--articles", article, "--models", "m1", "m1", "--out-dir", out])
    with pytest.raises(SystemExit):
        infer.extract_main(["--articles", article, article, "--models", "m1", "--out-dir", out])


def test_the_context_vote_takes_the_field_of_most_members() -> None:
    from bioparser_ft.document import build_document
    from bioparser_ft.ensemble import article_items

    text = "We measured Myotis ater in the cave. The forearm length of Myotis ater was 40.1 mm in Cave X."
    block = {"type": "text", "bbox": [0, 0, 1, 1], "content": text}
    doc = build_document({"pages": [{"page_idx": "0", "blocks": [block]}]}, "x")
    fact = {
        "verbatimScientificName": "Myotis ater",
        "verbatimTraitName": "forearm length",
        "verbatimTraitValue": "40.1",
    }
    runs = [[{**fact, "sex": "Male"}], [{**fact, "sex": "Female"}], [{**fact, "sex": "Female"}]]
    first = article_items(doc, runs, 2)
    voted = article_items(doc, runs, 2, context_vote=True)
    assert [i["record"].get("sex") for i in first] == ["Male"]  # The fields of the first member
    assert [i["record"].get("sex") for i in voted] == ["Female"]  # The field of most members


def test_vote_values_normalizes_sp_nov_and_article_items_uses_taxon_hint() -> None:
    from bioparser_ft.document import build_document
    from bioparser_ft.ensemble import article_items

    # Regression (146#1): "sp. nov." and "sp. nov" must vote together
    a = [rec("Oecomys jamari sp. nov.", "40.1")]
    b = [rec("Oecomys jamari sp. nov", "40.1")]
    assert len(vote_values([a, b], min_votes=2)) == 1
    # Regression (027): model's pre-replacement full genus disambiguates a 1:1 synonym tie
    html = "<table><tr><td>Species</td><td>FA</td></tr><tr><td>T. cirrhosus cirrhosus</td><td>60.5</td></tr></table>"
    doc = build_document(
        {
            "pages": [
                {
                    "page_idx": "0",
                    "blocks": [
                        {
                            "type": "text",
                            "bbox": [0, 0, 1, 1],
                            "content": "Trachops cirrhosus (syn. Trachyops cirrhosus).",
                        },
                        {
                            "type": "table",
                            "bbox": [0, 0, 1, 1],
                            "content": html,
                            "captions": [],
                            "footnotes": [],
                        },
                    ],
                }
            ]
        },
        "x",
    )
    [item] = article_items(doc, [[rec("Trachops cirrhosus", "60.5")]], min_votes=1)
    assert item["record"]["verbatimScientificName"] == "T. cirrhosus cirrhosus"
    assert item["record"]["scientificName"] == "Trachops cirrhosus cirrhosus"
