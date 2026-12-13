"""The added metrics (numbers, value_lenient, grounding, abstention) and the error analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bioparser_ft.analysis import (
    align_rows,
    analyse,
    article_of,
    bootstrap,
    compare_files,
    format_comparison,
    paired_bootstrap,
)
from bioparser_ft.evaluate import (
    CLIENT_METRICS,
    ETS_SCORED_COLUMNS,
    aggregate,
    ets_to_eval_records,
    format_summary,
    lenient_trait_groups,
    load_ets_records,
    score_document,
    trait_keys,
)
from bioparser_ft.postprocess import ets_dataset
from bioparser_ft.rowformat import to_model_text
from bioparser_ft.schema import MODEL_COLUMNS, NO_RECORDS


def _rec(**kw: str) -> dict[str, str]:
    return {c: kw.get(c, "") for c in MODEL_COLUMNS}


GOLD = [
    _rec(
        verbatimScientificName="Mus spretus",
        verbatimTraitName="zygomatic width (ZYW)",
        verbatimTraitValue="12.4",
        sex="female",
    ),
    _rec(
        verbatimScientificName="Mus spretus",
        verbatimTraitName="HB - head-body length",
        verbatimTraitValue="81.7",
        sex="female",
    ),
]


def test_other_form_of_the_trait_name_lowers_only_the_strict_metrics() -> None:
    pred = [dict(GOLD[0], verbatimTraitName="ZYW"), dict(GOLD[1], verbatimTraitName="head-body length (HB)")]
    s = aggregate([score_document(pred, GOLD)])
    assert s["value"]["f1"] == 0.0 and s["cell"]["f1"] < 1.0
    assert s["numbers"]["f1"] == s["value_lenient"]["f1"] == 1.0
    # A full record with another form of its trait name is a correct record for the lenient metric
    assert s["row"]["f1"] == 0.0 and s["record_lenient"]["f1"] == 1.0


def test_one_wrong_field_makes_the_full_record_wrong() -> None:
    pred = [dict(GOLD[0], sex="male"), dict(GOLD[1], verbatimTraitValue="81.70")]  # 81.70 = 81.7
    s = aggregate([score_document(pred, GOLD)])
    assert s["record_lenient"]["f1"] == 0.5 and s["numbers"]["f1"] == 1.0


def test_wrong_trait_lowers_the_lenient_metric_but_not_numbers() -> None:
    pred = [dict(GOLD[0], verbatimTraitName="braincase width (BCW)"), GOLD[1]]
    s = aggregate([score_document(pred, GOLD)])
    assert s["value_lenient"]["f1"] == 0.5 and s["numbers"]["f1"] == 1.0


def test_a_vocabulary_value_has_the_form_of_the_labels() -> None:
    # The client rows and the v10 model write "Male" and "SD". The output writes the words of the article.
    gold = [dict(GOLD[0], sex="Male", lifeStage="Adult", statisticalMethod="SD", dispersion="0.3")]
    pred = [dict(gold[0], sex="males", lifeStage="adults", statisticalMethod="standard deviations")]
    assert aggregate([score_document(pred, gold)])["row"]["f1"] == 1.0
    assert aggregate([score_document([dict(pred[0], sex="females")], gold)])["row"]["f1"] == 0.0


def test_the_number_levels_compare_the_accepted_name() -> None:
    # The client rows write the accepted name in verbatimScientificName. The output writes the name of
    # the article there, and the accepted name in scientificName.
    pred = [dict(r, verbatimScientificName="M. spretus", scientificName="Mus spretus") for r in GOLD]
    s = aggregate([score_document(pred, GOLD)])
    assert s["numbers"]["f1"] == s["value_lenient"]["f1"] == 1.0
    assert s["value"]["f1"] == 0.0  # The strict levels compare the name as written
    assert format_summary(s, CLIENT_METRICS) == "numbers F1 1.000, value_lenient F1 1.000 (1 documents)"


def test_the_ets_columns_score_scientific_name_and_trait_name() -> None:
    gold = [
        dict(r, scientificName="Mus spretus", traitName=name)
        for r, name in zip(GOLD, ("zygomatic width", "head-body length"), strict=True)
    ]
    pred = [dict(gold[0], traitName=""), gold[1]]
    s = aggregate([score_document(pred, gold, ETS_SCORED_COLUMNS)])
    assert s["row"]["f1"] == s["record_lenient"]["f1"] == 0.5 and s["cell"]["f1"] < 1.0
    assert s["numbers"]["f1"] == 1.0
    assert aggregate([score_document(pred, gold)])["row"]["f1"] == 1.0  # The delivered columns only


def test_trait_keys() -> None:
    assert trait_keys("zygomatic width (ZYW)") == {"abbr:zyw", "name:zygomatic width"}
    assert (
        trait_keys("ZYW - zygomatic width")
        == trait_keys("ZYW: zygomatic width")
        == trait_keys("zygomatic width (ZYW)")
    )
    assert trait_keys("ZYW") == {"abbr:zyw"}
    assert trait_keys("Body mass (g)") == trait_keys("Body mass") == {"name:body mass"}
    assert trait_keys("total length of skull (STOTL): from the rim") == {
        "abbr:stotl",
        "name:total length of skull",
    }
    assert not trait_keys("Forearm length") & trait_keys("Tail length")
    # Metric version 2 (review): a unit in brackets is not an abbreviation, a dash needs spaces
    assert not trait_keys("Start frequency (kHz)") & trait_keys("End frequency (kHz)")
    assert not trait_keys("SF: Start frequency (kHz)") & trait_keys("EF: End frequency (kHz)")
    assert not trait_keys("Condylo-canine length") & trait_keys("Condylo-incisive length")
    assert not trait_keys("C1-M3 length") & trait_keys("M1-M3 length")
    assert trait_keys("HB, head-body length") == {"abbr:hb", "name:head body length"}
    assert trait_keys("Forearm (Male)") == {"name:forearm"}
    groups = lenient_trait_groups(["ZYW", "zygomatic width (ZYW)", "zygomatic width", "BCW", ""])
    assert groups["ZYW"] == groups["zygomatic width (ZYW)"] == groups["zygomatic width"] != groups["BCW"]
    assert groups[""] != groups["BCW"]


def test_individual_count_alone_does_not_pair_rows() -> None:
    assert (
        align_rows([_rec(individualCount="12")], [_rec(individualCount="12", verbatimTraitValue="3.3")]) == []
    )


def test_bootstrap_is_deterministic_and_contains_the_score() -> None:
    docs = {
        "001#1": score_document(GOLD, GOLD),
        "001#2": score_document(GOLD[:1], GOLD),
        "002": score_document([], GOLD),
        "003": score_document(GOLD, GOLD),
    }
    a, b = bootstrap(docs), bootstrap(docs)
    assert a == b
    low, high = a["value"]
    assert 0.0 <= low <= aggregate(list(docs.values()))["value"]["f1"] <= high <= 1.0
    assert bootstrap({}) == {}


def test_paired_bootstrap() -> None:
    a = {str(i): score_document(GOLD[:1], GOLD) for i in range(10)}
    b = {str(i): score_document(GOLD, GOLD) for i in range(10)}
    result = paired_bootstrap(a, b)
    assert (result["blocks"], result["articles"]) == (10, 10)
    assert result["value"]["difference"] > 0 and result["value"]["interval"][0] > 0  # B is better
    assert paired_bootstrap(a, a)["value"]["interval"] == [0.0, 0.0]
    with pytest.raises(ValueError, match="no shared block"):
        paired_bootstrap(a, {"x": b["0"]})
    some = paired_bootstrap(a, b, CLIENT_METRICS)  # Only some levels, for example against the client rows
    assert some["metrics"] == list(CLIENT_METRICS) and "value" not in some
    assert "numbers" in format_comparison(some) and "record_lenient" not in format_comparison(some)


def test_bootstrap_resamples_whole_articles() -> None:
    # The two blocks of article "a" change in opposite directions, so for each article A = B.
    # A resample of single blocks can take "a#1" two times and give a wide interval.
    perfect, empty = score_document(GOLD, GOLD), score_document([], GOLD)
    a = {"a#1": perfect, "a#2": empty, "b": perfect}
    b = {"a#1": empty, "a#2": perfect, "b": perfect}
    result = paired_bootstrap(a, b)
    assert (result["blocks"], result["articles"]) == (3, 2)
    assert result["value"]["difference"] == 0.0
    assert result["value"]["interval"] == [0.0, 0.0]
    assert article_of("053#16") == "053" and article_of("088") == "088"


def test_perfect_output_gets_1_for_all_metrics() -> None:
    s = aggregate([score_document(GOLD, GOLD)])
    for level in ("row", "record_lenient", "cell", "value", "numbers", "value_lenient"):
        assert s[level]["f1"] == 1.0, level
    assert s["exact_match"] == 1.0 and (s["rows_pred"], s["rows_gold"]) == (2, 2)


def test_align_rows_pairs_the_rows_with_the_same_values() -> None:
    pred = [dict(GOLD[1], verbatimTraitName="HB"), dict(GOLD[0], verbatimScientificName="Mus musculus")]
    assert align_rows(pred, GOLD) == [(0, 1), (1, 0)]  # Each row with the gold row of its value
    assert align_rows([_rec(verbatimTraitValue="99.9")], GOLD) == []  # No shared value: no pair


BLOCK = "Mus spretus, females: ZYW 12.4 mm, HB 81.7 mm."


def test_invented_number_lowers_grounding() -> None:
    pred = [GOLD[0], dict(GOLD[1], verbatimTraitValue="91.7")]
    s = aggregate([score_document(pred, GOLD, block=BLOCK)])
    assert s["grounded_share"] == 0.5
    assert "grounded_share" not in aggregate([score_document(pred, GOLD)])  # No block, no grounding


def test_abstention_on_blocks_without_gold_records() -> None:
    s = aggregate(
        [
            score_document([], [], block=BLOCK),
            score_document(GOLD, [], block=BLOCK),
            score_document(GOLD, GOLD, block=BLOCK),
        ]
    )
    assert s["empty_blocks"] == 2 and s["empty_blocks_with_records"] == 0.5


def _write(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _example(ex_id: str, user: str, records: list[dict[str, str]]) -> dict[str, object]:
    target = to_model_text(records) if records else NO_RECORDS
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": user},
        {"role": "assistant", "content": target},
    ]
    return {"id": ex_id, "article_id": ex_id.split("#")[0], "value_coverage": 1.0, "messages": messages}


def test_analyse_and_compare_files(tmp_path: Path) -> None:
    table = "<table><tr><td>ZYW</td><td>12.4</td></tr><tr><td>HB</td><td>81.7</td></tr></table> Mus spretus"
    dataset = _write(
        tmp_path / "val.jsonl",
        [_example("001#1", table, GOLD), _example("001#2", BLOCK, GOLD), _example("002", "no values", [])],
    )
    good = _write(
        tmp_path / "a.jsonl",
        [
            {"id": "001#1", "output": to_model_text(GOLD), "complete": True},
            {"id": "001#2", "output": to_model_text(GOLD), "complete": True},
            {"id": "002", "output": NO_RECORDS, "complete": True},
        ],
    )
    worse = _write(
        tmp_path / "b.jsonl",
        [
            {"id": "001#1", "output": to_model_text(GOLD[:1]), "complete": True},
            {
                "id": "001#2",
                "output": to_model_text([dict(GOLD[0], verbatimTraitName="ZYW")]),
                "complete": True,
            },
            {"id": "002", "output": to_model_text(GOLD), "complete": True},
        ],
    )
    report = analyse(dataset, good)
    analysis = report["analysis"]
    assert report["summary"]["value"]["f1"] == 1.0 and report["summary"]["grounded_share"] == 1.0
    assert analysis["aligned_rows"] == 4 and analysis["aligned_share_of_gold"] == 1.0
    assert set(analysis["slices"]["block_type"]) == {"table", "text"}
    assert set(analysis["slices"]["article"]) == {"001", "002"}
    assert analysis["columns"]["verbatimTraitName"]["agreement"] == 1.0

    worse_report = analyse(dataset, worse)
    assert worse_report["summary"]["empty_blocks_with_records"] == 1.0
    assert worse_report["analysis"]["trait_pairs"] == [
        {"generated": "ZYW", "gold": "zygomatic width (ZYW)", "rows": 1}
    ]
    assert compare_files(dataset, good, worse)["value"]["difference"] < 0


def test_decimal_comma_and_thousands_normalization() -> None:
    gold = [
        _rec(
            verbatimScientificName="Eptesicus furinalis",
            verbatimTraitName="Maximum skull length",
            verbatimTraitValue="15.5",
            measurementValue_min="0.125",
            measurementValue_max="1234.5",
            dispersion="-0.5",
        )
    ]
    pred = [
        _rec(
            verbatimScientificName="Eptesicus furinalis",
            verbatimTraitName="Maximum skull length",
            verbatimTraitValue="15,5",
            measurementValue_min="0,125",
            measurementValue_max="1,234.5",
            dispersion="−0,50",
        )
    ]
    s = aggregate([score_document(pred, gold)])
    assert s["numbers"]["f1"] == s["value_lenient"]["f1"] == s["row"]["f1"] == 1.0


def test_ets_to_eval_records_supports_fine_tuning_and_bioparser_envelopes(tmp_path: Path) -> None:
    gold = [
        dict(
            GOLD[0],
            scientificName="Mus spretus",
            traitName="zygomatic width",
            associatedReferences="Original study",
            references="Doe, 2020.",
        ),
        dict(
            GOLD[1],
            scientificName="Mus spretus",
            traitName="head-body length",
            associatedReferences="Smith 1990",
            references="Doe, 2020.",
        ),
    ]
    # 1. fine-tuning postprocess.ets_dataset() envelope ("records")
    ft_payload = ets_dataset([{"record": r, "page": 1, "table": "T1"} for r in gold])
    ft_eval = ets_to_eval_records(ft_payload)
    assert [r["associatedReferences"] for r in ft_eval] == ["Original study", "Smith 1990"]
    assert all("evidence" not in r for r in ft_eval)
    s_ft = aggregate([score_document(ft_eval, gold, ETS_SCORED_COLUMNS)])
    assert s_ft["record_lenient"]["f1"] == 1.0 and s_ft["references_exact"] == 1.0

    # 2. BioParser API /api/jobs/{id}/ets envelope ("rows") with None & bool fields
    bp_payload = {
        "bibliographicCitation": "Doe, 2020.",
        "author": "BioParser",
        "rows": [
            {
                "verbatimScientificName": "Mus spretus",
                "scientificName": "Mus spretus",
                "verbatimTraitName": "zygomatic width (ZYW)",
                "traitName": "zygomatic width",
                "verbatimTraitValue": "12,4",
                "sex": "female",
                "aggregateMeasure": True,
                "references": None,
            },
            {
                "verbatimScientificName": "Mus spretus",
                "scientificName": "Mus spretus",
                "verbatimTraitName": "HB - head-body length",
                "traitName": "head-body length",
                "verbatimTraitValue": "81.7",
                "sex": "female",
                "aggregateMeasure": False,
                "references": "Smith 1990",
            },
        ],
    }
    p = tmp_path / "doc.ets.json"
    p.write_text(json.dumps(bp_payload), encoding="utf-8")
    bp_eval = load_ets_records(p)
    assert [r["associatedReferences"] for r in bp_eval] == ["Original study", "Smith 1990"]
    assert [r["aggregateMeasure"] for r in bp_eval] == ["TRUE", "FALSE"]
    s_bp = aggregate([score_document(bp_eval, gold, ETS_SCORED_COLUMNS)])
    assert s_bp["record_lenient"]["f1"] == 1.0 and s_bp["references_exact"] == 1.0
