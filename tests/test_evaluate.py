"""The added metrics (numbers, value_lenient, grounding, abstention) and the error analysis."""

from __future__ import annotations

import pytest

from bioparser_ft.analysis import (
    align_rows,
    article_of,
    bootstrap,
    format_comparison,
    paired_bootstrap,
)
from bioparser_ft.evaluate import (
    CLIENT_METRICS,
    ETS_SCORED_COLUMNS,
    aggregate,
    format_summary,
    lenient_trait_groups,
    score_document,
    trait_keys,
)
from bioparser_ft.schema import MODEL_COLUMNS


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
