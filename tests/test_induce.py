"""Mapping induction (induce.py): the mapping that gives the label rows of a table again."""

from __future__ import annotations

from conftest import make_table

from bioparser_ft.evidence import Evidence
from bioparser_ft.induce import article_form, decide_traits_in, derive_template, induce
from bioparser_ft.tables import expand, mapping_from_json, table_text


def ev(*cells: tuple[int, int]) -> Evidence:
    return Evidence(kind="table", values="all", table="T1", cells=tuple(cells))


def rec(**fields: str) -> dict[str, str]:
    return {"associatedReferences": "Original study", **fields}


COLUMNS = make_table(
    "<table><tr><td></td><td>B. gabbii n = 13</td><td>B. medius n = 36</td></tr>"
    "<tr><td>TL</td><td>873 ± 54.8(785 - 970)</td><td>819 ± 60.5(680 - 905)</td></tr>"
    "<tr><td>HF</td><td>84 ± 8.7(65 - 100)</td><td>81 ± 7.3(58 - 92)</td></tr></table>"
)


def columns_rows() -> list[tuple[dict[str, str], Evidence]]:
    out = []
    for c, (taxon, n) in enumerate((("Bassaricyon gabbii", "13"), ("Bassaricyon medius", "36")), start=1):
        for r, (trait, values) in enumerate(
            (
                ("total length (TL)", ("873", "54.8", "785", "970")),
                ("hind foot (HF)", ("84", "8.7", "65", "100")),
            ),
            start=1,
        ):
            if c == 2:
                values = {1: ("819", "60.5", "680", "905"), 2: ("81", "7.3", "58", "92")}[r]
            mean, sd, lo, hi = values
            fields = rec(
                verbatimScientificName=taxon,
                verbatimTraitName=trait,
                verbatimTraitUnit="mm",
                individualCount=n,
                verbatimTraitValue=mean,
                dispersion=sd,
                statisticalMethod="SD",
                measurementValue_min=lo,
                measurementValue_max=hi,
            )
            out.append((fields, ev((r, c))))
    return out


def test_taxa_in_columns() -> None:
    rows = columns_rows()
    assert decide_traits_in(COLUMNS, rows) == "rows"
    result = induce(COLUMNS, rows)
    m = result.mapping
    assert (result.rows, result.reproduced, result.missing, result.extra) == (4, 4, 0, 0)
    assert m.traits_in == "rows" and m.template == "{mean} ± {sd}({min} - {max})"
    assert dict(m.fields) == {"source": "Original study", "unit": "mm", "stat": "SD"}
    assert [dict(g.fields) for g in m.groups] == [
        {"taxon": "Bassaricyon gabbii", "n": "13"},
        {"taxon": "Bassaricyon medius", "n": "36"},
    ]
    assert [dict(t.fields) for t in m.traits] == [{"trait": "total length (TL)"}, {"trait": "hind foot (HF)"}]


ROWS = make_table(
    "<table><tr><td>Species</td><td>Sample size</td><td>Mass (g)</td><td>FA (mm)</td></tr>"
    "<tr><td>Myotis ater</td><td>8</td><td>12.5</td><td>40.1</td></tr>"
    "<tr><td>Myotis nigra</td><td>7</td><td>13.4</td><td>41.7</td></tr>"
    "<tr><td>Myotis alba</td><td>13</td><td>11.9</td><td>39.2</td></tr></table>"
)


def rows_rows(wrong_taxon: bool = False) -> list[tuple[dict[str, str], Evidence]]:
    out = []
    data = {
        1: ("Myotis ater", "8", "12.5", "40.1"),
        2: ("Myotis nigra", "7", "13.4", "41.7"),
        3: ("Myotis alba", "13", "11.9", "39.2"),
    }
    for r, (taxon, n, mass, fa) in data.items():
        for c, (trait, value) in ((2, ("Body mass", mass)), (3, ("Forearm length", fa))):
            name = "Myotis wrong" if wrong_taxon and (r, c) == (3, 3) else taxon
            fields = rec(
                verbatimScientificName=name,
                verbatimTraitName=trait,
                individualCount=n,
                verbatimTraitValue=value,
            )
            out.append((fields, ev((r, 1), (r, c))))  # The evidence has the cell of n
    return out


def test_taxa_in_rows_with_a_column_of_n() -> None:
    result = induce(ROWS, rows_rows())
    m = result.mapping
    assert m.traits_in == "columns" and (result.reproduced, result.missing) == (6, 0)
    assert [t.cells for t in m.traits] == [((2, "", 0),), ((3, "", 0),)]  # The cell of n is not a trait cell
    assert all(dict(g.cells) == {"taxon": 0, "n": 1} for g in m.groups)  # From the columns of each row


def test_one_wrong_row_does_not_break_a_field() -> None:
    result = induce(ROWS, rows_rows(wrong_taxon=True))
    assert result.reproduced == 5  # Only the row with the other taxon
    assert result.differences == {"verbatimScientificName": 1}
    assert all(dict(g.cells).get("taxon") == 0 for g in result.mapping.groups)


SUBROWS = make_table(
    "<table><tr><td></td><td>Hylomys maxi</td><td>Hylomys parvus</td></tr>"
    "<tr><td>GLS</td><td>36.9 (±0.8)</td><td>30.9 (±1.0)</td></tr>"
    "<tr><td>GLS</td><td>35.5–38.4</td><td>29.2–33.4</td></tr>"
    "<tr><td>GLS</td><td>N=28</td><td>N=15</td></tr></table>"
)


def test_sub_rows_of_a_trait() -> None:
    rows = [
        (
            rec(
                verbatimScientificName=t,
                verbatimTraitName="greatest length of skull",
                individualCount=n,
                verbatimTraitValue=v,
                dispersion=sd,
                statisticalMethod="SD",
                measurementValue_min=lo,
                measurementValue_max=hi,
            ),
            ev((1, c), (2, c), (3, c)),
        )
        for c, (t, n, v, sd, lo, hi) in (
            (1, ("Hylomys maxi", "28", "36.9", "0.8", "35.5", "38.4")),
            (2, ("Hylomys parvus", "15", "30.9", "1.0", "29.2", "33.4")),
        )
    ]
    result = induce(SUBROWS, rows)
    assert result.reproduced == 2
    assert result.mapping.traits[0].cells == (
        (1, "{mean} (±{sd})", 0),
        (2, "{min}–{max}", 0),
        (3, "N={n}", 0),
    )


def test_glued_numbers() -> None:
    table = make_table(
        "<table><tr><td></td><td>West Iran</td></tr><tr><td>IW</td><td>3.93 ± 0.392.93-4.86, n = 124</td></tr></table>"
    )
    fields = rec(
        verbatimScientificName="Tatera indica",
        verbatimTraitName="IW",
        verbatimTraitValue="3.93",
        dispersion="0.39",
        measurementValue_min="2.93",
        measurementValue_max="4.86",
        individualCount="124",
        verbatimLocality="West Iran",
    )
    result = induce(table, [(fields, ev((1, 1)))])
    assert result.mapping.template == "{mean} ± {sd}{min}-{max}, n = {n}"
    assert result.reproduced == 1
    got = expand(result.mapping, table).records[0].record
    assert (got["dispersion"], got["measurementValue_min"]) == ("0.39", "2.93")


def test_derive_template() -> None:
    record = {
        "verbatimTraitValue": "35.0",
        "measurementValue_min": "33.7",
        "measurementValue_max": "36.8",
        "individualCount": "22",
    }
    assert derive_template("35.0 (33.7-36.8) 22", record, set()) == "{mean} ({min}-{max}) {n}"
    assert derive_template("35.0 (12)", {"verbatimTraitValue": "35.0"}, set()) == "{mean} ({_})"
    assert derive_template("Insectivore^a", {"verbatimTraitValue": "Insectivore"}, set()) == "{text}"
    assert derive_template("99.9", {"verbatimTraitValue": "35.0"}, set()) is None


def test_no_template_over_the_limits_of_the_templates() -> None:
    # A cell of a broken parse: the values of several columns in one cell. The template would have 10
    # slots, but tables.compile_template accepts at most MAX_SLOTS, so the cell gets no template.
    taken: set[str] = set()
    assert derive_template("1 2 3 4 5 6 7 8 9 40.1", {"verbatimTraitValue": "40.1"}, taken) is None
    assert taken == set()  # The slot {mean} stays free for the other cells of the row
    assert derive_template("40.1 (38-42)", {"verbatimTraitValue": "40.1"}, taken) == "{mean} ({_}-{_})"


_HTML_NO_CAPTION = (
    "<table><tr><td></td><td>M. ater ♂♂</td><td>M. nigra ♀♀</td></tr>"
    "<tr><td>GSL</td><td>15.2 ± 0.4</td><td>15.9 ± 0.3</td></tr>"
    "<tr><td>FA</td><td>40.1 ± 1.2</td><td>41.5 ± 1.1</td></tr></table>"
)
ARTICLE_TABLE = make_table(
    _HTML_NO_CAPTION,
    caption="Table 1. Measurements (mm) of adults from Somewhere Cave: mean ± standard deviation.",
)
ARTICLE_TEXT = "Myotis ater and Myotis nigra were caught in Somewhere Cave. We measured adult males in May."


def model_input(table: object) -> str:
    """The text that the model sees for a table (as maptask.table_message: the caption and the cells)."""
    return f"Caption: {table.caption}\n\n{table_text(table)}"  # type: ignore[attr-defined]


def client_mapping(**change: object) -> object:
    data = {
        "table": "T1",
        "template": "{mean} ± {sd}",
        "fields": {
            "unit": "mm",
            "stat": "SD",
            "stage": "Adult",
            "locality": "Somewhere Cave",
            "by": "A. Curator",
        },
        "groups": [
            {"index": 1, "taxon": "Myotis ater", "sex": "Male"},
            {"index": 2, "taxon": "Myotis nigra", "sex": "Female"},
        ],
        "traits": [
            {"index": 1, "trait": "greatest length of skull (GLS)"},
            {"index": 2, "trait": "forearm length (FA)"},
        ],
    }
    return mapping_from_json({**data, **change})


def test_the_target_has_the_words_of_the_article() -> None:
    target, error = article_form(client_mapping(), ARTICLE_TABLE, ARTICLE_TEXT, model_input(ARTICLE_TABLE))  # type: ignore[arg-type]
    assert error == "" and target is not None
    assert target.fields == {
        "unit": "mm",
        "stat": "standard deviation",
        "stage": "adults",
        "locality": "Somewhere Cave",
    }  # No "by": the person who made the labels is not in the article
    assert [g.fields for g in target.groups] == [
        {"taxon": "M. ater", "sex": "♂♂"},
        {"taxon": "M. nigra", "sex": "♀♀"},
    ]
    # The labels give the trait names: "GSL" is the name that the article uses for the "GLS" of the labels
    assert [t.fields for t in target.traits] == [{}, {}]


def test_the_target_has_no_text_that_the_model_does_not_see() -> None:
    # "adult" and "May" are only in the text of the article, not in the input of the model: no guess
    fields = {"unit": "mm", "stage": "Adult", "locality": "May"}
    groups = [
        {"index": 1, "taxon": "Myotis aterr", "sex": "Male"},  # Another spelling than the table
        {"index": 2, "taxon": "Myotis nigra", "sex": "Female", "n": "12"},  # n is not in the table
    ]
    table = make_table(_HTML_NO_CAPTION)
    target, error = article_form(
        client_mapping(fields=fields, groups=groups), table, ARTICLE_TEXT, model_input(table)
    )
    assert error == "" and target is not None
    assert target.fields == {}  # No unit, life stage or locality in the input
    assert [g.fields for g in target.groups] == [
        {"taxon": "M. ater", "sex": "♂♂"},
        {"taxon": "M. nigra", "sex": "♀♀"},
    ]


def test_no_target_for_a_name_that_the_article_does_not_write() -> None:
    groups = [{"index": 1, "taxon": "Myotis alba"}, {"index": 2, "taxon": "Myotis nigra"}]
    target, error = article_form(
        client_mapping(groups=groups), ARTICLE_TABLE, ARTICLE_TEXT, model_input(ARTICLE_TABLE)
    )  # type: ignore[arg-type]
    assert target is None and error == "the taxon is not in the input"
    traits = [{"index": 1, "trait": "forearm length (FA)"}, {"index": 2, "trait": "skull length (GSL)"}]
    target, error = article_form(
        client_mapping(traits=traits), ARTICLE_TABLE, ARTICLE_TEXT, model_input(ARTICLE_TABLE)
    )  # type: ignore[arg-type]
    assert target is None and error == "a trait label does not name its trait"  # The lines are shifted


def test_a_trait_name_in_the_line_above_its_values() -> None:
    table = make_table(
        "<table><tr><td></td><td>M. ater</td></tr>"
        '<tr><td colspan="2">Greatest length of skull</td></tr><tr><td></td><td>15.2</td></tr></table>'
    )
    mapping = mapping_from_json(
        {
            "table": "T1",
            "groups": [{"index": 1, "taxon": "Myotis ater"}],
            "traits": [{"index": 2, "trait": "greatest length of skull (GLS)"}],
        }
    )
    target, _ = article_form(mapping, table, ARTICLE_TEXT, model_input(table))
    assert target is not None and target.traits[0].fields == {"trait": "Greatest length of skull"}
