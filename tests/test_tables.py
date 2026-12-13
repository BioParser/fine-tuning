"""Table mappings (tables.py): cell templates, the mapping schema and the expander."""

from __future__ import annotations

from typing import Any

import pytest

from bioparser_ft.coverage import numbers_in
from bioparser_ft.document import build_document
from bioparser_ft.tables import (
    MappingError,
    check_mapping,
    clean_cell,
    compile_template,
    expand,
    is_empty_cell,
    mapping_from_json,
    mapping_to_json,
    parse_cell,
    plain_label,
    table_text,
    trait_label,
)


def make_table(html: str, caption: str = "") -> Any:
    blocks = [{"type": "table", "bbox": [0, 0, 1, 1], "content": html, "captions": [], "footnotes": []}]
    if caption:
        blocks[0]["captions"] = [{"bbox": [0, 0, 1, 1], "content": caption}]
    return build_document({"pages": [{"page_idx": "2", "blocks": blocks}]}, "x").tables[0]


TAXA_IN_COLUMNS = make_table(
    "<table><tr><td></td><td>B. gabbii n = 13</td><td>B. medius n = 36</td></tr>"
    "<tr><td>TL</td><td>873 ± 54.8(785 - 970)</td><td>819 ± 60.5(680 – 905)</td></tr>"
    "<tr><td>HF</td><td>84 ± 8.7(65 - 100)</td><td>—</td></tr>"
    "<tr><td>Mass (g)</td><td>1382 ± 165</td><td>1076 ± 71.6(915 - 1200)</td></tr></table>"
)
TAXA_IN_ROWS = make_table(
    "<table><tr><td>Species</td><td>Sex</td><td>Body mass (g)</td><td>Diet</td><td>Ref.</td></tr>"
    "<tr><td>Myotis ater</td><td>M</td><td>12.5^a</td><td>Insectivore</td><td>Doe 2001</td></tr>"
    "<tr><td>Myotis nigra</td><td>F</td><td>NA</td><td>Insectivore</td><td>Roe 1999</td></tr>"
    "<tr><td>Total</td><td></td><td>99</td><td></td><td></td></tr></table>"
)
SUBROWS = make_table(
    "<table><tr><td>Trait</td><td></td><td>Myotis ater</td></tr>"
    "<tr><td>FA</td><td>mean</td><td>40.1</td></tr>"
    "<tr><td>FA</td><td>SD</td><td>1.2</td></tr>"
    "<tr><td>FA</td><td>range</td><td>38.0–42.3</td></tr></table>"
)


@pytest.mark.parametrize(
    ("template", "text", "expected"),
    [
        ("{mean}", "41.22", {"mean": "41.22"}),
        ("{mean}", "41.3^a *", {"mean": "41.3"}),
        ("{min}-{max}", "20.36 – 21.45", {"min": "20.36", "max": "21.45"}),
        (
            "{mean} ({min}-{max}) {n}",
            "35.0 (33.7—36.8) 22",
            {"mean": "35.0", "min": "33.7", "max": "36.8", "n": "22"},
        ),
        (
            "{mean} ± {sd}({min} - {max})",
            "873±54.8 (785-970)",
            {"mean": "873", "sd": "54.8", "min": "785", "max": "970"},
        ),
        ("{mean} ± {sd}", "67.94 +/- 0.91", {"mean": "67.94", "sd": "0.91"}),
        (
            "{mean} ± {sd}({min} to {max})",
            "154 ± 4.24(151 to 157)",
            {"mean": "154", "sd": "4.24", "min": "151", "max": "157"},
        ),
        (
            "{min}-{max} ({mean} ± {sd})",
            "62-125 (84 ± 13.79)",
            {"min": "62", "max": "125", "mean": "84", "sd": "13.79"},
        ),
        (
            "{mean} ± {sd} ({min}-{max}) [{n}]",
            "10.8 ± 0.9 (8.5–11.7) [15]",
            {"mean": "10.8", "sd": "0.9", "min": "8.5", "max": "11.7", "n": "15"},
        ),
        (
            "{mean}±{sd}({min}-{max} n ={n})",
            "50.5±1.21(48-52 n =16)",
            {"mean": "50.5", "sd": "1.21", "min": "48", "max": "52", "n": "16"},
        ),
        ("{mean} ({_})", "18.1 (22)", {"mean": "18.1"}),
        ("{text}", "Insectivore^b", {"text": "Insectivore"}),
        ("{mean}%", "12,5%", {"mean": "12,5"}),
    ],
)
def test_parse_cell(template: str, text: str, expected: dict[str, str]) -> None:
    assert parse_cell(text, template) == expected


def test_template_alternatives() -> None:
    template = "{mean} ({min}-{max}) {n} || {mean}"
    assert parse_cell("114.10 (101.9-129.5) 11", template) == {
        "mean": "114.10",
        "min": "101.9",
        "max": "129.5",
        "n": "11",
    }
    assert parse_cell("50.76", template) == {"mean": "50.76"}
    assert parse_cell("50.76 cm", template) is None
    with pytest.raises(MappingError):
        mapping_from_json({**gabbii_mapping(), "template": "{mean} || {avg}"})


def test_parse_cell_no_fit() -> None:
    assert parse_cell("41.2 (12)", "{mean}") is None
    assert parse_cell("12-13", "{mean} ± {sd}") is None
    assert parse_cell("", "{mean}") is None


@pytest.mark.parametrize("template", ["no slot", "{mean} {mean}", "{avg}", "{mean} ({sd)"])
def test_bad_templates(template: str) -> None:
    with pytest.raises(MappingError):
        compile_template(template)


def test_clean_and_empty_cells() -> None:
    assert clean_cell("  12.5^a  *† ") == "12.5"
    assert all(is_empty_cell(t) for t in ["", "—", " - ", "NA", "n/a", "?", "–^b"])
    assert not is_empty_cell("0")


def gabbii_mapping(**extra: Any) -> dict[str, Any]:
    return {
        "table": "T1",
        "traits_in": "rows",
        "template": "{mean} ± {sd}({min} - {max})",
        "fields": {"stat": "SD", "source": "Original study", "unit": "mm"},
        "groups": [
            {"index": 1, "taxon": "Bassaricyon gabbii", "n": "13"},
            {"index": 2, "taxon": "Bassaricyon medius", "n": 36},
        ],
        "traits": [
            {"index": 1, "trait": "total length (TL)"},
            {"index": 2, "trait": "hind foot (HF)"},
            {"index": 3, "trait": "body mass", "unit": "g", "template": "{mean} ± {sd}"},
        ],
        **extra,
    }


def test_expand_taxa_in_columns() -> None:
    x = expand(mapping_from_json(gabbii_mapping()), TAXA_IN_COLUMNS)
    assert x.empty_cells == 1  # "—"
    assert x.failed == [(3, 2, "1076 ± 71.6(915 - 1200)", "{mean} ± {sd}")]
    first = x.records[0]
    assert (first.table, first.page, first.cells, first.text) == ("T1", 3, ((1, 1),), "873 ± 54.8(785 - 970)")
    assert first.record == {
        "statisticalMethod": "SD",
        "associatedReferences": "Original study",
        "verbatimTraitUnit": "mm",
        "verbatimScientificName": "Bassaricyon gabbii",
        "individualCount": "13",
        "verbatimTraitName": "total length (TL)",
        "verbatimTraitValue": "873",
        "dispersion": "54.8",
        "measurementValue_min": "785",
        "measurementValue_max": "970",
    }
    mass = next(r for r in x.records if r.record["verbatimTraitName"] == "body mass")
    assert mass.record["verbatimTraitUnit"] == "g" and mass.record["individualCount"] == "13"
    assert [r.record["verbatimScientificName"] for r in x.records] == [
        "Bassaricyon gabbii",
        "Bassaricyon gabbii",
        "Bassaricyon gabbii",
        "Bassaricyon medius",
    ]


def test_each_number_of_a_record_is_in_its_cells() -> None:
    for table, mapping in ((TAXA_IN_COLUMNS, gabbii_mapping()), (TAXA_IN_ROWS, rows_mapping())):
        for rec in expand(mapping_from_json(mapping), table).records:
            cell_numbers = numbers_in(rec.text, min_value=0)
            for column in (
                "verbatimTraitValue",
                "dispersion",
                "measurementValue_min",
                "measurementValue_max",
            ):
                assert numbers_in(rec.record.get(column, ""), min_value=0) <= cell_numbers


def rows_mapping() -> dict[str, Any]:
    return {
        "table": "T1",
        "traits_in": "columns",
        "groups": [{"lines": [1, 3], "skip": [3], "from": {"taxon": 0, "sex": 1, "source": 4}}],
        "traits": [
            {"index": 2, "trait": "Body mass", "unit": "g"},
            {"index": 3, "trait": "Diet", "unit": "NA", "template": "{text}"},
        ],
    }


def test_expand_taxa_in_rows_with_fields_from_cells() -> None:
    x = expand(mapping_from_json(rows_mapping()), TAXA_IN_ROWS)
    got = [
        (r.record["verbatimScientificName"], r.record["verbatimTraitName"], r.record["verbatimTraitValue"])
        for r in x.records
    ]
    assert got == [
        ("Myotis ater", "Body mass", "12.5"),
        ("Myotis ater", "Diet", "Insectivore"),
        ("Myotis nigra", "Diet", "Insectivore"),
    ]
    assert x.records[0].record["sex"] == "Male" and x.records[0].record["associatedReferences"] == "Doe 2001"
    assert "statisticalMethod" not in x.records[0].record
    assert x.empty_cells == 1  # NA


def test_expand_a_trait_with_more_cells() -> None:
    mapping = {
        "table": "T1",
        "traits_in": "rows",
        "fields": {"stat": "SD"},
        "groups": [{"index": 2, "taxon": "Myotis ater"}],
        "traits": [
            {"cells": [[1, "{mean}"], [2, "{sd}"], [3, "{min}-{max}"]], "trait": "Forearm length (FA)"}
        ],
    }
    rec = expand(mapping_from_json(mapping), SUBROWS).records[0]
    assert rec.cells == ((1, 2), (2, 2), (3, 2)) and rec.text == "40.1 | 1.2 | 38.0–42.3"
    assert (rec.record["verbatimTraitValue"], rec.record["dispersion"], rec.record["statisticalMethod"]) == (
        "40.1",
        "1.2",
        "SD",
    )
    assert (rec.record["measurementValue_min"], rec.record["measurementValue_max"]) == ("38.0", "42.3")


def test_sub_columns_of_a_group() -> None:
    table = make_table(
        "<table><tr><td></td><td>West</td><td>West</td><td>West</td><td>East</td><td>East</td><td>East</td></tr>"
        "<tr><td></td><td>x̄</td><td>min</td><td>SD</td><td>x̄</td><td>min</td><td>SD</td></tr>"
        "<tr><td>LCs</td><td>0.991</td><td>0.97</td><td>0.022</td><td>1.10</td><td>1.01</td><td>0.03</td></tr></table>"
    )
    mapping = {
        "table": "T1",
        "fields": {"taxon": "Rhinolophus hipposideros", "stat": "SD"},
        "groups": [{"index": 1, "locality": "West"}, {"index": 4, "locality": "East"}],
        "traits": [{"cells": [[2, "{mean}"], [2, "{min}", 1], [2, "{sd}", 2]], "trait": "LCs"}],
    }
    m = mapping_from_json(mapping)
    assert mapping_from_json(mapping_to_json(m)) == m
    got = [
        (
            r.record["verbatimLocality"],
            r.record["verbatimTraitValue"],
            r.record["measurementValue_min"],
            r.cells,
        )
        for r in expand(m, table).records
    ]
    assert got == [
        ("West", "0.991", "0.97", ((2, 1), (2, 2), (2, 3))),
        ("East", "1.10", "1.01", ((2, 4), (2, 5), (2, 6))),
    ]
    with pytest.raises(MappingError, match="the offset 2"):
        check_mapping(mapping_from_json({**mapping, "groups": [{"index": 5}]}), table)
    # A group near the end of the table: its sub-columns outside the table give no value
    x = expand(mapping_from_json({**mapping, "groups": [{"index": 1}, {"index": 5}]}), table)
    assert x.outside == 1 and len(x.records) == 2  # Column 7 is outside the table


def test_a_group_with_its_own_template() -> None:
    table = make_table(
        "<table><tr><td></td><td>Male</td><td>Bates (1997)</td></tr>"
        "<tr><td>T (mm)</td><td>51</td><td>40.00-50.00</td></tr><tr><td>FA (mm)</td><td>52</td><td>44.10-50.10</td></tr></table>"
    )
    mapping = {
        "table": "T1",
        "fields": {"taxon": "Harpiocephalus harpia", "unit": "mm"},
        "groups": [
            {"index": 1, "sex": "Male", "n": "1"},
            {"index": 2, "source": "Bates (1997)", "template": "{min}-{max}"},
        ],
        "traits": [{"index": 1, "trait": "T - Tail length"}, {"index": 2, "trait": "FA - Forearm length"}],
    }
    m = mapping_from_json(mapping)
    assert (
        mapping_from_json(mapping_to_json(m)) == m
        and mapping_to_json(m)["groups"][1]["template"] == "{min}-{max}"
    )
    x = expand(m, table)
    assert not x.failed
    got = [
        (
            r.record.get("verbatimTraitValue"),
            r.record.get("measurementValue_min"),
            r.record.get("associatedReferences"),
        )
        for r in x.records
    ]
    assert got == [
        ("51", None, None),
        ("52", None, None),
        (None, "40.00", "Bates (1997)"),
        (None, "44.10", "Bates (1997)"),
    ]


def test_specimens_in_the_positions_of_one_cell() -> None:
    table = make_table(
        "<table><tr><td></td><td>China</td></tr>"
        "<tr><td>FA</td><td>37.30 / 37.28 / 38.49</td></tr><tr><td>ZYW</td><td>8.13 / - / 8.22</td></tr></table>"
    )
    templates = ["{mean} / {_} / {_}", "{_} / {mean} / {_}", "{_} / {_} / {mean}"]
    mapping = {
        "table": "T1",
        "fields": {"taxon": "Plecotus homochrous", "n": "1"},
        "groups": [
            {"index": 1, "sex": sex, "template": tpl}
            for sex, tpl in zip(("Male", "Male", "Female"), templates, strict=True)
        ],
        "traits": [{"index": 1, "trait": "FA"}, {"index": 2, "trait": "ZYW"}],
    }
    x = expand(mapping_from_json(mapping), table)
    got = [
        (r.record["verbatimTraitName"], r.record["sex"], r.record["verbatimTraitValue"]) for r in x.records
    ]
    assert got == [
        ("FA", "Male", "37.30"),
        ("ZYW", "Male", "8.13"),
        ("FA", "Male", "37.28"),
        ("FA", "Female", "38.49"),
        ("ZYW", "Female", "8.22"),
    ]
    assert x.failed == [(2, 1, "8.13 / - / 8.22", "{_} / {mean} / {_}")]  # The dash is no value


def test_a_group_with_extra_cells() -> None:
    table = make_table(
        "<table><tr><td></td><td>This study</td><td>Görföl (2020)</td><td>Görföl (2020)</td><td>Thomas (1915)</td></tr>"
        "<tr><td>FA</td><td>37.31</td><td>38.6 ±1.08</td><td>35.7 - 40.2(28)</td><td>39</td></tr></table>"
    )
    mapping = {
        "table": "T1",
        "fields": {"taxon": "Mirostrellus joffrei", "unit": "mm"},
        "groups": [
            {"index": 1, "n": "1", "source": "Original study"},
            {
                "index": 2,
                "source": "Görföl et al. (2020)",
                "template": "{mean} ±{sd}",
                "extra": [[1, "{min} - {max}({n})"]],
            },
            {"index": 4, "source": "Thomas (1915)"},
        ],
        "traits": [{"index": 1, "trait": "forearm length (FA)"}],
    }
    m = mapping_from_json(mapping)
    assert mapping_from_json(mapping_to_json(m)) == m
    x = expand(m, table)
    gorfol = x.records[1]
    assert gorfol.cells == ((1, 2), (1, 3)) and not x.failed
    assert {
        k: gorfol.record[k]
        for k in (
            "verbatimTraitValue",
            "dispersion",
            "measurementValue_min",
            "measurementValue_max",
            "individualCount",
        )
    } == {
        "verbatimTraitValue": "38.6",
        "dispersion": "1.08",
        "measurementValue_min": "35.7",
        "measurementValue_max": "40.2",
        "individualCount": "28",
    }
    assert [r.record["associatedReferences"] for r in x.records] == [
        "Original study",
        "Görföl et al. (2020)",
        "Thomas (1915)",
    ]
    with pytest.raises(MappingError, match="extra cell"):
        mapping_from_json({**mapping, "groups": [{"index": 2, "extra": [[1]]}]})


def test_a_merged_cell_over_two_groups_gives_one_record() -> None:
    table = make_table(
        "<table><tr><td></td><td>Males</td><td>Females</td></tr>"
        '<tr><td>FA</td><td colspan="2">40.1</td></tr><tr><td>GLS</td><td>15.2</td><td>15.0</td></tr></table>'
    )
    mapping = {
        "table": "T1",
        "groups": [{"index": 1, "sex": "Male"}, {"index": 2, "sex": "Female"}],
        "traits": [{"index": 1, "trait": "FA"}, {"index": 2, "trait": "GLS"}],
        "fields": {"taxon": "Myotis ater"},
    }
    got = [
        (r.record["verbatimTraitName"], r.record["sex"])
        for r in expand(mapping_from_json(mapping), table).records
    ]
    assert got == [("FA", "Male"), ("GLS", "Male"), ("GLS", "Female")]


def test_no_records_mapping() -> None:
    m = mapping_from_json({"table": "T1", "records": False})
    assert not m.records and mapping_to_json(m) == {"table": "T1", "records": False}
    assert expand(m, TAXA_IN_COLUMNS).records == []


def test_round_trip() -> None:
    m = mapping_from_json(rows_mapping())
    data = mapping_to_json(m)
    assert data["groups"] == [
        {"lines": [1, 2], "from": {"taxon": 0, "sex": 1, "source": 4}}
    ]  # Without line 3
    assert mapping_from_json(data) == m
    gapped = mapping_from_json(
        {**rows_mapping(), "groups": [{"lines": [1, 4], "skip": [3], "from": {"taxon": 0}}]}
    )
    assert [g.get("lines", g.get("index")) for g in mapping_to_json(gapped)["groups"]] == [[1, 2], 4]
    multi = mapping_from_json(
        {"table": "T1", "groups": [{"index": 2}], "traits": [{"cells": [[1, "{mean}"], [2]], "trait": "FA"}]}
    )
    assert mapping_from_json(mapping_to_json(multi)) == multi


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"traits_in": "diagonal"}, "traits_in"),
        ({"template": "{avg}"}, "unknown slot"),
        ({"fields": {"colour": "red"}}, "unknown field"),
        ({"fields": {"rank": "Species"}}, "unknown field"),
        ({"traits": []}, "at least one trait"),
        ({"groups": []}, "at least one group"),
        ({"groups": [{"index": -1}]}, "not a line index"),
        ({"groups": [{"index": True}]}, "not a line index"),
        ({"groups": [{"lines": [1]}]}, "lines is"),
        ({"groups": [{"index": 1, "from": {"taxon": "c0"}}]}, "not a line index"),
        ({"traits": [{"cells": [[1, "{mean}", 0, 9]], "trait": "FA"}]}, "a cell is"),
        ({"table": ""}, "no table id"),
        ({"fields": ["unit", "mm"]}, "must be an object"),
        ({"traits": {"index": 1}}, "traits must be a list"),
        ({"groups": [{"index": 1, "from": ["taxon"]}]}, "from must be an object"),
        ({"groups": [{"lines": [1, 2], "skip": 3}]}, "skip must be a list"),
        ({"traits": [{"cells": 3, "trait": "x"}]}, "cells must be a list"),
    ],
)
def test_bad_mappings(change: dict[str, Any], message: str) -> None:
    with pytest.raises(MappingError, match=message):
        mapping_from_json({**gabbii_mapping(), **change})


def test_check_mapping_against_the_table() -> None:
    check_mapping(mapping_from_json(gabbii_mapping()), TAXA_IN_COLUMNS)
    with pytest.raises(MappingError, match="group line 5"):
        check_mapping(mapping_from_json({**gabbii_mapping(), "groups": [{"index": 5}]}), TAXA_IN_COLUMNS)
    with pytest.raises(MappingError, match="trait line 9"):
        check_mapping(
            mapping_from_json({**gabbii_mapping(), "traits": [{"index": 9, "trait": "x"}]}), TAXA_IN_COLUMNS
        )
    with pytest.raises(MappingError, match="not for T1"):
        check_mapping(mapping_from_json({**gabbii_mapping(), "table": "T7"}), TAXA_IN_COLUMNS)


def test_table_text() -> None:
    text = table_text(SUBROWS)
    assert text.splitlines()[0] == "   | c0 | c1 | c2"
    assert text.splitlines()[2] == "r1 | FA | mean | 40.1"


SPECIMENS = make_table(
    "<table><tr><td></td><td>MZUSP 1</td><td>MZUSP 2</td><td>MZUSP 3</td><td>MZUSP 4</td></tr>"
    "<tr><td>Sex</td><td>♂</td><td>♂</td><td>♀</td><td>♂</td></tr>"
    "<tr><td>FA</td><td>40.1</td><td>41.3</td><td>39.0</td><td>40.6</td></tr>"
    "<tr><td>GLS</td><td>15.20</td><td>15.62</td><td>14.9</td><td>—</td></tr></table>"
)
SPECIMEN_MAPPING: dict[str, Any] = {
    "table": "T1",
    "pool": True,
    "fields": {"taxon": "M. ater", "sciname": "Myotis ater", "n": "1", "unit": "mm"},
    "groups": [{"lines": [1, 4], "from": {"sex": 1}}],
    "traits": [{"index": 2, "trait": "FA", "traitname": "forearm length"}, {"index": 3, "trait": "GLS"}],
}


def test_pool_gives_one_summary_of_the_specimens_of_each_group() -> None:
    out = expand(mapping_from_json(SPECIMEN_MAPPING), SPECIMENS, verbatim=True)
    records = {(r.record["verbatimTraitName"], r.record["sex"]): r for r in out.records}
    assert sorted(records) == [("FA", "female"), ("FA", "male"), ("GLS", "female"), ("GLS", "male")]
    fa = records[("FA", "male")]
    assert fa.record == {
        "verbatimScientificName": "M. ater",
        "scientificName": "Myotis ater",
        "verbatimTraitName": "FA",
        "traitName": "forearm length",
        "verbatimTraitUnit": "mm",
        "sex": "male",
        "verbatimTraitValue": "40.7",  # The mean of 40.1, 41.3 and 40.6, with the decimals of the values
        "dispersion": "0.6",  # The sample SD (n - 1)
        "statisticalMethod": "SD",
        "measurementValue_min": "40.1",
        "measurementValue_max": "41.3",
        "individualCount": "3",
        "warnings": "calculated from 3 specimen values",
    }
    assert fa.cells == ((2, 1), (2, 2), (2, 4)) and fa.text == "40.1 | 41.3 | 40.6"
    gls = records[("GLS", "male")].record  # The empty cell of MZUSP 4 is not a specimen value
    assert (gls["verbatimTraitValue"], gls["dispersion"], gls["individualCount"]) == ("15.41", "0.30", "2")
    one = records[("FA", "female")].record  # One specimen: its value, without a warning
    assert (one["verbatimTraitValue"], one["individualCount"], "warnings" in one) == ("39.0", "1", False)


def test_the_client_form_and_groups_that_are_not_specimens() -> None:
    client = expand(mapping_from_json({**SPECIMEN_MAPPING, "pool": False}), SPECIMENS)
    assert len(client.records) == 7 and {r.record["sex"] for r in client.records} == {"Male", "Female"}
    two = {**SPECIMEN_MAPPING, "fields": {**SPECIMEN_MAPPING["fields"], "n": "2"}}  # Not single specimens
    assert len(expand(mapping_from_json(two), SPECIMENS, verbatim=True).records) == 7
    words = {**SPECIMEN_MAPPING, "groups": [{"lines": [1, 4], "sex": "females"}]}
    verbatim = expand(mapping_from_json(words), SPECIMENS, verbatim=True).records
    assert {r.record["sex"] for r in verbatim} == {"females"}  # As the article writes it
    assert {r.record["sex"] for r in expand(mapping_from_json(words), SPECIMENS).records} == {"Female"}


def test_pool_and_the_accepted_names_in_json() -> None:
    mapping = mapping_from_json(SPECIMEN_MAPPING)
    data = mapping_to_json(mapping)
    assert data["pool"] is True and data["traits"][0]["traitname"] == "forearm length"
    assert mapping_from_json(data) == mapping
    assert "pool" not in mapping_to_json(mapping_from_json({**SPECIMEN_MAPPING, "pool": False}))
    with pytest.raises(MappingError, match="pool must be"):
        mapping_from_json({**SPECIMEN_MAPPING, "pool": "yes"})


def test_pool_of_specimens_in_the_positions_of_one_cell() -> None:
    table = make_table(
        "<table><tr><td></td><td>MZUSP 1 ♂ / MZUSP 2 ♂</td></tr><tr><td>FA</td><td>40.1 / 41.3</td></tr></table>"
    )
    mapping = mapping_from_json(
        {
            "table": "T1",
            "pool": True,
            "fields": {"taxon": "M. ater", "sex": "♂", "n": "1"},
            "groups": [{"index": 1, "template": "{mean} / {_}"}, {"index": 1, "template": "{_} / {mean}"}],
            "traits": [{"index": 1, "trait": "FA"}],
        }
    )
    (record,) = expand(mapping, table, verbatim=True).records
    assert record.record["verbatimTraitValue"] == "40.7" and record.record["individualCount"] == "2"
    assert record.cells == ((1, 1),) and record.text == "40.1 / 41.3"


def test_a_trait_field_from_a_cell_of_its_line() -> None:
    table = make_table(
        "<table><tr><td>Trait</td><td>n</td><td>M. ater</td></tr>"
        "<tr><td>FA</td><td>12</td><td>40.1</td></tr><tr><td>GLS</td><td>10</td><td>15.2</td></tr></table>"
    )
    data = {
        "table": "T1",
        "groups": [{"index": 2, "taxon": "M. ater"}],
        "traits": [
            {"index": 1, "trait": "FA", "from": {"n": 1}},
            {"index": 2, "trait": "GLS", "from": {"n": 1}},
        ],
    }
    mapping = mapping_from_json(data)
    assert [r.record["individualCount"] for r in expand(mapping, table).records] == ["12", "10"]
    assert mapping_from_json(mapping_to_json(mapping)) == mapping
    with pytest.raises(MappingError, match="line 7 is not in"):
        check_mapping(mapping_from_json({**data, "traits": [{"index": 1, "from": {"n": 7}}]}), table)


def test_pool_keeps_two_trait_lines_with_the_same_label_apart() -> None:
    table = make_table(
        "<table><tr><td></td><td>MZUSP 1</td><td>MZUSP 2</td></tr>"
        "<tr><td>W</td><td>10.0</td><td>12.0</td></tr><tr><td>W</td><td>20.0</td><td>22.0</td></tr></table>"
    )
    mapping = mapping_from_json(
        {
            "table": "T1",
            "pool": True,
            "fields": {"taxon": "M. ater", "n": "1"},
            "groups": [{"lines": [1, 2]}],
            "traits": [{"index": 1}, {"index": 2}],
        }
    )
    records = expand(mapping, table, verbatim=True).records
    assert sorted(r.record["verbatimTraitValue"] for r in records) == [
        "11.0",
        "21.0",
    ]  # Two summaries, not one


def test_the_limits_against_slow_regex_searches() -> None:
    with pytest.raises(MappingError, match="without a separator"):
        compile_template("{mean}{sd}{min}")  # Three glued slots
    with pytest.raises(MappingError, match="more than 8 slots"):
        compile_template(" ".join(["{_}"] * 9))
    assert parse_cell("40.1 12", "{mean} {n}") == {"mean": "40.1", "n": "12"}
    assert parse_cell("40.112", "{mean} {n}") is None  # A space of the template must be in the cell
    assert parse_cell("0.392.93", "{sd}{min}") == {"sd": "0.39", "min": "2.93"}  # Two glued slots
    assert parse_cell("1" * 201, "{mean}") is None  # Too long for a value cell


def test_the_label_of_a_trait_line() -> None:
    table = make_table(
        "<table><tr><td></td><td></td><td>Item</td><td>M. ater</td></tr>"
        "<tr><td>1</td><td>FA</td><td>♀♀</td><td>40.1</td></tr>"
        "<tr><td></td><td></td><td>Mean ± SD</td><td>15.2 ± 0.4</td></tr>"
        "<tr><td>2</td><td>GLS</td><td>Range</td><td>14.6-15.9</td></tr></table>"
    )
    mapping = mapping_from_json(
        {
            "table": "T1",
            "groups": [{"index": 3}],
            "traits": [{"index": 1}, {"cells": [[2, "{mean} ± {sd}"], [3, "{min}-{max}"]]}],
        }
    )
    # The number of the line and the sex after the name are not the label. The label of a trait in
    # two lines ("Mean ± SD" and "Range") is in its second line.
    assert [trait_label(mapping, table, t) for t in mapping.traits] == ["FA", "GLS"]
    assert plain_label("$M^2M^2$ (mm)") == "M²M²"  # No "$" of a formula of the parser


def test_plain_label_preserves_ordinals_while_stripping_footnotes() -> None:
    assert plain_label("1^st Phalanx on 2^nd metacarpal (mm)") == "1st Phalanx on 2nd metacarpal"
    assert plain_label("3^{rd} phalanx on 4^th digit^a *") == "3rd phalanx on 4th digit"
    assert plain_label("Forearm length^b † (mm)") == "Forearm length"
    assert plain_label("CM^3L / CM_3L") == "CM³L / CM₃L"
