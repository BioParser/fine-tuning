"""Line permutations of a table and its mapping (mapvariants.py): the same records at other places."""

from __future__ import annotations

import json
import random
from typing import Any

from conftest import make_table

from bioparser_ft.mapvariants import variant
from bioparser_ft.tables import expand, mapping_from_json

TABLE = make_table(
    "<table><tr><td></td><td>Sex</td><td>M. ater</td><td>M. nigra</td></tr>"
    "<tr><td>FA</td><td>M</td><td>40.1 (38-42) 5</td><td>41.0 (39-43) 4</td></tr>"
    "<tr><td>GLS</td><td>M</td><td>15.2 (15-16) 5</td><td>15.9 (15-17) 4</td></tr>"
    "<tr><td>Mass</td><td>M</td><td>12.5 (11-14) 5</td><td>13.1 (12-14) 4</td></tr></table>"
)
MAPPING = mapping_from_json(
    {
        "table": "T1",
        "traits_in": "rows",
        "template": "{mean} ({min}-{max}) {n}",
        "groups": [{"index": 2, "taxon": "Myotis ater"}, {"index": 3, "taxon": "Myotis nigra"}],
        "traits": [
            {"index": 1, "trait": "FA", "unit": "mm"},
            {"index": 2, "trait": "GLS", "unit": "mm"},
            {"index": 3, "trait": "Mass", "unit": "g"},
        ],
    }
)


def records(table: Any, mapping: Any) -> list[str]:
    return sorted(json.dumps(r.record, sort_keys=True) for r in expand(mapping, table).records)


def test_a_variant_has_the_same_records_at_other_places() -> None:
    for axis in ("traits", "groups"):
        for seed in range(5):
            out = variant(TABLE, MAPPING, axis, random.Random(seed))
            assert out is not None
            new_table, new_mapping = out
            assert records(new_table, new_mapping) == records(TABLE, MAPPING)
            assert new_table.grid[0][1].text == "Sex"  # A header line does not move
    table, mapping = variant(TABLE, MAPPING, "traits", random.Random(0))  # type: ignore[misc]
    assert table.text_at(0, 0) == ""
    assert sorted(t.cells[0][0] for t in mapping.traits) == [1, 2, 3]
    assert [table.text_at(r, 0) for r in (1, 2, 3)] != ["FA", "GLS", "Mass"]


def test_no_variant_for_a_complex_mapping() -> None:
    multi = mapping_from_json(
        {
            "table": "T1",
            "groups": [{"index": 2}],
            "traits": [{"cells": [[1, "{mean}"], [2, "{sd}"]], "trait": "FA"}],
        }
    )
    assert variant(TABLE, multi, "traits", random.Random(0)) is None
    one_group = mapping_from_json(
        {"table": "T1", "groups": [{"index": 2}], "traits": [{"index": 1, "trait": "FA"}]}
    )
    assert variant(TABLE, one_group, "groups", random.Random(0)) is None  # One line cannot move
