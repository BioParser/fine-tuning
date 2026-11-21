"""Mapping induction: the table mapping that gives the label rows of a table again (stdlib only).

    uv run bioparser-induce --out-dir outputs/mappings

For each table with label rows that evidence.py links to its cells, induce() finds a mapping
(tables.py). These mappings are the silver targets of the mapping task.

1. Traits in rows or in columns: the cells of one trait share a row (traits in rows) or a column.
   The cells of one group (taxon, sex, life stage, locality) share the other line. Each gives a vote.
2. The cells of a label row give a pattern. The pattern has the index of each cell on the trait
   axis, and its offset on the group axis from the first cell (sub-columns). One pattern is one
   trait line.
3. The anchor of a label row (its first cell) gives its group line.
4. Each label value in its cell becomes a slot of the cell template: "873 ± 54.8(785 - 970)" with
   the mean 873 and the SD 54.8 gives "{mean} ± {sd}({min} - {max})".
5. A field with one value in all the label rows of the table is a field of the table. Else, a field
   with one value in each trait line is a trait field. A field with one value in each group line is
   a group field. If all the groups have the value in the same line, the field comes from that cell.

reproduce() expands the mapping and compares the records with the label rows. A label row that the
mapping cannot give again can be a value that the curator calculated (a summary of specimen
columns). It can also be a convention that differs from row to row, or a layout that a mapping
cannot express.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .coverage import _NUMBER, _canonical_numbers
from .document import Table
from .evidence import Evidence, trait_in
from .tables import (
    FIELD_COLUMNS,
    GroupLine,
    MappingError,
    TableMapping,
    TraitLine,
    canonical_field,
    clean_cell,
    compile_template,
    expand,
    mapping_to_json,
)
from .tsv import Record

# The slots of a template and their columns, in the sequence that takes a number of a cell
SLOT_COLUMNS = (
    ("mean", "verbatimTraitValue"),
    ("sd", "dispersion"),
    ("min", "measurementValue_min"),
    ("max", "measurementValue_max"),
    ("n", "individualCount"),
)
NUMBER_COLUMNS = frozenset(column for _, column in SLOT_COLUMNS)
# The fields of the mapping, in short keys. The values of the slots come from the cells.
GROUP_FIRST = ("taxon", "sex", "stage", "locality", "n", "source", "by")
TRAIT_FIRST = ("trait", "unit", "stat")
COMPARED_COLUMNS = (
    "verbatimScientificName",
    "verbatimTraitName",
    "verbatimTraitUnit",
    "individualCount",
    "measurementValue_min",
    "measurementValue_max",
    "dispersion",
    "statisticalMethod",
    "verbatimTraitValue",
    "sex",
    "lifeStage",
    "measurementDeterminedBy",
    "verbatimLocality",
    "associatedReferences",
)

_ONE_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
Pattern = tuple[tuple[int, int], ...]  # (index on the trait axis, offset on the group axis) of each cell


@dataclass
class Induction:
    mapping: TableMapping
    rows: int  # The label rows of the table
    reproduced: int = 0  # The label rows that the mapping gives again, with all their fields
    missing: int = 0  # The label rows without a record at their cells
    extra: int = 0  # The records of the mapping without a label row at their cells
    differences: Counter[str] = field(default_factory=Counter)  # column -> label rows with another value
    varying: list[str] = field(default_factory=list)  # Fields that no line of the mapping can hold

    @property
    def rate(self) -> float:
        return self.reproduced / self.rows if self.rows else 0.0


def _axes(traits_in: str, cell: tuple[int, int]) -> tuple[int, int]:
    """(index on the trait axis, index on the group axis) of a cell."""
    r, c = cell
    return (r, c) if traits_in == "rows" else (c, r)


def _short(record: Mapping[str, str], key: str) -> str:
    return " ".join(record.get(FIELD_COLUMNS[key], "").split())


def decide_traits_in(table: Table, rows: Sequence[tuple[Record, Evidence]]) -> str:
    """ "rows" if each trait is a row of the table, "columns" if each trait is a column."""
    votes: Counter[str] = Counter()
    by_trait: dict[str, list[tuple[int, int]]] = defaultdict(list)
    by_group: dict[tuple[str, ...], list[tuple[int, int]]] = defaultdict(list)
    for rec, ev in rows:
        anchor = min(ev.cells)
        by_trait[_short(rec, "trait")].append(anchor)
        by_group[tuple(_short(rec, k) for k in ("taxon", "sex", "stage", "locality"))].append(anchor)
    for anchors, same_row_vote in ((by_trait.values(), "rows"), (by_group.values(), "columns")):
        for cells in anchors:
            if len(cells) < 2:
                continue
            one_row, one_col = len({r for r, _ in cells}) == 1, len({c for _, c in cells}) == 1
            if one_row != one_col:
                other = "columns" if same_row_vote == "rows" else "rows"
                votes[same_row_vote if one_row else other] += 1
    if votes["rows"] != votes["columns"]:
        return "rows" if votes["rows"] > votes["columns"] else "columns"
    # No vote: the trait name is in the column header (traits in columns) or in the row label
    header = row_label = 0
    for rec, ev in rows:
        header += trait_in(rec, ev.header)
        row_label += trait_in(rec, ev.row_label)
    return "columns" if header > row_label else "rows"


def derive_template(text: str, record: Mapping[str, str], taken: set[str]) -> str | None:
    """The template of a cell: each value of the record in the cell becomes its slot, each other number
    becomes {_}. A category cell with the text of the value is "{text}". None if no slot fits, or if
    tables.compile_template refuses the template (a cell of a broken parse with too many numbers): the
    expander cannot read such a cell. Then the slots of the cell stay free in taken."""
    clean = clean_cell(text)
    if "{" in clean or "}" in clean:
        return None
    value = record.get("verbatimTraitValue", "")
    if (
        value
        and not _canonical_numbers(value.strip())
        and clean.casefold() == " ".join(value.split()).casefold()
    ):
        taken.add("text")
        return "{text}"

    def slot_of(token: str) -> str | None:
        canon = _canonical_numbers(token)
        return next(
            (
                s
                for s, column in SLOT_COLUMNS
                if s not in taken
                and record.get(column)
                and canon & _canonical_numbers(record[column].strip())
            ),
            None,
        )

    before = set(taken)
    parts: list[str] = []
    pos = 0
    found = False
    for m in _NUMBER.finditer(clean):
        token = m.group(0)
        parts.append(clean[pos : m.start()])
        pos = m.end()
        slot = slot_of(token)
        if slot:
            parts.append("{" + slot + "}")
            taken.add(slot)
            found = True
            continue
        glued = _split_glued(token, slot_of, taken)
        if glued:
            parts.append(glued)
            found = True
        else:
            parts.append("{_}")
    parts.append(clean[pos:])
    if not found:
        return None
    template = "".join(parts)
    try:
        compile_template(template)
    except MappingError:
        taken.intersection_update(before)
        return None
    return template


def _split_glued(token: str, slot_of: Callable[[str], str | None], taken: set[str]) -> str | None:
    """Two values that the parser joined into one token: "0.392.93" is the SD 0.39 and the min 2.93.

    A split must give two numbers with one decimal point each, and both must be values of the record.
    """
    if token.count(".") + token.count(",") < 2:
        return None
    for k in range(1, len(token)):
        left, right = token[:k], token[k:]
        if not (_ONE_NUMBER.fullmatch(left) and _ONE_NUMBER.fullmatch(right)):
            continue
        first = slot_of(left)
        if first is None:
            continue
        taken.add(first)
        second = slot_of(right)
        if second is not None:
            taken.add(second)
            return "{" + first + "}{" + second + "}"
        taken.discard(first)
    return None


def _pattern(traits_in: str, cells: Sequence[tuple[int, int]]) -> tuple[int, Pattern]:
    """The group line of a label row and the pattern of its cells."""
    axes = [_axes(traits_in, c) for c in cells]
    group = min(g for _, g in axes)
    return group, tuple(sorted((t, g - group) for t, g in axes))


def _majority(values: Sequence[str]) -> tuple[str, int]:
    """The most frequent value and its count ("" and 0 for no values)."""
    if not values:
        return "", 0
    value, count = Counter(values).most_common(1)[0]
    return value, count


def induce(table: Table, rows: Sequence[tuple[Record, Evidence]]) -> Induction:
    """The mapping of a table from its linked label rows, and its reproduction of the rows."""
    traits_in = decide_traits_in(table, rows)
    placed: list[tuple[Record, int, Pattern, tuple[str, ...]]] = []  # record, group, pattern, templates
    keyed: list[tuple[Record, tuple[tuple[int, int], ...]]] = []  # record, value cells
    for rec, ev in rows:
        taken: set[str] = set()
        row_cells: list[tuple[tuple[int, int], str]] = []
        for cell in sorted(ev.cells):
            template = derive_template(table.text_at(*cell), rec, taken) or ""
            # A cell with only n (a column "Sample size") is not a cell of the trait: n is then a field
            # of the group, from that line
            if template != "{n}" or len(ev.cells) == 1:
                row_cells.append((cell, template))
        group, pattern = _pattern(traits_in, [c for c, _ in row_cells])
        by_cell = dict(row_cells)
        templates: list[str] = []
        for t, offset in pattern:
            r, c = (t, group + offset) if traits_in == "rows" else (group + offset, t)
            templates.append(by_cell.get((r, c), ""))
        placed.append((rec, group, pattern, tuple(templates)))
        keyed.append((rec, tuple(sorted(c for c, _ in row_cells))))

    # One pattern for each anchor line of the trait axis: the most frequent. A row with another
    # pattern (a wrong link, or a calculated summary over cells) is not part of the mapping.
    by_anchor: dict[int, Counter[Pattern]] = defaultdict(Counter)
    for _, _, pattern, _ in placed:
        by_anchor[pattern[0][0]][pattern] += 1
    chosen = {anchor: counts.most_common(1)[0][0] for anchor, counts in by_anchor.items()}
    kept = [x for x in placed if x[2] == chosen[x[2][0][0]]]

    # The table template: the most frequent template of a one-cell pattern
    single = Counter(tpl[0] for _, _, p, tpl in kept if len(p) == 1 and tpl[0])
    table_template = single.most_common(1)[0][0] if single else "{mean}"

    by_pattern: dict[Pattern, list[tuple[Record, int, tuple[str, ...]]]] = defaultdict(list)
    by_group: dict[int, list[Record]] = defaultdict(list)
    for rec, group, pattern, cell_templates in kept:
        by_pattern[pattern].append((rec, group, cell_templates))
        by_group[group].append(rec)

    table_fields: dict[str, str] = {}
    trait_fields: dict[Pattern, dict[str, str]] = {p: {} for p in by_pattern}
    group_fields: dict[int, dict[str, str]] = {g: {} for g in by_group}
    group_cells: dict[int, dict[str, int]] = {g: {} for g in by_group}
    varying: list[str] = []
    n_from_cells = {id(rec) for rec, _, _, tpls in kept if any("{n}" in tpl for tpl in tpls)}
    for key in (*GROUP_FIRST, *TRAIT_FIRST):
        # SD or SE goes with a dispersion: the rows without one do not decide the method. The rows
        # whose cells give n do not decide the field n.
        def counts(rec: Record, key: str = key) -> bool:
            if key == "stat":
                return bool(rec.get("dispersion"))
            return key != "n" or id(rec) not in n_from_cells

        values = [_short(rec, key) for rec, _, _, _ in kept if counts(rec)]
        if not any(values):
            continue
        table_value, table_agree = _majority(values)
        per_trait = {
            p: _majority([_short(rec, key) for rec, _, _ in items if counts(rec)])
            for p, items in by_pattern.items()
        }
        per_group = {
            g: _majority([_short(rec, key) for rec in items if counts(rec)]) for g, items in by_group.items()
        }
        trait_agree = sum(n for _, n in per_trait.values())
        group_agree = sum(n for _, n in per_group.values())
        # The level that gives the most rows their value. A tie: the table, then the usual level.
        levels = [(table_agree, 2, "table")]
        levels.append((trait_agree, 1 if key in TRAIT_FIRST else 0, "trait"))
        levels.append((group_agree, 1 if key in GROUP_FIRST else 0, "group"))
        best_agree, _, level = max(levels)
        if best_agree < len(values):
            varying.append(key)  # Some rows have another value: they are not reproduced
        if level == "table":
            if table_value:
                table_fields[key] = table_value
        elif level == "trait":
            for p, (v, _) in per_trait.items():
                if v:
                    trait_fields[p][key] = v
        else:
            group_values = {g: v for g, (v, _) in per_group.items()}
            line = _from_line(table, traits_in, group_values, key)
            for g, v in group_values.items():
                if not v:
                    continue
                if line is not None:
                    group_cells[g][key] = line
                else:
                    group_fields[g][key] = v

    traits = []
    for pattern, items in sorted(by_pattern.items()):
        cells = []
        for i, (t, offset) in enumerate(pattern):
            tcounts = Counter(tpls[i] for _, _, tpls in items if tpls[i])
            template = tcounts.most_common(1)[0][0] if tcounts else ""
            cells.append((t, "" if template == table_template else template, offset))
        traits.append(TraitLine(tuple(cells), trait_fields[pattern]))
    # A group whose one-cell values have another form than the table template gets its own template
    # (for example the column of a reference range "{min}-{max}" next to columns of one value)
    group_templates: dict[int, str] = {}
    one_cell: dict[int, list[str]] = defaultdict(list)
    for _, group, pattern, tpls in kept:
        if len(pattern) == 1:
            one_cell[group].append(tpls[0])
    for g, group_tpls in one_cell.items():
        tally = Counter(t for t in group_tpls if t)
        if tally:
            template, count = tally.most_common(1)[0]
            if template != table_template and count * 2 > len(group_tpls):
                group_templates[g] = template
    groups = [
        GroupLine(g, group_fields[g], group_cells[g], group_templates.get(g, "")) for g in sorted(by_group)
    ]
    mapping = TableMapping(
        table=table.id,
        traits_in=traits_in,
        template=table_template,
        fields=table_fields,
        traits=traits,
        groups=groups,
    )
    result = Induction(mapping=mapping, rows=len(rows), varying=varying)
    reproduce(result, table, keyed)
    return result


def _from_line(table: Table, traits_in: str, per_group: Mapping[int, str], key: str) -> int | None:
    """The line on the trait axis whose cell has the value of each group (as the expander reads the
    cell: clean_cell and canonical_field), or None. One group alone does not make a line."""
    groups = [(g, v) for g, v in per_group.items() if v]
    if len(groups) < 2:
        return None
    column = FIELD_COLUMNS[key]
    length = table.n_rows if traits_in == "rows" else table.n_cols
    for line in range(length):
        ok = True
        for g, value in groups:
            r, c = (line, g) if traits_in == "rows" else (g, line)
            if canonical_field(column, clean_cell(table.text_at(r, c))) != canonical_field(column, value):
                ok = False
                break
        if ok:
            return line
    return None


def _same(column: str, a: str, b: str) -> bool:
    a, b = canonical_field(column, a), canonical_field(column, b)
    if a == b:
        return True
    if column in NUMBER_COLUMNS and a and b:
        try:
            return Decimal(a.replace(",", ".")).normalize() == Decimal(b.replace(",", ".")).normalize()
        except InvalidOperation:
            return False
    return False


def reproduce(
    result: Induction, table: Table, rows: Sequence[tuple[Record, tuple[tuple[int, int], ...]]]
) -> None:
    """Expand the mapping, and compare its records with the label rows at the same value cells.

    rows: each label row with the cells of its values (the evidence cells without a cell of only n).
    """
    expansion = expand(result.mapping, table)
    made = {tuple(sorted(rec.cells)): rec.record for rec in expansion.records}
    labels = {cells: rec for rec, cells in rows}
    for cells, rec in labels.items():
        got = made.get(cells)
        if got is None:
            result.missing += 1
            continue
        wrong = [c for c in COMPARED_COLUMNS if not _same(c, rec.get(c, ""), got.get(c, ""))]
        result.differences.update(wrong)
        result.reproduced += not wrong
    # Two label rows on the same cells count as one place (the second one cannot be reproduced)
    result.missing += len(rows) - len(labels)
    result.extra = sum(cells not in labels for cells in made)


@dataclass
class TableResult:
    article: str
    table: str
    rows: int
    reproduced: int
    missing: int
    extra: int
    differences: dict[str, int]
    varying: list[str]
    mapping: dict[str, Any]


def induce_articles(links_path: Path) -> list[TableResult]:
    """Induce the mappings of all the linked tables of links.jsonl (bioparser-evidence)."""
    from .document import load_document

    by_table: dict[tuple[str, str], list[tuple[Record, Evidence]]] = defaultdict(list)
    paths: dict[str, Path] = {}
    with links_path.open(encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            ev = item["evidence"]
            if item["excluded"] is not None or ev["kind"] != "table":
                continue
            paths[item["article"]] = Path(item["path"])
            evidence = Evidence(**{**ev, "cells": tuple(tuple(c) for c in ev["cells"])})
            by_table[(item["article"], ev["table"])].append((item["record"], evidence))
    out: list[TableResult] = []
    docs: dict[str, Any] = {}
    for (article, table_id), rows in sorted(by_table.items()):
        if article not in docs:
            docs[article] = load_document(paths[article], key=article)
        result = induce(docs[article].table(table_id), rows)
        out.append(
            TableResult(
                article=article,
                table=table_id,
                rows=result.rows,
                reproduced=result.reproduced,
                missing=result.missing,
                extra=result.extra,
                differences=dict(result.differences.most_common()),
                varying=result.varying,
                mapping=mapping_to_json(result.mapping),
            )
        )
    return out


def summary(results: Sequence[TableResult]) -> dict[str, Any]:
    rows = sum(r.rows for r in results)
    reproduced = sum(r.reproduced for r in results)
    differences: Counter[str] = Counter()
    for r in results:
        differences.update(r.differences)
    good = [r for r in results if r.rows and r.reproduced / r.rows >= 0.9]
    return {
        "tables": len(results),
        "label_rows": rows,
        "reproduced": reproduced,
        "reproduced_share": round(reproduced / rows, 4) if rows else None,
        "missing": sum(r.missing for r in results),
        "extra": sum(r.extra for r in results),
        "tables_at_90": len(good),
        "rows_in_tables_at_90": sum(r.rows for r in good),
        "differences": dict(differences.most_common()),
        "varying_fields": dict(Counter(f for r in results for f in r.varying).most_common()),
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Induce the table mappings of the linked label rows.")
    ap.add_argument("--links", type=Path, default=Path("outputs/evidence/links.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/mappings"))
    args = ap.parse_args(argv)
    results = induce_articles(args.links)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "mappings.jsonl").open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    s = summary(results)
    (args.out_dir / "summary.json").write_text(json.dumps(s, indent=2))
    print(
        f"{s['tables']} tables, {s['label_rows']} label rows: reproduced {s['reproduced']} "
        f"({s['reproduced_share']}); missing {s['missing']}; extra records {s['extra']}"
    )
    print(f"tables with 90% or more: {s['tables_at_90']} ({s['rows_in_tables_at_90']} label rows)")
    print(f"fields with another value: {s['differences']}")
    print(f"fields that no line can hold: {s['varying_fields']}")


if __name__ == "__main__":
    main()
