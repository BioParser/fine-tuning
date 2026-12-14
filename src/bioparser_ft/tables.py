"""Table mappings: the model decides the structure of a table, and code copies the values (stdlib only).

A mapping (TableMapping) tells, for one table of the document model (document.py):

* ``traits_in``: ``"rows"`` (each trait is a row, and each group of records is a column, for example
  one column for each species) or ``"columns"`` (each trait is a column, and each group is a row);
* the trait lines: for each trait, its cells (the index of the row or column, and the template of
  the cell) and its fields (for example the unit);
* the group lines: for each group, its index and its fields (taxon, sex, life stage, locality, n,
  source), as text, or from a cell of the line ("from");
* the fields of all the records of the table.

expand() makes one record for each trait and each group. The values come from the cells, through
the template of each cell (parse_cell). So each record has its evidence: the page, the table, and the
cells with their text. A record cannot contain a number that is not in its cells.

A template has slots for the numbers: ``{mean}``, ``{sd}``, ``{min}``, ``{max}``, ``{n}``, and ``{_}``
for a number to skip, and ``{text}`` for a category ("Insectivore"). For example
``"{mean} ± {sd} ({min}-{max}) {n}"``. Alternatives for the cells of mixed forms are separated by
``||``: ``"{mean} ({min}-{max}) {n} || {mean}"``. A dash, a space or "±" in a template accepts all its forms in
the cell ("-", "–", "—", "−"). The values are copied as the cell writes them.

The fields use the short keys of schema.OUTPUT_KEYS: taxon, trait, unit, n, min, max, disp, stat,
value, sex, stage, by, locality and source. sciname and traitname are the accepted names
(scientificName, traitName). ``"pool": true`` makes one summary record of the specimen values of each
group (pool_records). expand(..., verbatim=True) keeps the fields as the article writes them (the ETS
form of docs/annotation.md section 6). The default gives the forms of the delivered labels.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from functools import lru_cache
from typing import Any

from .document import Table
from .schema import CANONICAL_VALUES, OUTPUT_KEYS
from .tsv import canonicalize

# The fields that a mapping can set. "ref" (the citation of the article) and "rank" (a rule on the
# name) do not come from a table.
FIELD_COLUMNS: Mapping[str, str] = {
    **{short: column for column, short in OUTPUT_KEYS.items() if short not in ("ref", "rank")},
    # The accepted names (docs/annotation.md section 6): from a rule, or from the gold set
    "sciname": "scientificName",
    "traitname": "traitName",
}
SLOT_FIELDS: Mapping[str, str] = {
    "mean": "verbatimTraitValue",
    "sd": "dispersion",
    "min": "measurementValue_min",
    "max": "measurementValue_max",
    "n": "individualCount",
    "text": "verbatimTraitValue",
}
_SLOT_KEYS = {slot: OUTPUT_KEYS[column] for slot, column in SLOT_FIELDS.items()}  # "sd" -> "disp"
_SLOT = re.compile(r"\{(mean|sd|min|max|n|text|_)\}")
# A number of a template: optional minus sign, thousands groups ("1,234.5"), or one decimal separator.
# A number with two decimal points is two numbers that the parser joined: "0.392.93" is "0.39" and "2.93" ({sd}{min}).
_NUMBER = r"[-−]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)"
_DASHES = "-–—−‒"
# A cell with one of these texts has no value: skip it
EMPTY_CELLS = frozenset({"", "-", "–", "—", "−", "na", "n/a", "nd", "n.d.", "?", "/", "x", "…", "..."})
# Marks after a value: footnote superscripts ("^a", "^{a}", "^1" after digits/parens) and asterisks/daggers.
# Preserves tooth/unit exponents ("M^2-M^2"), ordinals ("2^nd"), and trailing punctuation ("41.3^a-45.2", "(38.0-45.2^a)").
_MARKS = re.compile(
    r"\^(?!\{?(?:st|nd|rd|th)\}?(?![A-Za-z]))"
    r"(?:\{(?:[A-Za-z]{1,2}(?:,[A-Za-z]{1,2})*|[*†‡§¶#]+|\d{1,2})\}"
    r"|[A-Za-z]{1,2}(?:,[A-Za-z]{1,2})*(?![A-Za-z0-9])"
    r"|[*†‡§¶#]+"
    r"|(?<=[0-9)\]]\^)\d{1,2}(?![0-9A-Za-z]))"
    r"|[*†‡§¶]+"
)
TRAITS_IN = ("rows", "columns")
MAX_LINES = 100_000
# The limits of a template and of a value cell. A number slot can take any part of a run of digits,
# so many slots on a long cell give a very slow regex search: a model output must not stop a run.
MAX_SLOTS = 8  # In one alternative of a template
MAX_GLUED_SLOTS = 2  # Slots without a separator between them, for example {sd}{min} for "0.392.93"
MAX_GLUED_PAIRS = 1  # At most one glued slot pair per alternative (prevents polynomial ReDoS)
MAX_TEMPLATE_CHARS = 256  # Cap template length against ReDoS and cache abuse
MAX_TEMPLATE_ALTERNATIVES = 8  # Cap '||' alternatives in one template
MAX_VALUE_CELL_CHARS = 200  # A longer cell is not a value cell: parse_cell does not read it


# The codes that tables use for a sex or a life stage. The labels use the words (schema.CANONICAL_VALUES).
CELL_CODES: Mapping[str, Mapping[str, str]] = {
    "sex": {
        "f": "Female",
        "m": "Male",
        "♀": "Female",
        "♂": "Male",
        "♀♀": "Female",
        "♂♂": "Male",
        "fem.": "Female",
    },
    "lifeStage": {"ad.": "Adult", "ad": "Adult", "juv.": "Juvenile", "juv": "Juvenile", "subad.": "Subadult"},
}


def canonical_field(column: str, value: str) -> str:
    """The form of a value that the labels use: "F" -> "Female", "males" -> "Male", "sd" -> "SD"."""
    value = " ".join(value.split())
    value = CELL_CODES.get(column, {}).get(value.casefold(), value)
    return canonicalize(column, value)


# The ETS words of the codes (docs/annotation.md section 6): "F" -> "female", "juv." -> "juvenile"
ETS_CODES: Mapping[str, Mapping[str, str]] = {
    column: {code: word.lower() for code, word in codes.items()} for column, codes in CELL_CODES.items()
}


_SUPERSCRIPTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_ORDINAL = re.compile(r"(?<=\d)\^\{?(st|nd|rd|th)\}?(?![A-Za-z])", re.IGNORECASE)
_LABEL_UNIT = re.compile(r"\s*[\(\[]\s*(?:mm|cm|m|mg|g|kg|ml|Hz|kHz|ms|s|%|°C|N/m\S*)\s*[\)\]]\s*$")


def script_digits(text: str) -> str:
    """The superscripts and subscripts that document.inline_text writes with ^ and _, as characters:
    "CM^3L" -> "CM³L" and "CM_3L" -> "CM₃L"."""
    text = re.sub(r"\^(\d+)", lambda m: m.group(1).translate(_SUPERSCRIPTS), text)
    return re.sub(r"_(\d+)", lambda m: m.group(1).translate(_SUBSCRIPTS), text)


def plain_label(text: str) -> str:
    """A label as the article writes it, with its superscripts and subscripts (script_digits). The
    label keeps ordinal suffixes ("2^nd" -> "2nd"), has no footnote marks, no unit at the end
    ("FA (mm)" -> "FA") and no "$" of the formulas of the parser ("$M^2M^2$" -> "M²M²")."""
    text = _ORDINAL.sub(r"\1", script_digits(text).replace("$", ""))
    return _LABEL_UNIT.sub("", " ".join(_MARKS.sub("", text).split()))


def verbatim_field(column: str, value: str) -> str:
    """The value as the article writes it. Only a code of a sex or a life stage becomes its ETS word."""
    value = " ".join(value.split())
    return ETS_CODES.get(column, {}).get(value.casefold(), value)


class MappingError(ValueError):
    """A mapping that does not agree with its table, or with the schema."""


def _literal(text: str) -> str:
    """The regex of the text between two slots. Spaces are optional, also around punctuation."""
    out: list[str] = []

    def add(piece: str) -> None:
        if not (piece == r"\s*" and out and out[-1].endswith(r"\s*")):
            out.append(piece)

    for ch in text:
        if ch.isspace():
            add(r"\s*")
        elif ch in _DASHES:
            add(r"\s*")
            add(f"[{_DASHES}]")
            add(r"\s*")
        elif ch == "±":
            add(r"\s*")
            add(r"(?:±|\+/-|\+-)")
            add(r"\s*")
        elif ch.isalnum():
            out.append(re.escape(ch))
        else:
            add(r"\s*")
            out.append(re.escape(ch))
            add(r"\s*")
    return "".join(out)


@lru_cache(maxsize=4096)
def compile_template(template: str) -> re.Pattern[str]:
    """The regex of a cell template. Raises MappingError for an unknown or repeated slot."""
    if len(template) > MAX_TEMPLATE_CHARS:
        raise MappingError(f"template is longer than {MAX_TEMPLATE_CHARS} characters")
    leftover = _SLOT.sub("", template)
    if "{" in leftover or "}" in leftover:
        raise MappingError(f"template {template!r} has an unknown slot")
    if not _SLOT.search(template):
        raise MappingError(f"template {template!r} has no slot")
    parts: list[str] = []
    seen: set[str] = set()
    pos = 0
    glued = 0
    glued_pairs = 0
    for slots, m in enumerate(_SLOT.finditer(template), start=1):
        between = template[pos : m.start()]
        # Empty separators and numeric/punctuation-only separators (e.g. "1", ".", ",") overlap _NUMBER
        # and can cause exponential regex backtracking if chained across multiple slots.
        overlaps_number = not between or (bool(between.strip()) and not between.strip("0123456789., \t\r\n"))
        if pos and overlaps_number:
            glued += 1
            if glued == 2:
                glued_pairs += 1
        else:
            glued = 1
        if slots > MAX_SLOTS or glued > MAX_GLUED_SLOTS or glued_pairs > MAX_GLUED_PAIRS:
            raise MappingError(
                f"template {template!r} has more than {MAX_SLOTS} slots, more than "
                f"{MAX_GLUED_SLOTS} slots without a separator (or with a numeric separator), "
                f"or more than {MAX_GLUED_PAIRS} glued pair"
            )
        # Only spaces between two slots: the cell must have a space there (the numbers stay apart)
        parts.append(r"\s+" if pos and between and not between.strip() else _literal(between))
        name = m.group(1)
        if name in seen and name != "_":
            raise MappingError(f"template {template!r} has the slot {{{name}}} two times")
        seen.add(name)
        if name == "_":
            parts.append(f"(?:{_NUMBER}|[{_DASHES}])")  # A number to skip, or a dash (no value)
        elif name == "text":
            parts.append(r"(?P<text>.+?)")
        else:
            parts.append(f"(?P<{name}>{_NUMBER})")
        pos = m.end()
    parts.append(_literal(template[pos:]))
    return re.compile(r"\s*" + "".join(parts) + r"\s*", re.IGNORECASE)


def clean_cell(text: str) -> str:
    """The cell text without footnote marks and with single spaces: "41.3^a *" -> "41.3"."""
    return " ".join(_MARKS.sub("", text).split())


def is_empty_cell(text: str) -> bool:
    return clean_cell(text).casefold() in EMPTY_CELLS


ALTERNATIVE = "||"  # Template alternatives: "{mean} ({min}-{max}) {n} || {mean}"


def template_alternatives(template: str) -> list[str]:
    """The alternatives of a template, in their sequence."""
    if len(template) > MAX_TEMPLATE_CHARS:
        raise MappingError(f"template is longer than {MAX_TEMPLATE_CHARS} characters")
    alts = [t.strip() for t in template.split(ALTERNATIVE) if t.strip()]
    if len(alts) > MAX_TEMPLATE_ALTERNATIVES:
        raise MappingError(f"template has more than {MAX_TEMPLATE_ALTERNATIVES} alternatives")
    return alts


def check_template(template: str) -> None:
    """Raise MappingError if an alternative of the template is not valid."""
    alternatives = template_alternatives(template)
    if not alternatives:
        raise MappingError(f"template {template!r} has no slot")
    for alternative in alternatives:
        compile_template(alternative)


def parse_cell(text: str, template: str) -> dict[str, str] | None:
    """The slot values of a cell, as the cell writes them, or None if the cell fits no alternative of
    the template. The first alternative that fits gives the values."""
    clean = clean_cell(text)
    if len(clean) > MAX_VALUE_CELL_CHARS:
        return None
    for alternative in template_alternatives(template):
        m = compile_template(alternative).fullmatch(clean)
        if m is not None:
            return {k: v.strip() for k, v in m.groupdict().items() if v is not None and v.strip()}
    return None


@dataclass(frozen=True)
class TraitLine:
    """One trait and its cells. Each cell is (index, template, offset). The index is the row or the
    column of the trait. The template "" is the template of the table. The offset is on the group
    axis: it gives a value in a sub-column (or a sub-row) of the group. For example, the columns
    "x̄ | min | max | SD" under each region are the offsets 0, 1, 2 and 3."""

    cells: tuple[tuple[int, str, int], ...]
    fields: Mapping[str, str]  # trait, unit, stat, and other fields (for example sex for a column "Males")
    # Fields from a cell of the trait line: field -> the index on the group axis ("n" in its own column)
    from_cells: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class GroupLine:
    """One group of records: its index, its fields as text, and its fields from a cell of its line."""

    index: int
    fields: Mapping[str, str] = field(default_factory=dict)
    cells: Mapping[str, int] = field(default_factory=dict)  # field -> the index on the trait axis
    template: str = ""  # The template of the cells of this group ("" = the template of the trait or table)
    # More cells of this group for each trait cell: (offset on the group axis, template). For example a
    # source with the columns "mean ± SD | min - max (n)": the second column is the extra cell (1, ...).
    extra: tuple[tuple[int, str], ...] = ()


@dataclass
class TableMapping:
    table: str  # The table id ("T3")
    records: bool = True  # False: the table has no trait values (localities, sequences, statistics)
    traits_in: str = "rows"
    template: str = "{mean}"
    fields: Mapping[str, str] = field(default_factory=dict)
    traits: list[TraitLine] = field(default_factory=list)
    groups: list[GroupLine] = field(default_factory=list)
    pool: bool = False  # True: one summary record of the specimen values of each group (pool_records)


@dataclass(frozen=True)
class CellRecord:
    """One record of a table, with its evidence."""

    record: dict[str, str]  # ETS columns (full names)
    table: str
    page: int
    cells: tuple[tuple[int, int], ...]  # (row, column) of the value cells
    text: str  # The texts of the value cells (" | ")


@dataclass
class Expansion:
    records: list[CellRecord] = field(default_factory=list)
    empty_cells: int = 0
    outside: int = 0  # Trait cells that are outside the table for a group
    failed: list[tuple[int, int, str, str]] = field(default_factory=list)  # row, column, text, template


def _check_fields(fields: Any, where: str) -> dict[str, str]:
    if not isinstance(fields, Mapping):
        raise MappingError(f"{where}: the fields must be an object")
    out: dict[str, str] = {}
    for key, value in fields.items():
        if key not in FIELD_COLUMNS:
            raise MappingError(f"{where}: unknown field {key!r} (use {sorted(FIELD_COLUMNS)})")
        if not isinstance(value, str | int | float):
            raise MappingError(f"{where}: the field {key!r} must be a text")
        out[key] = str(value).strip()
    return out


def _index(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < MAX_LINES:
        raise MappingError(f"{where}: {value!r} is not a line index")
    return value


def mapping_from_json(data: Mapping[str, Any]) -> TableMapping:
    """Read a mapping from its JSON form. Raises MappingError for a mapping that does not agree with
    the schema. check_mapping() then checks it against its table.

    {"table": "T6", "traits_in": "rows", "template": "{mean} ± {sd}({min}-{max})",
     "fields": {"stat": "SD", "source": "Original study"},
     "groups": [{"index": 1, "taxon": "Bassaricyon gabbii", "n": "13"}]
              or [{"lines": [2, 40], "from": {"taxon": 0, "sex": 1}}],
     "traits": [{"index": 2, "trait": "total length", "unit": "mm"},
                {"cells": [[3, "{mean}"], [4, "{sd}"]], "trait": "Forearm length (FA)"}]}
    """
    if not isinstance(data, Mapping):
        raise MappingError("a mapping must be a JSON object")
    table = data.get("table")
    if not isinstance(table, str) or not table:
        raise MappingError("the mapping has no table id")
    if data.get("records", True) is False:
        return TableMapping(table=table, records=False)
    traits_in = data.get("traits_in", "rows")
    if traits_in not in TRAITS_IN:
        raise MappingError(f"traits_in must be one of {TRAITS_IN}")
    template = data.get("template", "{mean}")
    if not isinstance(template, str):
        raise MappingError("the template must be a text")
    check_template(template)
    pool = data.get("pool", False)
    if not isinstance(pool, bool):
        raise MappingError("pool must be true or false")
    mapping = TableMapping(
        table=table,
        traits_in=traits_in,
        template=template,
        fields=_check_fields(data.get("fields", {}), "fields"),
        pool=pool,
    )
    for key in ("traits", "groups"):
        if not isinstance(data.get(key, []), list):
            raise MappingError(f"{key} must be a list")
    for i, raw in enumerate(data.get("traits", [])):
        where = f"traits[{i}]"
        if not isinstance(raw, Mapping):
            raise MappingError(f"{where} must be an object")
        if "cells" in raw:
            if not isinstance(raw["cells"], list):
                raise MappingError(f"{where}: cells must be a list")
            cells: list[tuple[int, str, int]] = []
            for item in raw["cells"]:
                if not isinstance(item, Sequence) or isinstance(item, str) or len(item) not in (1, 2, 3):
                    raise MappingError(
                        f"{where}: a cell is [index], [index, template] or [index, template, offset]"
                    )
                cell_template = str(item[1]) if len(item) >= 2 else ""
                offset = _index(item[2], where) if len(item) == 3 else 0
                if cell_template:
                    check_template(cell_template)
                cells.append((_index(item[0], where), cell_template, offset))
        else:
            cell_template = str(raw.get("template", ""))
            if cell_template:
                check_template(cell_template)
            cells = [(_index(raw.get("index"), where), cell_template, 0)]
        rest = {k: v for k, v in raw.items() if k not in ("index", "cells", "template", "from")}
        trait_from = raw.get("from", {})
        if not isinstance(trait_from, Mapping):
            raise MappingError(f"{where}: from must be an object")
        for key in trait_from:
            if key not in FIELD_COLUMNS:
                raise MappingError(f"{where}: unknown field {key!r} in from")
        trait_cells = {key: _index(value, where) for key, value in trait_from.items()}
        mapping.traits.append(TraitLine(tuple(cells), _check_fields(rest, where), trait_cells))
    for i, raw in enumerate(data.get("groups", [])):
        where = f"groups[{i}]"
        if not isinstance(raw, Mapping):
            raise MappingError(f"{where} must be an object")
        source = raw.get("from", {})
        if not isinstance(source, Mapping):
            raise MappingError(f"{where}: from must be an object")
        from_cells: dict[str, int] = {}
        for key, value in source.items():
            if key not in FIELD_COLUMNS:
                raise MappingError(f"{where}: unknown field {key!r} in from")
            from_cells[key] = _index(value, where)
        literal = _check_fields(
            {
                k: v
                for k, v in raw.items()
                if k not in ("index", "lines", "from", "skip", "template", "extra")
            },
            where,
        )
        extra_raw = raw.get("extra", [])
        if not isinstance(extra_raw, list):
            raise MappingError(f"{where}: extra must be a list of [offset, template]")
        extra: list[tuple[int, str]] = []
        for item in extra_raw:
            if not isinstance(item, list) or len(item) != 2 or not isinstance(item[1], str):
                raise MappingError(f"{where}: an extra cell is [offset, template]")
            check_template(item[1])
            extra.append((_index(item[0], where), item[1]))
        group_template = raw.get("template", "")
        if not isinstance(group_template, str):
            raise MappingError(f"{where}: the template must be a text")
        if group_template:
            check_template(group_template)
        if "lines" in raw:
            lines = raw["lines"]
            if not isinstance(lines, Sequence) or len(lines) != 2:
                raise MappingError(f"{where}: lines is [first, last]")
            first, last = _index(lines[0], where), _index(lines[1], where)
            skip_list = raw.get("skip", [])
            if not isinstance(skip_list, list):
                raise MappingError(f"{where}: skip must be a list")
            skip = {_index(s, where) for s in skip_list}
            for line in range(first, last + 1):
                if line not in skip:
                    mapping.groups.append(GroupLine(line, literal, from_cells, group_template, tuple(extra)))
        else:
            mapping.groups.append(
                GroupLine(_index(raw.get("index"), where), literal, from_cells, group_template, tuple(extra))
            )
    if not mapping.traits:
        raise MappingError("a mapping with records needs at least one trait")
    if not mapping.groups:
        raise MappingError("a mapping with records needs at least one group")
    return mapping


def mapping_to_json(mapping: TableMapping) -> dict[str, Any]:
    """The JSON form of a mapping. Consecutive groups with the same fields are one range ("lines")."""
    if not mapping.records:
        return {"table": mapping.table, "records": False}
    traits = []
    for t in mapping.traits:
        if len(t.cells) == 1 and t.cells[0][2] == 0:
            index, template, _ = t.cells[0]
            item: dict[str, Any] = {"index": index, **t.fields}
            if template:
                item["template"] = template
        else:
            item = {
                "cells": [[i, tpl, off] if off else [i, tpl] if tpl else [i] for i, tpl, off in t.cells],
                **t.fields,
            }
        if t.from_cells:
            item["from"] = dict(t.from_cells)
        traits.append(item)
    groups: list[dict[str, Any]] = []
    # Consecutive groups with the same fields are one range: {"lines": [first, last], ...}
    runs: list[list[GroupLine]] = []
    for g in mapping.groups:
        last = runs[-1][-1] if runs else None
        same = last is not None and (g.fields, g.cells, g.template, g.extra) == (
            last.fields,
            last.cells,
            last.template,
            last.extra,
        )
        if last is not None and same and g.index == last.index + 1:
            runs[-1].append(g)
        else:
            runs.append([g])
    for run in runs:
        first = run[0]
        item = {"lines": [first.index, run[-1].index]} if len(run) > 1 else {"index": first.index}
        item.update(first.fields)
        if first.cells:
            item["from"] = dict(first.cells)
        if first.template:
            item["template"] = first.template
        if first.extra:
            item["extra"] = [[off, tpl] for off, tpl in first.extra]
        groups.append(item)
    out: dict[str, Any] = {
        "table": mapping.table,
        "traits_in": mapping.traits_in,
        "template": mapping.template,
    }
    if mapping.fields:
        out["fields"] = dict(mapping.fields)
    if mapping.pool:
        out["pool"] = True
    out["groups"] = groups
    out["traits"] = traits
    return out


def check_mapping(mapping: TableMapping, table: Table) -> None:
    """Raise MappingError if an index of the mapping is not in its table."""
    if mapping.table != table.id:
        raise MappingError(f"the mapping is for {mapping.table}, not for {table.id}")
    if not mapping.records:
        return
    trait_axis, group_axis = (
        (table.n_rows, table.n_cols) if mapping.traits_in == "rows" else (table.n_cols, table.n_rows)
    )
    for g in mapping.groups:
        if g.index >= group_axis:
            raise MappingError(f"group line {g.index} is not in {table.id} ({group_axis} lines)")
    first_group = min((g.index for g in mapping.groups), default=0)
    for t in mapping.traits:
        for index, _, offset in t.cells:
            if index >= trait_axis:
                raise MappingError(f"trait line {index} is not in {table.id} ({trait_axis} lines)")
            if first_group + offset >= group_axis:
                raise MappingError(f"the offset {offset} of trait line {index} is not in {table.id}")
        for key, index in t.from_cells.items():
            if index >= group_axis:
                raise MappingError(
                    f"the field {key!r} of trait line {t.cells[0][0]}: line {index} is not in {table.id}"
                )
    for g in mapping.groups:
        for key, index in g.cells.items():
            if index >= trait_axis:
                raise MappingError(f"the field {key!r} of group {g.index}: line {index} is not in {table.id}")


_VALUE_CHARS = frozenset("0123456789.,±()[]–—−-")


def is_value_text(text: str) -> bool:
    """True for the text of a value cell ("12.5", "40 ± 2 (38-42)"): digits and value marks only."""
    return any(c.isdigit() for c in text) and all(c in _VALUE_CHARS or c.isspace() for c in text)


# The words of the name of a statistic in a label ("Mean ± SD", "x̄ (min-max)", "n"): such a label
# tells the form of the values, not the trait
STATISTIC_WORDS = frozenset(
    {"mean", "x", "average", "sd", "se", "sem", "std", "range", "min", "max", "minimum", "maximum"}
    | {"n", "cv", "median", "standard", "deviation", "error", "of", "the"}
)


def qualifies_values(label: str) -> bool:
    """True for a label that tells the group or the form of the values of a line, not its trait: a
    sex or a life stage ("♀♀", "M", "adults") or the name of a statistic ("Mean ± SD")."""
    word = label.casefold()
    if any(word in CANONICAL_VALUES[c] or word in CELL_CODES[c] for c in ("sex", "lifeStage")):
        return True
    tokens = re.findall(r"[^\W\d_]+", word.replace(".", ""))
    return bool(tokens) and all(t in STATISTIC_WORDS for t in tokens)


def trait_label(mapping: TableMapping, table: Table, trait: TraitLine) -> str:
    """The label of a trait line as the article writes it (plain_label). This is the last text of
    the line before the first group line, or "" if there is no text.

    * A text after the trait name that tells the sex or the statistic of the values ("FA | ♀♀",
      "ML | Mean ± SD") is not the label.
    * A number before the label is the number of the line ("1 | Head and body length").
    * A trait with cells in more lines (a line "Mean ± SD" and a line "Range") has its label in one of
      them: the first line with a label that is not a statistic gives it.
    """
    first = min((g.index for g in mapping.groups), default=0)
    fallback = ""
    for index in dict.fromkeys(i for i, _, _ in trait.cells):
        if mapping.traits_in == "rows":
            texts = [table.text_at(index, c) for c in range(min(first, table.n_cols))]
        else:
            texts = [table.text_at(r, index) for r in range(min(first, table.n_rows))]
        labels: list[str] = []
        for text in texts:
            if is_value_text(text.strip()):
                if not labels and text.strip().isdigit():
                    continue
                break  # A value: the header of the line ends before it
            if label := plain_label(text):
                labels.append(label)
        names = [label for label in labels if not qualifies_values(label)]
        if names:
            return names[-1]
        fallback = fallback or (labels[-1] if labels else "")
    return fallback


def _position(mapping: TableMapping, trait_line: int, group_line: int) -> tuple[int, int]:
    return (trait_line, group_line) if mapping.traits_in == "rows" else (group_line, trait_line)


def expand(mapping: TableMapping, table: Table, *, verbatim: bool = False) -> Expansion:
    """Make the records of a table from its mapping. Each record has the cells of its values.

    verbatim: the fields as the article writes them (verbatim_field, the ETS form). Without it, the
    fields get the forms of the delivered labels (canonical_field, for the silver targets). With it,
    a trait without a "trait" field gets the label of its line (trait_label).
    """
    check_mapping(mapping, table)
    form = verbatim_field if verbatim else canonical_field
    labels: dict[int, str] = {}  # The label of each trait without a "trait" field (verbatim)
    lines: list[int] = []  # The trait line of each record, for pool_records
    out = Expansion()
    if not mapping.records:
        return out
    # A merged cell over two groups (for example one value for both sexes) gives one record: the
    # record of the first group. used has the cells of each trait with their template: two groups can
    # read two values of one cell ("37.30 / 37.28": one specimen in each position) with two templates.
    used: set[tuple[int, tuple[int, int], str]] = set()
    for group in mapping.groups:
        group_fields = dict(group.fields)
        for key, index in group.cells.items():
            r, c = _position(mapping, index, group.index)
            text = clean_cell(table.text_at(r, c))
            if text:
                group_fields[key] = text
        for t, trait in enumerate(mapping.traits):
            slots: dict[str, str] = {}
            cells: list[tuple[int, int]] = []
            texts: list[str] = []
            read: list[tuple[tuple[int, int], str]] = []
            positions = [(index, tpl, offset) for index, tpl, offset in trait.cells]
            positions += [
                (index, tpl, offset + off) for index, _, offset in trait.cells for off, tpl in group.extra
            ]
            for index, cell_template, offset in positions:
                r, c = _position(mapping, index, group.index + offset)
                if r >= table.n_rows or c >= table.n_cols:
                    out.outside += 1  # A sub-column of the last group that the table does not have
                    continue
                cell = table.grid[r][c]
                origin = (cell.row, cell.col)
                if is_empty_cell(cell.text):
                    out.empty_cells += 1
                    continue
                # The template of the cell of the trait, else of the group, else of the table
                template = cell_template or group.template or mapping.template
                if (t, origin, template) in used:
                    continue  # The same cell and template for one trait: one record
                values = parse_cell(cell.text, template)
                if values is None:
                    out.failed.append((r, c, cell.text, template))
                    continue
                for key, value in values.items():
                    slots.setdefault(key, value)
                cells.append(origin)
                texts.append(cell.text)
                read.append((origin, template))
            if not slots:
                continue
            used.update((t, cell, template) for cell, template in read)
            trait_fields = dict(trait.fields)
            for key, index in trait.from_cells.items():
                r, c = _position(mapping, trait.cells[0][0], index)
                if text := clean_cell(table.text_at(r, c)):
                    trait_fields[key] = text
            short = {**mapping.fields, **group_fields, **trait_fields}
            if verbatim and "trait" not in short:
                if t not in labels:
                    labels[t] = trait_label(mapping, table, trait)
                short["trait"] = labels[t]
            for slot, value in slots.items():
                short[_SLOT_KEYS[slot]] = value
            if "sd" not in slots:
                short.pop("stat", None)  # SD or SE only with a dispersion
            record = {FIELD_COLUMNS[k]: form(FIELD_COLUMNS[k], v) for k, v in short.items() if v}
            out.records.append(
                CellRecord(record, table.id, table.block.page, tuple(cells), " | ".join(texts))
            )
            lines.append(t)
    if mapping.pool:
        out.records = pool_records(out.records, lines)
    return out


# The number fields of the record of one specimen, and the fields of a summary
_SPECIMEN_NUMBERS = ("verbatimTraitValue", "individualCount")
_SUMMARY_FIELDS = ("measurementValue_min", "measurementValue_max", "dispersion", "statisticalMethod")
_THOUSANDS = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?")


def number_value(text: str) -> Decimal | None:
    """The number of a value ("1,234.5", "12,5", "-0.3"), or None for a text that is not a number."""
    text = text.strip().replace("−", "-")
    if _THOUSANDS.fullmatch(text.lstrip("-")):
        text = text.replace(",", "")
    elif re.fullmatch(r"-?\d+,\d+", text):
        text = text.replace(",", ".")
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


POOLED = "calculated from"  # The start of the warning of a summary of pool_records (validate reads it)


def pool_records(records: Sequence[CellRecord], lines: Sequence[int]) -> list[CellRecord]:
    """One summary record of the specimen records of each group (docs/annotation.md section 6).

    The records of single specimens with the same fields and the same trait line become one record.
    The fields are the taxon, the trait, the sex, the life stage, the locality and the other fields.
    lines gives the trait line of each record, so that two traits with the same label stay apart.
    The record has:

    * the mean and the sample SD (n - 1), with the decimals of the specimen values (as in the
      delivered samples);
    * the minimum and the maximum as the cells write them, and n;
    * the warning "calculated from n specimen values", and all the specimen cells as evidence.

    These groups stay as they are:

    * a group of one specimen;
    * a group with a range, a dispersion, an n that is not 1, or a value that is not a number.
    """
    groups: dict[tuple[int, tuple[tuple[str, str], ...]], list[CellRecord]] = {}
    for line, rec in zip(lines, records, strict=True):
        fields = tuple(sorted((k, v) for k, v in rec.record.items() if v and k not in _SPECIMEN_NUMBERS))
        groups.setdefault((line, fields), []).append(rec)
    out: list[CellRecord] = []
    for (_, key), members in groups.items():
        numbers = [number_value(m.record.get("verbatimTraitValue", "")) for m in members]
        values = [n for n in numbers if n is not None]
        poolable = (
            len(members) > 1
            and len(values) == len(members)
            and all((m.record.get("individualCount") or "1") == "1" for m in members)
            and not any(dict(key).get(column) for column in _SUMMARY_FIELDS)
        )
        if not poolable:
            out.extend(members)
            continue
        places = max(-int(v.as_tuple().exponent) for v in values)
        step = Decimal(1).scaleb(-places)
        texts = [m.record["verbatimTraitValue"] for m in members]
        record = dict(key)
        record.update(
            {
                "verbatimTraitValue": str(statistics.mean(values).quantize(step, rounding=ROUND_HALF_UP)),
                "dispersion": str(statistics.stdev(values).quantize(step, rounding=ROUND_HALF_UP)),
                "statisticalMethod": "SD",
                "measurementValue_min": min(zip(values, texts, strict=True))[1],
                "measurementValue_max": max(zip(values, texts, strict=True))[1],
                "individualCount": str(len(members)),
                "warnings": f"{POOLED} {len(members)} specimen values",
            }
        )
        # Specimens in the positions of one cell ("37.30 / 37.28") share the cell: each cell one time
        cells = tuple(dict.fromkeys(cell for m in members for cell in m.cells))
        text = " | ".join(dict.fromkeys(m.text for m in members))
        out.append(CellRecord(record, members[0].table, members[0].page, cells, text))
    return out


def table_text(table: Table, max_cell_chars: int = 80) -> str:
    """The table with the index of each row and column, for a prompt or a review sheet.

    r0 | Species | FA (mm)
    r1 | Myotis ater | 40.1 ± 1.2
    A merged cell shows its text in each of its positions.
    """
    head = " | ".join(f"c{c}" for c in range(table.n_cols))
    lines = [f"   | {head}"]
    for r, row in enumerate(table.grid):
        cells = [" ".join(cell.text.split())[:max_cell_chars] for cell in row]
        lines.append(f"r{r} | " + " | ".join(cells))
    return "\n".join(lines)
