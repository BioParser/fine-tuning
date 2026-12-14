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

article_form() then makes the target of the mapping task: the same mapping with the texts as the
article writes them (docs/annotation.md section 6). The label rows find the rows and columns, but
their texts are often not the texts of the article.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

from .abbreviations import is_abbreviation
from .coverage import _NUMBER, _canonical_numbers, _name_key
from .document import Document, Table, load_document
from .evaluate import SCORED_COLUMNS
from .evidence import Evidence, trait_in
from .maptask import NEW_NAME, article_text, defined_trait_name, table_message
from .schema import CANONICAL_VALUES, ORIGINAL_STUDY
from .tables import (
    CELL_CODES,
    FIELD_COLUMNS,
    SLOT_FIELDS,
    GroupLine,
    MappingError,
    TableMapping,
    TraitLine,
    canonical_field,
    clean_cell,
    compile_template,
    expand,
    mapping_to_json,
    plain_label,
    qualifies_values,
    trait_label,
)
from .tsv import Record

# The slots of a template and their columns, in the sequence that takes a number of a cell
SLOT_COLUMNS = tuple((s, SLOT_FIELDS[s]) for s in ("mean", "sd", "min", "max", "n"))
NUMBER_COLUMNS = frozenset(column for _, column in SLOT_COLUMNS)
# The fields of the mapping, in short keys. The values of the slots come from the cells.
GROUP_FIRST = ("taxon", "sex", "stage", "locality", "n", "source", "by")
TRAIT_FIRST = ("trait", "unit", "stat")
COMPARED_COLUMNS = tuple(c for c in SCORED_COLUMNS if c != "taxonRank")  # The rank comes from a rule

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
    if column in NUMBER_COLUMNS and a and b and len(a) <= 64 and len(b) <= 64:
        try:
            da = Decimal(a.replace(",", "."))
            db = Decimal(b.replace(",", "."))
            if not (da.is_finite() and db.is_finite()):
                return False
            if abs(da.adjusted()) > 100 or abs(db.adjusted()) > 100:
                return False
            return da.normalize() == db.normalize()
        except ArithmeticError:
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


# The fields of a target as the article writes them (article_form)
_NUMBER_KEYS = frozenset({"n", "min", "max", "disp", "value"})
_VOCABULARY_KEYS = ("sex", "stage", "stat")
_LOOSE_KEYS = ("locality", "source")  # Other punctuation: "Winkler 1993" is "Winkler (1993)"
# Words that are a value only as the full text of a cell. In a sentence they are other words
# ("both species", "a mixed forest", "5 m").
_CELL_ONLY = frozenset({"both", "mixed", "unknown", "ad", "juv"})
_LABEL_WORD = re.compile(r"[a-z]{3,}")
Place = tuple[Sequence[str], bool]  # Texts, and True if each text is the text of one cell


def _forms(key: str, value: str) -> list[tuple[str, str]]:
    """The forms of a field value that the article can write, the longest first: (kind, form). The
    kind "cell" is a form that must be the full text of a cell, "upper" a short abbreviation in
    capital letters ("SD": "se" is also a part of words), "loose" a form with other punctuation."""
    value = " ".join(value.split())
    if key in _VOCABULARY_KEYS:
        column = FIELD_COLUMNS[key]
        target = canonical_field(column, value)
        words = {value.casefold()}
        words |= {w for w, v in CANONICAL_VALUES.get(column, {}).items() if v == target}
        words |= {w for w, v in CELL_CODES.get(column, {}).items() if v == target}
        out = []
        for word in sorted(words, key=lambda w: (-len(w), w)):
            if word in _CELL_ONLY or (len(word) == 1 and word.isalpha()):
                out.append(("cell", word))
            elif word.isalpha() and len(word) <= 3:
                out.append(("upper", word.upper()))
            else:
                out.append(("text", word))
        return out
    if key == "taxon":
        name = NEW_NAME.sub("", value).strip()
        parts = name.split()
        forms = [("text", name)]
        if len(parts) >= 2 and len(parts[0]) > 2 and not parts[0].endswith("."):
            forms.append(("text", f"{parts[0][0]}. {' '.join(parts[1:])}"))  # "M. ater"
        return forms
    if key in _NUMBER_KEYS:
        return [("number", value)]
    return [("loose" if key in _LOOSE_KEYS else "text", value)]


@lru_cache(maxsize=4096)
def _form_regex(kind: str, form: str) -> re.Pattern[str]:
    """The regex of a form: its words in their sequence, with spaces (kind "loose": up to 3 other
    characters) in one line between them, and no letter or digit next to the form. Case is not
    important, except for the kind "upper"."""
    if kind == "upper":
        return re.compile(rf"(?<!\w){re.escape(form)}(?!\w)")
    if kind == "number":  # "12" is not a part of "12.5" or "112"
        return re.compile(rf"(?<![\w.,]){re.escape(form)}(?!\w|[.,]\d)")
    tokens = re.findall(r"\w+", form) if kind == "loose" else re.findall(r"\w+|[^\w\s]", form)
    if not tokens:
        return re.compile(r"(?!)")  # No match
    # Not over a line end: article_text puts each cell and each block on its own line
    gap = r"[^\w\n]{0,3}?" if kind == "loose" else r"[^\S\n]*"
    return re.compile(rf"(?<!\w){gap.join(re.escape(t) for t in tokens)}(?!\w)", re.IGNORECASE)


def _written(key: str, value: str, places: Sequence[Place]) -> str:
    """The form of a field value that the article writes, as it writes it, or "". The first place
    with a form gives it: places has the nearest texts first (the line, the table, the article)."""
    forms = _forms(key, value)
    for texts, cells in places:
        for kind, form in forms:
            for text in texts:
                if kind == "cell":
                    if cells and text.casefold() == form:
                        return text
                    continue
                m = _form_regex(kind, form).search(text)
                if m is None:
                    continue
                found = m.group(0)
                if found.count("(") > found.count(")") and text[m.end() : m.end() + 1] == ")":
                    found += ")"  # "Winkler (1993"
                return found
    return ""


_NAME_IN_TEXT = re.compile(r"\b[A-Z][a-z]*\.?\s+(?:(?:cf|aff)\.\s+)?[a-z]{3,}(?:\s+[a-z]{3,})?")


def _name_in_line(texts: Sequence[str], value: str) -> str:
    """The name of a taxon as a cell of its line writes it, also with another spelling: "D. dasyrus"
    for the "Gerbillus dasyurus" of the label rows. The epithet must be the same or almost the same."""
    key = _name_key(value)
    if not key:
        return ""
    for text in texts:
        for m in _NAME_IN_TEXT.finditer(text):
            words = m.group(0).split()[1:]
            if any(w == key or SequenceMatcher(None, w, key).ratio() >= 0.8 for w in words):
                return m.group(0)
    return ""


def _line_texts(table: Table, traits_in: str, axis: str, index: int) -> list[str]:
    """The texts of the cells of a trait line (axis "trait") or a group line (axis "group")."""
    if (traits_in == "rows") == (axis == "trait"):
        return (
            [clean_cell(table.text_at(index, c)) for c in range(table.n_cols)] if index < table.n_rows else []
        )
    return [clean_cell(table.text_at(r, index)) for r in range(table.n_rows)] if index < table.n_cols else []


def _defined_name(label: str, text: str, cache: dict[str, str] | None = None) -> str:
    """maptask.defined_trait_name cached per article (never pins multi-MB articles in a global LRU)."""
    if cache is None:
        return defined_trait_name(label, text)
    if label not in cache:
        cache[label] = defined_trait_name(label, text)
    return cache[label]


def _plain(text: str) -> str:
    """The letters and digits of a text, casefolded, with superscripts as digits: "M²-M²" -> "m2m2"."""
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", text).casefold())


def _names_trait(label: str, trait: str, text: str, *, defined_cache: dict[str, str] | None = None) -> bool:
    """True if a label names a trait of the label rows: the same abbreviation or name
    (evidence.trait_in, or the same letters and digits: "M-M" and "Molar-Molar Width (M-M)"), the
    name that the article defines for the label, or the words of the label in the name ("2 Phalanx
    on 5 metacarpal" and "2nd Phalanx on 5th metacarpal")."""
    column = FIELD_COLUMNS["trait"]
    if trait_in({column: trait}, label) or trait_in({column: label}, trait):
        return True
    parts = [trait, *re.findall(r"\(([^()]+)\)", trait), trait.split()[0] if trait.split() else ""]
    if _plain(label) and _plain(label) in {_plain(p) for p in parts}:
        return True
    abbreviation = is_abbreviation(label.split()[0])
    if (
        abbreviation
        and (defined := _defined_name(label, text, defined_cache))
        and trait_in({column: trait}, defined)
    ):
        return True
    words = set(_LABEL_WORD.findall(label.casefold()))
    return bool(words) and words <= set(_LABEL_WORD.findall(trait.casefold()))


def _label_fits(
    label: str,
    trait: str,
    others: Sequence[str],
    text: str,
    *,
    defined_cache: dict[str, str] | None = None,
) -> bool:
    """True if the label of a trait line is the name of its trait as the article writes it. The label
    rows found the values of the trait in this line, so a short label (an abbreviation) is the name
    that the article uses ("GSL" for the "GLS" of the label rows). But a label that names another
    trait of the table is on a shifted line, and a qualifier ("Mean ± SD"), a value or a taxon is not
    a trait name."""
    if not label:
        return False
    if not trait or _names_trait(label, trait, text, defined_cache=defined_cache):
        return True  # Also a label that looks like a qualifier: "M" can be the body mass
    if qualifies_values(label) or any(
        _names_trait(label, o, text, defined_cache=defined_cache) for o in others if o != trait
    ):
        return False
    return _short_name(label)


def _short_name(label: str) -> bool:
    """True for the form of an abbreviation of a trait: one word of 12 characters or fewer, with a
    capital letter or a digit ("GSL", "M-M", "3ML", "M²M²", "W"), or of 3 small letters ("lm"). A
    plain word ("Tail", "chinga") is not an abbreviation."""
    if not re.fullmatch(r"\S{1,12}", label) or not any(c.isalpha() for c in label):
        return False
    if re.fullmatch(r"[A-Z]?[a-z]{3,}", label):
        return False
    return (label.islower() and len(label) <= 3) or any(c.isupper() or c.isdigit() for c in label)


def _name_above(table: Table, traits_in: str, line: int) -> str:
    """The trait name of a line before the values: the one text of the line above (a merged name over
    all the groups), as plain_label gives it, or ""."""
    if line == 0:
        return ""
    texts = {t for t in _line_texts(table, traits_in, "trait", line - 1) if t}
    if len(texts) != 1:
        return ""
    name = texts.pop()
    return "" if any(c.isdigit() for c in name) and _NUMBER.fullmatch(name) else plain_label(name)


def _numbers(expansion: Any) -> list[tuple[tuple[tuple[int, int], ...], tuple[str, ...]]]:
    """The cells and the values of each record of an expansion, in a fixed sequence. Not n: an n of a
    field (not of a cell) that the input of the model does not write is not in the target."""
    columns = [column for slot, column in SLOT_COLUMNS if slot != "n"]
    return sorted(
        (tuple(sorted(r.cells)), tuple(r.record.get(c, "") for c in columns)) for r in expansion.records
    )


def article_form(
    mapping: TableMapping,
    table: Table,
    text: str,
    shown: str,
    *,
    defined_cache: dict[str, str] | None = None,
) -> tuple[TableMapping | None, str]:
    """The target of the mapping task: the mapping with the texts as the input of the model writes
    them, or None and the reason to skip the table. text: article_text of the document (only to check
    the trait labels). shown: the input of the model for the table (maptask.table_message).

    The label rows find the rows and the columns. Their texts are often not the texts of the article
    (an accepted name, a curated trait name, "Male", "Adult", "SD"). A target must not teach the
    model to guess (docs/annotation.md section 6), so each text of a target must be in the input of
    the model: the table, its caption, its footnotes and its definitions. A text of the article that
    is not in this input (for example "adults" in the methods) is not in the target.

    * the trait name is the label of the trait line, without the field "trait". If the label does not
      name the trait of the label rows, the table must write that trait name, else the table is
      skipped;
    * the taxon as its line or the input writes it ("M. ater", also "D. dasyrus" for "Gerbillus
      dasyurus"), else the table is skipped;
    * sex, life stage, method, locality, source, unit and n as the input writes them ("males", "♀",
      "standard deviation", "Winkler (1993)"), else the field is empty. "Original study" stays: it
      is the value for the measurements of the study. The person who made the labels ("by") is not
      in the article.

    The target must give the same records at the same cells, with the same values (_numbers).
    """
    cells = [clean_cell(c.text) for c in table.cells()]
    in_input: list[Place] = [([shown], False), (cells, True)]

    def convert(fields: Mapping[str, str], own: Sequence[Place]) -> dict[str, str] | None:
        """The fields as the input writes them, without "trait"; None if the taxon is not in it."""
        out: dict[str, str] = {}
        for key, value in fields.items():
            if key in ("by", "trait"):
                continue
            if key == "source" and value == ORIGINAL_STUDY:
                out[key] = value
            elif key == "taxon":
                line = [t for texts, _ in own for t in texts]
                found = (
                    _written(key, value, own) or _name_in_line(line, value) or _written(key, value, in_input)
                )
                if not found:
                    return None
                out[key] = found
            elif found := _written(key, value, [*own, *in_input]):
                out[key] = found
        return out

    fields = convert(mapping.fields, ())
    if fields is None:
        return None, "the taxon is not in the input"
    groups: list[GroupLine] = []
    for g in mapping.groups:
        own = [(_line_texts(table, mapping.traits_in, "group", g.index), True)]
        group_fields = convert(g.fields, own)
        if group_fields is None:
            return None, "the taxon is not in the input"
        if "trait" in g.fields:  # One trait for each group line: the table must write it
            if not (found := _written("trait", g.fields["trait"], [*own, *in_input])):
                return None, "a trait name is not in the table"
            group_fields["trait"] = found
        groups.append(replace(g, fields=group_fields))
    group_traits = any("trait" in g.fields for g in mapping.groups)
    names = [t.fields.get("trait") or mapping.fields.get("trait", "") for t in mapping.traits]
    traits: list[TraitLine] = []
    if defined_cache is None:
        defined_cache = {}
    for t, trait in zip(mapping.traits, names, strict=True):
        own = [(_line_texts(table, mapping.traits_in, "trait", t.cells[0][0]), True)]
        trait_fields = convert(t.fields, own)
        if trait_fields is None:
            return None, "the taxon is not in the input"
        if not group_traits and not _label_fits(
            trait_label(mapping, table, t), trait, names, text, defined_cache=defined_cache
        ):
            # The name in the line above, or the name of the label rows as the table writes it
            above = _name_above(table, mapping.traits_in, t.cells[0][0])
            if trait and above and _names_trait(above, trait, text, defined_cache=defined_cache):
                trait_fields["trait"] = above
            elif not (found := _written("trait", trait, [*own, *in_input]) if trait else ""):
                return None, "a trait label does not name its trait"
            else:
                trait_fields["trait"] = found
        traits.append(replace(t, fields=trait_fields))
    target = replace(mapping, fields=fields, groups=groups, traits=traits)
    if _numbers(expand(target, table, verbatim=True)) != _numbers(expand(mapping, table)):
        return None, "the target gives other numbers"
    return target, ""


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
    mapping: dict[str, Any]  # The mapping with the texts of the label rows (for reproduce)
    target: dict[str, Any] | None  # The mapping with the texts of the article (article_form)
    target_error: str  # The reason for no target


def induce_articles(links_path: Path) -> list[TableResult]:
    """Induce the mappings of all the linked tables of links.jsonl (bioparser-evidence)."""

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
    doc: Document | None = None  # The tables of an article come one after the other: one document at a time
    text = ""
    defined_cache: dict[str, str] = {}
    for (article, table_id), rows in sorted(by_table.items()):
        if doc is None or doc.key != article:
            doc = load_document(paths[article], key=article)
            text = article_text(doc)
            defined_cache = {}
        table = doc.table(table_id)
        result = induce(table, rows)
        shown = table_message(doc, table, doc.table(table.continues) if table.continues else None)
        target, target_error = article_form(result.mapping, table, text, shown, defined_cache=defined_cache)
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
                target=mapping_to_json(target) if target is not None else None,
                target_error=target_error,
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
        "targets": sum(r.target is not None for r in results),
        "target_errors": dict(Counter(r.target_error for r in results if r.target_error).most_common()),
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
    print(f"targets in the words of the article: {s['targets']}; no target: {s['target_errors']}")


if __name__ == "__main__":
    main()
