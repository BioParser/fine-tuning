"""The trait names of the block model in the ETS form (docs/annotation.md section 6).

In the ETS form, verbatimTraitName is the label as the article writes it ("HB"; for a table, its
label without the unit), and traitName is the name that the article defines for it ("head and body
length"; maptask.derive_fields). The block model learned the form of the delivered labels: the
curator often adds a definition to an abbreviation ("HB - head and body length", "zygomatic width
(ZYW)") or writes a full name for a short label of a table ("Ear length" for "Ear"). Sometimes the
added definition is wrong ("FA - facial length", where the article defines forearm length).

article_trait_names replaces the name of the model with the label of the article at the evidence
of the record:

* For table cells: the label of the column or the row of a value cell, with the rule of
  tables.trait_label (the last label of the line that does not tell a group or a statistic). The
  name of the model only selects the line. A definition that the model adds is not used.
* For a sentence: the part of the name of the model that the sentence has.

A record keeps the name of the model if no label fits. On the silver targets of the CV articles
(the tables with a target, without the gold articles), the trait names of the aligned records agree
much more: verbatimTraitName 0.27 -> 0.91 and traitName 0.33 -> 0.92 for one v10 run, and 0.31 ->
0.92 and 0.33 -> 0.93 for the vote of the final members (folds 0, 2 and 4).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .coverage import numbers_in
from .document import Document, Table
from .evidence import row_numbers
from .names import defined_trait_name
from .records import is_value_text, plain_label, qualifies_values
from .schema import STATISTIC_WORDS

_SCRIPT_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉", "01234567890123456789")
_FOOTNOTE_MARK = re.compile(
    r"\^(?!\{?(?:st|nd|rd|th)\}?(?![A-Za-z]))"
    r"(?:\{(?:[A-Za-z]{1,2}(?:,[A-Za-z]{1,2})*|[*†‡§¶#]+|\d{1,2})\}"
    r"|[A-Za-z]{1,2}(?:,[A-Za-z]{1,2})*(?![A-Za-z0-9])"
    r"|[*†‡§¶#]+"
    r"|(?<=[0-9)\]]\^)\d{1,2}(?![0-9A-Za-z]))"
)
# A cell of numbers and their marks: "40.1", "1.63±0.06", "5.76~6.70", "12/15", "<0.05", "45 %"
_NUMBERS_ONLY = re.compile(r"[\d\s.,;:±()\[\]–—−\-~～/<>=%+*]*\d[\d\s.,;:±()\[\]–—−\-~～/<>=%+*]*")
# Units: a label of units and statistics ("kg min", "mm (mean)") tells the form of the values
_UNIT_WORDS = frozenset(
    {"mm", "cm", "m", "km", "g", "kg", "mg", "ml", "l", "hz", "khz", "ms", "s", "sec", "min"}
)
_CITATION = re.compile(r"\b(?:1[89]|20)\d\d\b|\bet al\b")
# The forms of the delivered labels that add a definition to a label of the article
_NAME_FORMS = (
    re.compile(r"^(.+?)\s+[-–—]\s+(.+)$"),  # "HB - head and body length"
    re.compile(r"^(.+?)\s*[:=]\s*(.+)$"),  # "FA: forearm length", "BM = body mass in grams"
    re.compile(r"^(.+?)\s*\(([^()]+)\)$"),  # "zygomatic width (ZYW)", "HB (head and body length)"
)

Line = tuple[str, list[str]]  # ("column" or "row", the labels of the line)


def _key(text: str) -> str:
    """The comparison form of a label: no case, spaces, punctuation or formula marks, and the
    superscript and subscript digits as digits ("M³-M³" and "$M^3-M^3$" give "m3m3")."""
    text = text.replace("$", "").replace("^", "").replace("_", "").translate(_SCRIPT_DIGITS)
    return re.sub(r"\W+", "", text.casefold())


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.replace("$", "").translate(_SCRIPT_DIGITS).casefold()))


def name_parts(name: str) -> list[str]:
    """The trait name of the model and, if it has a definition in a form of the delivered labels, its
    two parts: "HB - head and body length" gives the name, "HB" and "head and body length"."""
    name = " ".join(name.split())
    parts = [name] if name else []
    for form in _NAME_FORMS:
        if match := form.match(name):
            parts += [match.group(1).strip(), match.group(2).strip()]
    return parts


_VALUE_MARKS = re.compile(r"[†‡§¶*#]+")  # Footnote marks without "^" ("41.2‡")
_LATEX_PM = re.compile(r"\\pm\b")  # "$41.2 \pm 1.3$" of the parser
_LATEX_REST = re.compile(r"\\[,;!]|[${}]")
_RANGE_WORD = re.compile(r"(?<=\d)\s*\bto\b\s*(?=\d)")  # "151 to 157"


def _value_form(text: str) -> str:
    """The text of a cell without the marks of a value cell: footnote marks ("^A", "‡"), the LaTeX of the
    parser ("$", "\\pm") and the range word "to" between two numbers."""
    text = _VALUE_MARKS.sub("", _FOOTNOTE_MARK.sub("", text))
    text = _LATEX_REST.sub("", _LATEX_PM.sub("±", text))
    return _RANGE_WORD.sub("-", text).strip()


def is_value_cell(text: str) -> bool:
    """A value cell, also with footnote marks ("1.63±0.06^A", "41.2‡"), other range marks ("5.76~6.70",
    "154 ± 4.24(151 to 157)") and the LaTeX of the parser ("$41.2 \\pm 1.3$")."""
    text = _value_form(text)
    return is_value_text(text) or bool(_NUMBERS_ONLY.fullmatch(text))


_is_value = is_value_cell  # Backwards-compatible alias


@dataclass(frozen=True)
class TableIndex:
    """Cached grid analysis of value rows, header rows, and per-row value columns for one ``Table``."""

    table: Table
    row_has_value: tuple[bool, ...]
    first_value_row: int

    def column_header_texts(self, row: int, col: int) -> list[str]:
        """Texts over ``(row, col)``: header rows above ``first_value_row`` plus intervening label rows."""
        top = self.first_value_row
        header = [self.table.text_at(r, col) for r in range(min(top, row))]
        section: list[str] = []
        for r in range(row - 1, top - 1, -1):
            if self.row_has_value[r]:
                break
            section.append(self.table.text_at(r, col))
        return [*header, *reversed(section)]

    def row_value_cols(self, row: int) -> list[int]:
        """Column indices of value cells in ``row``."""
        return [c for c, cell in enumerate(self.table.grid[row]) if is_value_cell(cell.text)]


def table_index(table: Table) -> TableIndex:
    """Return a cached ``TableIndex`` for ``table``."""
    cached: TableIndex | None = table._cache.get("table_index")
    if cached is None:
        row_has = tuple(any(is_value_cell(c.text) for c in row) for row in table.grid)
        first = next((r for r, has in enumerate(row_has) if has), table.n_rows)
        cached = TableIndex(table=table, row_has_value=row_has, first_value_row=first)
        table._cache["table_index"] = cached
    return cached


def _qualifies(label: str) -> bool:
    """A label that tells the group or the form of the values, not the trait: a sex, a life stage, a
    statistic (tables.qualifies_values), or units and statistics only ("kg min")."""
    if qualifies_values(label):
        return True
    tokens = re.findall(r"[^\W\d_]+", label.casefold().replace(".", ""))
    return bool(tokens) and all(t in _UNIT_WORDS or t in STATISTIC_WORDS for t in tokens)


def _labels(texts: Iterable[str]) -> list[str]:
    """The labels (plain_label) of the texts of a line, up to its first value. A number before the
    first label is the number of the line, as in tables.trait_label."""
    labels: list[str] = []
    for text in texts:
        if is_value_cell(text):
            if not labels and text.strip().isdigit():
                continue
            break
        if (label := plain_label(text)) and label not in labels:
            labels.append(label)
    return labels


def cell_lines(table: Table, row: int, col: int) -> tuple[list[str], list[str]]:
    """The labels of the column of a cell and of its row.

    The column: the header (the rows over the first row with a value), then the label rows between
    the cell and the value rows over it (a trait in a row over its values). The row: the cells to the
    left of the cell, up to the first value."""
    cache: dict[tuple[int, int], tuple[tuple[str, ...], tuple[str, ...]]] = table._cache.setdefault(
        "cell_lines", {}
    )
    key = (row, col)
    if key not in cache:
        idx = table_index(table)
        col_labels = tuple(_labels(idx.column_header_texts(row, col)))
        row_labels = tuple(_labels(table.text_at(row, c) for c in range(col)))
        cache[key] = (col_labels, row_labels)
    col_t, row_t = cache[key]
    return list(col_t), list(row_t)


def value_cells(
    record: Mapping[str, str], table: Table, cells: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    """The cells of the evidence that have a number of the values of the record, not only its n (the
    evidence of a value can also have the cell of its n). Else the first cell."""
    wanted = row_numbers(record)
    num_cache: dict[tuple[int, int], set[str]] = table._cache.setdefault("cell_numbers", {})
    found: list[tuple[int, int]] = []
    for r, c in cells:
        rc = (r, c)
        nums = num_cache.get(rc)
        if nums is None:
            nums = numbers_in(table.text_at(r, c), min_value=0)
            num_cache[rc] = nums
        if nums & wanted:
            found.append(rc)
    return found or list(cells[:1])


def _line_label(labels: Sequence[str]) -> str:
    """The label of a trait line (tables.trait_label): the last label that does not tell a group or a
    statistic ("♀♀", "Mean ± SD"), else the last label."""
    names = [label for label in labels if not _qualifies(label)]
    return names[-1] if names else (labels[-1] if labels else "")


def _abbrev_compatible(label: str, model_words: set[str], raw_trait: str) -> bool:
    """True when a short abbreviation label (e.g. 'T', 'W', 'FL', 'GSL') is compatible with the
    initials of the model's trait name, preventing step-3 taxon-position fallback from replacing a
    valid trait name with unrelated headers (e.g. 'Species', 'SN', 'Amazonian rainforest', '-')."""
    stripped = label.strip()
    if not stripped or not stripped.replace("-", "").replace(".", "").isalnum():
        return False
    letters = re.sub(r"[^A-Za-z]", "", stripped).casefold()
    if not (1 <= len(letters) <= 6):
        return False
    if len(letters) == 1:
        raw_words = re.findall(r"[a-z]+", raw_trait.casefold())
        return bool(raw_words) and letters == raw_words[0][0]
    initials = {w[0] for w in model_words if w and w[0].isalpha()}
    return bool(initials) and all(ch in initials for ch in letters)


def table_trait_name(
    record: Mapping[str, str],
    table: Table,
    cells: Sequence[tuple[int, int]],
    defined: Callable[[str], str],
) -> str:
    """The label of the article for a record with its values in table cells, or "" if no line fits.

    The lines are the columns and the rows of the value cells of the record (the cells with a number
    of its values, not only its n). The label is the label of the first line that fits:

    1. A line with a label that is a part of the name of the model (name_parts); else the line with
       the most words of the name.
    2. A line with a label that the article defines with the name of the model: "GSL" for
       "Greatest Skull Length" (defined(label): maptask.defined_trait_name).
    3. The line of the trait by the place of the taxon: the column if the row has the taxon, else the
       row. The labels with the taxon or a citation ("Pacheco and Patton 2005") do not count.
    """
    lines: list[Line] = []
    for r, c in value_cells(record, table, cells):
        column, row = cell_lines(table, r, c)
        lines += [("column", column), ("row", row)]
    lines = [(kind, labels) for kind, labels in lines if labels]
    if not lines:
        return ""
    raw_trait = record.get("verbatimTraitName", "")
    parts = name_parts(raw_trait)
    keys = {key for part in parts if (key := _key(part))}
    words = set().union(*(_words(part) for part in parts))

    def fit(line: Line) -> tuple[bool, int, bool]:
        labels = line[1]
        return (
            any(_key(label) in keys for label in labels),
            max(len(_words(label) & words) for label in labels),
            any(not _qualifies(label) for label in labels),
        )

    best = max(lines, key=fit)
    if fit(best)[:2] != (False, 0):
        return _line_label(best[1])
    for _, labels in lines:
        for label in labels:
            name = defined(label)
            if not name:
                continue
            name_words = _words(name)
            needed = len(name_words) if len(name_words) <= 2 else len(name_words) - 1
            if _key(name) in keys or (name_words and len(name_words & words) >= needed):
                return _line_label(labels)
    taxon = _words(record.get("verbatimScientificName", ""))
    rows = [labels for kind, labels in lines if kind == "row"]
    columns = [labels for kind, labels in lines if kind == "column"]
    taxon_in_row = any(_words(label) & taxon for labels in rows for label in labels)
    for labels in columns if columns and (taxon_in_row or not rows) else rows:
        plain = [label for label in labels if not _words(label) & taxon and not _CITATION.search(label)]
        if any(not _qualifies(label) for label in plain):
            candidate = _line_label(plain)
            if _abbrev_compatible(candidate, words, raw_trait):
                return candidate
    return ""


def text_trait_name(record: Mapping[str, str], sentence: str) -> str:
    """The label of the article for a record with a sentence as its evidence: the name of the model
    if the sentence has it, else the longest part of the name that the sentence has, else "". A part
    that is only a unit or a statistic ("g" of "Mass (g)") is not a trait name."""
    for part in sorted(name_parts(record.get("verbatimTraitName", "")), key=len, reverse=True):
        if _qualifies(part):
            continue
        pattern = r"\s+".join(re.escape(word) for word in part.split())
        if match := re.search(rf"(?<!\w){pattern}(?!\w)", sentence, re.IGNORECASE):
            return " ".join(match.group(0).split())  # As the sentence writes it
    return ""


def article_trait_names(items: Sequence[dict[str, Any]], doc: Document, text: str) -> None:
    """Set verbatimTraitName of the records of an article to the labels of the article.

    items: the records with their evidence ({"record", "table", "cells", "text"}, as
    ensemble.article_items). text: maptask.article_text of the document, for the definitions. Call
    this before maptask.derive_fields, which gives traitName from the new label."""
    cache: dict[str, str] = {}

    def defined(label: str) -> str:
        if label not in cache:
            cache[label] = defined_trait_name(label, text)
        return cache[label]

    for item in items:
        record = item["record"]
        if item.get("table") and item.get("cells"):
            label = table_trait_name(record, doc.table(item["table"]), item["cells"], defined)
        else:
            label = text_trait_name(record, item.get("text", ""))
        if label and not _is_value(label):  # A value text is not a trait name: keep the name of the model
            record["verbatimTraitName"] = label
