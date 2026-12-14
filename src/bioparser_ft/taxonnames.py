"""The taxon names of the block model in the ETS form (docs/annotation.md section 6).

In the ETS form, verbatimScientificName is the name as the article writes it ("S. uralensis"), and
scientificName is the full name that the article gives for it ("Sylvaemus uralensis";
maptask.derive_fields). The block model learned the names of the delivered labels: the curator
often writes the full name where the table has an abbreviated genus, and adds "sp. nov." to a new
species.

article_taxon_names replaces the name of the model with the form of the same name at the evidence of
the record:

* For table cells: the labels of the column and the row of the value cells (traitnames.cell_lines),
  else the caption of the table.
* For a sentence: the sentence.

The form must have the genus of the model (in full or abbreviated: "Sylvaemus", "S.", "S", "Sy.")
and the same epithets. In a label of a table, the form can also add a subspecies epithet at its end
("T. cirrhosus cirrhosus (N = 202)" for "Trachops cirrhosus"): the values of that cell are of the
subspecies. A record keeps the name of the model if the article has no such form there.

On the silver targets of the CV articles (the tables with a target, without the gold articles), the
aligned records have the same verbatimScientificName in 0.90 of the pairs (0.46 before) for one v10
run, 0.95 (0.48) for the other, and 0.97 (0.45) for the vote of the final members (folds 0, 2 and
4); scientificName 0.87 -> 0.91, 0.91 -> 0.95 and 0.94 -> 0.97.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

from .coverage import numbers_in
from .document import Document, Table
from .evidence import row_numbers
from .maptask import NEW_NAME
from .traitnames import cell_lines, value_cells

# Words after a name in a label that are not a subspecies epithet
_NOT_EPITHETS = frozenset(
    {"and", "or", "from", "in", "of", "at", "to", "with", "sp", "spp", "nov", "var", "sensu", "type"}
    | {
        "male",
        "males",
        "female",
        "females",
        "adult",
        "adults",
        "juvenile",
        "juveniles",
        "subadult",
        "subadults",
    }
    | {"holotype", "paratype", "paratypes", "specimen", "specimens", "population", "group", "complex"}
)
_SUBGENUS = re.compile(r"\([A-Z][a-z]+\)")
_NAME_WORD = re.compile(r"[a-z][a-z.\-]*")  # An epithet, or "cf.", "aff.", "sp.", "ssp."


_OPEN_SP = re.compile(r"spp?\.?", re.IGNORECASE)  # "sp.", "spp." of a name in open nomenclature
_DESIGNATION = re.compile(r"(?:\d+[A-Za-z]?|[A-Z]|[a-z]\d+)\.?")  # After "sp.": "1", "A", "2b", "a1"
_SP_NUMBER = re.compile(r"spp?\d+[A-Za-z]?", re.IGNORECASE)  # "sp1", "sp2a"


def name_words(name: str) -> list[str]:
    """The words of a taxon name without "sp. nov.", a subgenus and the authority: "Myotis
    (Chrysopteron) ater Peters, 1866" gives ["Myotis", "ater"]. A morphospecies keeps its designation
    ("Soriculus sp. 1", "Oligoryzomys sp1", "Myotis sp. A"), so two morphospecies stay apart."""
    words = NEW_NAME.sub("", " ".join(name.split())).split()
    out = words[:1]
    for word in words[1:]:
        if _SUBGENUS.fullmatch(word):
            continue
        if _SP_NUMBER.fullmatch(word) or (_OPEN_SP.fullmatch(out[-1]) and _DESIGNATION.fullmatch(word)):
            out.append(word)
            continue
        if not _NAME_WORD.fullmatch(word):
            break  # An author, a year or other text
        out.append(word)
    return out


@lru_cache(maxsize=4096)
def name_pattern(name: str, *, subspecies: bool = False) -> re.Pattern[str] | None:
    """The regex of the forms of a taxon name in the article: its genus in full or abbreviated, an
    optional subgenus, "cf." or "aff.", then its epithets. With subspecies, a form can add one more
    epithet at the end of the text, or before a bracket or a mark ("(N = 202)", "^a", ","). None for
    a name without a genus."""
    words = name_words(name)
    if not words:
        return None
    genus, epithets = words[0], words[1:]
    if re.fullmatch(r"[A-Z][a-z]?\.", genus):  # The model abbreviated the genus too ("T. indica")
        dotted = rf"{re.escape(genus[:-1])}[a-z]*\."
        plain = rf"{re.escape(genus[:-1])}[a-z]+"
    elif re.fullmatch(r"[A-Z][a-z]+", genus):
        # Only actual prefixes of `genus` (e.g. M., My., Myo. for Myotis; never Mi. = Miniopterus)
        prefixes = [re.escape(genus[:k]) for k in range(min(3, len(genus)), 0, -1)]
        prefix_pat = "(?:" + "|".join(prefixes) + ")"
        dotted = rf"{prefix_pat}\."
        plain = rf"(?:{re.escape(genus)}|{prefix_pat})"
    else:
        return None
    if not epithets:
        return re.compile(rf"(?<!\w){re.escape(genus)}(?!\w)")
    # Only a dotted genus abbreviation ("O.jumandi", "V.foramena") may omit space before the epithet;
    # a full genus requires whitespace so OCR-glued tokens ("Hylomyscuswalterverheyeni") never match.
    genus_sep = rf"(?:{dotted}\s*|{plain}\s+)"
    mid = rf"(?:{_SUBGENUS.pattern}\s+)?(?:(?:cf|aff)\.\s*)?"
    tail_parts = [re.escape(epithets[0])]
    for prev, word in itertools.pairwise(epithets):
        sep = r"\s*" if prev.endswith(".") else r"\s+"
        tail_parts.append(f"{sep}{re.escape(word)}")
    tail = "".join(tail_parts)
    extra = ""
    if subspecies and len(epithets) == 1:
        stop = "|".join(sorted(_NOT_EPITHETS))
        extra = rf"(?:\s+(?!(?:{stop})\b)[a-z]{{3,}}(?=\s*(?:$|[(\[^*†‡§,;:])))?"
    return re.compile(rf"(?<!\w){genus_sep}{mid}{tail}{extra}(?!\w)")


def _find(pattern: re.Pattern[str] | None, texts: Sequence[str]) -> str:
    for text in texts:
        if pattern is not None and (match := pattern.search(text)):
            return " ".join(match.group(0).split())
    return ""


def table_taxon_name(record: Mapping[str, str], table: Table, cells: Sequence[tuple[int, int]]) -> str:
    """The form of the taxon name of a record in the labels of the lines of its value cells (with a
    subspecies epithet that a label adds), else in the caption of the table, else ""."""
    name = record.get("verbatimScientificName", "")
    labels: list[str] = []
    for r, c in value_cells(record, table, cells):
        column, row = cell_lines(table, r, c)
        labels += [*row, *column]
    return _find(name_pattern(name, subspecies=True), labels) or _find(name_pattern(name), [table.caption])


def text_taxon_name(record: Mapping[str, str], sentence: str) -> str:
    """The form of the taxon name of a record in its sentence, else ""."""
    return _find(name_pattern(record.get("verbatimScientificName", "")), [sentence])


def article_taxon_names(items: Sequence[dict[str, Any]], doc: Document) -> dict[int, str]:
    """Set verbatimScientificName of the records of an article to the form of the article at their
    evidence. items: the records with their evidence ({"record", "table", "cells", "text"}, as
    ensemble.article_items). Call this before maptask.derive_fields, which gives scientificName and
    taxonRank from the new form. Returns {item_index: previous_name} for replaced names as hints."""
    hints: dict[int, str] = {}
    for i, item in enumerate(items):
        record = item["record"]
        previous = record.get("verbatimScientificName", "")
        if item.get("table") and item.get("cells"):
            name = table_taxon_name(record, doc.table(item["table"]), item["cells"])
        else:
            name = text_taxon_name(record, item.get("text", ""))
        if name:
            if previous and previous != name:
                hints[i] = previous
            record["verbatimScientificName"] = name
    return hints


_GENUS = re.compile(r"[A-Z][a-z]{2,}")
_MARK_AFTER = r"(?=\s*(?:$|[(\[^*†‡§,;:]))"  # After a subspecies epithet: the end, a bracket or a mark


def article_genera(records: Sequence[Mapping[str, str]]) -> set[str]:
    """The genera in full of the taxon names of the records of an article ("Nyctinomops")."""
    out: set[str] = set()
    for record in records:
        for column in ("verbatimScientificName", "scientificName"):
            words = name_words(record.get(column, ""))
            if words and _GENUS.fullmatch(words[0]):
                out.add(words[0])
    return out


@lru_cache(maxsize=256)
def _taxa_pattern(genera: frozenset[str]) -> re.Pattern[str] | None:
    """One regex for the taxon names with one of the genera (label_taxa)."""
    if not genera:
        return None
    stop = "|".join(sorted(_NOT_EPITHETS))
    full = "|".join(re.escape(g) for g in sorted(genera))
    abbr_prefixes = sorted(
        {g[:k] for g in genera for k in range(1, min(3, len(g)) + 1)},
        key=lambda p: (-len(p), p),
    )
    abbr = "|".join(rf"{re.escape(p)}\." for p in abbr_prefixes)
    word = rf"(?!(?:{stop})\b)[a-z]{{3,}}"
    return re.compile(rf"(?<!\w)(?:(?:{full})\s+|(?:{abbr})\s*){word}(?:\s+{word}{_MARK_AFTER})?(?!\w)")


def label_taxa(labels: Sequence[str], genera: set[str] | frozenset[str]) -> list[str]:
    """The taxon names in labels with a genus of the article, in full or abbreviated with a dot
    ("Nyctinomops macrotis", "N. macrotis"), and a subspecies epithet at the end of a label or before a
    bracket or a mark (as name_pattern). In the order of the labels, each name one time."""
    pattern = _taxa_pattern(frozenset(genera))
    found: list[str] = []
    if pattern is None:
        return found
    for text in labels:
        for match in pattern.finditer(text):
            name = " ".join(match.group(0).split())
            if name not in found:
                found.append(name)
    return found


def _name_key(name: str, genera: frozenset[str] = frozenset()) -> tuple[str, tuple[str, ...]]:
    """Normalized (genus_key, epithets): preserves distinct full genera sharing an initial while
    resolving unambiguous genus abbreviations ("N. macrotis" -> "Nyctinomops") when `genera` is given."""
    words = name_words(name)
    if not words:
        return ("", ())
    genus = words[0]
    epithets = tuple(words[1:])
    if genus.endswith(".") or len(genus) <= 2:
        prefix = genus.rstrip(".")
        matches = [g for g in genera if g.startswith(prefix)]
        if len(matches) == 1:
            return (matches[0], epithets)
        return (prefix, epithets)
    return (genus, epithets)


class _TableCells:
    """The labels, the taxon names in the labels and the numbers of the cells of one table, each
    computed one time (an article can have thousands of records in large tables)."""

    def __init__(self, table: Table, genera: frozenset[str]) -> None:
        self.table = table
        self.genera = genera
        self._labels: dict[tuple[int, int], list[str]] = {}
        self._names: dict[tuple[int, int], list[str]] = {}
        self._keys: dict[tuple[int, int], set[tuple[str, tuple[str, ...]]]] = {}
        self._numbers: dict[tuple[int, int], set[str]] = table._cache.setdefault("cell_numbers", {})
        self.texts = [table.caption, *(cell.text for cell in table.cells())]  # All the text of the table

    def labels(self, r: int, c: int) -> list[str]:
        if (r, c) not in self._labels:
            column, row = cell_lines(self.table, r, c)
            self._labels[(r, c)] = [*row, *column]
        return self._labels[(r, c)]

    def names(self, r: int, c: int) -> list[str]:
        if (r, c) not in self._names:
            self._names[(r, c)] = label_taxa(self.labels(r, c), self.genera)
        return self._names[(r, c)]

    def keys(self, r: int, c: int) -> set[tuple[str, tuple[str, ...]]]:
        if (r, c) not in self._keys:
            self._keys[(r, c)] = {_name_key(n, self.genera) for n in self.names(r, c)}
        return self._keys[(r, c)]

    def numbers(self, r: int, c: int) -> set[str]:
        if (r, c) not in self._numbers:
            self._numbers[(r, c)] = numbers_in(self.table.text_at(r, c), min_value=0)
        return self._numbers[(r, c)]


def table_taxon(
    record: Mapping[str, str],
    table: Table,
    cells: Sequence[tuple[int, int]],
    genera: set[str],
    *,
    _cells: _TableCells | None = None,
) -> str:
    """The taxon name that the labels of the value cells of a record give, if the name of the record is
    not in the table (its cells and its caption); else "". A name of the record in another part of the
    table stays: the model can read a table better than the grid of the parse (CV: a correction of such
    names made the client rows worse, numbers -0.018 [-0.036, -0.001]).

    Each value cell must have labels with exactly one taxon name, the same for all the cells. The other
    cells of the same row and of the same column with a value of the record must not have another taxon
    in their labels: then the value does not tell its taxon ("" too)."""
    info = _cells or _TableCells(table, frozenset(genera))
    own = name_pattern(record.get("verbatimScientificName", ""), subspecies=True)
    if own is None or any(own.search(text) for text in info.texts):
        return ""  # The name of the record is in the table (or the record has no name)
    wanted = row_numbers(record)
    keys: set[tuple[str, tuple[str, ...]]] = set()
    name = ""
    for r, c in value_cells(record, table, cells):
        found = info.names(r, c)
        if len(found) != 1:
            return ""
        keys |= info.keys(r, c)
        name = name or found[0]
        for k in range(table.n_cols):
            if k != c and info.numbers(r, k) & wanted:
                keys |= info.keys(r, k)
        for k in range(table.n_rows):
            if k != r and info.numbers(k, c) & wanted:
                keys |= info.keys(k, c)
        if len(keys) > 1:
            return ""
    return name if len(keys) == 1 else ""


def correct_table_taxa(items: Sequence[dict[str, Any]], doc: Document) -> int:
    """Give each record with table evidence the taxon of the labels of its value cells (table_taxon),
    if the model wrote another taxon: in a table with the taxa in the column headers, the model can put
    the values of a column under the taxon of another column (gold article 014: the values of "N.
    macrotis" under "Nyctinomops femorosaccus"). A changed record loses its scientificName, so
    maptask.derive_fields gives it again for the new name. Call this after the evidence and before
    article_taxon_names. Returns the number of changed records."""
    genera = article_genera([item["record"] for item in items])
    tables: dict[str, _TableCells] = {}
    changed = 0
    for item in items:
        if not (item.get("table") and item.get("cells")):
            continue
        record = item["record"]
        table_id = item["table"]
        if table_id not in tables:
            tables[table_id] = _TableCells(doc.table(table_id), frozenset(genera))
        info = tables[table_id]
        name = table_taxon(record, info.table, item["cells"], genera, _cells=info)
        if name:
            record["verbatimScientificName"] = name
            record.pop("scientificName", None)
            changed += 1
    return changed
