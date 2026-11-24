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

import re
from collections.abc import Mapping, Sequence
from typing import Any

from .document import Document, Table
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


def name_words(name: str) -> list[str]:
    """The words of a taxon name without "sp. nov.", a subgenus and the authority: "Myotis
    (Chrysopteron) ater Peters, 1866" gives ["Myotis", "ater"]."""
    words = NEW_NAME.sub("", " ".join(name.split())).split()
    out = words[:1]
    for word in words[1:]:
        if _SUBGENUS.fullmatch(word):
            continue
        if not _NAME_WORD.fullmatch(word):
            break  # An author, a year or other text
        out.append(word)
    return out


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
        start = rf"{re.escape(genus[:-1])}[a-z]*\.?"
    elif re.fullmatch(r"[A-Z][a-z]+", genus):
        start = rf"(?:{re.escape(genus)}|{re.escape(genus[0])}[a-z]{{0,2}}\.?)"
    else:
        return None
    if not epithets:
        return re.compile(rf"(?<!\w){re.escape(genus)}(?!\w)")
    tail = "".join(rf"\s*{re.escape(word)}" for word in epithets)
    extra = ""
    if subspecies and len(epithets) == 1:
        stop = "|".join(sorted(_NOT_EPITHETS))
        extra = rf"(?:\s+(?!(?:{stop})\b)[a-z]{{3,}}(?=\s*(?:$|[(\[^*†‡§,;:])))?"
    return re.compile(rf"(?<!\w){start}(?:\s*{_SUBGENUS.pattern})?(?:\s*(?:cf|aff)\.)?{tail}{extra}(?!\w)")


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


def article_taxon_names(items: Sequence[dict[str, Any]], doc: Document) -> None:
    """Set verbatimScientificName of the records of an article to the form of the article at their
    evidence. items: the records with their evidence ({"record", "table", "cells", "text"}, as
    ensemble.article_items). Call this before maptask.derive_fields, which gives scientificName and
    taxonRank from the new form."""
    for item in items:
        record = item["record"]
        if item.get("table") and item.get("cells"):
            name = table_taxon_name(record, doc.table(item["table"]), item["cells"])
        else:
            name = text_taxon_name(record, item.get("text", ""))
        if name:
            record["verbatimScientificName"] = name
