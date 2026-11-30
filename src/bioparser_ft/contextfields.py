"""The context fields of a record from its evidence (the client rules, docs/annotation.md sections 5 and 6).

The block model learned the context fields of the delivered labels, and these often have a value that the
article does not state at the values ("Adult" for most records: on the silver targets of the CV articles the
model writes lifeStage in 42% of the aligned records, the targets have it in 10%). The rules: "sex and life
stage when the table, its caption or the sentence states them for the values"; "only what the article
states"; statisticalMethod "the words of the article".

article_context_fields sets, for each record with evidence:

* sex and lifeStage from the first of these places that states one: the labels of the value cells (the row
  and the column: "Males", "♀♀", "F" in a header row, "adults"), the caption and the footnotes of the table,
  the sentence of a text record. One value: that value. More values: the value of the model if it is one of
  them, else "Mixed" for sex when the caption states both sexes, else empty. No place states one: empty.
* statisticalMethod, for a record with a dispersion, as the first place writes it ("SD", "S.E.",
  "standard deviation"). If no place states it, the value of the model stays: the methods can state it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from .document import Document, Table
from .tables import CELL_CODES
from .traitnames import cell_lines, value_cells

# The words of a sex or a life stage in a text, and their field value. The order counts: "subadult" before
# "adult", "both sexes" before "males"
_SEX_WORDS = (
    (re.compile(r"\b(?:both sexes|sexes (?:combined|pooled)|(?:combined|pooled) sexes)\b", re.I), "Mixed"),
    (re.compile(r"\bfemales?\b|♀", re.I), "Female"),
    (re.compile(r"\bmales?\b|♂", re.I), "Male"),
)
_STAGE_WORDS = (
    (re.compile(r"\bsub-?adults?\b|\bsubad\.", re.I), "Subadult"),
    (re.compile(r"\bjuveniles?\b|\bjuv\.", re.I), "Juvenile"),
    (re.compile(r"\badults?\b|\bad\.", re.I), "Adult"),
)
_STATISTIC = re.compile(
    r"\b(?:(?i:standard deviations?|standard errors?(?: of the mean)?)|S\.E\.M\.|S\.D\.|S\.E\.|SEM|SD|SE)(?!\w)"
)
_CONTINUED_CAPTION = re.compile(
    r"^\s*(?:table|tab\.|tabla|tabela|tableau)\s*([A-Z]?\d+)\b.*?(?:continued|cont\.|contd\.?)",
    re.IGNORECASE,
)
_TABLE_NUM = re.compile(r"^\s*(?:table|tab\.|tabla|tabela|tableau)\s*([A-Z]?\d+)\b", re.IGNORECASE)


def _effective_captions(table: Table, doc: Document) -> list[str]:
    """Return [caption, *footnotes] for table, inheriting parent caption on continued tables."""
    texts = [table.caption, *table.footnotes]
    parent: Table | None = None
    if table.continues:
        parent = next((t for t in doc.tables if t.id == table.continues), None)
    if parent is None:
        m_cont = _CONTINUED_CAPTION.match(table.caption or "")
        if m_cont:
            target_num = m_cont.group(1).casefold()
            for prev in doc.tables:
                if prev.id == table.id:
                    break
                m_prev = _TABLE_NUM.match(prev.caption or "")
                if (
                    m_prev
                    and m_prev.group(1).casefold() == target_num
                    and not _CONTINUED_CAPTION.match(prev.caption or "")
                ):
                    parent = prev
                    break
    if parent is not None:
        texts = [table.caption, parent.caption, *table.footnotes, *parent.footnotes]
    return texts


def _found(
    texts: Sequence[str], words: Sequence[tuple[re.Pattern[str], str]], column: str, labels: bool
) -> list[str]:
    """The field values that the texts state, each one time. A whole label can also be a code ("F", "♂♂")."""
    out: list[str] = []
    for text in texts:
        value = CELL_CODES.get(column, {}).get(text.strip().casefold()) if labels else None
        if value is None:
            # "subadults" is not also "adults", "females" is not also "males": the first word wins in each text
            value = next((v for pattern, v in words if pattern.search(text)), None)
            if value is not None and column == "sex":
                both = re.search(r"\bfemales?\b|♀", text, re.I) and re.search(
                    r"(?<!fe)\bmales?\b|♂", text, re.I
                )
                if both and value != "Mixed":
                    out += [v for v in ("Female", "Male") if v not in out]
                    continue
        if value is not None and value not in out:
            out.append(value)
    return out


def _places(item: dict[str, Any], doc: Document) -> tuple[list[list[str]], Table | None]:
    """The texts of the places of a record, from the most specific: the labels of its value cells; the caption
    and the footnotes of its table; its sentence."""
    if item.get("table") and item.get("cells"):
        table = doc.table(item["table"])
        labels: list[str] = []
        for r, c in value_cells(item["record"], table, item["cells"]):
            column, row = cell_lines(table, r, c)
            labels += [*row, *column]
        return [labels, _effective_captions(table, doc)], table
    return [[item.get("text", "")]], None


def _choose(levels: list[list[str]], model: str, *, caption_level: int | None, sex: bool) -> str:
    for n, values in enumerate(levels):
        if not values:
            continue
        if len(values) == 1:
            return values[0]
        if model in values:
            return model
        if sex and n == caption_level and "Female" in values and "Male" in values:
            return "Mixed"
        return ""
    return ""


def article_context_fields(items: Sequence[dict[str, Any]], doc: Document) -> int:
    """Set sex, lifeStage and statisticalMethod of the records from their evidence (see the module). Call it
    after the names (traitnames, taxonnames) and before the warnings. Returns the number of changed fields."""
    changed = 0
    for item in items:
        record = item["record"]
        places, table = _places(item, doc)
        caption_level = 1 if table is not None else None
        for column, words in (("sex", _SEX_WORDS), ("lifeStage", _STAGE_WORDS)):
            levels = [
                _found(texts, words, column, labels=(n == 0 and table is not None))
                for n, texts in enumerate(places)
            ]
            value = _choose(levels, record.get(column, ""), caption_level=caption_level, sex=column == "sex")
            if value != record.get(column, ""):
                changed += 1
                if value:
                    record[column] = value
                else:
                    record.pop(column, None)
        if record.get("dispersion"):
            stated = next(
                (m.group(0) for texts in places for text in texts if (m := _STATISTIC.search(text))), ""
            )
            if stated and stated != record.get("statisticalMethod", ""):
                record["statisticalMethod"] = stated
                changed += 1
    return changed
