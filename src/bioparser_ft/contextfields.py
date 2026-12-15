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
from .names import article_text
from .schema import CELL_CODES
from .traitnames import cell_lines, value_cells

# The words of a sex or a life stage in a text, and their field value. The order counts: "subadult" before
# "adult", "both sexes" before "males"
SEX_WORDS = (
    (re.compile(r"\b(?:both sexes|sexes (?:combined|pooled)|(?:combined|pooled) sexes)\b", re.I), "Mixed"),
    (re.compile(r"\bfemales?\b|♀", re.I), "Female"),
    (re.compile(r"\bmales?\b|♂", re.I), "Male"),
)
STAGE_WORDS = (
    (re.compile(r"\bsub-?adults?\b|\bsubad\.", re.I), "Subadult"),
    (re.compile(r"\bjuveniles?\b|\bjuv\.", re.I), "Juvenile"),
    (re.compile(r"(?<!sub-)(?<!sub)\badults?\b|\bad\.", re.I), "Adult"),
)
_STATISTIC_STRONG = re.compile(
    r"\b(?:(?i:standard deviations?|standard errors?(?: of the mean)?)|S\.E\.M\.|S\.D\.|S\.E\.|SEM|SD)(?!\w)"
)
# Bare "SE" must not match compass directions like "SE Brazil", "SE USA", "in SE Europe", or "NW/SE".
_STATISTIC_SE = re.compile(
    r"(?<!\w)(?<!in\s)(?<!from\s)(?<!near\s)(?<!of\s)(?<!to\s)(?<!NW/)(?<!NE/)(?<!SW/)SE(?!\w)(?!\s+[A-Z])"
)
STATISTIC_PATTERN = re.compile(rf"(?:{_STATISTIC_STRONG.pattern}|{_STATISTIC_SE.pattern})")
_SEX_WORDS = SEX_WORDS  # Backwards-compatible aliases
_STAGE_WORDS = STAGE_WORDS
_STATISTIC = STATISTIC_PATTERN
_CONTINUED_CAPTION = re.compile(
    r"^\s*(?:table|tab\.|tabla|tabela|tableau)\s*([A-Z]?\d+)\b.*?(?:continued|cont\.|contd\.?)",
    re.IGNORECASE,
)
_TABLE_NUM = re.compile(r"^\s*(?:table|tab\.|tabla|tabela|tableau)\s*([A-Z]?\d+)\b", re.IGNORECASE)


def _find_parent_table(table: Table, doc: Document) -> Table | None:
    if table.continues:
        try:
            return doc.table(table.continues)
        except KeyError:
            pass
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
                return prev
    return None


def effective_captions(table: Table, doc: Document) -> list[str]:
    """Return [captions..., *footnotes...] for table, walking multi-hop continued-table chains."""
    cache_key = f"effective_captions:{id(doc)}:{len(doc.tables)}"
    cached: list[str] | None = table._cache.get(cache_key)
    if cached is not None:
        return cached
    captions = [table.caption]
    footnotes = list(table.footnotes)
    seen = {table.id}
    cur = table
    while (parent := _find_parent_table(cur, doc)) is not None and parent.id not in seen:
        seen.add(parent.id)
        captions.append(parent.caption)
        footnotes.extend(parent.footnotes)
        cur = parent
    result = [*captions, *footnotes]
    table._cache[cache_key] = result
    return result


_effective_captions = effective_captions  # Backwards-compatible alias


def find_context_values(
    texts: Sequence[str], words: Sequence[tuple[re.Pattern[str], str]], column: str, labels: bool
) -> list[str]:
    """The field values that the texts state, each one time. A whole label can also be a code ("F", "♂♂")."""
    out: list[str] = []
    for text in texts:
        code_value = CELL_CODES.get(column, {}).get(text.strip().casefold()) if labels else None
        if code_value is not None:
            if code_value not in out:
                out.append(code_value)
            continue
        matched = [v for pattern, v in words if pattern.search(text)]
        if column == "sex" and "Mixed" in matched:
            if "Mixed" not in out:
                out.append("Mixed")
            continue
        for v in matched:
            if v not in out:
                out.append(v)
    return out


_found = find_context_values  # Backwards-compatible alias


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
    model_cf = model.strip().casefold()
    for n, values in enumerate(levels):
        if not values:
            continue
        if len(values) == 1:
            return values[0]
        if model_cf:
            for v in values:
                if v.casefold() == model_cf:
                    return v
        if sex and n == caption_level and "Female" in values and "Male" in values:
            return "Mixed"
        return ""
    return ""


def _find_statistic(places: Sequence[Sequence[str]]) -> str:
    """Find dispersion statistic across place levels, preferring unambiguous terms over bare 'SE'."""
    for texts in places:
        for text_part in texts:
            if m := _STATISTIC_STRONG.search(text_part):
                return m.group(0)
        for text_part in texts:
            if m := _STATISTIC_SE.search(text_part):
                return m.group(0)
    return ""


def _same_token_char(a: str, b: str) -> bool:
    return (a.isalpha() and b.isalpha()) or (a.isdigit() and b.isdigit())


def _bounded(text: str, start: int, end: int) -> bool:
    left_ok = start == 0 or not _same_token_char(text[start - 1], text[start])
    right_ok = end == len(text) or not _same_token_char(text[end - 1], text[end])
    return left_ok and right_ok


def _text_present(needle: str, haystack: str, haystack_folded: str) -> bool:
    """True if needle appears as a bounded span in haystack (case-insensitive, flexible whitespace)."""
    needle = needle.strip()
    if not needle or not haystack:
        return False
    folded = needle.casefold()
    pos = 0
    while (idx := haystack_folded.find(folded, pos)) >= 0:
        if _bounded(haystack_folded, idx, idx + len(folded)):
            return True
        pos = idx + 1
    words = needle.split()
    if len(words) > 1:
        pattern = re.compile(r"\s+".join(re.escape(w) for w in words), re.IGNORECASE)
        for match in pattern.finditer(haystack):
            if _bounded(haystack, match.start(), match.end()):
                return True
    return False


def ground_locality_fields(items: Sequence[dict[str, Any]], text: str) -> int:
    """Drop verbatimLocality values that do not appear as a bounded span in the article text."""
    changed = 0
    if not text:
        for item in items:
            if item["record"].get("verbatimLocality", "").strip():
                item["record"].pop("verbatimLocality", None)
                changed += 1
        return changed
    folded = text.casefold()
    cache: dict[str, bool] = {}
    for item in items:
        rec = item["record"]
        locality = rec.get("verbatimLocality", "").strip()
        if not locality:
            continue
        if locality not in cache:
            cache[locality] = _text_present(locality, text, folded)
        if not cache[locality]:
            rec.pop("verbatimLocality", None)
            changed += 1
    return changed


def article_context_fields(items: Sequence[dict[str, Any]], doc: Document, *, text: str | None = None) -> int:
    """Set sex, lifeStage and statisticalMethod of the records from their evidence (see the module),
    and prune verbatimLocality values absent from the article text. Call it after the names
    (traitnames, taxonnames) and before the warnings. Returns the number of changed fields."""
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
            stated = _find_statistic(places)
            if stated and stated != record.get("statisticalMethod", ""):
                record["statisticalMethod"] = stated
                changed += 1
    if any(item["record"].get("verbatimLocality", "").strip() for item in items):
        if text is None:
            text = article_text(doc)
        changed += ground_locality_fields(items, text)
    return changed
