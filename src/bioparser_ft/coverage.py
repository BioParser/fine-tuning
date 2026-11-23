"""The numbers of the label rows that are in the parsed text of their article (stdlib only).

An article is useful only if its label values are in its parsed text. A low coverage can show a TSV
file linked to the wrong PDF, or tables that the parser lost (for example tables as images). It can
also show values from supplementary files. pairing.exclusion_reason excludes such an article.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

VALUE_COLUMNS = (
    "verbatimTraitValue",
    "measurementValue_min",
    "measurementValue_max",
    "dispersion",
    "individualCount",
)
# The value columns of a row for coverage.row_support. individualCount is not in the list: a small
# sample size such as "12" is in almost every article.
SUPPORT_COLUMNS = ("verbatimTraitValue", "measurementValue_min", "measurementValue_max", "dispersion")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
MAX_NUMBER_CHARS = 30  # A longer digit run (an ID, a sequence or OCR noise) is not a label value
_WORD = re.compile(r"[a-z]+")
_NAME_STOPWORDS = frozenset({"cf", "aff", "sp", "spp", "nov", "nr", "n", "var", "ssp", "subsp"})


def _canonical_numbers(token: str) -> set[str]:
    """'5.20' -> {'5.2'}; '1,234' -> {'1234', '1.234'} (thousands or decimal comma)."""
    variants = {token}
    if "," in token:
        variants.add(token.replace(",", ""))
        if token.count(",") == 1 and "." not in token:
            variants.add(token.replace(",", "."))
    out: set[str] = set()
    for v in variants:
        try:
            out.add(format(Decimal(v).normalize(), "f"))
        except InvalidOperation:
            continue
    return out


def numbers_in(text: str, *, min_value: int = 10) -> set[str]:
    """The canonical numbers of the text, without the integers below min_value. A small count such as
    "3" is in almost all articles, so it does not show if a value is in the text."""
    out: set[str] = set()
    for token in _NUMBER.findall(text):
        if len(token) > MAX_NUMBER_CHARS:
            continue  # int() below stops with an error above 4,300 digits
        for canon in _canonical_numbers(token):
            if "." in canon or int(canon) >= min_value:
                out.add(canon)
    return out


def _name_key(name: str) -> str:
    """Most specific lower-case epithet of a name (genus if there is none)."""
    words: list[str] = re.findall(r"[A-Za-z]+", name)
    epithets = [w.casefold() for w in words[1:] if w.islower() and w.casefold() not in _NAME_STOPWORDS]
    if epithets:
        return epithets[-1]
    return words[0].casefold() if words else ""


@dataclass
class Coverage:
    values_total: int
    values_found: int
    names_total: int
    names_found: int
    missing_values: list[str] = field(default_factory=list)  # sample, for the report
    missing_names: list[str] = field(default_factory=list)

    @property
    def value_ratio(self) -> float | None:
        return self.values_found / self.values_total if self.values_total else None

    @property
    def name_ratio(self) -> float | None:
        return self.names_found / self.names_total if self.names_total else None


def row_support(record: Mapping[str, str], text_numbers: set[str]) -> str:
    """Return "all", "some" or "none": the part of the values of the row that are in the text.

    text_numbers is numbers_in(text). The result is "unchecked" for a row without a number that
    the check can use, for example a text value or only small integers.
    """
    numbers: set[str] = set()
    for column in SUPPORT_COLUMNS:
        numbers |= numbers_in(record.get(column, ""))
    if not numbers:
        return "unchecked"
    found = numbers & text_numbers
    return "all" if found == numbers else "some" if found else "none"


def label_coverage(markdown: str, records: Iterable[Mapping[str, str]], sample: int = 10) -> Coverage:
    records = list(records)
    md_numbers = numbers_in(markdown)
    gold_numbers: set[str] = set()
    for rec in records:
        for col in VALUE_COLUMNS:
            gold_numbers |= numbers_in(rec.get(col, ""))
    found = gold_numbers & md_numbers

    md_words = set(_WORD.findall(markdown.casefold()))
    names = {k for r in records if (k := _name_key(r.get("verbatimScientificName", "")))}
    names_found = names & md_words

    def by_magnitude(values: set[str]) -> list[str]:
        return sorted(values, key=lambda s: (-len(s), s))[:sample]

    return Coverage(
        values_total=len(gold_numbers),
        values_found=len(found),
        names_total=len(names),
        names_found=len(names_found),
        missing_values=by_magnitude(gold_numbers - found),
        missing_names=sorted(names - names_found)[:sample],
    )


def invented_numbers(records: Iterable[Mapping[str, str]], text: str) -> tuple[int, int]:
    """Return (invented, generated): the numbers in the VALUE_COLUMNS of the records, and how many of
    them are not in text. A number that is not in the input is a value that the model invented.

    All numbers count here (min_value=0), also small counts, because the check is on the output.
    """
    allowed = numbers_in(text, min_value=0)
    generated = [
        n for rec in records for col in VALUE_COLUMNS for n in numbers_in(rec.get(col, ""), min_value=0)
    ]
    return sum(n not in allowed for n in generated), len(generated)
