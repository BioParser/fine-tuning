"""The warnings of the records (stdlib only).

The client decisions (docs/annotation.md section 6) ask for a warning in these cases:

* a value of a field with an ETS vocabulary (sex, lifeStage) that is not in the vocabulary;
* a derived value that is not certain: a name that gives no rank;
* numbers that do not agree: a value outside its range, a minimum larger than the maximum, an n that
  is not a whole number of 1 or more, or a negative dispersion;
* a number that is not in the evidence of its record (the cells or the sentence);
* a verbatim name or locality that the article does not write.

add_warnings writes the warnings in the column "warnings", with schema.LIST_SEPARATOR between them.
A warning that the record has (for example the warning of a pooled summary) stays.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from .schema import LIST_SEPARATOR
from .tables import number_value

# The ETS vocabulary of the fields. A capital letter or a plural ("Males") is the same term.
VOCABULARIES: Mapping[str, frozenset[str]] = {
    "sex": frozenset({"male", "female", "hermaphrodite", "unknown"}),
    "lifeStage": frozenset({"adult", "subadult", "juvenile", "unknown"}),
}
# The columns that the article must write as they are in the record
VERBATIM_COLUMNS = ("verbatimScientificName", "verbatimTraitName", "verbatimLocality")
NUMBER_COLUMNS = (
    "verbatimTraitValue",
    "measurementValue_min",
    "measurementValue_max",
    "dispersion",
    "individualCount",
)
POOLED = "calculated from"  # The start of the warning of tables.pool_records
_SUPERSCRIPTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def normalized_text(text: str) -> str:
    """The text for a search: superscripts and subscripts as in the labels ("^3" -> "³"), one space
    between the words, and no capital letters."""
    text = re.sub(r"\^(\d+)", lambda m: m.group(1).translate(_SUPERSCRIPTS), text)
    text = re.sub(r"_(\d+)", lambda m: m.group(1).translate(_SUBSCRIPTS), text)
    return " ".join(text.split()).casefold()


def _in_vocabulary(column: str, value: str) -> bool:
    word = " ".join(value.split()).casefold()
    terms = VOCABULARIES[column]
    return word in terms or (word.endswith("s") and word[:-1] in terms)


def record_warnings(item: Mapping[str, Any], article: str) -> list[str]:
    """The warnings of one record. item: {"record", "text" (the evidence text), ...}.
    article: the normalized text of the article (normalized_text)."""
    record: Mapping[str, str] = item["record"]
    out: list[str] = []
    for column in VOCABULARIES:
        value = record.get(column, "")
        if value and not _in_vocabulary(column, value):
            out.append(f"{column} {value!r} is not in the ETS vocabulary")
    if record.get("verbatimScientificName") and not record.get("taxonRank"):
        out.append("the name gives no taxonRank")
    numbers: dict[str, Decimal] = {}
    for column in NUMBER_COLUMNS:
        if (value := record.get(column, "")) and (number := number_value(value)) is not None:
            numbers[column] = number
    low, high = numbers.get("measurementValue_min"), numbers.get("measurementValue_max")
    mean = numbers.get("verbatimTraitValue")
    if low is not None and high is not None and low > high:
        out.append("the minimum is larger than the maximum")
    if mean is not None and ((low is not None and mean < low) or (high is not None and mean > high)):
        out.append("the value is outside its range")
    n = record.get("individualCount", "")
    if n and not (n.isdigit() and int(n) >= 1):
        out.append(f"individualCount {n!r} is not a whole number of 1 or more")
    if (dispersion := numbers.get("dispersion")) is not None and dispersion < 0:
        out.append("the dispersion is negative")
    pooled = POOLED in record.get("warnings", "")
    evidence = " ".join(str(item.get("text", "")).split())
    for column in NUMBER_COLUMNS:
        value = record.get(column, "")
        if (
            column == "individualCount"
            or not value
            or (pooled and column in ("verbatimTraitValue", "dispersion"))
        ):
            continue
        if value not in evidence:
            out.append(f"{column} {value!r} is not in its evidence")
    for column in VERBATIM_COLUMNS:
        value = record.get(column, "")
        if value and normalized_text(value) not in article:
            out.append(f"{column} {value!r} is not in the article")
    return out


def add_warnings(items: Sequence[Mapping[str, Any]], article: str) -> None:
    """Add the warnings of record_warnings to each record. article: the text of the article (for
    example maptask.article_text); the function normalizes it."""
    text = normalized_text(article)
    for item in items:
        record = item["record"]
        old = [w for w in record.get("warnings", "").split(LIST_SEPARATOR) if w]
        new = [w for w in record_warnings(item, text) if w not in old]
        if new:
            record["warnings"] = LIST_SEPARATOR.join(old + new)
