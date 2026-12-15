"""Production record normalization, label cleaning, and specimen pooling utilities (stdlib only).

Extracted from ``tables.py`` so production evaluation, validation, ensembling, and context/trait
alignment modules do not depend on the table-mapping subsystem (``tables``, ``induce``, ``maptask``,
``maprun``).
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from .coverage import parse_decimal
from .schema import CANONICAL_VALUES, CELL_CODES, STATISTIC_WORDS
from .tsv import canonicalize


@dataclass(frozen=True)
class CellRecord:
    """One record extracted from a table, with its evidence."""

    record: dict[str, str]  # ETS columns (full names)
    table: str
    page: int
    cells: tuple[tuple[int, int], ...]  # (row, column) of the value cells
    text: str  # The texts of the value cells (" | ")


# Marks after a value: footnote superscripts ("^a", "^{a}", "^1" after digits/parens) and asterisks/daggers.
# Preserves tooth/unit exponents ("M^2-M^2"), ordinals ("2^nd"), and trailing punctuation ("41.3^a-45.2", "(38.0-45.2^a)").
FOOTNOTE_MARKS = re.compile(
    r"\^(?!\{?(?:st|nd|rd|th)\}?(?![A-Za-z]))"
    r"(?:\{(?:[A-Za-z]{1,2}(?:,[A-Za-z]{1,2})*|[*†‡§¶#]+|\d{1,2})\}"
    r"|[A-Za-z]{1,2}(?:,[A-Za-z]{1,2})*(?![A-Za-z0-9])"
    r"|[*†‡§¶#]+"
    r"|(?<=[0-9)\]]\^)\d{1,2}(?![0-9A-Za-z]))"
    r"|[*†‡§¶]+"
)
_MARKS = FOOTNOTE_MARKS
_SUPERSCRIPTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_ORDINAL = re.compile(r"(?<=\d)\^\{?(st|nd|rd|th)\}?(?![A-Za-z])", re.IGNORECASE)
_LABEL_UNIT = re.compile(r"\s*[\(\[]\s*(?:mm|cm|m|mg|g|kg|ml|Hz|kHz|ms|s|%|°C|N/m\S*)\s*[\)\]]\s*$")
_VALUE_CHARS = frozenset("0123456789.,±()[]–—−-")

# The ETS words of the codes (docs/annotation.md section 6): "F" -> "female", "juv." -> "juvenile"
ETS_CODES: Mapping[str, Mapping[str, str]] = {
    column: {code: word.lower() for code, word in codes.items()} for column, codes in CELL_CODES.items()
}


def canonical_field(column: str, value: str) -> str:
    """The form of a value that the labels use: "F" -> "Female", "males" -> "Male", "sd" -> "SD"."""
    value = " ".join(value.split())
    value = CELL_CODES.get(column, {}).get(value.casefold(), value)
    return canonicalize(column, value)


def verbatim_field(column: str, value: str) -> str:
    """The value as the article writes it. Only a code of a sex or a life stage becomes its ETS word."""
    value = " ".join(value.split())
    return ETS_CODES.get(column, {}).get(value.casefold(), value)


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


def is_value_text(text: str) -> bool:
    """True for the text of a value cell ("12.5", "40 ± 2 (38-42)"): digits and value marks only."""
    return any(c.isdigit() for c in text) and all(c in _VALUE_CHARS or c.isspace() for c in text)


def qualifies_values(label: str) -> bool:
    """True for a label that tells the group or the form of the values of a line, not its trait: a
    sex or a life stage ("♀♀", "M", "adults") or the name of a statistic ("Mean ± SD")."""
    word = label.casefold()
    if any(word in CANONICAL_VALUES[c] or word in CELL_CODES[c] for c in ("sex", "lifeStage")):
        return True
    tokens = re.findall(r"[^\W\d_]+", word.replace(".", ""))
    return bool(tokens) and all(t in STATISTIC_WORDS for t in tokens)


def number_value(text: str) -> Decimal | None:
    """The number of a value ("1,234.5", "12,5", "-0.3"), or None for a text that is not a number."""
    return parse_decimal(text, allow_scientific=False)


# The number fields of the record of one specimen, and the fields of a summary
_SPECIMEN_NUMBERS = ("verbatimTraitValue", "individualCount")
_SUMMARY_FIELDS = ("measurementValue_min", "measurementValue_max", "dispersion", "statisticalMethod")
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
