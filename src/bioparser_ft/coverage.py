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


_THOUSANDS = re.compile(r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?")
_DECIMAL_COMMA = re.compile(r"^[+-]?\d+,\d+$")
_PLAIN_DECIMAL = re.compile(r"^-?\d+(?:\.\d+)?$")
MAX_DECIMAL_CHARS = 64


def parse_decimal(text: str, *, allow_scientific: bool = False) -> Decimal | None:
    """Parse a numeric string ("1,234.5", "12,5", "−0.3") into a finite ``Decimal``, or ``None``.

    Preserves trailing decimal places (no ``normalize()``), so callers such as ``pool_records`` can
    inspect ``exponent``. Rejects strings over ``MAX_DECIMAL_CHARS``, underscores (Python numeric
    separators), non-finite values, and huge exponents (``abs(adjusted()) > 100``).
    When ``allow_scientific`` is False (default), only plain signed decimals are accepted.
    """
    num = text.strip().replace("−", "-")
    if not num or len(num) > MAX_DECIMAL_CHARS or "_" in num:
        return None
    if _THOUSANDS.fullmatch(num.lstrip("+-")):
        num = num.replace(",", "")
    elif _DECIMAL_COMMA.fullmatch(num):
        num = num.replace(",", ".")
    if not allow_scientific and not _PLAIN_DECIMAL.fullmatch(num):
        return None
    try:
        d = Decimal(num)
        if not d.is_finite() or abs(d.adjusted()) > 100:
            return None
        return d
    except (InvalidOperation, ArithmeticError):
        return None


def normalize_number(text: str) -> str | None:
    """Return canonical decimal string ("5.20" -> "5.2", "5.0" -> "5", "1,234.5" -> "1234.5"), or None."""
    d = parse_decimal(text, allow_scientific=True)
    if d is None:
        return None
    return format(d.normalize(), "f")


def _canonical_numbers(token: str) -> set[tuple[str, bool]]:
    """Return {(canonical_str, had_decimal)} for one numeric token.

    '5.20' -> {('5.2', True)}; '5.0' -> {('5', True)}; '1,5' -> {('1.5', True)};
    '1,234' -> {('1234', False), ('1.234', True)} (ambiguous thousands vs decimal comma);
    '1,234.5' -> {('1234.5', True)}.
    """
    candidates: list[tuple[str, bool]] = []
    if "," not in token:
        candidates.append((token, "." in token))
    elif _THOUSANDS.fullmatch(token):
        candidates.append((token.replace(",", ""), "." in token))
        if token.count(",") == 1 and "." not in token:
            candidates.append((token.replace(",", "."), True))
    elif token.count(",") == 1 and "." not in token:
        candidates.append((token.replace(",", "."), True))
    out: set[tuple[str, bool]] = set()
    for v, is_decimal in candidates:
        try:
            d = Decimal(v)
            if not d.is_finite() or abs(d.adjusted()) > 100:
                continue
            out.add((format(d.normalize(), "f"), is_decimal))
        except (InvalidOperation, ArithmeticError):
            continue
    return out


def token_number_sets(text: str, *, min_value: int = 10) -> list[set[str]]:
    """Return one set of canonical interpretations per numeric token in `text`.

    Each numeric token yields a non-empty set (size 1 for unambiguous numbers, size 2 only for
    ambiguous `1,234` thousands-vs-decimal-comma tokens). Decimals like `5.0` are always kept even
    when their normalized form is an integer below `min_value`.
    """
    groups: list[set[str]] = []
    for token in _NUMBER.findall(text):
        if len(token) > MAX_NUMBER_CHARS:
            continue  # int() below stops with an error above 4,300 digits
        alts: set[str] = set()
        for canon, is_decimal in _canonical_numbers(token):
            if is_decimal or "." in canon or int(canon) >= min_value:
                alts.add(canon)
        if alts:
            groups.append(alts)
    return groups


def numbers_in(text: str, *, min_value: int = 10) -> set[str]:
    """The canonical numbers of the text, without plain integers below min_value. A small integer
    such as "3" is in almost all articles, so it does not show if a value is in the text; decimals
    such as "5.0" are always kept."""
    out: set[str] = set()
    for alts in token_number_sets(text, min_value=min_value):
        out |= alts
    return out


def all_numbers_in(text: str, allowed: set[str] | frozenset[str], *, min_value: int = 0) -> bool:
    """True if every numeric token in `text` has at least one canonical interpretation in `allowed`."""
    return all(bool(alts & allowed) for alts in token_number_sets(text, min_value=min_value))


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
    groups: list[set[str]] = []
    for column in SUPPORT_COLUMNS:
        groups.extend(token_number_sets(record.get(column, "")))
    if not groups:
        return "unchecked"
    found = sum(bool(alts & text_numbers) for alts in groups)
    return "all" if found == len(groups) else "some" if found else "none"


def label_coverage(markdown: str, records: Iterable[Mapping[str, str]], sample: int = 10) -> Coverage:
    records = list(records)
    md_numbers = numbers_in(markdown)
    gold_groups: set[frozenset[str]] = set()
    for rec in records:
        for col in VALUE_COLUMNS:
            for alts in token_number_sets(rec.get(col, "")):
                gold_groups.add(frozenset(alts))
    found_groups = {g for g in gold_groups if g & md_numbers}
    missing = {min(g) for g in (gold_groups - found_groups)}

    md_words = set(_WORD.findall(markdown.casefold()))
    names = {k for r in records if (k := _name_key(r.get("verbatimScientificName", "")))}
    names_found = names & md_words

    def by_magnitude(values: set[str]) -> list[str]:
        return sorted(values, key=lambda s: (-len(s), s))[:sample]

    return Coverage(
        values_total=len(gold_groups),
        values_found=len(found_groups),
        names_total=len(names),
        names_found=len(names_found),
        missing_values=by_magnitude(missing),
        missing_names=sorted(names - names_found)[:sample],
    )


def invented_numbers(
    records: Iterable[Mapping[str, str]],
    text: str,
    *,
    allowed: set[str] | frozenset[str] | None = None,
) -> tuple[int, int]:
    """Return (invented, generated): the numbers in the VALUE_COLUMNS of the records, and how many of
    them are not in text. A number that is not in the input is a value that the model invented.

    All numbers count here (min_value=0), also small counts, because the check is on the output.
    """
    text_nums = allowed if allowed is not None else numbers_in(text, min_value=0)
    generated = [
        alts
        for rec in records
        for col in VALUE_COLUMNS
        for alts in token_number_sets(rec.get(col, ""), min_value=0)
    ]
    return sum(not (alts & text_nums) for alts in generated), len(generated)
