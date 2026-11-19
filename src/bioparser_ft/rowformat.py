"""The output format of the model: one record per line, key=value fields. Stdlib only.

    taxon=Myotis ater<TAB>rank=Species<TAB>trait=Forearm length (FA)<TAB>unit=mm<TAB>n=12<TAB>value=37.42
    taxon="<TAB>rank="<TAB>trait=Body mass<TAB>unit=g<TAB>n=12<TAB>value=5.8

Until PROMPT_VERSION ets-tsv-v3, the model wrote a TSV with the 19 columns in fixed positions. Most
cells of a row are empty, so a row was mostly runs of TABs, and the model had to count them: 55% of
the generated rows of the 4B model had too few or too many cells, and each value after the error
went into the wrong column. Now the model writes only the fields that have a value, each with its
key. A missing TAB cannot move a value to another column, and an empty cell costs no tokens.

Rules (schema.OUTPUT_KEYS gives the keys, in the order of MODEL_COLUMNS):

* A field that is not written is empty.
* In the text columns (schema.DITTO_COLUMNS), the value DITTO means "the value of the line above".
* The citation (ref) is written on the first line only. The parser copies it to the other lines.
* A block without measurements is the line NO_RECORDS.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from .schema import DITTO, DITTO_COLUMNS, DOCUMENT_COLUMNS, MODEL_COLUMNS, NO_RECORDS, OUTPUT_KEYS
from .tsv import MAX_WARNINGS, REPETITION_WARN_RUN, ParsedTsv, Record, normalize_cell

COLUMN_OF_KEY: dict[str, str] = {key: col for col, key in OUTPUT_KEYS.items()}
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"^\s*```")


def to_model_text(records: Sequence[Mapping[str, str]]) -> str:
    """Write records as the training target (no line break at the end)."""
    if not records:
        return NO_RECORDS
    lines: list[str] = []
    last: dict[str, str] = {}  # The last value of each document column
    above: dict[str, str] = {}  # The values of the line above
    for rec in records:
        fields: list[str] = []
        for col in MODEL_COLUMNS:
            value = normalize_cell(rec.get(col, ""))
            cell = value
            if col in DOCUMENT_COLUMNS:
                if value and value == last.get(col):
                    cell = ""  # The parser copies it from the line above
                elif value:
                    last[col] = value
            elif col in DITTO_COLUMNS and value and value == above.get(col):
                cell = DITTO
            above[col] = value
            if cell:
                fields.append(f"{OUTPUT_KEYS[col]}={cell}")
        lines.append("\t".join(fields))
    return "\n".join(lines)


def parse_model_text(text: str, *, complete: bool = True) -> ParsedTsv:
    """Parse the model output into records with the MODEL_COLUMNS keys. Never raises.

    complete=False means that the generation stopped at the token budget: then the text after the
    last line break is a partial line, and the parser drops it. Unknown keys and fields without "="
    are ignored and reported in the warnings.
    """
    warnings: list[str] = []
    text = _THINK_BLOCK.sub("", text)
    lines = [ln.rstrip("\r") for ln in text.split("\n")]
    if not complete:
        if lines[-1].strip():
            lines.pop()
            warnings.append("generation hit max_new_tokens; dropped the last (partial) line")
        else:
            warnings.append("generation hit max_new_tokens after a full line; the next lines are not there")
    if any(_FENCE.match(ln) for ln in lines):
        warnings.append("code fences removed")
    records: list[Record] = []
    unknown = 0
    run, prev = 0, None
    for n, line in enumerate(lines, start=1):
        if not line.strip() or _FENCE.match(line) or line.strip().casefold() == NO_RECORDS:
            continue
        rec = dict.fromkeys(MODEL_COLUMNS, "")
        for field_text in line.split("\t"):
            key, sep, value = field_text.partition("=")
            col = COLUMN_OF_KEY.get(key.strip())
            if not sep or col is None:
                if field_text.strip():
                    unknown += 1
                    if unknown <= MAX_WARNINGS:
                        warnings.append(f"line {n}: field {field_text[:40]!r} has no known key")
                continue
            rec[col] = normalize_cell(value)
        run = run + 1 if line == prev else 1
        prev = line
        if run == REPETITION_WARN_RUN:
            warnings.append(f"line {n}: {run} identical consecutive lines (repetition loop?)")
        records.append(rec)

    last: dict[str, str] = {}
    above: dict[str, str] = {}
    first_dittos = 0
    for rec in records:
        for col in DOCUMENT_COLUMNS:
            if rec[col]:
                last[col] = rec[col]
            elif col in last:
                rec[col] = last[col]
        for col in DITTO_COLUMNS:
            if rec[col] == DITTO:
                if col not in above:
                    first_dittos += 1
                rec[col] = above.get(col, "")
            above[col] = rec[col]
    if first_dittos:
        warnings.append(f"{first_dittos} {DITTO} fields in the first line have no line above; left empty")
    return ParsedTsv(records=records, warnings=warnings, header_ok=True, malformed_rows=unknown)


def traits_text(records: Sequence[Mapping[str, str]]) -> str:
    """The target of step 1 of two steps: one line for each taxon, with its traits, in label order.

    taxon=Myotis ater<TAB>traits=Forearm length (FA); Body mass
    """
    traits: dict[str, list[str]] = {}
    for rec in records:
        taxon = normalize_cell(rec.get("verbatimScientificName", ""))
        trait = normalize_cell(rec.get("verbatimTraitName", "")).replace(";", ",")
        names = traits.setdefault(taxon, [])
        if trait and trait not in names:
            names.append(trait)
    if not traits:
        return NO_RECORDS
    return "\n".join(f"taxon={taxon}\ttraits={'; '.join(names)}" for taxon, names in traits.items())
