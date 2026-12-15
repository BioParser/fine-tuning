"""The output formats of the model: one record per line. Stdlib only.

keyed (key=value fields with TABs):

    taxon=Myotis ater<TAB>rank=Species<TAB>trait=Forearm length (FA)<TAB>unit=mm<TAB>n=12<TAB>value=37.42
    taxon="<TAB>rank="<TAB>trait=Body mass<TAB>unit=g<TAB>n=12<TAB>value=5.8

Until PROMPT_VERSION ets-tsv-v3, the model wrote a TSV with the 19 columns in fixed positions. Most
cells of a row are empty, so a row was mostly runs of TABs, and the model had to count them: 55% of
the generated rows of the 4B model had too few or too many cells, and each value after the error
went into the wrong column. Now the model writes only the fields that have a value, each with its
key. A missing TAB cannot move a value to another column, and an empty cell costs no tokens.

Rules (schema.OUTPUT_KEYS gives the keys, in the order of MODEL_COLUMNS):

* A field that is not written is empty.
* In the long text columns (schema.DITTO_COLUMNS), the value DITTO means "the value of the line above".
  The format keyed_taxon writes the taxon in full on each line (schema.ditto_columns).
  The parser also reads DITTO in the other text columns (schema.DITTO_READ_COLUMNS), for old models.
* The citation (ref) is written on the first line only. The parser copies it to the other lines.
* A block without measurements is the line NO_RECORDS.

json (JSON Lines, schema.OUTPUT_FORMATS): one object for each record, with the same keys, all values
in full (no DITTO), ref in the first object only:

    {"taxon": "Myotis ater", "rank": "Species", "trait": "Forearm length (FA)", "value": "37.42"}

parse_model_text reads both: a line that starts with "{" is a JSON object.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence

from .schema import (
    DEFAULT_FORMAT,
    DITTO,
    DITTO_READ_COLUMNS,
    DOCUMENT_COLUMNS,
    MODEL_COLUMNS,
    NO_RECORDS,
    OUTPUT_FORMATS,
    OUTPUT_KEYS,
    ditto_columns,
)
from .tsv import MAX_WARNINGS, REPETITION_WARN_RUN, ParsedTsv, Record, normalize_cell

COLUMN_OF_KEY: dict[str, str] = {key: col for col, key in OUTPUT_KEYS.items()}
_FENCE = re.compile(r"^\s*```")


def strip_think_blocks(text: str) -> tuple[str, bool]:
    """Remove all closed <think>...</think> spans in linear O(N) time.

    Returns (cleaned_text, had_unterminated_think). If an unclosed <think> remains, everything from
    that <think> onward is truncated cleanly without regex backtracking.
    """
    out: list[str] = []
    pos = 0
    while True:
        start = text.find("<think>", pos)
        if start < 0:
            out.append(text[pos:])
            return "".join(out), False
        out.append(text[pos:start])
        end = text.find("</think>", start + len("<think>"))
        if end < 0:
            return "".join(out), True
        pos = end + len("</think>")


def to_model_text(records: Sequence[Mapping[str, str]], output_format: str = DEFAULT_FORMAT) -> str:
    """Write records as the training target (no line break at the end), in schema.OUTPUT_FORMATS."""
    if output_format not in OUTPUT_FORMATS:
        raise ValueError(f"unknown output format {output_format!r}; use one of {OUTPUT_FORMATS}")
    if not records:
        return NO_RECORDS
    if output_format == "json":
        return _to_json_lines(records)
    ditto = ditto_columns(output_format)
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
            elif col in ditto and value and value == above.get(col):
                cell = DITTO
            above[col] = value
            if cell:
                fields.append(f"{OUTPUT_KEYS[col]}={cell}")
        lines.append("\t".join(fields))
    return "\n".join(lines)


def _to_json_lines(records: Sequence[Mapping[str, str]]) -> str:
    """One JSON object for each record, with the fields that have a value. ref in the first line only."""
    lines: list[str] = []
    citation = ""
    for rec in records:
        obj: dict[str, str] = {}
        for col in MODEL_COLUMNS:
            value = normalize_cell(rec.get(col, ""))
            if col in DOCUMENT_COLUMNS:
                if not value or value == citation:
                    continue
                citation = value
            if value:
                obj[OUTPUT_KEYS[col]] = value
        lines.append(json.dumps(obj, ensure_ascii=False))
    return "\n".join(lines)


def _json_objects(line: str) -> list[list[tuple[str, str]]] | None:
    """The (key, value) pairs of each JSON object on a line: one object, or an array of objects.

    Returns None if the line is not JSON. Items of an array that are not objects are left out.
    """
    text = line.strip().rstrip(",")
    if not text.startswith(("{", "[")):
        return None
    try:
        obj = json.loads(text)
    except (ValueError, RecursionError):
        return None
    items = obj if isinstance(obj, list) else [obj]
    return [
        [(str(k), "" if v is None else str(v)) for k, v in item.items()]
        for item in items
        if isinstance(item, dict)
    ]


def parse_model_text(text: str, *, complete: bool = True, dedupe: bool = True) -> ParsedTsv:
    """Parse the model output into records with the MODEL_COLUMNS keys. Never raises.

    complete=False means that the generation stopped at the token budget: then the text after the
    last line break is a partial line, and the parser drops it. Unknown keys and fields without "="
    are ignored and reported in the warnings. A line without a value of a known key (for example a
    sentence) is not a record. The text after an unterminated <think> is ignored.
    """
    warnings: list[str] = []
    text, unterminated_think = strip_think_blocks(text)
    if unterminated_think:  # For example, reasoning that the token budget cut
        warnings.append("unterminated <think> block; text after it ignored")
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
    unknown = 0  # Fields without a known key
    skipped = 0  # Lines without a field of a known key
    run, prev = 0, None
    for n, line in enumerate(lines, start=1):
        if not line.strip() or _FENCE.match(line) or line.strip().casefold() == NO_RECORDS:
            continue
        stripped = line.strip()
        if stripped in ("[", "]"):
            continue  # The model wrote a JSON array around the objects
        objects = _json_objects(line)
        if objects is None and stripped.startswith(("{", "[")):
            unknown += 1
            if unknown <= MAX_WARNINGS:
                warnings.append(f"line {n}: not valid JSON")
            continue
        if objects is None:  # The keyed format: key=value fields with TABs
            pairs = []
            for field_text in line.split("\t"):
                key, sep, value = field_text.partition("=")
                if not sep:
                    if field_text.strip():
                        unknown += 1
                        if unknown <= MAX_WARNINGS:
                            warnings.append(f"line {n}: field {field_text[:40]!r} has no key")
                    continue
                pairs.append((key, value))
            objects = [pairs]
        for pairs in objects:
            rec = dict.fromkeys(MODEL_COLUMNS, "")
            known = False
            for key, value in pairs:
                col = COLUMN_OF_KEY.get(key.strip())
                if col is None:
                    unknown += 1
                    if unknown <= MAX_WARNINGS:
                        warnings.append(f"line {n}: unknown key {key[:40]!r}")
                    continue
                rec[col] = normalize_cell(value)
                known = known or bool(rec[col])
            if not known:
                # Text that is not a record, e.g. "Here are the records:". An empty record would be a
                # wrong row in the ETS output and a false positive in the metrics.
                skipped += 1
                continue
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
        for col in DITTO_READ_COLUMNS:
            if rec[col] == DITTO:
                if col not in above:
                    first_dittos += 1
                rec[col] = above.get(col, "")
            above[col] = rec[col]
    # The labels have no repeated record in a block (build_dataset removes them). A repeated record
    # comes from a loop of the model, and it is a false positive.
    if dedupe:
        unique: list[Record] = []
        seen: set[tuple[str, ...]] = set()
        for rec in records:
            record_key = tuple(rec[c] for c in MODEL_COLUMNS)
            if record_key not in seen:
                seen.add(record_key)
                unique.append(rec)
        if len(unique) < len(records):
            warnings.append(f"{len(records) - len(unique)} repeated records removed")
            records = unique
    if skipped:
        warnings.append(f"{skipped} lines without a known key are not records; skipped")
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
