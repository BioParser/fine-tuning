"""The reader and the writer of the client ETS TSV files (stdlib only).

The client files (the labels) are exports of Excel. A cell can be in quotes and contain TABs and
CRLF line breaks, for example ``"Greatest Length of Skull<TAB>/Breadth Across Molars"`` or more
references with CRLF between them. The reader uses the ``csv`` module, which knows the quotes:
``line.split("\\t")`` breaks 150 rows of the delivered data. ``normalize_cell`` gives each cell one
line without TAB, so that the written TSV files have one record on each line.
"""

from __future__ import annotations

import csv
import io
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .schema import (
    CANONICAL_VALUES,
    DITTO,
    DITTO_COLUMNS,
    DITTO_READ_COLUMNS,
    DOCUMENT_COLUMNS,
    ETS_COLUMNS,
    LIST_SEPARATOR,
    MODEL_COLUMNS,
)

Record = dict[str, str]

MAX_TSV_BYTES = 64 * 1024 * 1024  # largest delivered file is 2.8 MB
SUSPICIOUS_CELL_CHARS = 4000  # longer usually means an unbalanced quote swallowed rows
MAX_WARNINGS = 50  # per file / per parse; keeps reports readable

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")  # keeps \t \n \r
_ZERO_WIDTH = re.compile(r"[\u200b-\u200d\u2060\ufeff]")
_LINE_BREAK = re.compile(r"[\r\n\u2028\u2029]")
_INLINE_WS = re.compile(r"\s+")  # Unicode-aware: TAB, NBSP (801 cells), thin spaces, ...
_NUMERIC_LEADING_MINUS = re.compile(r"^-(?:\d+(?:[.,]\d+)?|\.\d+)$")


def _join_whitespace(match: re.Match[str]) -> str:
    """Return LIST_SEPARATOR for a whitespace run with a line break, and one space for other runs.

    normalize_cell uses this function in one regex pass. So the time is linear for each cell.
    """
    return LIST_SEPARATOR if _LINE_BREAK.search(match.group()) else " "


def normalize_cell(value: str | None) -> str:
    """Make a cell one line of text without invisible characters.

    The steps: NFC; remove the control characters and the characters of zero width; remove the
    spaces at the start and at the end (2,275 delivered cells had them, for example "mm " or
    " 0.1 mm"); join the line breaks with " | "; make each other run of spaces, TABs and NBSPs one
    space.
    The code does not use NFKC on purpose: NFKC changes units such as "mm²" to "mm2".
    """
    if not value:
        return ""
    v = unicodedata.normalize("NFC", value)
    v = _ZERO_WIDTH.sub("", _CONTROL.sub("", v)).strip()
    return _INLINE_WS.sub(_join_whitespace, v).strip()


def canonicalize(column: str, value: str) -> str:
    """Map controlled-vocabulary variants (case, plurals, known typos) to one form."""
    table = CANONICAL_VALUES.get(column)
    if not table or not value:
        return value
    return table.get(value.casefold(), value)


def normalize_record(raw: Mapping[str, str], columns: Sequence[str] = ETS_COLUMNS) -> Record:
    return {c: canonicalize(c, normalize_cell(raw.get(c, ""))) for c in columns}


# --------------------------------------------------------------------------- client files


@dataclass
class EtsTable:
    path: Path
    records: list[Record]
    warnings: list[str] = field(default_factory=list)


def read_ets_tsv(path: str | Path) -> EtsTable:
    """Read one client ETS export (quote-aware), mapping columns by header name."""
    path = Path(path)
    with path.open("rb") as fh:
        raw = fh.read(MAX_TSV_BYTES + 1)
    if len(raw) > MAX_TSV_BYTES:
        raise ValueError(f"{path.name}: exceeds MAX_TSV_BYTES ({MAX_TSV_BYTES} bytes)")
    warnings: list[str] = []
    try:
        text = raw.decode("utf-8-sig")  # tolerate a BOM from Excel
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
        warnings.append("not valid UTF-8; decoded as cp1252 (check special characters)")

    # newline="" and csv: a cell in quotes can contain CR, LF and TAB (an export of Excel).
    reader = csv.reader(io.StringIO(text, newline=""), delimiter="\t", quotechar='"', strict=False)
    try:
        rows = list(reader)
    except csv.Error as exc:  # e.g. "field larger than field limit": an unclosed quote
        raise ValueError(f"{path.name}: unparseable TSV ({exc})") from exc
    if not rows:
        raise ValueError(f"{path.name}: empty file")

    header = [normalize_cell(h) for h in rows[0]]
    index: dict[str, int] = {}
    for i, name in enumerate(header):
        if name in ETS_COLUMNS and name not in index:
            index[name] = i
        elif name:
            warnings.append(f"unknown or duplicate column {name!r} ignored")
    missing = [c for c in ETS_COLUMNS if c not in index]
    if missing:
        warnings.append(f"missing columns filled with empty values: {missing}")
    if not index:
        raise ValueError(f"{path.name}: no ETS columns in header {header[:5]}")

    records: list[Record] = []
    for n, row in enumerate(rows[1:], start=1):  # n = record number (not physical line)
        if not any(cell.strip() for cell in row):
            continue
        if len(row) > len(header) and any(c.strip() for c in row[len(header) :]):
            warnings.append(f"record {n}: {len(row)} cells for {len(header)} columns, extra dropped")
        raw_rec = {c: (row[i] if i < len(row) else "") for c, i in index.items()}
        long = [c for c, v in raw_rec.items() if len(v) > SUSPICIOUS_CELL_CHARS]
        if long:
            warnings.append(f"record {n}: very long cell in {long} (unbalanced quote?)")
        records.append(normalize_record(raw_rec))
    return EtsTable(path=path, records=records, warnings=warnings[:MAX_WARNINGS])


# --------------------------------------------------------------------------- model dialect


def _safe_tsv_cell(value: str) -> str:
    """Normalize a cell and neutralize spreadsheet formula triggers (=, +, @, non-numeric -)."""
    cell = normalize_cell(value)
    if not cell:
        return cell
    first = cell[0]
    if first in ("=", "+", "@") or (first == "-" and not _NUMERIC_LEADING_MINUS.fullmatch(cell)):
        return "'" + cell
    return cell


def to_ets_tsv(records: Sequence[Mapping[str, str]]) -> str:
    """Write records in the client's full 20-column ETS layout (quote-safe TSV, LF)."""
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", quotechar='"', quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    writer.writerow(ETS_COLUMNS)
    for rec in records:
        writer.writerow([_safe_tsv_cell(rec.get(c, "")) for c in ETS_COLUMNS])
    return buf.getvalue()


# The output of the block model: the rows as a TSV table (schema.OUTPUT_FORMATS "tsv"), and its parser.


def to_model_tsv(records: Sequence[Mapping[str, str]], columns: Sequence[str] = MODEL_COLUMNS) -> str:
    """Serialise records as the training target: header + one line per record.

    Document-level columns (``references``) are written only when they change, i.e.
    normally on the first data row; ``parse_model_tsv`` forward-fills them. A cell of
    DITTO_COLUMNS that is equal to the cell above is written as DITTO; ``parse_model_tsv``
    gives it the value of the cell above again. No trailing newline: the training text
    ends with the EOS token directly after the last cell (TRL appends EOS only when the
    text does not already end with it).
    """
    lines = ["\t".join(columns)]
    last: dict[str, str] = {}  # The last non-empty value of each document column
    above: dict[str, str] = {}  # The values of the row above
    for rec in records:
        cells = []
        for col in columns:
            value = normalize_cell(rec.get(col, ""))
            cell = value
            if col in DOCUMENT_COLUMNS:
                if value and value == last.get(col):
                    cell = ""  # same as the row above -> "ditto"
                elif value:
                    last[col] = value
            elif col in DITTO_COLUMNS and value and value == above.get(col):
                cell = DITTO
            above[col] = value
            cells.append(cell)
        lines.append("\t".join(cells))
    return "\n".join(lines)


@dataclass
class ParsedTsv:
    records: list[Record]
    warnings: list[str]
    header_ok: bool
    malformed_rows: int


_FENCE = re.compile(r"^\s*```")


REPETITION_WARN_RUN = 25  # identical consecutive rows usually mean a degenerate loop


def _strip_think_blocks_tsv(text: str) -> tuple[str, bool]:
    """Remove closed <think>...</think> spans in linear O(N) time."""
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


def parse_model_tsv(text: str, columns: Sequence[str] = MODEL_COLUMNS, *, complete: bool = True) -> ParsedTsv:
    """Parse model output into records with ``columns`` keys; never raises on bad output.

    ``complete=False`` means generation stopped at max_new_tokens (no EOS). Then the text
    after the last line break is a partial row, and the parser drops it. If the cut is
    directly after a line break, all rows are full and the parser keeps them. Repairs are reported in
    ``warnings``: missing header, header in another order (mapped by name), rows with
    the wrong number of cells (padded/truncated), code fences, think blocks.
    """
    warnings: list[str] = []
    text, unterminated_think = _strip_think_blocks_tsv(text)
    if unterminated_think:
        warnings.append("unterminated <think> block; text after it ignored")
    lines = [ln.rstrip("\r") for ln in text.split("\n")]
    after_last_break = lines[-1]  # The text after the last line break. It is "" if the cut is after a row.
    if any(_FENCE.match(ln) for ln in lines):
        warnings.append("code fences removed")
    lines = [ln for ln in lines if ln.strip() and not _FENCE.match(ln)]
    if not complete:
        if after_last_break.strip() and not _FENCE.match(after_last_break):
            lines.pop()  # This line is the last item of `lines`, because the filter keeps it
            warnings.append("generation hit max_new_tokens; dropped the last (partial) row")
        else:
            warnings.append("generation hit max_new_tokens after a full row; the next rows are not there")

    expected = list(columns)
    names = expected
    header_ok = False
    if lines:
        first = [c.strip() for c in lines[0].split("\t")]
        if first == expected:
            header_ok = True
            lines = lines[1:]
        elif sum(c in ETS_COLUMNS for c in first) >= max(3, len(first) // 2):
            names = first  # a header with another order/column set: map by name
            unknown = [c for c in first if c not in expected]
            warnings.append(f"header differs from expected columns; mapped by name (ignored: {unknown})")
            lines = lines[1:]
        else:
            warnings.append("no header line; assuming the expected column order")

    records: list[Record] = []
    malformed = 0
    run, prev = 0, None
    for n, line in enumerate(lines, start=1):
        cells = line.split("\t")
        if [c.strip() for c in cells] == names:
            continue  # header repeated mid-output
        while len(cells) > len(names) and not cells[-1].strip():
            cells.pop()  # trailing empty cells are harmless
        if len(cells) != len(names):
            malformed += 1
            if malformed <= MAX_WARNINGS:
                warnings.append(f"row {n}: {len(cells)} cells, expected {len(names)}")
            cells = (cells + [""] * len(names))[: len(names)]
        rec = dict.fromkeys(expected, "")
        for name, cell in zip(names, cells, strict=True):
            if name in rec:
                rec[name] = normalize_cell(cell)
        run = run + 1 if line == prev else 1
        prev = line
        if run == REPETITION_WARN_RUN:
            warnings.append(f"row {n}: {run} identical consecutive rows (repetition loop?)")
        records.append(rec)

    last: dict[str, str] = {}
    above: dict[str, str] = {}
    first_row_dittos = 0
    for rec in records:  # forward-fill "ditto" cells of document-level columns
        for col in DOCUMENT_COLUMNS:
            if col not in rec:
                continue
            if rec[col]:
                last[col] = rec[col]
            elif col in last:
                rec[col] = last[col]
        for col in DITTO_READ_COLUMNS:  # DITTO: the value of the cell above
            if rec.get(col) == DITTO:
                if col not in above:
                    first_row_dittos += 1
                rec[col] = above.get(col, "")
            above[col] = rec.get(col, "")
    if first_row_dittos:
        warnings.append(f"{first_row_dittos} {DITTO} cells in the first row have no cell above; left empty")
    return ParsedTsv(records=records, warnings=warnings, header_ok=header_ok, malformed_rows=malformed)
