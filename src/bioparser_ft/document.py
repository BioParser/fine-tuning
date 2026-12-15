"""The document model of a parsed PDF: blocks with their pages and sections, and tables as grids.

MinerU 4.2.3 (``--format zip``) writes ``structured_content.json`` next to ``markdown.md``. Each page
has a list of blocks. Each block has a type, a position (``bbox``, from 0 to 1 of the page) and its
content. Tables have their captions and footnotes, and ``continues_prev`` marks a table that
continues the table before it (on the next page). The evidence of a label row (``evidence.py``)
and the table mappings (Phase 2 of the plan) use this model. The old pipeline uses ``markdown.md``.

The text of each block gets the same cleaning as the model input (``markdown.clean_markdown``), so
that the numbers have the same form. Standard library only.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .linking import ZIP_ERRORS, read_zip_member
from .markdown import clean_markdown, ends_back_matter, is_back_matter

STRUCTURED_MEMBER = "structured_content.json"  # MinerU 4.2.3 --format zip
MAX_JSON_BYTES = 64 * 1024 * 1024  # The largest file of the delivered articles is 15 MB (053, 514 pages)
# Block types that are not article text: the parts that repeat on each page.
FURNITURE_TYPES = frozenset({"header", "footer", "page_number", "aside_text"})
# The largest rowspan and colspan that the grid accepts. A larger value is an error in the HTML, and
# a hostile value (rowspan="100000000") can make a very large grid.
MAX_SPAN = 1_000
MAX_GRID_CELLS = 200_000
_PIPE_SEPARATOR = re.compile(r":?-{3,}:?")
# Inline tags in the text of a pipe-table cell. The character limits keep the time linear.
_SUP = re.compile(r"<sup>([^<]{0,200})</sup>", re.IGNORECASE)
_SUB = re.compile(r"<sub>([^<]{0,200})</sub>", re.IGNORECASE)
_BREAK = re.compile(r"<br\s{0,5}/?>", re.IGNORECASE)
_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+[^<>]{0,200})?/?>")


@dataclass(frozen=True)
class Block:
    """One block of the parsed PDF."""

    index: int  # The position in the document, over all the pages
    page: int  # The PDF page, from 1
    type: str  # The MinerU type: text, table, paragraph_title, ref_text, header, ...
    bbox: tuple[float, ...]  # (x0, y0, x1, y1), from 0 to 1 of the page
    text: str  # The cleaned content. For a table: the HTML or pipe text of the table
    section: str = ""  # The title of the last section title before the block
    level: int | None = None  # The level of a title block
    continues_prev: bool = False  # MinerU: the block continues the block before it
    back_matter: bool = False  # In the references, acknowledgements, funding and similar sections

    @property
    def furniture(self) -> bool:
        return self.type in FURNITURE_TYPES


@dataclass(frozen=True)
class Cell:
    """One cell of a table. A merged cell fills all the grid positions of its rowspan and colspan."""

    text: str  # The text: tags removed, <sup>x</sup> as "^x" and <sub>x</sub> as "_x"
    row: int  # The first grid row of the cell
    col: int  # The first grid column of the cell
    rowspan: int = 1
    colspan: int = 1


@dataclass
class Table:
    """One table block as a grid of cells. grid[r][c] is the cell at row r and column c."""

    id: str  # "T1", "T2", ... in the order of the document
    block: Block  # The source block: page, bbox, section and the table text
    caption: str
    footnotes: tuple[str, ...]
    grid: list[list[Cell]]
    kind: str  # "html", "pipe", or "text" if the content is not a table that the parser can read
    continues: str | None = None  # The id of the table that this table continues
    image: str = ""  # The image of the table in the zip file, for a review
    _cache: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def n_rows(self) -> int:
        return len(self.grid)

    @property
    def n_cols(self) -> int:
        return len(self.grid[0]) if self.grid else 0

    def text_at(self, row: int, col: int) -> str:
        return self.grid[row][col].text

    def cells(self) -> Iterator[Cell]:
        """Each cell one time (a merged cell is not repeated), in the order of the rows."""
        for r, row in enumerate(self.grid):
            for c, cell in enumerate(row):
                if cell.row == r and cell.col == c:
                    yield cell


@dataclass
class Document:
    """A parsed article."""

    key: str  # The name of the parsed file without ".zip", for example "014"
    title: str
    pages: int
    parse_mode: str  # MinerU: "txt" for a PDF with a text layer, "ocr" for a scan
    blocks: list[Block] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    references: list[str] = field(default_factory=list)  # The entries of the reference list
    _table_by_id: dict[str, Table] = field(default_factory=dict, init=False, repr=False, compare=False)
    _cache: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)

    def body(self) -> list[Block]:
        """The blocks of the article text: not the page parts, not the back matter."""
        return [b for b in self.blocks if not b.furniture and not b.back_matter]

    def table(self, table_id: str) -> Table:
        if len(self._table_by_id) != len(self.tables):
            self._table_by_id = {t.id: t for t in self.tables}
        if table_id in self._table_by_id:
            return self._table_by_id[table_id]
        self._table_by_id = {t.id: t for t in self.tables}
        if table_id in self._table_by_id:
            return self._table_by_id[table_id]
        raise KeyError(table_id)


class _TableParser(HTMLParser):
    """Collect the rows of an HTML table: for each cell its text, rowspan and colspan."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[tuple[str, int, int]]] = []
        self._cell: list[str] | None = None
        self._span = (1, 1)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            if self._cell is not None:  # Close an unclosed cell before starting the next row
                self._end_cell()
            self.rows.append([])
        elif tag in ("td", "th"):
            if not self.rows:
                self.rows.append([])
            if self._cell is not None:  # A cell without its end tag ends at the next cell
                self._end_cell()
            values = dict(attrs)
            self._span = (_span(values.get("rowspan")), _span(values.get("colspan")))
            self._cell = []
        elif self._cell is not None:
            if tag == "sup":
                self._cell.append("^")
            elif tag == "sub":
                self._cell.append("_")
            elif tag == "br":
                self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th", "tr") and self._cell is not None:
            self._end_cell()

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)

    def _end_cell(self) -> None:
        assert self._cell is not None
        self.rows[-1].append((" ".join("".join(self._cell).split()), *self._span))
        self._cell = None

    def close(self) -> None:
        super().close()
        if self._cell is not None:
            self._end_cell()


def _span(value: str | None) -> int:
    try:
        return min(max(int(value or "1"), 1), MAX_SPAN)
    except ValueError:
        return 1


def inline_text(text: str) -> str:
    """The text of a pipe-table cell as the HTML parser gives it: "41.3<sup>a</sup>" -> "41.3^a"."""
    if "<" not in text and "&" not in text:
        return text
    t = _SUP.sub(lambda m: "^" + m.group(1), text)
    t = _SUB.sub(lambda m: "_" + m.group(1), t)
    t = _TAG.sub("", _BREAK.sub(" ", t))
    return " ".join(html.unescape(t).split())


def _split_pipe_line(line: str) -> list[str]:
    """Split "| a | b \\| c |" into ["a", "b | c"]. An escaped pipe stays in its cell."""
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|") and not body.endswith("\\|"):
        body = body[:-1]
    cells: list[str] = []
    current: list[str] = []
    i = 0
    while i < len(body):
        if body.startswith("\\|", i):
            current.append("|")
            i += 2
            continue
        if body[i] == "|":
            cells.append("".join(current))
            current = []
        else:
            current.append(body[i])
        i += 1
    cells.append("".join(current))
    return [" ".join(c.split()) for c in cells]


def pipe_rows(text: str) -> list[list[tuple[str, int, int]]]:
    """The rows of a Markdown pipe table, without the separator line ("| --- | --- |")."""
    rows: list[list[tuple[str, int, int]]] = []
    for line in text.split("\n"):
        if not line.strip().startswith("|"):
            continue
        cells = _split_pipe_line(line)
        if any(cells) and all(_PIPE_SEPARATOR.fullmatch(c) for c in cells if c):
            continue
        rows.append([(inline_text(c), 1, 1) for c in cells])
    return rows


def html_rows(html: str) -> list[list[tuple[str, int, int]]]:
    """The rows of an HTML table: for each cell its text, rowspan and colspan."""
    parser = _TableParser()
    parser.feed(html)
    parser.close()
    return parser.rows


def build_grid(rows: Sequence[Sequence[tuple[str, int, int]]]) -> list[list[Cell]]:
    """Put the cells in a rectangular grid. A merged cell fills each position of its span.

    A rowspan below the last row is cut at the last row, as a browser does. A row with fewer cells
    gets empty cells at its end.
    """
    n_rows = len(rows)
    placed: dict[tuple[int, int], Cell] = {}
    n_cols = 0
    for r, cells in enumerate(rows):
        c = 0
        for text, rowspan, colspan in cells:
            while (r, c) in placed:
                c += 1
            cell = Cell(text, r, c, min(rowspan, n_rows - r), colspan)
            if len(placed) + cell.rowspan * cell.colspan > MAX_GRID_CELLS:
                raise ValueError(f"table larger than {MAX_GRID_CELLS} cells")
            for dr in range(cell.rowspan):
                for dc in range(cell.colspan):
                    placed[(r + dr, c + dc)] = cell
            c += colspan
            n_cols = max(n_cols, c)
    if n_rows * n_cols > MAX_GRID_CELLS:
        raise ValueError(f"table larger than {MAX_GRID_CELLS} cells")
    return [[placed.get((r, c)) or Cell("", r, c) for c in range(n_cols)] for r in range(n_rows)]


def table_grid(text: str) -> tuple[str, list[list[Cell]]]:
    """Return the kind ("html", "pipe" or "text") and the grid of the content of a table block."""
    start = text.lstrip()
    if start.lower().startswith("<table"):
        return "html", build_grid(html_rows(start))
    if start.startswith("|"):
        return "pipe", build_grid(pipe_rows(start))
    return "text", []


def _contents(items: Any) -> list[str]:
    """The texts of a caption or footnote list: [{"bbox": ..., "content": "..."}, ...] or strings."""
    if not isinstance(items, list):
        return []
    out = []
    for item in items:
        text = item.get("content", "") if isinstance(item, Mapping) else str(item)
        text = clean_markdown(str(text), drop_back_matter=False)
        if text:
            out.append(text)
    return out


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _bbox(value: Any) -> tuple[float, ...]:
    try:
        return tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return ()


def build_document(structured: Mapping[str, Any], key: str) -> Document:
    """Make the document model from the content of structured_content.json."""
    mineru = structured.get("extensions", {}).get("mineru", {})
    pages = structured.get("pages", [])
    doc = Document(key=key, title="", pages=len(pages), parse_mode=str(mineru.get("parse_mode", "")))
    section = ""
    back = False
    index = 0
    for page in pages:
        page_no = _int(page.get("page_idx"), 0) + 1
        for raw in page.get("blocks", []):
            kind = str(raw.get("type", ""))
            text = clean_markdown(str(raw.get("content", "")), drop_back_matter=False)
            level = _int(raw["level"]) if "level" in raw else None
            if kind == "paragraph_title":
                section = text
                back = is_back_matter(text)
            elif kind == "doc_title" and not doc.title:
                doc.title = text
            elif back and kind not in FURNITURE_TYPES and (kind == "table" or ends_back_matter(text)):
                back = False
            block = Block(
                index=index,
                page=page_no,
                type=kind,
                bbox=_bbox(raw.get("bbox")),
                text=text,
                section=section,
                level=level,
                continues_prev=bool(raw.get("continues_prev", False)),
                back_matter=back,
            )
            index += 1
            doc.blocks.append(block)
            if kind == "table":
                grid_kind, grid = table_grid(text)
                previous = doc.tables[-1].id if doc.tables and block.continues_prev else None
                doc.tables.append(
                    Table(
                        id=f"T{len(doc.tables) + 1}",
                        block=block,
                        caption=" ".join(_contents(raw.get("captions"))),
                        footnotes=tuple(_contents(raw.get("footnotes"))),
                        grid=grid,
                        kind=grid_kind,
                        continues=previous,
                        image=str(raw.get("image_source", "")),
                    )
                )
            elif kind == "ref_text" and text:
                if block.continues_prev and doc.references:
                    doc.references[-1] = f"{doc.references[-1]} {text}"
                else:
                    doc.references.append(text)
    return doc


def read_structured(path: Path, max_bytes: int = MAX_JSON_BYTES) -> dict[str, Any]:
    """Read structured_content.json from a MinerU zip file. Raises ValueError for a bad file."""
    try:
        data = read_zip_member(path, STRUCTURED_MEMBER, max_bytes)
    except ZIP_ERRORS as exc:
        raise ValueError(f"{path.name}: no readable {STRUCTURED_MEMBER} ({exc})") from exc
    try:
        content = json.loads(data.decode("utf-8", errors="replace"))
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"{path.name}:{STRUCTURED_MEMBER}: not JSON ({exc})") from exc
    if not isinstance(content, dict) or not isinstance(content.get("pages"), list):
        raise ValueError(f"{path.name}:{STRUCTURED_MEMBER}: no page list")
    return content


def load_document(path: str | Path, key: str | None = None) -> Document:
    """Read the document model of a parsed MinerU zip file."""
    p = Path(path)
    return build_document(read_structured(p), key if key is not None else p.stem)
