"""The form of the HTML tables in the text of a block for the model (the setting table_form).

The model reads the tables of the parse as HTML. In a table with merged header cells (colspan), the model
must count the columns to find the header of a value: in a table of specimens with the species over
groups of specimen columns (gold article 014: "N. macrotis" over 4 columns), the outputs put values under
the wrong species. The forms:

* "html" (the default): the HTML of the parse as it is.
* "expanded": the same table as HTML without merged cells: a merged cell is in each position of its span,
  so each row has a cell for each column, and the header of a value is in the same position.
* "labeled": each row on one line. A row with values starts with its row labels (the cells before its
  first value); then each other cell with the labels of its column (the header rows over it, and the
  label rows between it and the values over it): "ToL: N. macrotis / CML1404 / F = 128 | ...". The other
  rows (the header rows, a row of labels) stay as their cells. The lines stay between <table> and </table>.
  A table with more than LABELED_MAX_CHARS characters in this form gets the form "expanded" (the labels
  of a wide table can make it 9 times longer: 2 of the 105 tables of the CV test blocks).

The cells have the text of the parser (document.html_rows: "<sup>a</sup>" as "^a"). A table that the
parser cannot read, or with no value cell, stays as it is in "expanded"; in "labeled" a table without a
value cell gives its rows as their cells. Use the same form for the training data and at inference (the
setting is in bioparser_ft.json, as glossary). Pipe tables do not change (they have no merged cells).
"""

from __future__ import annotations

import html
import re

from .document import Block, Cell, Table, build_grid, html_rows
from .traitnames import _is_value

TABLE_FORMS = ("html", "expanded", "labeled")
DEFAULT_TABLE_FORM = "html"
LABELED_MAX_CHARS = 20_000  # A longer labeled table gets the form "expanded"
_HTML_TABLE = re.compile(r"<table\b.*?(?:</table>|\Z)", re.IGNORECASE | re.DOTALL)


def _table(html_text: str) -> Table | None:
    try:
        grid = build_grid(html_rows(html_text))
    except ValueError:  # Larger than document.MAX_GRID_CELLS
        return None
    if not grid or not grid[0]:
        return None
    block = Block(index=0, page=0, type="table", bbox=(), text=html_text)
    return Table(id="T0", block=block, caption="", footnotes=(), grid=grid, kind="html")


def _cells_of_row(row: list[Cell], start: int = 0) -> list[Cell]:
    """The cells of a grid row from a column, a merged cell one time, without the empty cells."""
    out: list[Cell] = []
    seen: set[tuple[int, int]] = set()
    for cell in row[start:]:
        if cell.text and (cell.row, cell.col) not in seen:
            seen.add((cell.row, cell.col))
            out.append(cell)
    return out


def _expanded_from_table(table: Table) -> str:
    rows = [
        "<tr>" + "".join(f"<td>{html.escape(c.text, quote=False)}</td>" for c in row) + "</tr>"
        for row in table.grid
    ]
    return "<table>" + "".join(rows) + "</table>"


def expanded_table(html_text: str) -> str:
    """The HTML of a table without merged cells (the form "expanded")."""
    table = _table(html_text)
    if table is None:
        return html_text
    return _expanded_from_table(table)


def _column_labels(table: Table, top: int, r: int, c: int) -> list[str]:
    """The texts over a cell: the header rows (over the first row with a value), then the rows of labels
    between the cell and the value rows over it. Each text one time."""
    texts = [table.text_at(k, c) for k in range(min(top, r))]
    section: list[str] = []
    for k in range(r - 1, top - 1, -1):
        if any(_is_value(cell.text) for cell in table.grid[k]):
            break
        section.append(table.text_at(k, c))
    labels: list[str] = []
    for text in [*texts, *reversed(section)]:
        if text and text not in labels:
            labels.append(text)
    return labels


def labeled_table(html_text: str) -> str:
    """The lines of a table in the form "labeled"."""
    table = _table(html_text)
    if table is None:
        return html_text
    top = next((r for r, row in enumerate(table.grid) if any(_is_value(c.text) for c in row)), table.n_rows)
    lines: list[str] = []
    for r, row in enumerate(table.grid):
        values = [c for c, cell in enumerate(row) if _is_value(cell.text)]
        if r < top or not values:
            line = " | ".join(cell.text for cell in _cells_of_row(row))
            if line:
                lines.append(line)
            continue
        first = values[0]
        head = " / ".join(dict.fromkeys(cell.text for cell in _cells_of_row(row[:first])))
        parts = []
        for cell in _cells_of_row(row, first):
            labels = " / ".join(_column_labels(table, top, r, cell.col))
            parts.append(f"{labels} = {cell.text}" if labels else cell.text)
        lines.append((f"{head}: " if head else "") + " | ".join(parts))
    out = "<table>\n" + "\n".join(lines) + "\n</table>"
    return out if len(out) <= LABELED_MAX_CHARS else _expanded_from_table(table)


def table_form_text(text: str, form: str) -> str:
    """The text of a block with its HTML tables in a form of TABLE_FORMS."""
    if form == DEFAULT_TABLE_FORM:
        return text
    if form not in TABLE_FORMS:
        raise ValueError(f"unknown table form {form!r}; use one of {TABLE_FORMS}")
    convert = expanded_table if form == "expanded" else labeled_table
    return _HTML_TABLE.sub(lambda m: convert(m.group(0)), text)
