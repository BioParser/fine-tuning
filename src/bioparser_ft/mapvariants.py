"""Line permutations of a table and its mapping: more examples of the mapping task (stdlib only).

A variant moves the trait lines (or the group lines) of a table to other positions, and changes the
indexes of the mapping in the same way. The records of the variant are the records of the table: only
their places change. The model then learns to read the indexes of each table, not to remember them.

A permutation is possible only for a simple mapping: each trait has one cell without an offset, each
group is one line without extra cells, and the fields "from" a line are on the other axis. Header
lines (before the first line of the permuted axis that the mapping uses) do not move.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import replace

from .document import Cell, Table
from .tables import TableMapping


def _simple(mapping: TableMapping) -> bool:
    if not mapping.records or not mapping.traits or not mapping.groups:
        return False
    if any(len(t.cells) != 1 or t.cells[0][2] != 0 or t.from_cells for t in mapping.traits):
        return False
    return not any(g.extra for g in mapping.groups)


def permute_grid(table: Table, rows: Sequence[int], cols: Sequence[int]) -> Table:
    """A table whose cell (i, j) is the cell (rows[i], cols[j]) of the table. A merged cell becomes
    one cell in each of its positions (the text of the table for the model does not change)."""
    grid = [[Cell(table.grid[r][c].text, i, j) for j, c in enumerate(cols)] for i, r in enumerate(rows)]
    return replace(table, grid=grid)


def _order(lines: Sequence[int], length: int, rng: random.Random) -> list[int] | None:
    """A new sequence of all the lines: the given lines take the places of each other."""
    lines = sorted(set(lines))
    if len(lines) < 2:
        return None
    moved = lines[:]
    rng.shuffle(moved)
    if moved == lines:
        moved = lines[1:] + lines[:1]  # The same sequence: each line one place on
    order = list(range(length))
    for place, line in zip(lines, moved, strict=True):
        order[place] = line
    return order


def variant(
    table: Table, mapping: TableMapping, axis: str, rng: random.Random
) -> tuple[Table, TableMapping] | None:
    """A variant with the trait lines ("traits") or the group lines ("groups") in another sequence."""
    if not _simple(mapping) or axis not in ("traits", "groups"):
        return None
    lines = [t.cells[0][0] for t in mapping.traits] if axis == "traits" else [g.index for g in mapping.groups]
    on_rows = (mapping.traits_in == "rows") == (axis == "traits")
    length = table.n_rows if on_rows else table.n_cols
    order = _order(lines, length, rng)
    if order is None:
        return None
    new_place = {old: new for new, old in enumerate(order)}
    rows = order if on_rows else list(range(table.n_rows))
    cols = list(range(table.n_cols)) if on_rows else order
    new_table = permute_grid(table, rows, cols)
    if axis == "traits":
        traits = [replace(t, cells=((new_place[t.cells[0][0]], t.cells[0][1], 0),)) for t in mapping.traits]
        traits.sort(key=lambda t: t.cells[0][0])
        new_mapping = replace(mapping, traits=traits)
    else:
        # A group field "from" a line is on the trait axis: it does not move
        groups = [replace(g, index=new_place[g.index]) for g in mapping.groups]
        groups.sort(key=lambda g: g.index)
        new_mapping = replace(mapping, groups=groups)
    return new_table, new_mapping
