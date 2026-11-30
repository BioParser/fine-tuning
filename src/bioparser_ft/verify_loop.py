"""Phase 6C: Zero-label block diagnostics and selective Pass-2 self-verification / continuation.

Flags ~10-20% of extracted blocks using strictly label-free structural & evidence cues:
  1. `truncated_or_looped`: output hit max_tokens or loop-stopped (`complete=False`).
  2. `low_line_taxon_rate`: model emitted >= 4 records for a block, yet < 50% linked to evidence
     with `taxon == "line"` (strong signal of species mixup / ditto collapse!).
  3. `low_table_coverage`: block contains a table with >= 10 numeric cells, yet the extracted
     records cover < 35% of those numeric cells (strong signal of premature EOS / skipped columns).
  4. `empty_table_suspect`: model emitted NO_RECORDS despite `p_no < 0.85` on a block containing
     a numeric table (`>= 6` number cells) and binomial species names.

For flagged blocks, provides two single-model Pass-2 repair prompts (reusing the SAME deployed 4B
model — zero extra weights!):
  - `continuation_messages`: resumes cleanly from the last complete line when truncated/undercovered.
  - `table_zoom_messages`: re-prompts with just the isolated HTML table(s) + explicit taxon header
    reminder when species mixup / low `line_taxon_rate` is detected.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .coverage import numbers_in
from .document import Document
from .evidence import index_document, is_number_cell, link_records
from .rowformat import parse_model_text
from .schema import NO_RECORDS

_TABLE_BLOCK_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_TD_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_BINOMIAL_RE = re.compile(r"\b[A-Z][a-z]{2,}\s+[a-z]{3,}\b")


@dataclass(frozen=True)
class BlockDiagnosis:
    """Label-free quality assessment of one block's extraction output."""

    flags: tuple[str, ...]
    n_records: int
    n_table_number_cells: int
    table_cell_coverage: float
    line_taxon_rate: float
    evidence_rate: float

    @property
    def needs_pass2(self) -> bool:
        return bool(self.flags)


def _table_number_cells(block_text: str) -> set[str]:
    """Distinct normalized number tokens appearing inside numeric HTML table cells of block_text."""
    vals: set[str] = set()
    for tbl in _TABLE_BLOCK_RE.findall(block_text):
        for m in _TD_RE.finditer(tbl):
            cell = " ".join(_TAG_RE.sub(" ", m.group(1)).split())
            if cell and is_number_cell(cell):
                vals.update(numbers_in(cell, min_value=0))
    return vals


def diagnose_block_output(
    block_text: str,
    output_text: str,
    *,
    complete: bool = True,
    p_no: float | None = None,
    doc: Document | None = None,
    doc_index: Any | None = None,
    min_records_for_taxon_check: int = 4,
    min_line_taxon_rate: float = 0.50,
    min_table_cells: int = 10,
    min_table_coverage: float = 0.35,
) -> BlockDiagnosis:
    """Compute label-free quality metrics and Pass-2 trigger flags for one extracted block."""
    records = parse_model_text(output_text, complete=complete).records
    n_rec = len(records)
    table_nums = _table_number_cells(block_text)
    n_table_cells = len(table_nums)

    # Estimate numeric cell coverage in tables
    if n_table_cells > 0 and n_rec > 0:
        extracted_nums: set[str] = set()
        for r in records:
            for col in (
                "verbatimTraitValue",
                "measurementValue_min",
                "measurementValue_max",
                "dispersion",
                "individualCount",
            ):
                if v := r.get(col, ""):
                    extracted_nums.update(numbers_in(v, min_value=0))
        cov = len(table_nums & extracted_nums) / n_table_cells
    else:
        cov = 1.0 if n_table_cells == 0 else 0.0

    # Document evidence check if Document or pre-built DocumentIndex is supplied
    ev_rate = 1.0
    line_rate = 1.0
    if (doc_index is not None or doc is not None) and n_rec > 0:
        idx = doc_index if doc_index is not None else index_document(doc)  # type: ignore[arg-type]
        evs = link_records(records, idx)
        linked = sum(1 for ev in evs if ev.kind != "none")
        line_ok = sum(1 for ev in evs if ev.kind != "none" and ev.taxon == "line")
        ev_rate = linked / n_rec
        line_rate = line_ok / n_rec

    flags: list[str] = []
    if not complete:
        flags.append("truncated_or_looped")
    if (doc_index is not None or doc is not None) and n_rec >= min_records_for_taxon_check and line_rate < min_line_taxon_rate:
        flags.append("low_line_taxon_rate")
    if n_table_cells >= min_table_cells and n_rec > 0 and cov < min_table_coverage:
        flags.append("low_table_coverage")
    if (
        output_text.strip() == NO_RECORDS
        and n_table_cells >= 6
        and _BINOMIAL_RE.search(block_text)
        and (p_no is None or p_no < 0.85)
    ):
        flags.append("empty_table_suspect")

    return BlockDiagnosis(
        flags=tuple(flags),
        n_records=n_rec,
        n_table_number_cells=n_table_cells,
        table_cell_coverage=round(cov, 4),
        line_taxon_rate=round(line_rate, 4),
        evidence_rate=round(ev_rate, 4),
    )


def build_table_zoom_messages(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]] | None:
    """Create a Table-Zoom Pass-2 message list keeping table HTML + nearest heading/caption context.

    Returns None if the user block contains no HTML table.
    """
    user_idx = next((i for i in range(len(messages) - 1, -1, -1) if messages[i]["role"] == "user"), None)
    if user_idx is None:
        return None
    block = messages[user_idx]["content"]
    tables = list(_TABLE_BLOCK_RE.finditer(block))
    if not tables:
        return None
    # Keep up to 1,200 chars before each table (title, species names, caption, footnotes) + table HTML
    # Merge overlapping spans first so adjacent tables are never duplicated or sliced mid-tag
    raw_spans = sorted((max(0, m.start() - 1200), min(len(block), m.end() + 400)) for m in tables)
    merged_spans: list[tuple[int, int]] = []
    for s, e in raw_spans:
        if merged_spans and s <= merged_spans[-1][1]:
            merged_spans[-1] = (merged_spans[-1][0], max(merged_spans[-1][1], e))
        else:
            merged_spans.append((s, e))
    snippets = [block[s:e].strip() for s, e in merged_spans]
    zoomed = "\n\n---\n\n".join(snippets)
    if len(zoomed) >= int(0.85 * len(block)):
        return None  # Already essentially a pure table block; zooming wouldn't reduce noise
    out = [dict(m) for m in messages]
    out[user_idx] = {"role": "user", "content": zoomed}
    return out


def merge_continuation_output(prefix_text: str, continuation_text: str, *, drop_tail: bool = True) -> str:
    """Cleanly stitch a Pass-1 output (optionally dropping a cut tail line) with Pass-2."""
    lines = [ln for ln in prefix_text.splitlines() if ln.strip()]
    if drop_tail and lines:
        lines = lines[:-1]
    cont_lines = [ln for ln in continuation_text.splitlines() if ln.strip() and ln.strip() != NO_RECORDS]
    merged = [*lines, *cont_lines]
    return "\n".join(merged) if merged else NO_RECORDS
