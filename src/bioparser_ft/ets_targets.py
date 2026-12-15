"""Strict PDF-grounded ETS target purification using local document evidence (stdlib only).

Training targets must match the ETS files as closely as possible for every column that is actually
stated in the PDF, while strictly stripping any column value added externally by a curator that
cannot be read from the PDF.

For each article with a parsed MinerU Document:
1. Link every label row to its PDF table cells or sentence via evidence.link_records.
2. Drop ungrounded rows (evidence.kind == "none" or taxon absent from the entire PDF).
3. Align verbatimTraitName and verbatimScientificName to the exact wording at the record's evidence.
4. Prune every context column that is not evidenced locally at the table/sentence (or in Methods for
   article-wide units and dispersion statistics):
   - measurementDeterminedBy: always emptied (100% absent from local evidence; 0% in gold).
   - lifeStage & sex: verified against local labels, table caption/footnotes, or sentence only.
   - verbatimLocality: verified against local scope or the article title (never 36k bag-of-words).
   - individualCount: verified in linked cells, explicit n labels/headers, caption, or sentence.
   - statisticalMethod: requires dispersion AND explicit SD/SE mention in local scope or Methods.
   - verbatimTraitUnit: verified in local scope, caption/footnotes, or Methods (keeping UNITLESS/NA).
   - references: optionally emptied for ablation (drop_references=True).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .blocks import MIN_TEXT_SHARE, TEXT_WORD, assign_rows, block_words, has_table, name_words, text_share
from .contextfields import (
    SEX_WORDS,
    STAGE_WORDS,
    STATISTIC_PATTERN,
    effective_captions,
    find_context_values,
)
from .coverage import SUPPORT_COLUMNS, numbers_in
from .document import Document, Table
from .evidence import Evidence, index_document, link_records
from .names import article_text
from .schema import MODEL_COLUMNS
from .taxonnames import article_taxon_names
from .traitnames import article_trait_names, cell_lines, value_cells

_METHODS_SECTION = re.compile(r"method|material|measurement|study\s+area|sampling|morphometr", re.IGNORECASE)
_SINGLE_SPECIMEN_CUE = re.compile(
    r"(?i)\b(?:holotype|paratype|single\s+specimen|one\s+specimen|one\s+individual|n\s*=\s*1)\b"
)
_UNIT_SYNONYMS: Mapping[str, tuple[str, ...]] = {
    "mm": ("mm", "millimeter", "millimetre", "millimeters", "millimetres"),
    "cm": ("cm", "centimeter", "centimetre", "centimeters", "centimetres"),
    "m": ("m", "meter", "metre", "meters", "metres"),
    "km": ("km", "kilometer", "kilometre", "kilometers", "kilometres"),
    "g": ("g", "gr", "gram", "grams", "gramme", "grammes"),
    "kg": ("kg", "kilogram", "kilograms"),
    "mg": ("mg", "milligram", "milligrams"),
    "khz": ("khz", "kilohertz"),
    "hz": ("hz", "hertz"),
    "ms": ("ms", "msec", "millisecond", "milliseconds"),
    "s": ("s", "sec", "second", "seconds"),
    "%": ("%", "percent", "percentage"),
}
_SUPERSCRIPT_TRANSLATE = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉µμ", "01234567890123456789uu")


@dataclass
class PurifyStats:
    """Summary counts from purifying one article's records against its parsed PDF."""

    input_rows: int = 0
    dropped_no_evidence: int = 0
    dropped_no_taxon: int = 0
    duplicates_removed: int = 0
    kept_rows: int = 0
    names_aligned: int = 0
    traits_aligned: int = 0
    cells_removed: Counter[str] = field(default_factory=Counter)

    @property
    def evidence_ratio(self) -> float | None:
        return (self.input_rows - self.dropped_no_evidence) / self.input_rows if self.input_rows else None


def _methods_text(doc: Document) -> str:
    """Text of Methods/Materials blocks (plus first quarter of body blocks if no Methods heading)."""
    body = doc.body()
    methods = [b.text for b in body if b.section and _METHODS_SECTION.search(b.section)]
    if not methods and body:
        methods = [b.text for b in body[: max(1, len(body) // 4)]]
    return "\n".join(methods)


def _local_scope(
    record: Mapping[str, str],
    ev: Evidence,
    doc: Document,
    line_cache: dict[tuple[str, int, int], tuple[list[str], list[str]]],
) -> tuple[list[str], list[str], Table | None]:
    """Return (label_and_cell_texts, caption_and_footnote_texts, table_or_none) for one linked record."""
    if ev.kind == "table" and ev.table and ev.cells:
        table = doc.table(ev.table)
        labels: list[str] = []
        for r, c in value_cells(record, table, ev.cells):
            key = (ev.table, r, c)
            if key not in line_cache:
                line_cache[key] = cell_lines(table, r, c)
            column, row = line_cache[key]
            labels += [*row, *column]
        cell_texts = [table.text_at(r, c) for r, c in ev.cells]
        return [*cell_texts, *labels], effective_captions(table, doc), table
    return ([ev.quote] if ev.quote else []), [], None


def _unit_pattern(token: str) -> re.Pattern[str]:
    norm = token.translate(_SUPERSCRIPT_TRANSLATE).strip()
    escaped = re.escape(norm)
    if norm and norm[0].isalpha() and norm[-1].isalpha():
        return re.compile(rf"(?<![A-Za-z]){escaped}(?![A-Za-z])", re.IGNORECASE)
    if norm and norm[0].isalpha():
        return re.compile(rf"(?<![A-Za-z]){escaped}", re.IGNORECASE)
    return re.compile(escaped, re.IGNORECASE)


def _has_unit(unit: str, texts: Sequence[str], *, methods_text: str = "") -> bool:
    """True if unit is UNITLESS/NA or stated in local evidence, captions, or Methods."""
    cleaned = unit.strip()
    if not cleaned:
        return True
    upper = cleaned.upper()
    if upper in ("UNITLESS", "NA"):
        return True
    haystack = "\n".join(t for t in (*texts, methods_text) if t).translate(_SUPERSCRIPT_TRANSLATE)
    if not haystack:
        return False
    forms = _UNIT_SYNONYMS.get(cleaned.casefold(), (cleaned,))
    if any(_unit_pattern(form).search(haystack) for form in forms):
        return True
    # Compound units like "mm^2", "g/cm3", "calls/min": accept if all alphabetic components appear
    parts = [p for p in re.split(r"[\s/^·]+", cleaned.translate(_SUPERSCRIPT_TRANSLATE)) if p]
    alpha_parts = [p for p in parts if any(c.isalpha() for c in p)]
    if alpha_parts:
        return all(_unit_pattern(p).search(haystack) for p in alpha_parts)
    return cleaned in haystack


def _has_locality(
    locality: str, local_texts: Sequence[str], caption_texts: Sequence[str], title: str
) -> bool:
    """True if verbatimLocality is evidenced locally at the table/sentence or in the article title."""
    cleaned = locality.strip()
    if not cleaned:
        return True
    blob = "\n".join(t for t in (*local_texts, *caption_texts, title) if t)
    lower = blob.casefold()
    words = set(TEXT_WORD.findall(lower))
    nums = numbers_in(blob, min_value=0)
    return text_share(cleaned, words, nums) >= MIN_TEXT_SHARE


def purify_article_records(
    doc: Document,
    records: Sequence[Mapping[str, str]],
    *,
    drop_references: bool = False,
    align_names: bool = False,
    align_traits: bool = False,
    keep_unlinked_rows: bool = False,
) -> tuple[list[dict[str, str]], list[Evidence], PurifyStats]:
    """Purify one article's label rows so every kept row and column is grounded in the PDF.

    By default keeps clean ETS `verbatimTraitName` and `verbatimScientificName` (`align_traits=False`,
    `align_names=False`) so noisy table sub-headers (e.g. "kg min", "kg max") never corrupt training
    targets, keeps `individualCount` whenever present in the article (table `N` columns often sit
    outside `ev.cells`, while `blocks.prune_cells` verifies block presence), and verifies
    `verbatimTraitUnit` against the full PDF text (papers often state global units outside Methods).
    Strictly prunes curator-added context columns (`measurementDeterminedBy`, ungrounded `sex`,
    `lifeStage`, `verbatimLocality`, and `statisticalMethod` without dispersion).

    With `keep_unlinked_rows=True` (non-destructive column-only mode), rows that heuristic
    `evidence.link_records` fails to link (e.g. qualitative trait rows or complex tables) are kept
    for downstream `row_support` + `in_block` + `prune_cells` filtering rather than punching holes
    in real tables, while still stripping curator-added context columns.

    Returns (purified_records, matching_evidences, stats).
    """
    stats = PurifyStats(input_rows=len(records))
    if not records:
        return [], [], stats
    index = index_document(doc)
    evidences = link_records(records, index)
    items: list[dict[str, Any]] = []
    kept_ev: list[Evidence] = []
    for rec, ev in zip(records, evidences, strict=True):
        if not keep_unlinked_rows:
            if ev.kind == "none":
                stats.dropped_no_evidence += 1
                continue
            if ev.taxon == "":
                stats.dropped_no_taxon += 1
                continue
        else:
            if ev.kind == "none":
                stats.dropped_no_evidence += 1
            elif ev.taxon == "":
                stats.dropped_no_taxon += 1
        items.append(
            {
                "record": dict(rec),
                "page": ev.page,
                "table": ev.table,
                "cells": ev.cells,
                "text": ev.quote,
            }
        )
        kept_ev.append(ev)
    if not items:
        return [], [], stats

    full_text = article_text(doc)
    if align_traits:
        before_traits = [it["record"].get("verbatimTraitName", "") for it in items]
        article_trait_names(items, doc, full_text)
        stats.traits_aligned = sum(
            it["record"].get("verbatimTraitName", "") != old
            for it, old in zip(items, before_traits, strict=True)
        )
    if align_names:
        before_names = [it["record"].get("verbatimScientificName", "") for it in items]
        article_taxon_names(items, doc)
        stats.names_aligned = sum(
            it["record"].get("verbatimScientificName", "") != old
            for it, old in zip(items, before_names, strict=True)
        )

    methods = _methods_text(doc)
    methods_has_stat = bool(STATISTIC_PATTERN.search(methods))
    full_nums = numbers_in(full_text, min_value=0)
    unit_cache: dict[str, bool] = {}
    title = doc.title
    line_cache: dict[tuple[str, int, int], tuple[list[str], list[str]]] = {}

    out_records: list[dict[str, str]] = []
    out_evidences: list[Evidence] = []
    seen: set[tuple[str, ...]] = set()
    for item, ev in zip(items, kept_ev, strict=True):
        record: dict[str, str] = item["record"]
        local_texts, caption_texts, table = _local_scope(record, ev, doc, line_cache)
        all_local = [*local_texts, *caption_texts]

        # 1. measurementDeterminedBy: 100% externally added by curators
        if record.get("measurementDeterminedBy"):
            record["measurementDeterminedBy"] = ""
            stats.cells_removed["measurementDeterminedBy"] += 1

        # 2. Optional references ablation
        if drop_references and record.get("references"):
            record["references"] = ""
            stats.cells_removed["references"] += 1

        # 3. sex and lifeStage: require local evidence at cells/labels/caption/sentence (when linked)
        if ev.kind != "none":
            for col, words in (("sex", SEX_WORDS), ("lifeStage", STAGE_WORDS)):
                val = record.get(col, "")
                if not val:
                    continue
                found_local = find_context_values(local_texts, words, col, labels=(table is not None))
                found_caption = (
                    find_context_values(caption_texts, words, col, labels=False) if caption_texts else []
                )
                found = set(found_local) | set(found_caption)
                if col == "sex" and {"Male", "Female"} <= found:
                    found.add("Mixed")
                if val not in found:
                    record[col] = ""
                    stats.cells_removed[col] += 1

            # 4. verbatimLocality: require local evidence or article title
            if record.get("verbatimLocality") and not _has_locality(
                record["verbatimLocality"], local_texts, caption_texts, title
            ):
                record["verbatimLocality"] = ""
                stats.cells_removed["verbatimLocality"] += 1

        # 5. individualCount: keep when locally evidenced OR present in the PDF (dedicated N columns
        #    often sit outside ev.cells; blocks.prune_cells checks block presence). For n="1", keep
        #    single-specimen rows (no dispersion/min/max) or explicit single-specimen cues.
        if (n_val := record.get("individualCount", "")) and ev.kind != "none":
            n_nums = numbers_in(n_val, min_value=0)
            is_single_specimen = (
                n_nums == {"1"}
                and not record.get("dispersion")
                and not record.get("measurementValue_min")
                and not record.get("measurementValue_max")
            )
            n_ok = (
                is_single_specimen
                or (bool(n_nums) and n_nums != {"1"} and n_nums <= full_nums)
                or (n_nums == {"1"} and any(_SINGLE_SPECIMEN_CUE.search(t) for t in all_local if t))
                or (
                    not n_nums
                    and text_share(
                        n_val.strip(),
                        set(TEXT_WORD.findall("\n".join(all_local).casefold())),
                        numbers_in("\n".join(all_local), min_value=0),
                    )
                    >= MIN_TEXT_SHARE
                )
            )
            if not n_ok:
                record["individualCount"] = ""
                stats.cells_removed["individualCount"] += 1

        # 6. statisticalMethod: require dispersion AND explicit SD/SE mention locally or in Methods
        if record.get("statisticalMethod"):
            has_stat = bool(record.get("dispersion")) and (
                methods_has_stat or any(STATISTIC_PATTERN.search(t) for t in all_local if t)
            )
            if not has_stat:
                record["statisticalMethod"] = ""
                stats.cells_removed["statisticalMethod"] += 1

        # 7. verbatimTraitUnit: require presence in full PDF (all_local is a subset of full_text; UNITLESS/NA kept)
        if unit := record.get("verbatimTraitUnit", ""):
            if unit not in unit_cache:
                unit_cache[unit] = _has_unit(unit, (), methods_text=full_text)
            if not unit_cache[unit]:
                record["verbatimTraitUnit"] = ""
                stats.cells_removed["verbatimTraitUnit"] += 1

        key = tuple(record.get(c, "") for c in MODEL_COLUMNS)
        if key in seen:
            stats.duplicates_removed += 1
            continue
        seen.add(key)
        out_records.append(record)
        out_evidences.append(ev)

    stats.kept_rows = len(out_records)
    return out_records, out_evidences, stats


def assign_rows_with_evidence(
    blocks: Sequence[str],
    records: Sequence[Mapping[str, str]],
    evidences: Sequence[Evidence],
    doc: Document,
    head: str = "",
) -> list[int]:
    """Assign each purified record to the block containing its PDF evidence and taxon, falling back to assign_rows."""
    if not blocks:
        raise ValueError("no blocks")
    if len(blocks) == 1:
        return [0] * len(records)
    fallback = assign_rows(blocks, records, head)
    block_nums = [numbers_in(b, min_value=0) for b in blocks]
    block_table = [has_table(b) for b in blocks]
    head_words = block_words(head)
    words_by_block = [block_words(b) | head_words for b in blocks]
    block_norm = [" ".join(b.split()).casefold() for b in blocks]
    out: list[int] = []
    for rec, ev, fb in zip(records, evidences, fallback, strict=True):
        names = name_words(rec)
        chosen: int | None = None
        if ev.kind == "table" and ev.table:
            table = doc.table(ev.table)
            row_nums = {x for col in SUPPORT_COLUMNS for x in numbers_in(rec.get(col, ""), min_value=0)}
            cap_words = set(TEXT_WORD.findall(table.caption.casefold()))
            label_words = set(TEXT_WORD.findall(f"{ev.row_label} {ev.header}".casefold()))
            best_score: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)
            for b_idx in range(len(blocks)):
                if not block_table[b_idx]:
                    continue
                overlap = len(row_nums & block_nums[b_idx])
                if row_nums and overlap == 0:
                    continue
                taxon_ok = int(not names or any(w in words_by_block[b_idx] for w in names))
                lbl_hit = sum(1 for w in label_words if w in words_by_block[b_idx]) if label_words else 0
                cap_hit = sum(1 for w in cap_words if w in block_norm[b_idx]) if cap_words else 0
                score = (taxon_ok, int(overlap == len(row_nums)), overlap, lbl_hit, cap_hit, int(b_idx == fb))
                if score > best_score:
                    best_score = score
                    chosen = b_idx
        elif ev.kind == "text" and ev.quote:
            probe = " ".join(ev.quote.split()).casefold()
            needle = probe[: min(64, len(probe))]
            for b_idx, norm in enumerate(block_norm):
                if (
                    needle
                    and needle in norm
                    and (not names or any(w in words_by_block[b_idx] for w in names))
                ):
                    chosen = b_idx
                    break
        out.append(chosen if chosen is not None else fb)
    return out
