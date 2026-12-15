"""Full-record composite verifier for RFT rollout filtering and block-output checking (stdlib only).

Scores all ETS columns plus grounding and structural integrity:

    R_base = 0.25 * numbers_f1 + 0.30 * value_lenient_f1 + 0.25 * cell_f1 + 0.20 * record_lenient_f1

minus explicit penalties for:
  - invented numbers absent from the input block (-1.0 * invented_fraction)
  - ungrounded taxa absent from the input block (-0.30 * ungrounded_taxon_fraction)
  - malformed empty output missing NO_RECORDS (-1.0)
  - truncated / looping output (-0.25)
  - excessive duplicate records beyond gold multiplicity (-0.25 * excess_dup_fraction)

It also assigns structured error tags (e.g. "false_positive_empty", "false_negative_empty",
"invented_number", "truncated", "species_mixup", "context_mismatch") for rollout diagnostics.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .coverage import invented_numbers
from .evaluate import SCORED_COLUMNS, _field, _taxon, aggregate, score_document
from .rowformat import parse_model_text
from .schema import MODEL_COLUMNS, NO_RECORDS

_WORD_RE = re.compile(r"[A-Za-z]{3,}")
_THINK_PREFIX_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
_TAXON_QUALIFIERS = frozenset({"cf", "aff", "sp", "spp", "nov", "nr", "var", "ssp", "subsp"})


@dataclass(frozen=True)
class BlockReward:
    total: float
    base: float
    numbers_f1: float
    value_lenient_f1: float
    cell_f1: float
    record_lenient_f1: float
    grounding_pen: float
    taxon_pen: float
    format_pen: float
    truncation_pen: float
    dup_pen: float
    error_tags: tuple[str, ...]


def _is_exact_no_records(output: str) -> bool:
    """True iff output (after optional empty/closed leading <think> block) is strictly NO_RECORDS."""
    cleaned = _THINK_PREFIX_RE.sub("", output).strip()
    return cleaned.casefold() == NO_RECORDS.casefold()


def _taxon_grounded_in_block(taxon: str, block_words: frozenset[str] | set[str]) -> bool:
    """True if the specific epithet (whole-word match, no genus-only fallback) appears in block_words."""
    words = _WORD_RE.findall(taxon)
    if not words:
        return True
    if len(words) == 1:
        return words[0].casefold() in block_words
    epithets = [w.casefold() for w in words[1:] if w.casefold() not in _TAXON_QUALIFIERS]
    if not epithets:
        return words[0].casefold() in block_words
    return epithets[-1] in block_words


def _excess_duplicate_fraction(got: Sequence[Mapping[str, str]], want: Sequence[Mapping[str, str]]) -> float:
    if not got:
        return 0.0
    got_c = Counter(tuple(_field(r, c) for c in SCORED_COLUMNS) for r in got)
    want_c = Counter(tuple(_field(r, c) for c in SCORED_COLUMNS) for r in want)
    excess = 0
    for key, count in got_c.items():
        allowed = max(1, want_c.get(key, 0))
        if count > allowed:
            excess += count - allowed
    return excess / len(got)


def _dedupe_records(records: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """Deduplicate parsed records identically to `parse_model_text(..., dedupe=True)` in one pass."""
    seen: set[tuple[str, ...]] = set()
    out: list[dict[str, str]] = []
    for rec in records:
        key = tuple(rec.get(c, "") for c in MODEL_COLUMNS)
        if key not in seen:
            seen.add(key)
            out.append(rec)
    return out


def score_block_full(
    output: str,
    target: str,
    block: str,
    *,
    complete: bool = True,
    want_records: Sequence[Mapping[str, str]] | None = None,
    block_numbers: set[str] | frozenset[str] | None = None,
    block_words: frozenset[str] | None = None,
) -> BlockReward:
    """Score one candidate block completion against the gold target and input block text."""
    want: Sequence[Mapping[str, str]] = (
        want_records if want_records is not None else parse_model_text(target).records
    )
    parsed_raw = parse_model_text(output, complete=complete, dedupe=False)
    raw_got = parsed_raw.records
    got = _dedupe_records(raw_got)
    tags: list[str] = []
    exact_no_records = _is_exact_no_records(output)
    has_format_noise = parsed_raw.malformed_rows > 0 or bool(parsed_raw.warnings) or "```" in output

    if not want:
        if not got:
            base = 1.0
            numbers_f1 = value_lenient_f1 = cell_f1 = record_lenient_f1 = 1.0
            format_pen = 0.0 if (exact_no_records and not has_format_noise) else -1.0
            if format_pen < 0.0:
                tags.append("bad_format")
        else:
            base = 0.0
            numbers_f1 = value_lenient_f1 = cell_f1 = record_lenient_f1 = 0.0
            format_pen = -0.5 if has_format_noise else 0.0
            tags.append("false_positive_empty")
            if format_pen < 0.0:
                tags.append("bad_format")
    else:
        if not got:
            base = 0.0
            numbers_f1 = value_lenient_f1 = cell_f1 = record_lenient_f1 = 0.0
            format_pen = 0.0 if (exact_no_records and not has_format_noise) else -1.0
            tags.append(
                "false_negative_empty" if (exact_no_records and not has_format_noise) else "bad_format"
            )
        else:
            summary = aggregate([score_document(got, want)])
            numbers_f1 = float(summary["numbers"]["f1"])
            value_lenient_f1 = float(summary["value_lenient"]["f1"])
            cell_f1 = float(summary["cell"]["f1"])
            record_lenient_f1 = float(summary["record_lenient"]["f1"])
            base = 0.25 * numbers_f1 + 0.30 * value_lenient_f1 + 0.25 * cell_f1 + 0.20 * record_lenient_f1
            format_pen = -0.5 if has_format_noise else 0.0
            if format_pen < 0.0:
                tags.append("bad_format")
            num_p = float(summary["numbers"]["precision"])
            num_r = float(summary["numbers"]["recall"])
            if num_r + 0.15 < num_p and num_r < 0.85:
                tags.append("recall_drop")
            elif num_p + 0.15 < num_r and num_p < 0.85:
                tags.append("precision_drop")
            got_taxa = {_taxon(r) for r in got if _taxon(r)}
            want_taxa = {_taxon(r) for r in want if _taxon(r)}
            if want_taxa and got_taxa != want_taxa:
                tags.append("species_mixup")
            if numbers_f1 - cell_f1 > 0.12:
                tags.append("context_mismatch")

    grounding_pen = 0.0
    taxon_pen = 0.0
    dup_pen = 0.0
    if got:
        invented, generated = invented_numbers(got, block, allowed=block_numbers)
        if generated > 0 and invented > 0:
            grounding_pen = -float(invented) / float(generated)
            tags.append("invented_number")
        words = block_words if block_words is not None else frozenset(_WORD_RE.findall(block.casefold()))
        ungrounded_taxa = sum(
            1
            for r in got
            if (t := r.get("verbatimScientificName", "")) and not _taxon_grounded_in_block(t, words)
        )
        if ungrounded_taxa > 0:
            taxon_pen = -0.30 * (ungrounded_taxa / len(got))
            tags.append("ungrounded_taxon")
        excess_dup = _excess_duplicate_fraction(raw_got, want)
        if excess_dup > 0.0:
            dup_pen = -0.25 * excess_dup
            tags.append("duplicate_spam")

    truncation_pen = 0.0 if complete else -0.25
    if not complete:
        tags.append("truncated")

    total = base + grounding_pen + taxon_pen + format_pen + truncation_pen + dup_pen
    return BlockReward(
        total=total,
        base=base,
        numbers_f1=numbers_f1,
        value_lenient_f1=value_lenient_f1,
        cell_f1=cell_f1,
        record_lenient_f1=record_lenient_f1,
        grounding_pen=grounding_pen,
        taxon_pen=taxon_pen,
        format_pen=format_pen,
        truncation_pen=truncation_pen,
        dup_pen=dup_pen,
        error_tags=tuple(dict.fromkeys(tags)),
    )


def full_block_verifier() -> Callable[[str, str, str], float]:
    """Return a verifier callable (output, target, block) -> float using score_block_full."""

    def verify(output: str, target: str, block: str) -> float:
        return score_block_full(output, target, block).total

    return verify
