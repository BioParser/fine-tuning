"""Full-record anti-hacking composite verifier for RFT, SimPO/DPO pair mining, and RLVR (stdlib only).

Unlike the legacy 2-metric block reward in grpo.py (which only scored numbers F1 + value_lenient F1,
leaving context columns, full-record coherence, taxon grounding, and repetition unguarded), this
verifier scores all ETS columns plus grounding and structural integrity:

    R_base = 0.25 * numbers_f1 + 0.30 * value_lenient_f1 + 0.25 * cell_f1 + 0.20 * record_lenient_f1

minus explicit penalties for:
  - invented numbers absent from the input block (-1.0 * invented_fraction)
  - ungrounded taxa absent from the input block (-0.30 * ungrounded_taxon_fraction)
  - malformed empty output missing NO_RECORDS (-1.0)
  - truncated / looping output (-0.25)
  - excessive duplicate records beyond gold multiplicity (-0.25 * excess_dup_fraction)

It also assigns structured error tags (e.g. "false_positive_empty", "false_negative_empty",
"invented_number", "truncated", "species_mixup", "context_mismatch") used for balanced SimPO pair
mining and OOF error-taxonomy diagnostics.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .coverage import invented_numbers
from .evaluate import SCORED_COLUMNS, _field, _taxon, aggregate, score_document
from .rowformat import parse_model_text
from .schema import NO_RECORDS

_WORD_RE = re.compile(r"[A-Za-z]{3,}")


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


def _taxon_grounded_in_block(taxon: str, block_cf: str) -> bool:
    """True if the specific epithet (or only word >=3 chars) of taxon appears in block_cf."""
    words = _WORD_RE.findall(taxon)
    if not words:
        return True
    # Match the specific epithet (second word) or final epithet; handles "M. myotis" and trinomials.
    epithet = words[-1].casefold()
    if epithet in block_cf:
        return True
    if len(words) >= 2 and words[1].casefold() in block_cf:
        return True
    return words[0].casefold() in block_cf


def _excess_duplicate_fraction(
    got: Sequence[Mapping[str, str]], want: Sequence[Mapping[str, str]]
) -> float:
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


def score_block_full(
    output: str,
    target: str,
    block: str,
    *,
    complete: bool = True,
) -> BlockReward:
    """Score one candidate block completion against the gold target and input block text."""
    want = parse_model_text(target).records
    raw_got = parse_model_text(output, complete=complete, dedupe=False).records
    got = parse_model_text(output, complete=complete, dedupe=True).records
    tags: list[str] = []

    if not want:
        if not got:
            base = 1.0
            numbers_f1 = value_lenient_f1 = cell_f1 = record_lenient_f1 = 1.0
            format_pen = 0.0 if NO_RECORDS in output else -1.0
            if format_pen < 0.0:
                tags.append("bad_format")
        else:
            base = 0.0
            numbers_f1 = value_lenient_f1 = cell_f1 = record_lenient_f1 = 0.0
            format_pen = 0.0
            tags.append("false_positive_empty")
    else:
        if not got:
            base = 0.0
            numbers_f1 = value_lenient_f1 = cell_f1 = record_lenient_f1 = 0.0
            format_pen = 0.0 if NO_RECORDS in output else -1.0
            tags.append("false_negative_empty" if NO_RECORDS in output else "bad_format")
        else:
            summary = aggregate([score_document(got, want)])
            numbers_f1 = float(summary["numbers"]["f1"])
            value_lenient_f1 = float(summary["value_lenient"]["f1"])
            cell_f1 = float(summary["cell"]["f1"])
            record_lenient_f1 = float(summary["record_lenient"]["f1"])
            base = (
                0.25 * numbers_f1
                + 0.30 * value_lenient_f1
                + 0.25 * cell_f1
                + 0.20 * record_lenient_f1
            )
            format_pen = 0.0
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
        invented, generated = invented_numbers(got, block)
        if generated > 0 and invented > 0:
            grounding_pen = -float(invented) / float(generated)
            tags.append("invented_number")
        block_cf = block.casefold()
        ungrounded_taxa = sum(
            1 for r in got if (t := r.get("verbatimScientificName", "")) and not _taxon_grounded_in_block(t, block_cf)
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
    """Return a Verifier callable compatible with dpo.build_pairs: (output, target, block) -> float."""

    def verify(output: str, target: str, block: str) -> float:
        return score_block_full(output, target, block).total

    return verify
