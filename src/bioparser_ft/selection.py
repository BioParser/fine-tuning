"""Select one output from several outputs of the same block: minimum Bayes risk (MBR).

With a temperature above 0 the model writes different outputs for the same block, and some of them
are better than the greedy output. MBR selects the output that agrees most with the other outputs.
The agreement of two outputs is the mean of the numbers F1 and the value_lenient F1 of their rows,
treating one output as the target. MBR needs no labels, so it can run at inference.

The vote of the outputs (ensemble.vote_values) is the other selection: it keeps only the values that
a minimum number of outputs give. The kept record has the other fields of the first output with the
value; with context=True each context field (CONTEXT_COLUMNS) is the value of most of the records of
the outputs with the same taxon, trait and value (vote_context). The outputs agree much less on the
context than on the values (E0 4B, the facts with 4 or more votes: locality different in 82%, life
stage 65%, sex 43%).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import combinations

from .ensemble import vote_values
from .evaluate import TRAIT, _field, _norm, _taxon, aggregate, score_document
from .rowformat import parse_model_text, to_model_text
from .schema import NO_RECORDS

Records = Sequence[Mapping[str, str]]

# The fields of a record that vote_context votes on (not the taxon, the trait and the values: they
# define the record)
CONTEXT_COLUMNS = (
    "verbatimTraitUnit",
    "statisticalMethod",
    "sex",
    "lifeStage",
    "verbatimLocality",
    "associatedReferences",
)
_SIGNATURE_VALUE_COLUMNS = (
    "verbatimTraitValue",
    "measurementValue_min",
    "measurementValue_max",
    "dispersion",
    "individualCount",
)


def _signature(record: Mapping[str, str]) -> tuple[str, str, tuple[str, ...]]:
    """The taxon, normalized trait, and all numeric value columns of a record."""
    vals = tuple(_field(record, c) for c in _SIGNATURE_VALUE_COLUMNS)
    return _taxon(record), _norm(record.get(TRAIT, "")), vals


def vote_context(kept: Sequence[Mapping[str, str]], outputs: Sequence[Records]) -> list[dict[str, str]]:
    """The kept records, each context field (CONTEXT_COLUMNS) set to the value of most of the records
    of the outputs with the same taxon, trait and numeric values (voting on normalized/canonicalized
    values; a tie keeps the value of the record; an empty field counts as a value)."""
    pool: dict[tuple[str, str, tuple[str, ...]], list[Mapping[str, str]]] = defaultdict(list)
    for output in outputs:
        for record in output:
            pool[_signature(record)].append(record)
    result = []
    for record in kept:
        new = dict(record)
        same = pool.get(_signature(record), [])
        for column in CONTEXT_COLUMNS:
            norm_counts: Counter[str] = Counter()
            raw_by_norm: dict[str, Counter[str]] = defaultdict(Counter)
            for r in same:
                raw = r.get(column, "")
                key = _field(r, column) if raw else ""
                norm_counts[key] += 1
                raw_by_norm[key][raw] += 1
            if not norm_counts:
                continue
            cur_raw = record.get(column, "")
            cur_key = _field(record, column) if cur_raw else ""
            best_key, n = norm_counts.most_common(1)[0]
            if n > norm_counts[cur_key]:
                if best_key:
                    new[column] = raw_by_norm[best_key].most_common(1)[0][0]
                else:
                    new.pop(column, None)
        result.append(new)
    return result


def agreement(a: Records, b: Records) -> float:
    """The agreement of the rows of two outputs of one block, from 0 to 1. It is symmetric."""
    if not a or not b:
        return 1.0 if not a and not b else 0.0
    summary = aggregate([score_document(a, b)])
    return float(summary["numbers"]["f1"] + summary["value_lenient"]["f1"]) / 2


def mbr_index(candidates: Sequence[Records], complete: Sequence[bool] | None = None) -> int:
    """The index of the output with the highest sum of the agreements with the other outputs.

    complete: False for an output that the length limit or the loop stop cut. MBR selects such an
    output only if all the outputs are cut, but each output counts in the sums of the others. A tie
    goes to the first output, so put the greedy output first.
    """
    if not candidates:
        raise ValueError("no candidates")
    if complete is not None and len(complete) != len(candidates):
        raise ValueError("complete must have one value for each candidate")
    totals = [0.0] * len(candidates)
    for i, j in combinations(range(len(candidates)), 2):
        u = agreement(candidates[i], candidates[j])
        totals[i] += u
        totals[j] += u
    allowed = [i for i in range(len(candidates)) if complete is None or complete[i]]
    return max(allowed or range(len(candidates)), key=lambda i: (totals[i], -i))


def select_text(
    texts: Sequence[str], complete: Sequence[bool], method: str, min_votes: int = 0, *, context: bool = False
) -> str:
    """The output text that a selection method gives for the outputs of one block.

    method "mbr": the text of mbr_index. method "vote": the rows with the values that min_votes of
    the outputs give (ensemble.vote_values), written again with rowformat.to_model_text; NO_RECORDS
    if no value has the votes. context: also the vote of the context fields (vote_context).
    """
    parsed = [parse_model_text(t, complete=c).records for t, c in zip(texts, complete, strict=True)]
    if method == "mbr":
        return texts[mbr_index(parsed, complete)]
    if method == "vote":
        kept = vote_values(parsed, min_votes)
        if context:
            kept = vote_context(kept, parsed)
        return to_model_text(kept) if kept else NO_RECORDS
    raise ValueError(f"unknown method {method!r}")
