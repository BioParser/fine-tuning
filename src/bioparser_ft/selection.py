"""Select one output from several outputs of the same block: minimum Bayes risk (MBR).

With a temperature above 0 the model writes different outputs for the same block, and some of them
are better than the greedy output (GRPO on fold 0: the mean reward of 8 samples 0.62, the best of the
8 samples 0.81). MBR selects the output that agrees most with the other outputs. The agreement of two
outputs is the reward of GRPO (grpo.make_block_rewards) with the other output as the target: the mean
of the numbers F1 and the value_lenient F1 of their rows. MBR needs no labels, so it can run at
inference.

The vote of the outputs (ensemble.vote_values) is the other selection: it keeps only the values that
a minimum number of outputs give.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations

from .ensemble import vote_values
from .evaluate import aggregate, score_document
from .rowformat import parse_model_text, to_model_text
from .schema import NO_RECORDS

Records = Sequence[Mapping[str, str]]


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


def select_text(texts: Sequence[str], complete: Sequence[bool], method: str, min_votes: int = 0) -> str:
    """The output text that a selection method gives for the outputs of one block.

    method "mbr": the text of mbr_index. method "vote": the rows with the values that min_votes of
    the outputs give (ensemble.vote_values), written again with rowformat.to_model_text; NO_RECORDS
    if no value has the votes.
    """
    parsed = [parse_model_text(t, complete=c).records for t, c in zip(texts, complete, strict=True)]
    if method == "mbr":
        return texts[mbr_index(parsed, complete)]
    if method == "vote":
        kept = vote_values(parsed, min_votes)
        return to_model_text(kept) if kept else NO_RECORDS
    raise ValueError(f"unknown method {method!r}")
