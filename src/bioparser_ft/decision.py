"""An extra loss on the first token of the answer of the block model (bioparser-train --decision-weight).

The first token of an answer is a decision: "ref" starts the records of the block, "no" starts
NO_RECORDS. The SFT loss is the mean over all the target tokens of an optimizer step (about 16,000 for
8 blocks), so the decision of each example is one of these tokens and the SFT barely trains it. The
decision then drifts with small changes of the data. Measured on CV5-nogold (2026-11-24): in folds 3
and 4, the adapters wrote NO_RECORDS for all the blocks, also for their own training blocks with
records (P("no") 0.93 on those blocks; the base model with the prompt only: 0.11). The 4B and the 9B
and both seeds did this in fold 3.

The decision loss is the cross-entropy of the first answer token (the first trained token after the
empty thinking block), with the mean over the examples of the optimizer step. bioparser-train adds it
times --decision-weight to the SFT loss: with weight 1, the mean decision loss of a step counts as
much as the mean token loss of the step. The hidden state before the decision token comes from a
forward hook on the text decoder, and the output layer gives its logits (the fused loss of Unsloth
does not give logits).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

IGNORE = -100  # The label of a token without loss


def answer_start(labels: Sequence[int], skip: frozenset[int]) -> int | None:
    """The position of the decision token: the first trained token (label != IGNORE) that is not in
    skip (the tokens of the empty thinking block and the whitespace tokens). None if there is none."""
    for i, token in enumerate(labels):
        if token != IGNORE and token not in skip:
            return i
    return None


def skip_tokens(tok: Any) -> frozenset[int]:
    """The token ids before the decision token in an answer: <think>, </think> and the whitespace
    tokens of the chat template."""
    ids: set[int] = set()
    for special in ("<think>", "</think>"):
        token = tok.convert_tokens_to_ids(special)
        if isinstance(token, int) and token != getattr(tok, "unk_token_id", None):
            ids.add(token)
    for text in ("\n", "\n\n", "\n\n\n", " ", "  "):
        ids.update(tok(text, add_special_tokens=False)["input_ids"])
    return frozenset(ids)


@dataclass
class DecisionState:
    weight: float
    skip: frozenset[int]
    hidden: Any = None  # The output of the decoder in the last forward pass
    total: float = 0.0  # Sum of the decision losses since the last log
    correct: int = 0
    count: int = 0
    handles: list[Any] = field(default_factory=list)


def decision_term(
    hidden: Any,
    head_weight: Any,
    input_ids: Any,
    labels: Any,
    skip: frozenset[int],
) -> tuple[Any, int, int] | None:
    """The sum of the decision cross-entropies of the sequences of a batch, the number of sequences
    with a decision token, and the number with the right top token. None if no sequence has one."""
    import torch
    import torch.nn.functional as F

    rows, cols = [], []
    for b in range(labels.shape[0]):
        p = answer_start(labels[b].tolist(), skip)
        if p is not None and p > 0:
            rows.append(b)
            cols.append(p)
    if not rows:
        return None
    r = torch.tensor(rows, device=hidden.device)
    c = torch.tensor(cols, device=hidden.device)
    logits = (hidden[r, c - 1] @ head_weight.T).float()  # The hidden state at i gives the token i + 1
    targets = input_ids[r, c]
    ce = F.cross_entropy(logits, targets, reduction="sum")
    correct = int((logits.argmax(-1) == targets).sum())
    return ce, len(rows), correct


def add_decision_loss(trainer: Any, tok: Any, weight: float) -> DecisionState:
    """Add weight times the decision loss to the loss of the trainer, and decision_loss and
    decision_accuracy (the means since the last log) to its logs."""
    from .dpo import _decoder_and_head

    state = DecisionState(weight=weight, skip=skip_tokens(tok))
    decoder, head = _decoder_and_head(trainer.model)

    def keep(_module: Any, _args: Any, output: Any) -> None:
        state.hidden = output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]

    state.handles.append(decoder.register_forward_hook(keep))
    original: Callable[..., Any] = trainer.compute_loss
    args = trainer.args

    def compute_loss(
        model: Any, inputs: dict[str, Any], return_outputs: bool = False, num_items_in_batch: Any = None
    ) -> Any:
        input_ids, labels = inputs.get("input_ids"), inputs.get("labels")
        state.hidden = None
        result = original(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        hidden, state.hidden = state.hidden, None
        if not model.training or hidden is None or input_ids is None or labels is None:
            return result
        term = decision_term(hidden, head.weight, input_ids, labels, state.skip)
        if term is None:
            return result
        ce, n, correct = term
        state.total += float(ce.detach())
        state.count += n
        state.correct += correct
        # The mean over the examples of the optimizer step. With num_items_in_batch, the loss of a
        # micro-batch is already a part of the mean of the step; without it, the trainer divides the
        # loss of each micro-batch by the accumulation steps.
        examples = args.per_device_train_batch_size
        if num_items_in_batch is not None:
            examples *= args.gradient_accumulation_steps
        extra = state.weight * ce / examples
        if return_outputs:
            loss, outputs = result
            return loss + extra, outputs
        return result + extra

    trainer.compute_loss = compute_loss
    original_log: Callable[..., Any] = trainer.log

    def log(logs: dict[str, float], *a: Any, **kw: Any) -> Any:
        if state.count and "loss" in logs:
            logs["decision_loss"] = round(state.total / state.count, 4)
            logs["decision_accuracy"] = round(state.correct / state.count, 3)
            state.total, state.correct, state.count = 0.0, 0, 0
        return original_log(logs, *a, **kw)

    trainer.log = log
    return state
