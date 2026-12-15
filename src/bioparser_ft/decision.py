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

The decision loss rescues the folds with the drift, but costs recall on the other folds: the adapters
stop sooner (0.83 times the target lines against 1.18 without it; weights 0.01 and 0.003 alike).

The calibrated decision (bioparser-calibrate) changes no weights. A drifted adapter still ranks the
blocks: its P("no") is higher for the blocks without records than for the blocks with records, but
all values are near 1 (fold 3: medians 0.94 and 0.99). So each adapter gets its own threshold, from
its training blocks (the labels are known there): platt_threshold, a logistic fit of "no records"
on logit P("no") (Platt scaling). The threshold with the most right decisions (choose_threshold) is
not stable: two separate ranges can have the same accuracy, and a small change of the probabilities
moves the choice from one range to the other (E0 4B fold 0: 0.36 in two runs, 0.63 in a third). The
logistic fit uses all the blocks, so it changes little. At inference, the first answer
token is "no" (NO_RECORDS) if P("no") is above the threshold, else "no" is not allowed and the model
writes the records (DecisionProcessor, infer.generate_from_messages). The threshold is never under
DECISION_FLOOR (0.5): a missed block with records loses all its records, but the records of a block
without records are partly removed by the evidence filter and the vote. So the calibration only
corrects a drift toward NO_RECORDS. (E0 4B fold 0: the first rule gave 0.345 there, and two more test
blocks with records were NO_RECORDS without the floor; the logistic fit gives 0.43.)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .io_utils import write_atomic

log = logging.getLogger(__name__)

IGNORE = -100  # The label of a token without loss
DECISION_FLOOR = 0.5  # The lowest decision threshold (see the module text)
RECORDS_START = "ref"  # The first token of an answer with records on the vLLM paths (records_start_tokens)


def records_start_tokens(tok: Any) -> list[int]:
    """The tokens that start an answer when the calibrated decision says records (scripts/vllm_predict.py,
    scripts/vllm_extract.py): only the token "ref", then the model
    writes the rest. The tokenizer often joins "=" with the first letter of the citation ("ref", "=B",
    "enda"), so "ref=" as the two tokens "ref" and "=" is a start that the training did not have (31 of
    the 109 record targets of data/cv5/base_f0)."""
    ids = list(tok(RECORDS_START, add_special_tokens=False)["input_ids"])
    if len(ids) != 1:
        raise ValueError(f"{RECORDS_START!r} is not one token for this tokenizer: {ids}")
    return ids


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


def build_skip_mask(vocab_size: int, skip: frozenset[int], device: Any) -> Any:
    """Return a 1D bool tensor [vocab_size] on `device` that is True for skip token IDs."""
    import torch

    mask = torch.zeros(max(1, vocab_size), dtype=torch.bool)
    valid_ids = [tid for tid in skip if 0 <= tid < mask.shape[0]]
    if valid_ids:
        mask[valid_ids] = True
    return mask.to(device)


@dataclass
class DecisionState:
    weight: float
    skip: frozenset[int]
    hidden: Any = None  # The output of the decoder in the last forward pass
    total: float = 0.0  # Sum of the decision losses since the last log
    correct: int = 0
    count: int = 0
    handles: list[Any] = field(default_factory=list)
    _acc_total: Any = None  # GPU scalar accumulator (synced to CPU only on log)
    _acc_correct: Any = None
    _acc_count: Any = None

    def flush(self) -> None:
        """Materialize any deferred device-tensor accumulators onto CPU scalars."""
        if self._acc_count is not None:
            self.total += float(self._acc_total.item())
            self.correct += int(self._acc_correct.item())
            self.count += int(self._acc_count.item())
            self._acc_total = None
            self._acc_correct = None
            self._acc_count = None

    def close(self) -> None:
        """Remove all registered forward hooks and release any retained hidden-state tensor."""
        self.hidden = None
        self._acc_total = None
        self._acc_correct = None
        self._acc_count = None
        while self.handles:
            handle = self.handles.pop()
            if hasattr(handle, "remove"):
                handle.remove()


def _decision_term_tensors(
    hidden: Any,
    head_weight: Any,
    input_ids: Any,
    labels: Any,
    skip_mask: Any,
) -> tuple[Any, Any, Any]:
    """Zero-sync GPU decision cross-entropy returning scalar tensors (ce_sum, active_count, correct_count)."""
    import torch
    import torch.nn.functional as F

    vocab_size = int(skip_mask.shape[0])
    valid = labels != IGNORE
    safe_labels = labels.clamp(min=0, max=vocab_size - 1)
    is_answer = valid & (~skip_mask[safe_labels])
    has_answer = is_answer.any(dim=1)
    first_pos = is_answer.to(torch.int64).argmax(dim=1)
    active = has_answer & (first_pos > 0)

    row_idx = torch.arange(labels.shape[0], device=hidden.device)
    prev_pos = (first_pos - 1).clamp(min=0)
    logits = (hidden[row_idx, prev_pos] @ head_weight.T).float()
    targets = input_ids[row_idx, first_pos].clamp(min=0, max=head_weight.shape[0] - 1)
    per_ex_ce = F.cross_entropy(logits, targets, reduction="none")
    ce_sum = torch.where(active, per_ex_ce, torch.zeros_like(per_ex_ce)).sum()
    active_count = active.sum()
    correct_count = ((logits.argmax(dim=-1) == targets) & active).sum()
    return ce_sum, active_count, correct_count


def decision_term(
    hidden: Any,
    head_weight: Any,
    input_ids: Any,
    labels: Any,
    skip: frozenset[int],
    *,
    skip_mask: Any = None,
) -> tuple[Any, int, int] | None:
    """The sum of the decision cross-entropies of the sequences of a batch, the number of sequences
    with a decision token, and the number with the right top token. None if no sequence has one."""
    vocab_size = max(int(head_weight.shape[0]), (max(skip) + 1) if skip else 1)
    if skip_mask is None:
        skip_mask = build_skip_mask(vocab_size, skip, labels.device)
    ce, active_count, correct_count = _decision_term_tensors(
        hidden, head_weight, input_ids, labels, skip_mask
    )
    n = int(active_count.item())
    if n == 0:
        return None
    return ce, n, int(correct_count.item())


def _decoder_and_head(model: Any) -> tuple[Any, Any]:
    """Return the text decoder (outputting final hidden states) and output embedding head.

    Qwen3.5 uses Qwen3_5ForConditionalGeneration where model.language_model is the text decoder.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = base.model
    return getattr(inner, "language_model", inner), base.get_output_embeddings()


def add_decision_loss(trainer: Any, tok: Any, weight: float) -> DecisionState:
    """Add weight times the decision loss to the loss of the trainer, and decision_loss and
    decision_accuracy (the means since the last log) to its logs."""
    state = DecisionState(weight=weight, skip=skip_tokens(tok))
    decoder, head = _decoder_and_head(trainer.model)

    def keep(_module: Any, _args: Any, output: Any) -> None:
        state.hidden = output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]

    state.handles.append(decoder.register_forward_hook(keep))
    original: Callable[..., Any] = trainer.compute_loss
    args = trainer.args
    skip_masks: dict[Any, Any] = {}

    def compute_loss(
        model: Any, inputs: dict[str, Any], return_outputs: bool = False, num_items_in_batch: Any = None
    ) -> Any:
        input_ids, labels = inputs.get("input_ids"), inputs.get("labels")
        state.hidden = None
        try:
            result = original(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
            hidden = state.hidden
        finally:
            state.hidden = None
        if not model.training or hidden is None or input_ids is None or labels is None:
            return result
        dev = labels.device
        mask = skip_masks.get(dev)
        if mask is None:
            vocab_size = max(int(head.weight.shape[0]), (max(state.skip) + 1) if state.skip else 1)
            mask = build_skip_mask(vocab_size, state.skip, dev)
            skip_masks[dev] = mask
        ce, n_t, correct_t = _decision_term_tensors(hidden, head.weight, input_ids, labels, mask)
        ce_det = ce.detach()
        n_det = n_t.detach()
        corr_det = correct_t.detach()
        if state._acc_count is None:
            state._acc_total = ce_det.clone()
            state._acc_correct = corr_det.clone()
            state._acc_count = n_det.clone()
        else:
            state._acc_total = state._acc_total + ce_det
            state._acc_correct = state._acc_correct + corr_det
            state._acc_count = state._acc_count + n_det
        # The mean over the examples of the optimizer step. With num_items_in_batch, the loss of a
        # micro-batch is already a part of the mean of the step; without it, the trainer divides the
        # loss of each micro-batch by the accumulation steps.
        examples = args.per_device_train_batch_size
        if num_items_in_batch is not None:
            accum = max(
                1,
                int(
                    getattr(trainer, "current_gradient_accumulation_steps", args.gradient_accumulation_steps)
                ),
            )
            examples *= accum
        extra = state.weight * ce / examples
        if return_outputs:
            loss, outputs = result
            return loss + extra, outputs
        return result + extra

    trainer.compute_loss = compute_loss
    original_log: Callable[..., Any] = trainer.log

    def log(logs: dict[str, float], *a: Any, **kw: Any) -> Any:
        state.flush()
        if state.count and "loss" in logs:
            logs["decision_loss"] = round(state.total / state.count, 4)
            logs["decision_accuracy"] = round(state.correct / state.count, 3)
            state.total, state.correct, state.count = 0.0, 0, 0
        return original_log(logs, *a, **kw)

    trainer.log = log
    return state


def no_token_id(tok: Any) -> int:
    """The id of the first token of NO_RECORDS ("no")."""
    from .schema import NO_RECORDS

    return int(tok(NO_RECORDS, add_special_tokens=False)["input_ids"][0])


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def platt_threshold(p_no: Sequence[float], empty: Sequence[bool], *, iterations: int = 100) -> float:
    """The P("no") where a logistic fit of "no records" on logit P("no") gives 0.5 (Platt scaling).

    The fit uses the targets of Platt, (N_empty + 1) / (N_empty + 2) for the blocks without records
    and 1 / (N_records + 2) for the others, so separable data give a finite fit; Newton steps with
    step halving. 0.5 if the fit gives no positive slope (P("no") does not rank the blocks).
    """
    if not p_no or len(p_no) != len(empty):
        raise ValueError("platt_threshold needs one label for each probability")
    eps = 1e-7
    x = [math.log(min(max(p, eps), 1 - eps) / (1 - min(max(p, eps), 1 - eps))) for p in p_no]
    n_empty = sum(empty)
    high, low = (n_empty + 1) / (n_empty + 2), 1 / (len(empty) - n_empty + 2)
    y = [high if e else low for e in empty]

    def loss(a: float, b: float) -> float:  # The negative log-likelihood, without overflow
        total = 0.0
        for xi, yi in zip(x, y, strict=True):
            z = a * xi + b
            total += max(z, 0.0) + math.log1p(math.exp(-abs(z))) - yi * z
        return total

    a, b = 1.0, 0.0
    current = loss(a, b)
    for _ in range(iterations):
        ga = gb = haa = hab = hbb = 0.0
        for xi, yi in zip(x, y, strict=True):
            q = _sigmoid(a * xi + b)
            r, w = q - yi, q * (1 - q)
            ga, gb = ga + r * xi, gb + r
            haa, hab, hbb = haa + w * xi * xi, hab + w * xi, hbb + w
        det = haa * hbb - hab * hab
        if det <= 1e-12:
            break
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        step = 1.0
        while step > 1e-6 and (new := loss(a - step * da, b - step * db)) > current:
            step /= 2
        if step <= 1e-6:
            break
        a, b = a - step * da, b - step * db
        done = current - new < 1e-12
        current = new
        if done:
            break
    return _sigmoid(-b / a) if a > 0 else 0.5


def calibrated_threshold(p_no: Sequence[float], empty: Sequence[bool]) -> tuple[float, float, float]:
    """The decision threshold (the threshold of platt_threshold, not under DECISION_FLOOR), the
    fitted threshold and the part of the right decisions of the fitted threshold."""
    fitted = platt_threshold(p_no, empty)
    accuracy = sum((p > fitted) == e for p, e in zip(p_no, empty, strict=True)) / len(p_no)
    return max(DECISION_FLOOR, fitted), fitted, accuracy


class DecisionProcessor:
    """A transformers logits processor for the first generated token: only "no" if P("no") is above
    the threshold, else everything but "no". Keeps P("no") of the first token in p_no."""

    def __init__(self, no_id: int, threshold: float, prompt_tokens: int) -> None:
        self.no_id, self.threshold, self.prompt_tokens = no_id, threshold, prompt_tokens
        self.p_no: float | None = None

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        import torch

        if input_ids.shape[1] != self.prompt_tokens:  # Not the first generated token
            return scores
        self.p_no = float(torch.softmax(scores[0].float(), dim=-1)[self.no_id])
        out = scores.clone()
        if self.p_no > self.threshold:
            out[:] = float("-inf")
            out[:, self.no_id] = scores[:, self.no_id]
        else:
            out[:, self.no_id] = float("-inf")
        return out


def first_token_p_no(model: Any, processor: Any, messages: Sequence[dict[str, str]]) -> float:
    """P("no") of the first answer token of a chat (the prompt of chat.render_prompt).

    Uses a single forward pass (`model(**enc, use_cache=False)`) to read next-token logits directly
    instead of invoking the full `model.generate` loop.
    """
    import torch

    from .chat import render_prompt, text_tokenizer

    tok = text_tokenizer(processor)
    enc = tok(render_prompt(processor, messages), return_tensors="pt", add_special_tokens=False).to(
        model.device
    )
    no_id = no_token_id(tok)
    with torch.inference_mode():
        out = model(**enc, use_cache=False)
        logits = getattr(out, "logits", None)
        if logits is not None:
            last_logits = logits[0, -1].float()
        else:
            gen = model.generate(
                **enc,
                max_new_tokens=1,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            )
            last_logits = gen.scores[0][0].float()
    return float(torch.softmax(last_logits, dim=-1)[no_id])


def load_calibration_rows(dataset_dir: Path) -> list[dict[str, Any]]:
    """Read real, non-augmented ``records`` training blocks from ``dataset_dir / 'train.jsonl'``."""
    with (dataset_dir / "train.jsonl").open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    return [r for r in rows if not r.get("augment") and r.get("task", "records") == "records"]


def calibrate_from_probs(
    p_no: Sequence[float],
    rows: Sequence[dict[str, Any]],
    dataset_dir: Path,
    *,
    engine: str = "transformers",
) -> dict[str, Any]:
    """Fit Platt calibration from probed ``P('no')`` values and return the ``decision`` metadata dict."""
    from .schema import NO_RECORDS

    empty = [r["messages"][-1]["content"].strip() == NO_RECORDS for r in rows]
    threshold, fitted, accuracy = calibrated_threshold(p_no, empty)
    argmax = sum((p > 0.5) == e for p, e in zip(p_no, empty, strict=True)) / len(rows)
    return {
        "threshold": threshold,
        "fitted_threshold": fitted,
        "accuracy": round(accuracy, 4),
        "accuracy_at_0.5": round(argmax, 4),
        "blocks": len(rows),
        "empty_blocks": sum(empty),
        "dataset_dir": str(dataset_dir),
        "engine": engine,
        "method": "platt",
        # The probe, to fit the threshold again without the GPU
        "probe": {"p_no": [round(p, 6) for p in p_no], "empty": empty},
    }


def calibrate_adapter(
    adapter: Path,
    dataset_dir: Path,
    probe_fn: Callable[[Sequence[dict[str, Any]]], Sequence[float]],
    *,
    engine: str = "transformers",
    meta: dict[str, Any] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Fit the Platt decision threshold on ``dataset_dir`` using ``probe_fn(rows) -> p_no`` and
    persist ``meta['decision']`` atomically to ``adapter / 'bioparser_ft.json'``.

    Returns ``(threshold, decision_dict)``.
    """
    from .infer import read_training_metadata

    resolved_meta = meta if meta is not None else read_training_metadata(adapter)
    if resolved_meta is None:
        raise ValueError(f"{adapter} has no bioparser_ft.json")
    rows = load_calibration_rows(dataset_dir)
    p_no = probe_fn(rows)
    decision = calibrate_from_probs(p_no, rows, dataset_dir, engine=engine)
    resolved_meta["decision"] = decision
    write_atomic(
        adapter / "bioparser_ft.json",
        json.dumps(resolved_meta, indent=2, ensure_ascii=False),
    )
    return float(decision["threshold"]), decision


def calibrate_main(argv: Sequence[str] | None = None) -> None:
    """bioparser-calibrate: the decision threshold of an adapter, from its training blocks.

    The command writes "decision" into the bioparser_ft.json of the adapter: the threshold, the part
    of the right decisions on the training blocks, and the numbers of blocks. bioparser-predict and
    bioparser-extract then use the threshold (--decision-threshold auto).
    """
    from .infer import load_for_inference, read_training_metadata
    from .schema import PROMPT_VERSION

    ap = argparse.ArgumentParser(prog="bioparser-calibrate", description=calibrate_main.__doc__)
    ap.add_argument("--adapter", type=Path, required=True, help="the lora_adapter of bioparser-train")
    ap.add_argument("--dataset-dir", type=Path, required=True, help="the training data (its train.jsonl)")
    ap.add_argument("--max-seq-length", type=int, default=32768)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    meta = read_training_metadata(args.adapter)
    if meta is None:
        raise SystemExit(f"{args.adapter} has no bioparser_ft.json")
    model, processor = load_for_inference(
        args.adapter, max_seq_length=args.max_seq_length, prompt_version=PROMPT_VERSION
    )
    threshold, decision = calibrate_adapter(
        args.adapter,
        args.dataset_dir,
        lambda rows: [first_token_p_no(model, processor, r["messages"]) for r in rows],
        engine="transformers",
        meta=meta,
    )
    log.info(
        "%s: threshold %.4f; right decisions on %d training blocks %.3f (at 0.5: %.3f)",
        args.adapter,
        threshold,
        decision["blocks"],
        decision["accuracy"],
        decision["accuracy_at_0.5"],
    )
