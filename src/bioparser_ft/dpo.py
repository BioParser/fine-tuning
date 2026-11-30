"""Direct preference optimization (DPO) of a block-model adapter, with negatives from the other folds.

The supervised training (SFT) makes the target of each block more probable. DPO also makes the
typical wrong outputs less probable: for a pair (chosen, rejected) of outputs for one prompt, the
loss is

    -log sigmoid(beta * ((log p(chosen) - log p_ref(chosen)) - (log p(rejected) - log p_ref(rejected))))
    + alpha * (the mean negative log-likelihood of the tokens of chosen)

p is the model in training, and p_ref is the SFT adapter (fixed). The second term (as in RPO) keeps
the probability of the target high.

The pairs (bioparser-dpo-pairs) need no sampling: in the cross-validation, each training block of a
fold is a test block of another fold. The held-out outputs of the runs of the same model family on
that block (scripts/cv_fold.sh, outputs/cv5/<run>_f<j>/preds_test.jsonl) are realistic wrong
outputs. The chosen output is the target of the block. A held-out output is a rejected output if
the verifier gives it a reward of 1 - margin or less. The verifier is the reward of GRPO
(grpo.make_block_rewards): the mean of the numbers F1 and the value_lenient F1 of its rows against
the target rows, minus the part of its numbers that are not in the block.

    uv run bioparser-dpo-pairs --dataset-dir data/cv5/base_f0 --negatives b4_s3407 b9_s3407 \\
        --out data/dpo/base_f0.jsonl
    uv run bioparser-dpo --adapter outputs/cv5/b4_s3407_f0/lora_adapter --pairs data/dpo/base_f0.jsonl \\
        --output-dir outputs/cv5/b4_s3407_dpo_f0

The training (bioparser-dpo) uses little GPU memory for long blocks:

* The log-probabilities come from the hidden states of the text decoder and the output layer in
  chunks of tokens (chunked_logps). The model never makes the logits of all the tokens at one time
  (a block of 16,000 tokens and a vocabulary of 248,320 would need 16 GB).
* The reference log-probabilities come from the SFT adapter before the first step: at that time, the
  model in training is the SFT model. So the training needs no second model.
* The gradient of the loss is a weight for each of the two log-probabilities (dpo_weights). The
  weights come from a pass without gradients; then the chosen and the rejected output each get one
  pass with gradients, one after the other. This gives the same gradient as one pass over both, with
  the memory of one sequence.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

FOLDS = 5
Verifier = Callable[[str, str, str], float]  # (output, target, block) -> reward


# ---------------------------------------------------------------- pairs (no torch) -----------------


def block_verifier() -> Verifier:
    """The reward of an output for a block: the sum of the two block rewards of GRPO (rows: 0 to 1;
    format: -1 for an output without records and without NO_RECORDS, else minus the part of the
    invented numbers). The target of a block gets 1, if its numbers are in the block."""
    from .grpo import make_block_rewards

    reward_rows, reward_format = make_block_rewards()

    def verify(output: str, target: str, block: str) -> float:
        return reward_rows([output], target=[target])[0] + reward_format([output], block=[block])[0]

    return verify


def held_out_outputs(runs: Sequence[str], runs_dir: Path) -> dict[str, list[tuple[str, str]]]:
    """The complete held-out outputs of the runs for each block id: {block id: [(run, output)]}.
    A run has a folder <run>_f<j> with preds_test.jsonl for each fold j that is done. An output that
    the length limit cut (complete false) is not used: it has no end, so it is not a full answer."""
    out: dict[str, list[tuple[str, str]]] = {}
    for run in runs:
        for j in range(FOLDS):
            path = runs_dir / f"{run}_f{j}" / "preds_test.jsonl"
            if not path.is_file():
                continue
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    item = json.loads(line)
                    if item.get("complete", True) and item.get("output", "").strip():
                        out.setdefault(item["id"], []).append((run, item["output"]))
    return out


def _user_message(messages: Sequence[Mapping[str, str]]) -> str:
    return next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")


def build_pairs(
    rows: Iterable[Mapping[str, Any]],
    outputs: Mapping[str, Sequence[tuple[str, str]]],
    verify: Verifier,
    *,
    margin: float = 0.05,
    max_per_block: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The preference pairs of the training rows: the target is chosen, and each held-out output of
    the block with a reward of (the reward of the target - margin) or less is rejected. The outputs
    with the lowest rewards come first; at most max_per_block pairs for each block. A simulated
    example (augment.py) has no held-out outputs, so it gives no pair.

    Returns the pairs ({"id", "messages", "chosen", "rejected", "run", "reward_chosen",
    "reward_rejected"}) and the counts of the reasons."""
    pairs: list[dict[str, Any]] = []
    counts = {"blocks": 0, "blocks without outputs": 0, "outputs too good": 0, "pairs": 0}
    for row in rows:
        messages = row["messages"]
        target = messages[-1]["content"]
        block = _user_message(messages)
        found = outputs.get(row["id"], [])
        counts["blocks"] += 1
        if not found:
            counts["blocks without outputs"] += 1
            continue
        best = verify(target, target, block)
        scored = sorted(
            {output: (verify(output, target, block), run) for run, output in found}.items(),
            key=lambda item: item[1][0],
        )
        kept = 0
        for output, (reward, run) in scored:
            if reward > best - margin:
                counts["outputs too good"] += 1
                continue
            if kept == max_per_block:
                break
            kept += 1
            pairs.append(
                {
                    "id": row["id"],
                    "messages": [dict(m) for m in messages[:-1]],
                    "chosen": target,
                    "rejected": output,
                    "run": run,
                    "reward_chosen": round(best, 4),
                    "reward_rejected": round(reward, 4),
                }
            )
    counts["pairs"] = len(pairs)
    return pairs, counts


def pairs_main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="bioparser-dpo-pairs", description="DPO pairs from the held-out outputs of other folds."
    )
    ap.add_argument("--dataset-dir", type=Path, required=True, help="the fold (its train.jsonl)")
    ap.add_argument("--negatives", nargs="+", required=True, help="the runs of scripts/cv_fold.sh")
    ap.add_argument("--runs-dir", type=Path, default=Path("outputs/cv5"))
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--max-per-block", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    with (args.dataset_dir / "train.jsonl").open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    held_out = held_out_outputs(args.negatives, args.runs_dir)
    test_ids = set()
    test = args.dataset_dir / "test.jsonl"
    if test.is_file():
        with test.open(encoding="utf-8") as fh:
            test_ids = {json.loads(line)["id"] for line in fh}
    if test_ids & {r["id"] for r in rows}:
        raise SystemExit("a block is in the train and the test split")
    pairs, counts = build_pairs(
        rows, held_out, block_verifier(), margin=args.margin, max_per_block=args.max_per_block
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs)
    rejected = [p["reward_rejected"] for p in pairs]
    mean = sum(rejected) / len(rejected) if rejected else 0.0
    print(f"{args.out}: {counts}; mean reward of the rejected outputs {mean:.3f}")


# ---------------------------------------------------------------- the loss (torch) -----------------


def chunked_logps(hidden: Any, weight: Any, targets: Any, chunk: int = 1024) -> Any:
    """The sum of the log-probabilities of the target tokens. hidden: [T, H], the hidden states at the
    positions before the targets; weight: [V, H], the output layer; targets: [T]. Each chunk of tokens
    makes its logits, and the backward pass makes them again (checkpoint), so the memory holds the
    logits of one chunk only."""
    import torch
    from torch.utils.checkpoint import checkpoint

    def part(h: Any, t: Any) -> Any:
        logits = (h @ weight.T).float()
        return (logits.gather(-1, t.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)).sum()

    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, targets.shape[0], chunk):
        h, t = hidden[start : start + chunk], targets[start : start + chunk]
        total = total + (
            checkpoint(part, h, t, use_reentrant=False) if torch.is_grad_enabled() else part(h, t)
        )
    return total


def dpo_weights(
    policy: tuple[float, float],
    reference: tuple[float, float],
    n_chosen: int,
    beta: float,
    alpha: float,
    *,
    n_rejected: int | None = None,
    length_norm: bool = False,
    gamma: float = 0.0,
) -> tuple[float, float, float]:
    """The loss of one pair and the derivatives of the loss for the two sums of log-probabilities.

    policy and reference: (log p(chosen), log p(rejected)). With length_norm=False (legacy), z uses
    raw sums. With length_norm=True (SimPO / LN-DPO), log-probs are divided by sequence length
    (n_chosen, n_rejected) with optional target margin gamma, preventing gradient explosion and
    short-sequence collapse on long extraction outputs. Returns (loss, d loss / d log p(chosen),
    d loss / d log p(rejected))."""
    nc = max(1, n_chosen)
    if length_norm:
        nr = max(1, n_rejected if n_rejected is not None else nc)
        z = (policy[0] - reference[0]) / nc - (policy[1] - reference[1]) / nr - gamma
        log_sigmoid = -math.log1p(math.exp(-beta * z)) if beta * z > -30 else beta * z
        loss = -log_sigmoid + alpha * (-policy[0] / nc)
        s = 1.0 / (1.0 + math.exp(beta * z)) if beta * z < 30 else 0.0
        return loss, (-beta * s - alpha) / nc, (beta * s) / nr
    z = (policy[0] - reference[0]) - (policy[1] - reference[1]) - gamma
    log_sigmoid = -math.log1p(math.exp(-beta * z)) if beta * z > -30 else beta * z
    loss = -log_sigmoid + alpha * (-policy[0] / nc)
    s = 1.0 / (1.0 + math.exp(beta * z)) if beta * z < 30 else 0.0  # sigmoid(-beta * z)
    return loss, -beta * s - alpha / nc, beta * s


# ---------------------------------------------------------------- the training (GPU) ---------------


def _decoder_and_head(model: Any) -> tuple[Any, Any]:
    """The text decoder (its output is the hidden states after the last norm) and the output layer.
    Qwen3.5 is Qwen3_5ForConditionalGeneration: model.language_model is the text decoder."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = base.model
    return getattr(inner, "language_model", inner), base.get_output_embeddings()


def _sequence_logps(model: Any, prompt_ids: list[int], response_ids: list[int], chunk: int) -> Any:
    import torch

    decoder, head = _decoder_and_head(model)
    device = head.weight.device
    ids = torch.tensor([prompt_ids + response_ids], device=device)
    hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state[0]
    start = len(prompt_ids) - 1  # The hidden state at position i gives the token i + 1
    targets = ids[0, len(prompt_ids) :]
    return chunked_logps(hidden[start : start + targets.shape[0]], head.weight, targets, chunk)


def _encode_pairs(
    processor: Any, pairs: Sequence[Mapping[str, Any]], max_seq_length: int
) -> list[dict[str, Any]]:
    """The token ids of the prompt (chat.render_prompt, as in the SFT) and of the two outputs with
    EOS. A pair with a sequence longer than max_seq_length is dropped."""
    from .chat import render_prompt, text_tokenizer

    tok = text_tokenizer(processor)
    out = []
    for p in pairs:
        prompt = tok(render_prompt(processor, p["messages"]), add_special_tokens=False)["input_ids"]
        chosen = tok(p["chosen"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        rejected = tok(p["rejected"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(prompt) + max(len(chosen), len(rejected)) <= max_seq_length:
            out.append({"id": p["id"], "prompt": prompt, "chosen": chosen, "rejected": rejected})
    return out


def train_main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="bioparser-dpo", description="DPO of a block-model adapter.")
    ap.add_argument("--adapter", type=Path, required=True, help="the SFT lora_adapter (also the reference)")
    ap.add_argument("--pairs", type=Path, required=True, help="the file of bioparser-dpo-pairs")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.5, help="the weight of the NLL of the chosen output")
    ap.add_argument("--gamma", type=float, default=0.2, help="target margin for length-normalized DPO")
    ap.add_argument(
        "--length-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="normalize log-probs by completion token count (SimPO/LN-DPO; prevents length collapse)",
    )
    ap.add_argument("--learning-rate", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-length", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=1024, help="the tokens of one chunk of logits")
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args(argv)

    import time

    import torch

    from .grpo import load_trainable_adapter, without_decision

    torch.manual_seed(args.seed)
    start = time.perf_counter()
    with args.pairs.open(encoding="utf-8") as fh:
        pairs = [json.loads(line) for line in fh]
    model, processor, meta = load_trainable_adapter(args.adapter, args.max_seq_length)
    encoded = _encode_pairs(processor, pairs, args.max_seq_length)
    if not encoded:
        raise SystemExit(f"{args.pairs}: no pair fits {args.max_seq_length} tokens")
    print(f"{len(encoded)} of {len(pairs)} pairs fit {args.max_seq_length} tokens")
    out = args.output_dir / "lora_adapter"
    if out.resolve() == args.adapter.resolve():
        raise ValueError(f"output adapter path {out} must differ from input adapter {args.adapter}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = (args.output_dir / "dpo_log.jsonl").open("w", encoding="utf-8")

    def logps(p: Mapping[str, Any], key: str) -> Any:
        return _sequence_logps(model, p["prompt"], p[key], args.chunk)

    model.eval()  # The reference: the SFT adapter before the first step
    with torch.no_grad():
        for p in encoded:
            p["ref"] = (float(logps(p, "chosen")), float(logps(p, "rejected")))
    model.train()
    params = [q for q in model.parameters() if q.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.0)
    rng = random.Random(args.seed)
    order: list[int] = []
    for _ in range(math.ceil(args.epochs)):  # A new order of the pairs in each epoch
        order += rng.sample(range(len(encoded)), len(encoded))
    order = order[: round(args.epochs * len(encoded))]
    steps: int = math.ceil(len(order) / int(args.grad_accum))
    warmup: int = max(1, steps // 10)

    peak = float(args.learning_rate)

    def lr_at(step: int) -> float:
        if step < warmup:
            return peak * (step + 1) / warmup
        return peak * max(0.0, (steps - step) / max(1, steps - warmup))

    step, window = 0, []
    for n, index in enumerate(order, start=1):
        p = encoded[index]
        with torch.no_grad():
            now = (float(logps(p, "chosen")), float(logps(p, "rejected")))
        loss, d_chosen, d_rejected = dpo_weights(
            now,
            p["ref"],
            len(p["chosen"]),
            args.beta,
            args.alpha,
            n_rejected=len(p["rejected"]),
            length_norm=args.length_norm,
            gamma=args.gamma,
        )
        (d_chosen * logps(p, "chosen") / args.grad_accum).backward()
        (d_rejected * logps(p, "rejected") / args.grad_accum).backward()
        if args.length_norm:
            c_diff = (now[0] - p["ref"][0]) / max(1, len(p["chosen"]))
            r_diff = (now[1] - p["ref"][1]) / max(1, len(p["rejected"]))
        else:
            c_diff = now[0] - p["ref"][0]
            r_diff = now[1] - p["ref"][1]
        z = c_diff - r_diff - args.gamma
        window.append({"loss": loss, "z": z, "chosen": c_diff, "rejected": r_diff})
        if n % args.grad_accum == 0 or n == len(order):
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            entry = {
                "step": step + 1,
                "of": steps,
                "lr": lr_at(step),
                "grad_norm": round(norm, 4),
                **{k: round(sum(w[k] for w in window) / len(window), 4) for k in window[0]},
                "accuracy": round(sum(w["z"] > 0 for w in window) / len(window), 3),
                "seconds": round(time.perf_counter() - start),
            }
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(entry, flush=True)
            step, window = step + 1, []
    log.close()
    if torch.cuda.is_available():
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    out = args.output_dir / "lora_adapter"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(args.adapter, out)  # The tokenizer files and bioparser_ft.json of the SFT
    model.save_pretrained(str(out))
    meta = without_decision(meta)  # DPO changes P("no"): the DPO adapter is calibrated again
    meta["dpo"] = {
        "sft_adapter": str(args.adapter),
        "pairs": str(args.pairs),
        "pairs_used": len(encoded),
        **{
            k: getattr(args, k)
            for k in ("beta", "alpha", "gamma", "length_norm", "learning_rate", "epochs", "grad_accum", "seed")
        },
    }
    (out / "bioparser_ft.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out}")
