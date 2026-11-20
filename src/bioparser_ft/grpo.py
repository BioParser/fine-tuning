"""CLI: GRPO (reinforcement learning) after the supervised fine-tuning.  `uv run bioparser-grpo --help`

The supervised training teaches the format and the copy of the values. Its loss treats each token
of the target the same. GRPO lets the model write NUM_GENERATIONS outputs for one block, gives each
output a reward, and makes the outputs with a higher reward more probable. The rewards are the
metrics that we want, so they also cover errors that the loss does not see:

* reward_extraction: the value F1 and the cell F1 of the output against the gold records
  (evaluate.score_output), from 0 to 1;
* reward_invented: minus the part of the generated numbers that are not in the block. A number
  that is not in the input is a value that the model invented;
* reward_format: minus 1 for a loop (infer.is_looping), minus the part of the lines that are not
  records.

The prototype uses short blocks only (--max-prompt-tokens, --max-gold-tokens), because each step
generates NUM_GENERATIONS outputs, and the generation of long outputs on an RTX 3090 is slow.

The rewards need no GPU (the tests use them). The training imports Unsloth and TRL in main().
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .coverage import VALUE_COLUMNS, numbers_in
from .evaluate import aggregate, gold_tsv, score_output
from .rowformat import parse_model_text
from .schema import NO_RECORDS

NUM_GENERATIONS = 4
INVENTED_WEIGHT = 0.5  # The weight of reward_invented against reward_extraction


def _text(completion: Any) -> str:
    """TRL gives a completion as a string, or as a list of messages for a conversational prompt."""
    if isinstance(completion, str):
        return completion
    return "".join(m.get("content", "") for m in completion if isinstance(m, dict))


def reward_extraction(completions: Sequence[Any], gold: Sequence[str], **kwargs: Any) -> list[float]:
    """The mean of the value F1 and the cell F1 of each completion against its gold records (0 ... 1)."""
    rewards = []
    for completion, target in zip(completions, gold, strict=True):
        summary = aggregate([score_output(_text(completion), target)])
        rewards.append((summary["value"]["f1"] + summary["cell"]["f1"]) / 2)
    return rewards


def reward_invented(completions: Sequence[Any], block: Sequence[str], **kwargs: Any) -> list[float]:
    """Minus INVENTED_WEIGHT times the part of the generated value numbers that are not in the block."""
    rewards = []
    for completion, text in zip(completions, block, strict=True):
        allowed = numbers_in(text, min_value=0)
        generated = [
            n
            for rec in parse_model_text(_text(completion)).records
            for col in VALUE_COLUMNS
            for n in numbers_in(rec[col], min_value=0)
        ]
        invented = sum(n not in allowed for n in generated)
        rewards.append(-INVENTED_WEIGHT * invented / len(generated) if generated else 0.0)
    return rewards


def reward_format(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """Minus 1 for a loop; else minus the part of the non-empty lines that are not records."""
    from .infer import is_looping  # Stdlib only at import: infer imports torch only in its functions

    rewards = []
    for completion in completions:
        text = _text(completion)
        if is_looping(text + "\n"):
            rewards.append(-1.0)
            continue
        lines = [ln for ln in text.split("\n") if ln.strip()]
        records = len(parse_model_text(text).records)
        if not lines or text.strip().casefold() == "no records":
            rewards.append(0.0)
        else:
            rewards.append(-max(0, len(lines) - records) / len(lines))
    return rewards


REWARD_FUNCS = (reward_extraction, reward_invented, reward_format)


def block_text(messages: Sequence[dict[str, str]]) -> str:
    """The text of the article block in the user message (between the <article> tags)."""
    user = next(m["content"] for m in messages if m["role"] == "user")
    return user.split(">", 1)[-1].rsplit("</article>", 1)[0].strip()


def grpo_rows(
    rows: Sequence[dict[str, Any]],
    processor: Any,
    *,
    max_prompt_tokens: int,
    max_gold_tokens: int,
    include_empty: bool = False,
) -> list[dict[str, str]]:
    """The records examples with a prompt and a gold target within the limits, as GRPO rows.

    Each row has the rendered prompt (chat.render_prompt, the prompt of the training), the gold
    records and the block text. Step-1 examples of two steps are not used. A block without
    measurements (gold NO_RECORDS) is not used unless include_empty: the fine-tuned model writes
    "no records" for it, all the outputs get the same reward, and GRPO learns nothing from them.
    """
    from .chat import count_tokens, render_prompt

    candidates = [
        r for r in rows if (gold := gold_tsv(r)) is not None and (include_empty or gold.strip() != NO_RECORDS)
    ]
    prompts = [render_prompt(processor, r["messages"]) for r in candidates]
    golds = [gold_tsv(r) or "" for r in candidates]
    prompt_tokens = count_tokens(processor, prompts)
    gold_tokens = count_tokens(processor, golds)
    out = []
    for r, prompt, gold, n_prompt, n_gold in zip(
        candidates, prompts, golds, prompt_tokens, gold_tokens, strict=True
    ):
        if n_prompt <= max_prompt_tokens and n_gold <= max_gold_tokens:
            out.append({"id": r["id"], "prompt": prompt, "gold": gold, "block": block_text(r["messages"])})
    return out


def load_trainable_adapter(adapter_dir: Path, max_seq_length: int) -> tuple[Any, Any, dict[str, Any]]:
    """Load the SFT adapter as a trainable LoRA model, on the base model commit of its training.

    train.load_model makes the same Unsloth LoRA model as the training (TrainConfig of
    bioparser_ft.json); then the saved adapter weights go into it.
    """
    from .train import TrainConfig, load_model

    meta = json.loads((adapter_dir / "bioparser_ft.json").read_text(encoding="utf-8"))
    saved = meta["config"]
    cfg = replace(
        TrainConfig(),
        model_name=saved["model_name"],
        model_revision=meta.get("base_model_commit") or saved.get("model_revision"),
        max_seq_length=max_seq_length,
        lora_r=int(saved["lora_r"]),
        lora_alpha=int(saved["lora_alpha"]),
        target_modules=tuple(saved["target_modules"]),
        tiled_mlp=bool(saved.get("tiled_mlp", True)),
    )
    model, processor = load_model(cfg)
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    result = set_peft_model_state_dict(model, load_file(str(adapter_dir / "adapter_model.safetensors")))
    unexpected = getattr(result, "unexpected_keys", []) or []
    if unexpected:
        raise SystemExit(
            f"{adapter_dir}: {len(unexpected)} adapter weights do not fit the model, e.g. {unexpected[:3]}"
        )
    return model, processor, meta


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, required=True, help="the lora_adapter folder of bioparser-train")
    ap.add_argument(
        "--dataset-dir", type=Path, required=True, help="the dataset of the adapter (train.jsonl)"
    )
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--num-generations", type=int, default=NUM_GENERATIONS)
    ap.add_argument("--max-prompt-tokens", type=int, default=8192)
    ap.add_argument("--max-gold-tokens", type=int, default=1536)
    ap.add_argument("--max-completion-length", type=int, default=2048)
    ap.add_argument("--learning-rate", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.04, help="the weight of the KL term to the SFT model")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--save-steps", type=int, default=20, help="save a checkpoint after this number of steps")
    ap.add_argument(
        "--include-empty",
        action="store_true",
        help="also use the blocks without measurements (they give no learning signal after the SFT)",
    )
    args = ap.parse_args(argv)

    # Unsloth compiles each decoder block (torch.compile). GRPO generates in inference mode between
    # the training steps. A new, longer sequence then compiles a graph whose tensors are inference
    # tensors, and the next backward pass stops with "Inference tensors cannot be saved for
    # backward" (2 x RTX 3090, step 38 of 60, 12k prompt + 3.5k completion). Without the block
    # compile, this cannot occur. Set the variable before Unsloth is imported.
    os.environ.setdefault("UNSLOTH_BLOCK_COMPILE", "0")

    from .train import read_split

    train_raw = read_split(args.dataset_dir, "train")
    if not train_raw:
        raise SystemExit(f"no train.jsonl in {args.dataset_dir}")
    max_seq_length = args.max_prompt_tokens + args.max_completion_length
    model, processor, meta = load_trainable_adapter(args.adapter, max_seq_length)
    from unsloth import FastLanguageModel  # noqa: F401, I001 - unsloth must patch trl first
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    rows = grpo_rows(
        train_raw,
        processor,
        max_prompt_tokens=args.max_prompt_tokens,
        max_gold_tokens=args.max_gold_tokens,
        include_empty=args.include_empty,
    )
    if not rows:
        raise SystemExit("no training example is within --max-prompt-tokens and --max-gold-tokens")
    print(f"GRPO: {len(rows)} of {len(train_raw)} training examples are within the limits", flush=True)

    config = GRPOConfig(
        output_dir=str(args.output_dir / "checkpoints"),
        max_steps=args.steps,
        per_device_train_batch_size=args.num_generations,  # One prompt for each step
        gradient_accumulation_steps=1,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        mask_truncated_completions=True,  # A cut output has no reward signal for its end
        temperature=args.temperature,
        learning_rate=args.learning_rate,
        beta=args.beta,
        loss_type="dapo",
        optim="adamw_8bit",
        logging_steps=1,
        save_steps=max(1, min(args.steps, args.save_steps)),
        report_to="none",
        seed=args.seed,
        log_completions=False,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=list(REWARD_FUNCS),
        args=config,
        train_dataset=Dataset.from_list(rows),
    )
    stats = trainer.train()
    adapter_dir = args.output_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    # Inference reads the settings of the SFT dataset (prompt, blocks, format) from this file
    meta = dict(meta)
    meta["grpo"] = {
        "from_adapter": str(args.adapter),
        "examples": len(rows),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "train_metrics": stats.metrics,
        "log_history": trainer.state.log_history,
    }
    (adapter_dir / "bioparser_ft.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"adapter saved to {adapter_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
