"""CLI: GRPO (reinforcement learning) after the supervised fine-tuning.  `uv run bioparser-grpo --help`

GRPO lets the model write NUM_GENERATIONS outputs for one example, gives each output a reward, and
makes the outputs with a higher reward more probable. The supervised training treats each token of the
target the same. The rewards come from code, so they measure the records and not the tokens. The task
of the dataset (its "task" field) selects the rewards:

* the block model (task "records"), make_block_rewards:
  * reward_rows: the rows of the output against the target rows of the block (rowformat.parse_model_text,
    evaluate.score_document). The reward is the mean of the numbers F1 and the value_lenient F1, from
    0 to 1. For a block without records, the reward is 1 for no records and 0 for records.
  * reward_block_format: minus 1 for an output that gives no records and is not NO_RECORDS; else minus
    the part of the generated numbers that are not in the block (coverage.invented_numbers).
* the mapping task (task "mapping"), make_rewards:
  * reward_records: code expands the mapping of the model and the target mapping on the same table
    (maptask.result_records, the verbatim form), and compares the records. The reward is the mean of
    the cell F1 and the value F1. If the target is "records": false, the reward is 1 for "records":
    false and 0 for records.
  * reward_format: minus 1 for an output that is not a valid mapping of its table.

The rewards need no GPU (the tests use them). The training imports Unsloth and TRL in main().
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from .coverage import invented_numbers
from .document import Table, load_document
from .evaluate import aggregate, score_document
from .maprun import article_paths
from .maptask import read_output, result_records
from .rowformat import parse_model_text
from .schema import NO_RECORDS

NUM_GENERATIONS = 4
TableOf = Callable[[str, str], Table]  # (article id, table id) -> the table


def _text(completion: Any) -> str:
    """TRL gives a completion as a string, or as a list of messages for a conversational prompt."""
    if isinstance(completion, str):
        return completion
    return "".join(m.get("content", "") for m in completion if isinstance(m, dict))


def mapping_records(text: str, table: Table) -> list[dict[str, str]] | None:
    """The records of a mapping text on its table (the verbatim form), or None for a bad mapping."""
    mapping = read_output(text, table)[1]
    return None if mapping is None else [item["record"] for item in result_records(mapping, table)]


def make_rewards(table_of: TableOf) -> list[Callable[..., list[float]]]:
    """The reward functions of GRPO. TRL gives them the columns of the dataset rows (target, article,
    table) as keyword arguments. The two functions share the records of each text: a completion is
    expanded one time, and the target one time for all the generations of its prompt."""

    @lru_cache(maxsize=1024)
    def records(text: str, article_id: str, table_id: str) -> tuple[dict[str, str], ...] | None:
        found = mapping_records(text, table_of(article_id, table_id))
        return None if found is None else tuple(found)

    def reward_records(
        completions: Sequence[Any],
        target: Sequence[str],
        article: Sequence[str],
        table: Sequence[str],
        **kwargs: Any,
    ) -> list[float]:
        rewards = []
        for completion, gold, article_id, table_id in zip(completions, target, article, table, strict=True):
            want = records(gold, article_id, table_id) or ()
            got = records(_text(completion), article_id, table_id)
            if got is None:
                rewards.append(0.0)
            elif not want:
                rewards.append(1.0 if not got else 0.0)  # The target is "records": false
            else:
                summary = aggregate([score_document(got, want)])
                rewards.append((summary["cell"]["f1"] + summary["value"]["f1"]) / 2)
        return rewards

    def reward_format(
        completions: Sequence[Any], article: Sequence[str], table: Sequence[str], **kwargs: Any
    ) -> list[float]:
        return [
            -1.0 if records(_text(completion), article_id, table_id) is None else 0.0
            for completion, article_id, table_id in zip(completions, article, table, strict=True)
        ]

    return [reward_records, reward_format]


def make_block_rewards() -> list[Callable[..., list[float]]]:
    """The reward functions of GRPO for the block model. TRL gives them the columns of the dataset
    rows (target, block) as keyword arguments. The two functions share the parsed rows of each text."""

    @lru_cache(maxsize=1024)
    def rows(text: str) -> tuple[dict[str, str], ...]:
        return tuple(dict(r) for r in parse_model_text(text).records)

    def reward_rows(completions: Sequence[Any], target: Sequence[str], **kwargs: Any) -> list[float]:
        rewards = []
        for completion, gold in zip(completions, target, strict=True):
            want, got = rows(gold), rows(_text(completion))
            if not want:
                rewards.append(1.0 if not got else 0.0)  # A block without records
            else:
                summary = aggregate([score_document(got, want)])
                rewards.append((summary["numbers"]["f1"] + summary["value_lenient"]["f1"]) / 2)
        return rewards

    def reward_block_format(completions: Sequence[Any], block: Sequence[str], **kwargs: Any) -> list[float]:
        rewards = []
        for completion, text in zip(completions, block, strict=True):
            output = _text(completion)
            got = rows(output)
            if not got:
                rewards.append(0.0 if NO_RECORDS in output else -1.0)
                continue
            invented, generated = invented_numbers(got, text)
            rewards.append(-invented / generated if generated else 0.0)
        return rewards

    return [reward_rows, reward_block_format]


def table_resolver(links_path: Path = Path("outputs/evidence/links.jsonl")) -> TableOf:
    """A table_of function that loads each article one time (the paths of bioparser-evidence). It keeps
    only the tables of an article, not the whole document."""
    paths = article_paths(links_path)
    cache: dict[str, dict[str, Table]] = {}

    def table_of(article_id: str, table_id: str) -> Table:
        if article_id not in cache:
            doc = load_document(paths[article_id], key=article_id)
            cache[article_id] = {table.id: table for table in doc.tables}
        return cache[article_id][table_id]

    return table_of


def grpo_rows(
    rows: Sequence[dict[str, Any]],
    processor: Any,
    *,
    max_prompt_tokens: int,
    max_gold_tokens: int,
    include_empty: bool = False,
) -> list[dict[str, str]]:
    """The examples with a prompt and a target within the limits, as GRPO rows.

    Each row has the prompt (chat.render_prompt, the prompt of the training), the target, the article,
    the table id (the mapping task) and the block text (the user message, for the block model).
    Without include_empty, the examples without records (the target "records": false, or NO_RECORDS)
    are not used. After the SFT, the model usually writes no records for them. Then all the outputs
    get the same reward, and GRPO learns nothing from them. A variant of a table (mapdata --variants)
    is not used: the rewards expand the mappings on the table of the article, and a variant has its
    lines at other places.
    """
    from .chat import count_tokens, render_prompt

    candidates = []
    for r in rows:
        if r.get("variant"):
            continue
        target = r["messages"][-1]["content"]
        if r.get("task") == "mapping":
            empty = json.loads(target).get("records") is False
        else:
            empty = not parse_model_text(target).records
        if include_empty or not empty:
            candidates.append((r, target))
    prompts = [render_prompt(processor, r["messages"]) for r, _ in candidates]
    prompt_tokens = count_tokens(processor, prompts)
    gold_tokens = count_tokens(processor, [t for _, t in candidates])
    out = []
    for (r, target), prompt, n_prompt, n_gold in zip(
        candidates, prompts, prompt_tokens, gold_tokens, strict=True
    ):
        if n_prompt <= max_prompt_tokens and n_gold <= max_gold_tokens:
            out.append(
                {
                    "id": r["id"],
                    "prompt": prompt,
                    "target": target,
                    "article": r["article_id"],
                    "table": r.get("table", ""),
                    "block": next((m["content"] for m in reversed(r["messages"]) if m["role"] == "user"), ""),
                }
            )
    return out


def without_decision(meta: Mapping[str, Any]) -> dict[str, Any]:
    """The metadata of the SFT adapter for a GRPO adapter, without the decision threshold of the SFT
    adapter ("decision" of bioparser-calibrate or scripts/vllm_extract.py). GRPO changes P("no"), so the
    threshold of the SFT adapter does not apply: an adapter without "decision" is calibrated again."""
    return {k: v for k, v in meta.items() if k != "decision"}


def load_trainable_adapter(adapter_dir: Path, max_seq_length: int) -> tuple[Any, Any, dict[str, Any]]:
    """Load the SFT adapter as a trainable LoRA model, on the base model commit of its training.

    The function train.load_model makes the same Unsloth LoRA model as the training (TrainConfig of
    bioparser_ft.json). Then the saved adapter weights go into it.
    """
    from .infer import read_training_metadata
    from .train import TrainConfig, load_model

    meta = read_training_metadata(adapter_dir)
    if meta is None:
        raise SystemExit(f"{adapter_dir} has no bioparser_ft.json: it is not an adapter of bioparser-train")
    saved = meta["config"]
    acfg_path = adapter_dir / "adapter_config.json"
    acfg: dict[str, Any] = json.loads(acfg_path.read_text(encoding="utf-8")) if acfg_path.is_file() else {}
    raw_alpha = acfg.get("lora_alpha", saved["lora_alpha"])
    lora_alpha: int | float = int(raw_alpha) if float(raw_alpha).is_integer() else float(raw_alpha)
    from safetensors.torch import load_file

    adapter_tensors = load_file(str(adapter_dir / "adapter_model.safetensors"))

    def _valid_target_list(val: Any) -> tuple[str, ...] | None:
        if isinstance(val, (list, tuple)) and val and all(isinstance(t, str) and len(t) > 1 for t in val):
            return tuple(val)
        return None

    target_modules = (
        _valid_target_list(acfg.get("target_modules"))
        or _valid_target_list(saved.get("target_modules"))
        or tuple(
            sorted(
                {
                    k.split(".lora_A.", 1)[0].rsplit(".", 1)[-1]
                    for k in adapter_tensors
                    if ".lora_A." in k
                }
            )
        )
    )
    cfg = replace(
        TrainConfig(),
        model_name=saved["model_name"],
        model_revision=meta.get("base_model_commit") or saved.get("model_revision"),
        max_seq_length=max_seq_length,
        lora_r=int(acfg.get("r", saved["lora_r"])),
        lora_alpha=lora_alpha,
        use_rslora=bool(acfg.get("use_rslora", saved.get("use_rslora", False))),
        target_modules=target_modules,
        tiled_mlp=bool(saved.get("tiled_mlp", True)),
        load_in_4bit=bool(saved.get("load_in_4bit", False)),  # As in the SFT: 16-bit LoRA or QLoRA
    )
    model, processor = load_model(cfg)
    from peft import set_peft_model_state_dict

    result = set_peft_model_state_dict(model, adapter_tensors)
    unexpected = getattr(result, "unexpected_keys", []) or []
    missing = [k for k in (getattr(result, "missing_keys", []) or []) if "lora_" in k]
    if unexpected or missing:
        raise SystemExit(
            f"{adapter_dir}: adapter weight mismatch (unexpected={len(unexpected)} e.g. {unexpected[:3]}, "
            f"missing_lora={len(missing)} e.g. {missing[:3]})"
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
    ap.add_argument(
        "--links",
        type=Path,
        default=Path("outputs/evidence/links.jsonl"),
        help="the article paths (bioparser-evidence)",
    )
    ap.add_argument("--max-completion-length", type=int, default=2048)
    ap.add_argument("--learning-rate", type=float, default=5e-6)
    ap.add_argument(
        "--beta",
        type=float,
        default=0.0,
        help="the weight of the KL term (default 0: no KL, as bioparser-grpo-vllm). Unsloth takes the base"
        " model without the adapter as the reference, not the SFT adapter, so a KL term pulls the policy"
        " toward the untrained model",
    )
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--save-steps", type=int, default=20, help="save a checkpoint after this number of steps")
    ap.add_argument(
        "--include-empty",
        action="store_true",
        help='also use the tables with the target "records": false (they give no learning signal after the SFT)',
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
        raise SystemExit("no training example is in the limits of --max-prompt-tokens and --max-gold-tokens")
    block_task = train_raw[0].get("task") != "mapping"  # The block model: task "records"
    task = "the block model" if block_task else "the mapping task"
    print(
        f"GRPO ({task}): {len(rows)} of {len(train_raw)} training examples are within the limits", flush=True
    )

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
        reward_funcs=make_block_rewards() if block_task else make_rewards(table_resolver(args.links)),
        args=config,
        train_dataset=Dataset.from_list(rows),
    )
    stats = trainer.train()
    adapter_dir = args.output_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    # bioparser-map reads the prompt version from this file (infer.check_prompt_version)
    meta = without_decision(meta)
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
