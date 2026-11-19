"""Compare the system prompts of schema.SYSTEM_PROMPTS on the examples of a dataset split (GPU).

    uv run python scripts/compare_prompts.py --model Qwen/Qwen3.5-4B \\
        --dataset data/processed/val.jsonl --prompts full compact guided --out outputs/prompts_base.json

For each prompt, the model writes the records of each example with the system message of that prompt
(for the output format and the steps of the example), and the script calculates the metrics of
bioparser-evaluate. An adapter of bioparser-train loads on the base model commit of its training. The user messages and the gold tables
of the dataset do not change, so the dataset can be built with any --prompt.

With a base model, the result shows how well each prompt explains the task without training. After
the fine-tuning, the model learned the task from the labels: then compare adapters that were trained
with each prompt (bioparser-build-dataset --prompt, then bioparser-train), each with its own prompt.

Use CUDA_VISIBLE_DEVICES to select a GPU, and run one process for each GPU to compare in parallel.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from bioparser_ft.evaluate import aggregate, format_summary, gold_tsv, scalar_metrics, score_output
from bioparser_ft.schema import DEFAULT_FORMAT, SYSTEM_PROMPTS, system_prompt


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a base model (Hub id), an adapter or a merged model")
    ap.add_argument("--model-revision", help="the commit of a Hub model (default: train.MODEL_REVISIONS)")
    ap.add_argument("--dataset", type=Path, required=True, help="a split JSONL of bioparser-build-dataset")
    ap.add_argument("--prompts", nargs="+", choices=sorted(SYSTEM_PROMPTS), default=sorted(SYSTEM_PROMPTS))
    ap.add_argument("--limit", type=int, help="use only the first N examples with a gold table")
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--max-seq-length", type=int, default=32768)
    ap.add_argument("--out", type=Path, required=True, help="JSON file with the metrics and the outputs")
    args = ap.parse_args(argv)

    examples = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line]
    examples = [ex for ex in examples if gold_tsv(ex) is not None][: args.limit]
    if not examples:
        raise SystemExit(f"{args.dataset}: no example with a gold table")

    from unsloth import FastLanguageModel  # Before transformers

    from bioparser_ft.infer import (
        base_model_of_adapter,
        generate_from_messages,
        generate_two_steps,
        load_for_inference,
        use_memory_efficient_attention,
    )
    from bioparser_ft.train import MODEL_REVISIONS

    if base_model_of_adapter(args.model) is not None:
        # An adapter of bioparser-train: load it on the base model commit of its training
        model, processor = load_for_inference(args.model, max_seq_length=args.max_seq_length)
    else:
        model, processor = FastLanguageModel.from_pretrained(
            model_name=args.model,
            revision=args.model_revision or MODEL_REVISIONS.get(args.model),
            max_seq_length=args.max_seq_length,
            load_in_4bit=False,
        )
        use_memory_efficient_attention()
        FastLanguageModel.for_inference(model)

    results: dict[str, Any] = {"model": args.model, "dataset": str(args.dataset), "prompts": {}}
    for name in args.prompts:
        docs, outputs = [], []
        for ex in examples:
            # The prompt of this name, for the output format and the steps of the example
            two_step = bool(ex.get("two_step"))
            prompt = system_prompt(
                name, two_step=two_step, output_format=ex.get("output_format", DEFAULT_FORMAT)
            )
            messages = [{"role": "system", "content": prompt}, *ex["messages"][1:2]]
            kwargs = {"max_new_tokens": args.max_new_tokens, "max_seq_length": args.max_seq_length}
            if two_step:
                gen = generate_two_steps(model, processor, messages, **kwargs)
            else:
                gen = generate_from_messages(model, processor, messages, **kwargs)
            docs.append(score_output(gen.text, gold_tsv(ex) or "", complete=gen.complete))
            outputs.append(
                {"id": ex["id"], "new_tokens": gen.new_tokens, "complete": gen.complete, "output": gen.text}
            )
            print(
                f"{name} {ex['id']}: {gen.new_tokens} tokens in {gen.seconds:.0f}s",
                file=sys.stderr,
                flush=True,
            )
        summary = aggregate(docs)
        print(f"{name}: {format_summary(summary)}", flush=True)
        results["prompts"][name] = {
            "metrics": scalar_metrics(summary),
            "summary": summary,
            "outputs": outputs,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )  # After each prompt


if __name__ == "__main__":
    main()
