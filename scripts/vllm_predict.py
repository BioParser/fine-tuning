"""Predict the blocks of a dataset with an adapter through a vLLM server, in the format of
bioparser-predict (preds_test.jsonl: id, output, complete, prompt_tokens, new_tokens, seconds).

    scripts/vllm_server.sh 1 8001
    uv run python scripts/vllm_predict.py --adapter outputs/cv5/RUN_f3/lora_adapter \\
        --dataset data/cv5/base_f3/test.jsonl --out outputs/cv5/RUN_f3/preds_test.jsonl

Greedy decoding, as bioparser-predict. The server gives the same text as the Hugging Face inference
for most blocks (scripts/vllm_check.py: 21 of 28 blocks; the others go apart after a near tie). The
server has no loop stop (infer.is_looping): a loop runs to --max-tokens. Use the same engine for the
runs of a comparison.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bioparser_ft.chat import render_prompt, text_tokenizer
from bioparser_ft.grpo_server import Sample, VllmServer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", default="http://127.0.0.1:8001")
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--name", help="the adapter name on the server (default: the run folder)")
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=20000)
    ap.add_argument("--max-seq-length", type=int, default=32768)
    ap.add_argument("--workers", type=int, default=8, help="the requests at the same time")
    args = ap.parse_args()

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(args.adapter))
    tok = text_tokenizer(processor)
    server = VllmServer(args.server)
    server.wait()
    name = args.name or args.adapter.resolve().parent.name
    server.load_adapter(name, args.adapter)
    with args.dataset.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    prompts = [
        tok(render_prompt(processor, r["messages"]), add_special_tokens=False)["input_ids"] for r in rows
    ]

    def greedy(prompt: list[int]) -> tuple[Sample, float]:
        start = time.perf_counter()
        budget = min(args.max_tokens, args.max_seq_length - len(prompt))
        sample = server.sample(name, prompt, 1, temperature=0.0, max_tokens=budget, seed=0)[0]
        return sample, time.perf_counter() - start

    start = time.perf_counter()
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(greedy, prompts))
    finally:
        server.unload_adapter(name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for row, prompt, (sample, seconds) in zip(rows, prompts, results, strict=True):
            item = {
                "id": row["id"],
                "output": sample.text,
                "complete": not sample.cut,
                "prompt_tokens": len(prompt),
                "new_tokens": len(sample.tokens),
                "seconds": round(seconds, 3),
                "engine": "vllm",
            }
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
    empty = sum(s.text.strip() == "no records" for s, _ in results)
    print(
        f"{args.out}: {len(rows)} blocks in {time.perf_counter() - start:.0f} s; {empty} NO_RECORDS, "
        f"{sum(s.cut for s, _ in results)} cut"
    )


if __name__ == "__main__":
    main()
