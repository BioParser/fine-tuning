"""Check that a vLLM server gives the outputs of the Hugging Face inference for an adapter.

    scripts/vllm_server.sh 1 8001
    uv run python scripts/vllm_check.py --server http://127.0.0.1:8001 \\
        --adapter outputs/cv5/b4_s3407_f0/lora_adapter --dataset data/cv5/base_f0/test.jsonl \\
        --hf outputs/cv5/b4_s3407_f0/preds_test.jsonl --out outputs/vllm/check_f0.jsonl

For each block: the greedy output of the server (temperature 0) and the output of bioparser-predict
(--hf). The requests go to the server at the same time (--workers), so that the server batches them. The report gives the part of the blocks with the same text, the mean reward of the server
output with the Hugging Face output as the target (verifier_reward.full_block_verifier: 1.0 is the same rows), the
time, and the time of --samples outputs at temperature 0.8 for --sample-blocks blocks. The outputs
(the predictions format of bioparser-predict) go to --out, for bioparser-map-score.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bioparser_ft.chat import render_prompt, text_tokenizer
from bioparser_ft.infer import _write_atomic
from bioparser_ft.verifier_reward import full_block_verifier
from bioparser_ft.vllm_client import Sample, VllmServer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", default="http://127.0.0.1:8001")
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--hf", type=Path, required=True, help="preds_test.jsonl of bioparser-predict")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=20000)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--sample-blocks", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8, help="the requests at the same time")
    args = ap.parse_args()

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(args.adapter))
    tok = text_tokenizer(processor)
    server = VllmServer(args.server)
    server.wait()
    server.load_adapter("check", args.adapter)
    try:
        with args.dataset.open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        with args.hf.open(encoding="utf-8") as fh:
            hf = {json.loads(line)["id"]: json.loads(line) for line in fh}
        verify = full_block_verifier()
        prompts = [
            tok(render_prompt(processor, row["messages"]), add_special_tokens=False)["input_ids"]
            for row in rows
        ]

        def greedy(prompt: list[int]) -> Sample:
            budget = min(args.max_tokens, 32768 - len(prompt))
            return server.sample("check", prompt, 1, temperature=0.0, max_tokens=budget, seed=0)[0]

        def sampled(prompt: list[int]) -> list[Sample]:
            return server.sample("check", prompt, args.samples, temperature=0.8, max_tokens=8192, seed=1)

        same = 0
        rewards = []
        start = time.perf_counter()
        with ThreadPoolExecutor(args.workers) as pool:
            outputs = list(pool.map(greedy, prompts))
        greedy_seconds = time.perf_counter() - start
        out_lines = []
        for row, sample in zip(rows, outputs, strict=True):
            reference = hf[row["id"]]["output"]
            same += sample.text.strip() == reference.strip()
            block = next(m["content"] for m in reversed(row["messages"]) if m["role"] == "user")
            rewards.append(verify(sample.text, reference, block))
            item = {
                "id": row["id"],
                "output": sample.text,
                "complete": not sample.cut,
                "new_tokens": len(sample.tokens),
            }
            out_lines.append(json.dumps(item, ensure_ascii=False) + "\n")
        _write_atomic(args.out, "".join(out_lines))
        start = time.perf_counter()
        with ThreadPoolExecutor(args.workers) as pool:
            groups = list(pool.map(sampled, prompts[: args.sample_blocks]))
        sample_seconds = time.perf_counter() - start
    finally:
        server.unload_adapter("check")
    lengths = [len(s.tokens) for group in groups for s in group]
    print(
        json.dumps(
            {
                "blocks": len(rows),
                "same_text": same,
                "mean_reward_vs_hf": round(sum(rewards) / len(rewards), 4),
                "min_reward_vs_hf": round(min(rewards), 4),
                "greedy_seconds": round(greedy_seconds),
                "sample_blocks": args.sample_blocks,
                "samples": args.samples,
                "sample_seconds": round(sample_seconds),
                "mean_sample_tokens": round(sum(lengths) / max(1, len(lengths))),
            }
        )
    )


if __name__ == "__main__":
    main()
