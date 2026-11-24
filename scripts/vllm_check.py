"""Check that a vLLM server gives the outputs of the Hugging Face inference for an adapter.

    scripts/vllm_server.sh 1 8001
    uv run python scripts/vllm_check.py --server http://127.0.0.1:8001 \\
        --adapter outputs/cv5/b4_s3407_f0/lora_adapter --dataset data/cv5/base_f0/test.jsonl \\
        --hf outputs/cv5/b4_s3407_f0/preds_test.jsonl --out outputs/vllm/check_f0.jsonl

For each block: the greedy output of the server (temperature 0) and the output of bioparser-predict
(--hf). The report gives the part of the blocks with the same text, the mean reward of the server
output with the Hugging Face output as the target (dpo.block_verifier: 1.0 is the same rows), the
time, and the time of --samples outputs at temperature 0.8 for --sample-blocks blocks. The outputs
(the predictions format of bioparser-predict) go to --out, for bioparser-map-score.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from bioparser_ft.chat import render_prompt, text_tokenizer
from bioparser_ft.dpo import block_verifier
from bioparser_ft.grpo_server import VllmServer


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
    args = ap.parse_args()

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(args.adapter))
    tok = text_tokenizer(processor)
    server = VllmServer(args.server)
    server.wait()
    server.load_adapter("check", args.adapter)
    with args.dataset.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    with args.hf.open(encoding="utf-8") as fh:
        hf = {json.loads(line)["id"]: json.loads(line) for line in fh}
    verify = block_verifier()
    same = 0
    rewards = []
    start = time.perf_counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for row in rows:
            prompt = tok(render_prompt(processor, row["messages"]), add_special_tokens=False)["input_ids"]
            budget = min(args.max_tokens, 32768 - len(prompt))
            [sample] = server.sample("check", prompt, 1, temperature=0.0, max_tokens=budget, seed=0)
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
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
    greedy = time.perf_counter() - start
    start = time.perf_counter()
    lengths = []
    for row in rows[: args.sample_blocks]:
        prompt = tok(render_prompt(processor, row["messages"]), add_special_tokens=False)["input_ids"]
        samples = server.sample("check", prompt, args.samples, temperature=0.8, max_tokens=8192, seed=1)
        lengths += [len(s.tokens) for s in samples]
    sampled = time.perf_counter() - start
    print(
        json.dumps(
            {
                "blocks": len(rows),
                "same_text": same,
                "mean_reward_vs_hf": round(sum(rewards) / len(rewards), 4),
                "min_reward_vs_hf": round(min(rewards), 4),
                "greedy_seconds": round(greedy),
                "sample_blocks": args.sample_blocks,
                "samples": args.samples,
                "sample_seconds": round(sampled),
                "mean_sample_tokens": round(sum(lengths) / max(1, len(lengths))),
            }
        )
    )


if __name__ == "__main__":
    main()
