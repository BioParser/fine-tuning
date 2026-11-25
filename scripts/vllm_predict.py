"""Predict the blocks of a dataset with an adapter through a vLLM server, in the format of
bioparser-predict (preds_test.jsonl: id, output, complete, prompt_tokens, new_tokens, seconds).

    scripts/vllm_server.sh 1 8001
    uv run python scripts/vllm_predict.py --adapter outputs/cv5/RUN_f3/lora_adapter \\
        --dataset data/cv5/base_f3/test.jsonl --out outputs/cv5/RUN_f3/preds_test.jsonl

Greedy decoding, as bioparser-predict. With --samples N the script also writes N outputs with a
temperature for each block with records into --samples-out (the greedy output first), for
scripts/select_samples.py (selection.py: MBR or the vote of the outputs). The server gives the same text as the Hugging Face inference
for most blocks (scripts/vllm_check.py: 21 of 28 blocks; the others go apart after a near tie). The
server has no loop stop, so the script cuts an output at the first line where infer.is_looping is
True (the loop stop of the Hugging Face inference) and marks it as not complete. Use the same engine
for the runs of a comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bioparser_ft.chat import render_prompt, text_tokenizer
from bioparser_ft.decision import calibrated_threshold
from bioparser_ft.grpo_server import Sample, VllmServer
from bioparser_ft.infer import LOOP_WINDOW, is_looping
from bioparser_ft.rowformat import DITTO
from bioparser_ft.schema import NO_RECORDS


def first_p_no(server: VllmServer, adapter: str, prompt: list[int]) -> float:
    """P("no") of the first answer token (the top 20 log-probabilities of the server)."""
    body = {"model": adapter, "prompt": prompt, "max_tokens": 1, "temperature": 0, "logprobs": 20}
    request = urllib.request.Request(
        server.url + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=server.timeout) as response:
        top = json.loads(response.read())["choices"][0]["logprobs"]["top_logprobs"][0]
    return math.exp(top["no"]) if "no" in top else 0.0


def stop_loop(text: str) -> tuple[str, bool]:
    """The text up to the first line where infer.is_looping is True, and True if it stops there."""
    lines = text.split("\n")
    for k in range(LOOP_WINDOW, len(lines)):
        if is_looping("\n".join(lines[:k]) + "\n"):
            return "\n".join(lines[:k]), True
    return text, False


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
    ap.add_argument(
        "--prefix",
        default="",
        help='the start of each answer (for example "ref="); the model writes the rest',
    )
    ap.add_argument(
        "--no-ditto",
        action="store_true",
        help='forbid the ditto token ("="": the value of the line above), so each line has all its values',
    )
    ap.add_argument("--samples", type=int, default=0, help="the outputs with a temperature for each block")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument(
        "--min-p",
        type=float,
        default=0.0,
        help="the samples: no token under min_p times the probability of the most probable token",
    )
    ap.add_argument("--samples-out", type=Path, help="the file of the outputs of --samples")
    ap.add_argument(
        "--calibrate-on",
        type=Path,
        help="a dataset folder: the decision threshold from the P(no) of its training blocks "
        "(decision.choose_threshold); a test block is NO_RECORDS if its P(no) is above the threshold, "
        'else its answer starts with "ref="',
    )
    args = ap.parse_args()
    if args.prefix and args.calibrate_on is not None:
        ap.error("--prefix and --calibrate-on do not go together (the calibrated decision sets the start)")
    if args.samples < 0 or (args.samples > 0) != (args.samples_out is not None):
        ap.error("--samples N (N > 0) and --samples-out go together")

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
        tok(render_prompt(processor, r["messages"]) + args.prefix, add_special_tokens=False)["input_ids"]
        for r in rows
    ]

    threshold: float | None = None
    p_no: list[float | None] = [None] * len(rows)
    ref = tok("ref=", add_special_tokens=False)["input_ids"]
    bias: dict[int, float] | None = None
    if args.no_ditto:
        ditto = tok(f"taxon={DITTO}", add_special_tokens=False)["input_ids"][-1]
        if tok.decode([ditto]) != f"={DITTO}":
            raise SystemExit(f"the ditto is not one token: {tok.decode([ditto])!r}")
        bias = {ditto: -100.0}

    def greedy(i: int) -> tuple[Sample, float, list[Sample]]:
        """The greedy output of block i, its time, and the outputs of --samples (none for a block
        that the decision calls NO_RECORDS)."""
        start = time.perf_counter()
        prompt = prompts[i]
        prefix = ""
        if threshold is not None:
            if (p_no[i] or 0.0) > threshold:
                return Sample(NO_RECORDS, [], cut=False), time.perf_counter() - start, []
            prompt, prefix = prompt + ref, "ref="
        budget = min(args.max_tokens, args.max_seq_length - len(prompt))
        sample = server.sample(name, prompt, 1, temperature=0.0, max_tokens=budget, seed=0, logit_bias=bias)[
            0
        ]
        seconds = time.perf_counter() - start
        others: list[Sample] = []
        if args.samples and (threshold is not None or sample.text.strip() != NO_RECORDS):
            others = [
                Sample(prefix + s.text, s.tokens, s.cut)
                for s in server.sample(
                    name,
                    prompt,
                    args.samples,
                    temperature=args.temperature,
                    max_tokens=budget,
                    seed=1 + i,
                    min_p=args.min_p,
                    logit_bias=bias,
                )
            ]
        return Sample(prefix + sample.text, sample.tokens, sample.cut), seconds, others

    start = time.perf_counter()
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            if args.calibrate_on is not None:
                with (args.calibrate_on / "train.jsonl").open(encoding="utf-8") as fh:
                    train = [json.loads(line) for line in fh]
                train = [r for r in train if not r.get("augment") and r.get("task", "records") == "records"]
                train_prompts = [
                    tok(render_prompt(processor, r["messages"]), add_special_tokens=False)["input_ids"]
                    for r in train
                ]
                train_p = list(pool.map(lambda q: first_p_no(server, name, q), train_prompts))
                empty = [r["messages"][-1]["content"].strip() == NO_RECORDS for r in train]
                threshold, fitted, accuracy = calibrated_threshold(train_p, empty)
                print(f"fitted threshold {fitted:.4f}", end="; ")
                print(
                    f"decision threshold {threshold:.4f} ({accuracy:.3f} right on {len(train)} training blocks)"
                )
                p_no[:] = list(pool.map(lambda q: first_p_no(server, name, q), prompts))
            results = list(pool.map(greedy, range(len(rows))))
    finally:
        server.unload_adapter(name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    loops = 0
    with args.out.open("w", encoding="utf-8") as out:
        for i, (row, prompt, (sample, seconds, _)) in enumerate(zip(rows, prompts, results, strict=True)):
            text, looped = stop_loop(args.prefix + sample.text)
            loops += looped
            item = {
                "id": row["id"],
                "output": text,
                "complete": not sample.cut and not looped,
                "prompt_tokens": len(prompt),
                "new_tokens": len(sample.tokens),
                "seconds": round(seconds, 3),
                "engine": "vllm",
                **(
                    {"p_no": round(p_no[i], 5), "decision_threshold": threshold}
                    if threshold is not None
                    else {}
                ),
            }
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
    empty = sum(s.text.strip() == "no records" for s, _, _ in results)
    print(
        f"{args.out}: {len(rows)} blocks in {time.perf_counter() - start:.0f} s; {empty} NO_RECORDS, "
        f"{sum(s.cut for s, _, _ in results)} cut, {loops} loops stopped"
    )
    if args.samples_out is not None:
        args.samples_out.parent.mkdir(parents=True, exist_ok=True)
        with args.samples_out.open("w", encoding="utf-8") as out:
            for i, (row, (sample, _, others)) in enumerate(zip(rows, results, strict=True)):
                texts, complete = [], []
                for s in (sample, *others):
                    text, looped = stop_loop(args.prefix + s.text)
                    texts.append(text)
                    complete.append(not s.cut and not looped)
                item = {
                    "id": row["id"],
                    "outputs": texts,
                    "complete": complete,
                    "temperature": args.temperature,
                    "min_p": args.min_p,
                    **(
                        {"p_no": round(p_no[i], 5), "decision_threshold": threshold}
                        if threshold is not None
                        else {}
                    ),
                }
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(
            f"{args.samples_out}: {args.samples} outputs with temperature {args.temperature} for each block with records"
        )


if __name__ == "__main__":
    main()
