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

--no-adapter sends the requests to the base model of the server (the model without fine-tuning, as a
baseline); --adapter then gives only the processor (the tokenizer and the chat template of the
training), so the prompts are those of the adapters.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from bioparser_ft.chat import render_prompt, text_tokenizer
from bioparser_ft.decision import (
    RECORDS_START,
    calibrate_from_probs,
    load_calibration_rows,
    records_start_tokens,
)
from bioparser_ft.infer import stop_loop
from bioparser_ft.io_utils import write_atomic
from bioparser_ft.schema import DITTO, NO_RECORDS
from bioparser_ft.vllm_client import Sample, VllmServer

log = logging.getLogger(__name__)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", default="http://127.0.0.1:8001")
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--name", help="the adapter name on the server (default: the run folder)")
    ap.add_argument(
        "--no-adapter",
        action="store_true",
        help="the base model of the server without an adapter; --adapter gives only the processor",
    )
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=20000)
    ap.add_argument("--max-seq-length", type=int, default=32768)
    ap.add_argument("--workers", type=int, default=8, help="the requests at the same time")
    ap.add_argument(
        "--timeout", type=float, default=14400.0, help="the seconds for one request (a busy server is slow)"
    )
    ap.add_argument(
        "--prefix",
        default="",
        help='the start of each answer (for example "ref", not "ref=": the training often has "=" joined'
        " with the next letter); the model writes the rest",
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
    ap.add_argument(
        "--top-p", type=float, default=1.0, help="nucleus sampling probability mass for --samples"
    )
    ap.add_argument("--samples-out", type=Path, help="the file of the outputs of --samples")
    ap.add_argument(
        "--calibrate-on",
        type=Path,
        help="a dataset folder: the decision threshold from the P(no) of its training blocks "
        "(decision.choose_threshold); a test block is NO_RECORDS if its P(no) is above the threshold, "
        'else its answer starts with the token "ref" (decision.records_start_tokens)',
    )
    ap.add_argument(
        "--skip-augment",
        action="store_true",
        help="skip augmented rows (row.get('augment')) when predicting on a train.jsonl for RFT rollouts",
    )
    ap.add_argument(
        "--seed-offset",
        type=int,
        default=0,
        help="added to per-block sampling seed (useful for drawing extra independent RFT rollouts)",
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.prefix and args.calibrate_on is not None:
        ap.error("--prefix and --calibrate-on do not go together (the calibrated decision sets the start)")
    if args.samples < 0 or (args.samples > 0) != (args.samples_out is not None):
        ap.error("--samples N (N > 0) and --samples-out go together")

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(args.adapter))
    tok = text_tokenizer(processor)
    server = VllmServer(args.server, timeout=args.timeout)
    server.wait()
    if args.no_adapter:
        name = server.base_model()
    else:
        name = args.name or args.adapter.resolve().parent.name
        server.load_adapter(name, args.adapter)
    with args.dataset.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if args.skip_augment:
        rows = [r for r in rows if not r.get("augment")]
    prompts = [
        tok(render_prompt(processor, r["messages"]) + args.prefix, add_special_tokens=False)["input_ids"]
        for r in rows
    ]

    threshold: float | None = None
    p_no: list[float | None] = [None] * len(rows)
    ref = records_start_tokens(tok)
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
            prompt, prefix = prompt + ref, RECORDS_START
        budget = min(args.max_tokens, args.max_seq_length - len(prompt))
        if budget <= 0:
            empty_others = [Sample(prefix, [], cut=True) for _ in range(args.samples)]
            return Sample(prefix, [], cut=True), time.perf_counter() - start, empty_others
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
                    seed=1 + i + args.seed_offset,
                    min_p=args.min_p,
                    top_p=args.top_p,
                    logit_bias=bias,
                )
            ]
        return Sample(prefix + sample.text, sample.tokens, sample.cut), seconds, others

    def done_ids(path: Path | None) -> set[str]:
        if path is None or not path.is_file():
            return set()
        with path.open(encoding="utf-8") as fh:
            return {json.loads(line)["id"] for line in fh if line.strip()}

    # The blocks of an earlier, stopped run stay: each block is written when it is done
    done = done_ids(args.out)
    if args.samples_out is not None:
        done &= done_ids(args.samples_out)
    todo = [i for i, r in enumerate(rows) if r["id"] not in done]
    for path in (args.out, args.samples_out):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_file():  # Keep only the complete blocks
                with path.open(encoding="utf-8") as fh:
                    kept = [line for line in fh if line.strip() and json.loads(line)["id"] in done]
                write_atomic(path, "".join(kept))

    def write(i: int, sample: Sample, seconds: float, others: list[Sample]) -> None:
        p_val = p_no[i]
        decision = (
            {"p_no": round(p_val, 5) if p_val is not None else None, "decision_threshold": threshold}
            if threshold is not None
            else {}
        )
        text, looped = stop_loop(args.prefix + sample.text)
        item = {
            "id": rows[i]["id"],
            "output": text,
            "complete": not sample.cut and not looped,
            "prompt_tokens": len(prompts[i]),
            "new_tokens": len(sample.tokens),
            "seconds": round(seconds, 3),
            "engine": "vllm",
            **decision,
        }
        if args.samples_out is not None:
            texts, complete = [], []
            for s in (sample, *others):
                t, lp = stop_loop(args.prefix + s.text)
                texts.append(t)
                complete.append(not s.cut and not lp)
            line = {
                "id": rows[i]["id"],
                "outputs": texts,
                "complete": complete,
                "temperature": args.temperature,
                "min_p": args.min_p,
                **decision,
            }
            with args.samples_out.open("a", encoding="utf-8") as out:
                out.write(json.dumps(line, ensure_ascii=False) + "\n")
        with args.out.open("a", encoding="utf-8") as out:  # After the samples: an id in --out is complete
            out.write(json.dumps(item, ensure_ascii=False) + "\n")

    start = time.perf_counter()
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            if args.calibrate_on is not None and todo:
                train = load_calibration_rows(args.calibrate_on)
                train_prompts = [
                    tok(render_prompt(processor, r["messages"]), add_special_tokens=False)["input_ids"]
                    for r in train
                ]
                train_p = list(
                    pool.map(lambda q: server.first_token_probability(name, q, "no"), train_prompts)
                )
                decision = calibrate_from_probs(train_p, train, args.calibrate_on, engine="vllm")
                threshold = float(decision["threshold"])
                log.info(
                    "fitted threshold %.4f; decision threshold %.4f (%.3f right on %d training blocks)",
                    decision["fitted_threshold"],
                    threshold,
                    decision["accuracy"],
                    decision["blocks"],
                )
                for i, value in zip(
                    todo,
                    pool.map(lambda i: server.first_token_probability(name, prompts[i], "no"), todo),
                    strict=True,
                ):
                    p_no[i] = value
            futures = {pool.submit(greedy, i): i for i in todo}
            for future in as_completed(futures):
                write(futures[future], *future.result())
    finally:
        if not args.no_adapter:
            server.unload_adapter(name)
    with args.out.open(encoding="utf-8") as fh:
        lines = [json.loads(line) for line in fh if line.strip()]
    empty = sum(x["output"].strip() == NO_RECORDS for x in lines)
    log.info(
        "%s: %d blocks (%d new) in %.0f s; %d NO_RECORDS, %d not complete",
        args.out,
        len(lines),
        len(todo),
        time.perf_counter() - start,
        empty,
        sum(not x["complete"] for x in lines),
    )
    if args.samples_out is not None:
        log.info(
            "%s: %d outputs with temperature %s for each block with records",
            args.samples_out,
            args.samples,
            args.temperature,
        )


if __name__ == "__main__":
    main()
