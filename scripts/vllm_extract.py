"""The block outputs of one adapter for parsed articles through a vLLM server, with the calibrated
decision and the vote of samples, written into the cache of bioparser-extract. bioparser-extract
--cache-dir DIR --cache-only then makes the ETS JSON from them (the vote of the adapters, the
evidence, the names of the article).

    scripts/vllm_server.sh 1 8001
    uv run python scripts/vllm_extract.py --adapter outputs/final/v2/b4_s3407/lora_adapter \\
        --articles fine_tuning_data/parsed/001.zip ... --cache-dir outputs/final/v4/cache --samples 8 --min-votes 4

The blocks and prompts are those of bioparser-extract (schema.article_blocks and schema.block_messages,
with the settings of the training of the adapter). The decision threshold is the "decision" of the
adapter (bioparser-calibrate); an adapter without it is calibrated through the server on its training
blocks (decision.calibrated_threshold; "engine": "vllm" in its bioparser_ft.json). A block with
P("no") above the threshold is NO_RECORDS; for the other blocks the output starts with the token "ref"
(decision.records_start_tokens), and with
--samples N the output is the vote of the greedy output and N samples (selection.select_text: the
values that --min-votes of the N + 1 outputs give). Use a cache folder for the outputs of one method
only: the cache key has the settings of the generation, not the method.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from bioparser_ft.chat import render_prompt, text_tokenizer
from bioparser_ft.decision import RECORDS_START, calibrated_threshold, records_start_tokens
from bioparser_ft.infer import (
    _write_atomic,
    article_markdown,
    extract_cache_key,
    extract_cache_path,
    prompt_settings,
    read_training_metadata,
    stop_loop,
)
from bioparser_ft.schema import NO_RECORDS, PROMPT_VERSION, article_blocks, block_messages
from bioparser_ft.selection import select_text
from bioparser_ft.vllm_client import VllmServer


def calibrate(
    server: VllmServer, name: str, adapter: Path, meta: dict[str, Any], tok: Any, processor: Any
) -> float:
    """Fit the decision threshold on the training blocks of the adapter through the server, and write it
    into the bioparser_ft.json of the adapter."""
    dataset_dir = Path(meta["config"]["dataset_dir"])
    with (dataset_dir / "train.jsonl").open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    rows = [r for r in rows if not r.get("augment") and r.get("task", "records") == "records"]
    prompts = [
        tok(render_prompt(processor, r["messages"]), add_special_tokens=False)["input_ids"] for r in rows
    ]
    with ThreadPoolExecutor(8) as pool:
        p_no = list(pool.map(lambda q: server.first_token_probability(name, q, "no"), prompts))
    empty = [r["messages"][-1]["content"].strip() == NO_RECORDS for r in rows]
    threshold, fitted, accuracy = calibrated_threshold(p_no, empty)
    meta["decision"] = {
        "threshold": threshold,
        "fitted_threshold": fitted,
        "accuracy": round(accuracy, 4),
        "accuracy_at_0.5": round(
            sum((p > 0.5) == e for p, e in zip(p_no, empty, strict=True)) / len(rows), 4
        ),
        "blocks": len(rows),
        "empty_blocks": sum(empty),
        "dataset_dir": str(dataset_dir),
        "engine": "vllm",
        "method": "platt",
        "probe": {"p_no": [round(p, 6) for p in p_no], "empty": empty},
    }
    _write_atomic(adapter / "bioparser_ft.json", json.dumps(meta, indent=2, ensure_ascii=False))
    print(
        f"{adapter}: threshold {threshold:.4f} (fitted {fitted:.4f}; {accuracy:.3f} right on {len(rows)} blocks)"
    )
    return threshold


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", default="http://127.0.0.1:8001")
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--name", help="the adapter/model name on the server (default: the run folder)")
    ap.add_argument(
        "--no-adapter",
        action="store_true",
        help="use the standalone merged_16bit model served directly by vLLM (no runtime LoRA load)",
    )
    ap.add_argument("--articles", type=Path, nargs="+", required=True, help="parsed articles: MinerU zips")
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=8, help="0: the greedy output only")
    ap.add_argument(
        "--no-greedy",
        action="store_true",
        help="skip the single-stream greedy pass and vote strictly over the batched --samples passes (1-token p_no gate still runs)",
    )
    ap.add_argument("--min-votes", type=int, default=4, help="minimum votes across kept passes")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--min-p", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help="sampling seed (default: deterministic per-adapter hash so ensemble members decorrelate)",
    )
    ap.add_argument(
        "--decision-threshold",
        default="auto",
        help="auto: adapter bioparser_ft.json threshold (or Platt-calibrate); or a float P(no) threshold (e.g. 0.50)",
    )
    ap.add_argument("--max-new-tokens", type=int, default=20000)
    ap.add_argument("--max-seq-length", type=int, default=32768)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.no_greedy and args.samples < 1:
        ap.error("--no-greedy requires --samples >= 1")
    max_members = args.samples if args.no_greedy else args.samples + 1
    if args.samples and not 1 <= args.min_votes <= max_members:
        ap.error(f"--min-votes must be 1 to {max_members}")
    meta = read_training_metadata(args.adapter)
    if meta is None or meta.get("prompt_version") != PROMPT_VERSION:
        raise SystemExit(f"{args.adapter}: not a block-model adapter of {PROMPT_VERSION}")
    settings = prompt_settings(args.adapter)
    if settings["two_step"]:
        raise SystemExit(f"{args.adapter}: two steps are not supported")

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(args.adapter))
    tok = text_tokenizer(processor)
    server = VllmServer(args.server)
    server.wait()
    name = args.name or (server.base_model() if args.no_adapter else args.adapter.resolve().parent.name)
    if not args.no_adapter:
        server.load_adapter(name, args.adapter)
    ref = records_start_tokens(tok)
    try:
        if args.decision_threshold == "auto":
            decision = meta.get("decision")
            threshold = (
                float(decision["threshold"])
                if decision
                else calibrate(server, name, args.adapter, meta, tok, processor)
            )
        else:
            threshold = float(args.decision_threshold)
            print(f"{args.adapter}: using explicit decision threshold {threshold:.4f}", flush=True)
        base_key = extract_cache_key(
            args.adapter, threshold, max_new_tokens=args.max_new_tokens, max_seq_length=args.max_seq_length
        )
        seed_basis = f"{args.adapter.resolve().parent.name}:{base_key.get('weights_sha256', str(args.adapter.resolve()))}"
        sample_seed = (
            args.seed
            if args.seed is not None
            else 1 + int(hashlib.sha256(seed_basis.encode()).hexdigest()[:7], 16)
        )
        decoding_extra = (
            {
                "samples": args.samples,
                "no_greedy": args.no_greedy,
                "sample_min_votes": args.min_votes,
                "temperature": args.temperature,
                "min_p": args.min_p,
                "top_p": args.top_p,
                "seed": sample_seed,
            }
            if args.samples > 0
            else None
        )
        key = (
            extract_cache_key(
                args.adapter,
                threshold,
                max_new_tokens=args.max_new_tokens,
                max_seq_length=args.max_seq_length,
                extra=decoding_extra,
            )
            if decoding_extra is not None
            else base_key
        )

        def block_output(messages: list[dict[str, str]]) -> list[Any]:
            """[text, complete, raw_texts, raw_completes] of one block for bioparser-extract."""
            prompt = tok(render_prompt(processor, messages), add_special_tokens=False)["input_ids"]
            if server.first_token_probability(name, prompt, "no") > threshold:
                return [NO_RECORDS, True, [NO_RECORDS], [True]]
            prompt = prompt + ref
            budget = min(args.max_new_tokens, args.max_seq_length - len(prompt))
            if budget <= 0:
                return ["", False, [""], [False]]
            outputs = []
            if not args.no_greedy:
                outputs += server.sample(name, prompt, 1, temperature=0.0, max_tokens=budget, seed=0)
            if args.samples:
                outputs += server.sample(
                    name,
                    prompt,
                    args.samples,
                    temperature=args.temperature,
                    max_tokens=budget,
                    seed=sample_seed,
                    min_p=args.min_p,
                    top_p=args.top_p,
                )
            texts, complete = [], []
            for s in outputs:
                text, looped = stop_loop(RECORDS_START + s.text)
                texts.append(text)
                complete.append(not s.cut and not looped)
            if len(texts) == 1:
                return [texts[0], complete[0], texts, complete]
            return [select_text(texts, complete, "vote", args.min_votes), True, texts, complete]

        # All the blocks of all the articles go to one pool (most articles have one or two blocks); the
        # cache of an article is written when its last block is done
        jobs: list[tuple[Path, Path, list[Any]]] = []
        for path in args.articles:
            markdown = article_markdown(path)
            cache = extract_cache_path(args.cache_dir, args.adapter, path, markdown, key)
            if cache.is_file():
                print(f"{path.name}: in the cache", flush=True)
                continue
            blocks = [
                block_messages(**where, prompt=settings["prompt"], output_format=settings["output_format"])
                for where in article_blocks(
                    markdown,
                    block_chars=settings["block_chars"],
                    glossary=settings["glossary"],
                    table_form=settings.get("table_form", "html"),
                    doc_header=bool(settings.get("doc_header", False)),
                )
            ]
            if not blocks:
                _write_atomic(cache, "[]")
                print(f"{path.name}: 0 blocks (cached empty)", flush=True)
                continue
            jobs.append((path, cache, blocks))
        start = time.perf_counter()
        results: list[list[Any]] = [[None] * len(blocks) for _, _, blocks in jobs]
        left = [len(blocks) for _, _, blocks in jobs]
        with ThreadPoolExecutor(args.workers) as pool:
            futures = {
                pool.submit(block_output, messages): (j, b)
                for j, (_, _, blocks) in enumerate(jobs)
                for b, messages in enumerate(blocks)
            }
            for future in as_completed(futures):
                j, b = futures[future]
                results[j][b] = future.result()
                left[j] -= 1
                if left[j]:
                    continue
                path, cache, blocks = jobs[j]
                _write_atomic(cache, json.dumps(results[j], ensure_ascii=False))
                empty = sum(o[0].strip() == NO_RECORDS for o in results[j])
                print(
                    f"{path.name}: {len(blocks)} blocks ({empty} NO_RECORDS); "
                    f"{time.perf_counter() - start:.0f} s from the start",
                    flush=True,
                )
    finally:
        if not args.no_adapter:
            server.unload_adapter(name)


if __name__ == "__main__":
    main()
