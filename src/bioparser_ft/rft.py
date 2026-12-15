"""Rejection-Sampled Fine-Tuning (RFT) data builder (stdlib only).

Given a fold's train.jsonl and sampled model completions on those training blocks
(e.g. from scripts/vllm_predict.py --samples 16 --samples-out ...), verifies every sample
with verifier_reward.score_block_full. Keeps complete, zero-hallucination, high-reward
trajectories (total >= min_reward, grounding_pen == 0, taxon_pen == 0, format_pen == 0,
dup_pen == 0) mixed with clean training rows for fresh LoRA training.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .coverage import numbers_in
from .rowformat import parse_model_text
from .verifier_reward import WORD_RE, BlockReward, score_block_full

log = logging.getLogger(__name__)


def _user_message(messages: Sequence[Mapping[str, str]]) -> str:
    return next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")


def read_sample_files(paths: Sequence[Path]) -> dict[str, list[tuple[str, str, bool]]]:
    """Read one or more vllm_predict.py --samples-out JSONL files into {block_id: [(source, text, complete)]}."""
    out: dict[str, list[tuple[str, str, bool]]] = {}
    for path in paths:
        if not path.is_file():
            continue
        source = path.parent.name or path.stem
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                item = json.loads(line)
                bid = str(item["id"])
                texts = item.get("outputs", [])
                completes = item.get("complete", [True] * len(texts))
                for idx, (text, comp) in enumerate(zip(texts, completes, strict=True)):
                    if text and text.strip():
                        out.setdefault(bid, []).append((f"{source}#{idx}", str(text), bool(comp)))
    return out


def build_rft_examples(
    train_rows: Sequence[Mapping[str, Any]],
    samples_by_id: Mapping[str, Sequence[tuple[str, str, bool]]],
    *,
    min_reward: float = 0.90,
    max_per_block: int = 2,
    include_gold: bool = True,
    require_distinct_from_gold: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build an RFT train.jsonl combining gold rows with verified high-reward model rollouts."""
    out: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    if include_gold:
        for row in train_rows:
            out.append(dict(row))
            counts["gold_rows"] += 1

    for row in train_rows:
        if row.get("augment"):
            continue
        bid = str(row["id"])
        cands = samples_by_id.get(bid, ())
        if not cands:
            continue
        counts["blocks_with_samples"] += 1
        messages = row["messages"]
        target = messages[-1]["content"]
        block = _user_message(messages)
        seen_texts: set[str] = {target.strip()} if require_distinct_from_gold else set()
        want_records = parse_model_text(target).records
        block_numbers = frozenset(numbers_in(block, min_value=0))
        block_words = frozenset(WORD_RE.findall(block.casefold()))

        scored: list[tuple[float, str, str, BlockReward]] = []
        for src, text, comp in cands:
            norm_text = text.strip()
            if not comp or not norm_text or norm_text in seen_texts:
                continue
            rew = score_block_full(
                text,
                target,
                block,
                complete=comp,
                want_records=want_records,
                block_numbers=block_numbers,
                block_words=block_words,
            )
            if rew.grounding_pen < 0.0 or rew.taxon_pen < 0.0 or rew.format_pen < 0.0 or rew.dup_pen < 0.0:
                counts["rejected_ungrounded_or_bad"] += 1
                continue
            if rew.total < min_reward:
                counts["rejected_low_reward"] += 1
                continue
            seen_texts.add(norm_text)
            scored.append((rew.total, src, text, rew))

        scored.sort(key=lambda x: x[0], reverse=True)
        for rank, (_, src, text, rew) in enumerate(scored[:max_per_block], start=1):
            rft_row = dict(row)
            rft_row["id"] = f"{bid}#rft{rank}"
            rft_row["rft"] = True
            rft_row["rft_source"] = src
            rft_row["rft_reward"] = round(rew.total, 4)
            rft_row["messages"] = [*[dict(m) for m in messages[:-1]], {"role": "assistant", "content": text}]
            out.append(rft_row)
            counts["rft_rows_added"] += 1

    counts["total_rows"] = len(out)
    return out, dict(counts)


def rft_main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="bioparser-rft-build", description="Build verified RFT dataset from samples."
    )
    ap.add_argument("--dataset-dir", type=Path, required=True, help="fold dataset dir containing train.jsonl")
    ap.add_argument(
        "--samples", type=Path, nargs="+", required=True, help="samples_*.jsonl files on train blocks"
    )
    ap.add_argument(
        "--out-dir", type=Path, required=True, help="output dataset dir (writes train.jsonl & test.jsonl)"
    )
    ap.add_argument("--min-reward", type=float, default=0.90)
    ap.add_argument("--max-per-block", type=int, default=2)
    ap.add_argument("--no-gold", action="store_true", help="keep only verified RFT trajectories (omit gold)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with (args.dataset_dir / "train.jsonl").open(encoding="utf-8") as fh:
        train_rows = [json.loads(line) for line in fh if line.strip()]
    test_path = args.dataset_dir / "test.jsonl"
    test_ids: set[str] = set()
    test_articles: set[str] = set()
    if test_path.is_file():
        with test_path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                item = json.loads(line)
                bid = str(item["id"])
                test_ids.add(bid)
                test_articles.add(str(item.get("article_id") or bid.split("#", 1)[0]))
    train_ids = {str(r["id"]) for r in train_rows}
    train_articles = {str(r.get("article_id") or str(r["id"]).split("#", 1)[0]) for r in train_rows}
    if (test_ids & train_ids) or (test_articles & train_articles):
        raise SystemExit("train/test leakage detected (overlapping block or article IDs)")

    samples_by_id = read_sample_files(args.samples)
    sample_ids = set(samples_by_id)
    sample_articles = {bid.split("#", 1)[0] for bid in sample_ids}
    if (test_ids & sample_ids) or (test_articles & sample_articles):
        raise SystemExit("RFT samples contain test split leakage")

    out_rows, counts = build_rft_examples(
        train_rows,
        samples_by_id,
        min_reward=args.min_reward,
        max_per_block=args.max_per_block,
        include_gold=not args.no_gold,
    )
    from .io_utils import write_atomic

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(
        args.out_dir / "train.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows),
    )
    val_path = args.dataset_dir / "val.jsonl"
    if val_path.is_file():
        write_atomic(args.out_dir / "val.jsonl", val_path.read_text(encoding="utf-8"))
    if test_path.is_file():
        write_atomic(args.out_dir / "test.jsonl", test_path.read_text(encoding="utf-8"))
    write_atomic(args.out_dir / "rft_report.json", json.dumps(counts, indent=2))
    log.info("%s: %s", args.out_dir, counts)
