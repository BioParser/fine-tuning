"""Phase 3 / 4A data builders: DeepSeek-style RFT trajectories & error-taxonomy SimPO pairs (stdlib only).

1. Rejection-Sampled Fine-Tuning (RFT, build_rft_dataset):
   Given a fold's train.jsonl and sampled model completions on those training blocks
   (e.g. from scripts/vllm_predict.py --samples 16 --samples-out ...), verifies every sample
   with verifier_reward.score_block_full. Keeps high-reward, zero-hallucination trajectories
   (total >= min_reward, grounding_pen == 0, taxon_pen == 0, complete=True) that teach the model
   valid on-policy extraction paths, optionally mixed with the clean gold SFT rows for fresh
   LoRA re-initialization (DeepSeek-R1 / STaR recipe).

2. Error-Taxonomy Balanced SimPO / LN-DPO Pair Mining (build_taxonomy_pairs):
   Mines (chosen, rejected) pairs from BOTH:
   - out-of-fold predictions of other CV folds (dpo.held_out_outputs), AND
   - on-policy sampled rollouts (samples_*.jsonl) on training blocks.
   Uses verifier_reward.score_block_full so context errors, species mixups, truncations,
   invented numbers, and empty-block false positives are explicitly rejected rather than ignored.
   Optionally caps pairs per error tag so one failure mode does not dominate preference updates.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .dpo import held_out_outputs
from .verifier_reward import BlockReward, score_block_full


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

        scored: list[tuple[float, str, str, BlockReward]] = []
        for src, text, comp in cands:
            norm_text = text.strip()
            if not comp or not norm_text or norm_text in seen_texts:
                continue
            rew = score_block_full(text, target, block, complete=comp)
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


def build_taxonomy_pairs(
    rows: Iterable[Mapping[str, Any]],
    candidates_by_id: Mapping[str, Sequence[tuple[str, str, bool]]],
    *,
    margin: float = 0.06,
    max_per_block: int = 3,
    min_chosen_reward: float = 0.85,
    prefer_gold_chosen: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build length-normalized SimPO / DPO preference pairs with full-record verifier & error tags.

    Unlike legacy dpo.build_pairs:
      - Scores ALL columns (cell_f1 + record_lenient_f1 + numbers_f1 + value_lenient_f1)
      - Rejects truncated / looping / ungrounded / species-mixup / context-error trajectories
      - Deduplicates identical candidate strings and prioritizes diverse error tags per block
        (e.g., picking one species_mixup + one recall_drop rather than 3 identical recall drops).
    """
    pairs: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()

    for row in rows:
        if row.get("augment"):
            continue
        bid = str(row["id"])
        cands = candidates_by_id.get(bid, ())
        counts["blocks"] += 1
        if not cands:
            counts["blocks_without_candidates"] += 1
            continue
        messages = row["messages"]
        target = messages[-1]["content"]
        block = _user_message(messages)
        gold_rew = score_block_full(target, target, block, complete=True)

        # Deduplicate by text, keeping lowest-scoring complete status if duplicated
        unique: dict[str, tuple[str, bool, BlockReward]] = {}
        for src, text, comp in cands:
            norm = text.strip()
            if not norm or norm == target.strip():
                continue
            rew = score_block_full(text, target, block, complete=comp)
            prev = unique.get(norm)
            if prev is None or rew.total < prev[2].total:
                unique[norm] = (src, comp, rew)

        chosen_text = target
        chosen_rew = gold_rew.total
        if not prefer_gold_chosen:
            best_cand = max(
                ((t, r.total) for t, (_, c, r) in unique.items() if c and r.total >= min_chosen_reward),
                key=lambda x: x[1],
                default=None,
            )
            if best_cand is not None:
                chosen_text, chosen_rew = best_cand

        # Sort rejected candidates by (worst reward first), then pick diverse error tags
        rejected_pool = [
            (text, src, comp, rew)
            for text, (src, comp, rew) in unique.items()
            if text != chosen_text.strip() and rew.total <= chosen_rew - margin
        ]
        rejected_pool.sort(key=lambda x: (x[3].total, x[0]))
        if not rejected_pool:
            counts["blocks_all_good"] += 1
            continue

        selected: list[tuple[str, str, bool, BlockReward]] = []
        used_primary_tags: set[str] = set()
        # Pass 1: maximize error-tag diversity within the block
        for item in rejected_pool:
            if len(selected) >= max_per_block:
                break
            primary = item[3].error_tags[0] if item[3].error_tags else "other"
            if primary not in used_primary_tags:
                selected.append(item)
                used_primary_tags.add(primary)
        # Pass 2: fill remaining slots with lowest-reward rejected outputs
        selected_texts = {x[0] for x in selected}
        for item in rejected_pool:
            if len(selected) >= max_per_block:
                break
            if item[0] not in selected_texts:
                selected.append(item)
                selected_texts.add(item[0])

        for text, src, comp, rew in selected:
            pairs.append(
                {
                    "id": bid,
                    "messages": [dict(m) for m in messages[:-1]],
                    "chosen": chosen_text,
                    "rejected": text,
                    "run": src,
                    "rejected_complete": comp,
                    "reward_chosen": round(chosen_rew, 4),
                    "reward_rejected": round(rew.total, 4),
                    "error_tags": list(rew.error_tags),
                }
            )
            counts["pairs"] += 1
            for t in rew.error_tags or ("other",):
                tag_counts[t] += 1

    return pairs, {**dict(counts), "error_tags": dict(tag_counts)}


def rft_main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="bioparser-rft-build", description="Build verified RFT dataset from samples.")
    ap.add_argument("--dataset-dir", type=Path, required=True, help="fold dataset dir containing train.jsonl")
    ap.add_argument("--samples", type=Path, nargs="+", required=True, help="samples_*.jsonl files on train blocks")
    ap.add_argument("--out-dir", type=Path, required=True, help="output dataset dir (writes train.jsonl & test.jsonl)")
    ap.add_argument("--min-reward", type=float, default=0.90)
    ap.add_argument("--max-per-block", type=int, default=2)
    ap.add_argument("--no-gold", action="store_true", help="keep only verified RFT trajectories (omit gold)")
    args = ap.parse_args(argv)

    with (args.dataset_dir / "train.jsonl").open(encoding="utf-8") as fh:
        train_rows = [json.loads(line) for line in fh if line.strip()]
    test_path = args.dataset_dir / "test.jsonl"
    test_ids: set[str] = set()
    if test_path.is_file():
        with test_path.open(encoding="utf-8") as fh:
            test_ids = {json.loads(line)["id"] for line in fh if line.strip()}
    if test_ids & {r["id"] for r in train_rows}:
        raise SystemExit("train/test leakage detected")

    samples_by_id = read_sample_files(args.samples)
    out_rows, counts = build_rft_examples(
        train_rows,
        samples_by_id,
        min_reward=args.min_reward,
        max_per_block=args.max_per_block,
        include_gold=not args.no_gold,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "train.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows)
    if test_path.is_file():
        (args.out_dir / "test.jsonl").write_text(test_path.read_text(encoding="utf-8"), encoding="utf-8")
    (args.out_dir / "rft_report.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(f"{args.out_dir}: {counts}")


def simpo_pairs_main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="bioparser-simpo-pairs",
        description="Build error-taxonomy balanced SimPO/LN-DPO pairs from OOF runs and/or sampled rollouts.",
    )
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--negatives", nargs="*", default=[], help="CV5 run names under --runs-dir")
    ap.add_argument("--runs-dir", type=Path, default=Path("outputs/cv5"))
    ap.add_argument("--samples", type=Path, nargs="*", default=[], help="optional samples_*.jsonl files on train blocks")
    ap.add_argument("--margin", type=float, default=0.06)
    ap.add_argument("--max-per-block", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    with (args.dataset_dir / "train.jsonl").open(encoding="utf-8") as fh:
        train_rows = [json.loads(line) for line in fh if line.strip()]
    test_path = args.dataset_dir / "test.jsonl"
    if test_path.is_file():
        with test_path.open(encoding="utf-8") as fh:
            test_ids = {json.loads(line)["id"] for line in fh if line.strip()}
        if test_ids & {r["id"] for r in train_rows}:
            raise SystemExit("train/test leakage detected")

    candidates: dict[str, list[tuple[str, str, bool]]] = {}
    if args.negatives:
        for bid, items in held_out_outputs(args.negatives, args.runs_dir).items():
            for run, text in items:
                candidates.setdefault(bid, []).append((run, text, True))
    if args.samples:
        for bid, sample_items in read_sample_files(args.samples).items():
            candidates.setdefault(bid, []).extend(sample_items)

    pairs, report = build_taxonomy_pairs(
        train_rows, candidates, margin=args.margin, max_per_block=args.max_per_block
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs)
    mean_rej = sum(p["reward_rejected"] for p in pairs) / len(pairs) if pairs else 0.0
    print(f"{args.out}: {report}; mean_rejected_reward={mean_rej:.3f}")
