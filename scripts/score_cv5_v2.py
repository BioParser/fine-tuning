"""Build production-form article predictions from CV5 vllm_predict outputs (1x1 greedy & 1+K vN)
in the exact JSONL schema expected by scripts/compare_groups.py.

Usage:
    uv run --offline python scripts/score_cv5_v2.py \
        --prefix b4v3w_s3407_swa --folds 0 1 3 4 --min-votes 4 \
        --out outputs/cv5/pred_b4v3w_swa_f0134.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bioparser_ft.document import load_document
from bioparser_ft.ensemble import article_items
from bioparser_ft.evidence import load_article_paths
from bioparser_ft.io_utils import write_atomic
from bioparser_ft.postprocess import block_outputs_to_ets_records

log = logging.getLogger(__name__)


def build_predictions(
    prefix: str,
    folds: Sequence[int],
    *,
    runs_dir: Path = Path("outputs/cv5"),
    data_dir: Path = Path("data/cv5"),
    data_prefix: str = "base",
    links: Path = Path("outputs/evidence/links.jsonl"),
    min_votes: int = 4,
    decision_threshold: float | None = None,
    pool: bool = True,
    table_taxa: bool = True,
    context: bool = True,
    include_greedy: bool = True,
    include_vote: bool = True,
    tag: str | None = None,
) -> list[dict[str, Any]]:
    paths = load_article_paths(links)
    base_tag = tag or prefix
    rows_out: list[dict[str, Any]] = []

    for k in folds:
        test_path = data_dir / f"{data_prefix}_f{k}" / "test.jsonl"
        block_to_art: dict[str, str] = {}
        block_order: dict[str, tuple[int, str]] = {}
        with test_path.open(encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if line.strip():
                    item = json.loads(line)
                    bid = str(item["id"])
                    block_to_art[bid] = str(item["article_id"])
                    part = int(item.get("part", idx + 1))
                    block_order[bid] = (part, bid)

        fold_dir = runs_dir / f"{prefix}_f{k}"
        samples_path = fold_dir / "samples_test.jsonl"
        preds_path = fold_dir / "preds_test.jsonl"

        p_no_by_block: dict[str, float] = {}
        if preds_path.is_file():
            with preds_path.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if "p_no" in row and row["p_no"] is not None:
                        p_no_by_block[str(row["id"])] = float(row["p_no"])

        by_art_samples: dict[str, list[tuple[tuple[int, str], list[tuple[str, bool]]]]] = {}
        by_art_greedy: dict[str, list[tuple[tuple[int, str], tuple[str, bool]]]] = {}

        if include_vote and samples_path.is_file():
            with samples_path.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    bid = str(row["id"])
                    aid = block_to_art[bid]
                    order_key = block_order.get(bid, (0, bid))
                    if decision_threshold is not None and p_no_by_block.get(bid, 0.0) > decision_threshold:
                        by_art_samples.setdefault(aid, []).append((order_key, [("no records", True)]))
                        continue
                    outs = [str(t) for t in row["outputs"]]
                    comps = [bool(c) for c in row.get("complete", [True] * len(outs))]
                    by_art_samples.setdefault(aid, []).append(
                        (order_key, list(zip(outs, comps, strict=True)))
                    )

        if include_greedy and preds_path.is_file():
            with preds_path.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    bid = str(row["id"])
                    aid = block_to_art[bid]
                    order_key = block_order.get(bid, (0, bid))
                    if decision_threshold is not None and p_no_by_block.get(bid, 0.0) > decision_threshold:
                        by_art_greedy.setdefault(aid, []).append((order_key, ("no records", True)))
                        continue
                    by_art_greedy.setdefault(aid, []).append(
                        (order_key, (str(row["output"]), bool(row.get("complete", True))))
                    )

        articles = sorted(set(by_art_samples) | set(by_art_greedy))
        for aid in articles:
            doc = load_document(paths[aid], key=aid)
            if include_greedy and aid in by_art_greedy:
                ordered_g = [pair for _, pair in sorted(by_art_greedy[aid], key=lambda x: x[0])]
                recs = [
                    dict(r)
                    for r in block_outputs_to_ets_records(
                        [t for t, _ in ordered_g], [c for _, c in ordered_g]
                    ).records
                ]
                items = article_items(
                    doc,
                    [recs],
                    min_votes=1,
                    pool=pool,
                    table_taxa=table_taxa,
                    context=context,
                    context_vote=False,
                )
                rows_out.append(
                    {
                        "run": f"{base_tag}_1x1",
                        "fold": k,
                        "article": aid,
                        "records": [it["record"] for it in items],
                    }
                )
            if include_vote and aid in by_art_samples:
                blocks = [b for _, b in sorted(by_art_samples[aid], key=lambda x: x[0])]
                n_s = max(len(b) for b in blocks)
                member_recs = []
                for si in range(n_s):
                    s_texts = [b[si][0] if si < len(b) else b[0][0] for b in blocks]
                    s_comps = [b[si][1] if si < len(b) else b[0][1] for b in blocks]
                    member_recs.append(
                        [dict(r) for r in block_outputs_to_ets_records(s_texts, s_comps).records]
                    )
                items = article_items(
                    doc,
                    member_recs,
                    min_votes=min(min_votes, len(member_recs)),
                    pool=pool,
                    table_taxa=table_taxa,
                    context=context,
                    context_vote=True,
                )
                rows_out.append(
                    {
                        "run": f"{base_tag}_v{min_votes}",
                        "fold": k,
                        "article": aid,
                        "records": [it["record"] for it in items],
                    }
                )
    return rows_out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Convert CV5 vllm_predict outputs to compare_groups JSONL.")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--runs-dir", type=Path, default=Path("outputs/cv5"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/cv5"))
    ap.add_argument("--data", default="base")
    ap.add_argument("--links", type=Path, default=Path("outputs/evidence/links.jsonl"))
    ap.add_argument("--min-votes", type=int, default=4)
    ap.add_argument("--decision-threshold", type=float, default=None)
    ap.add_argument("--no-pool", action="store_true")
    ap.add_argument("--no-table-taxa", action="store_true")
    ap.add_argument("--no-context", action="store_true")
    ap.add_argument("--no-greedy", action="store_true")
    ap.add_argument("--no-vote", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rows = build_predictions(
        args.prefix,
        args.folds,
        runs_dir=args.runs_dir,
        data_dir=args.data_dir,
        data_prefix=args.data,
        links=args.links,
        min_votes=args.min_votes,
        decision_threshold=args.decision_threshold,
        pool=not args.no_pool,
        table_taxa=not args.no_table_taxa,
        context=not args.no_context,
        include_greedy=not args.no_greedy,
        include_vote=not args.no_vote,
        tag=args.tag,
    )
    write_atomic(args.out, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    log.info("wrote %s: %d rows", args.out, len(rows))


if __name__ == "__main__":
    main()
