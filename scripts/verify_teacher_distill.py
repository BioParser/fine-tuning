"""Verify teacher-distilled ets-v6 block annotations against PDF evidence and non-gold/CV5-disjoint rules.

Usage:
    uv run --offline python scripts/verify_teacher_distill.py \
        --block-meta outputs/distill_teacher/blocks_meta.json \
        --block-id 045#1 \
        --tsv outputs/distill_teacher/annotations/045#1.txt \
        --out-jsonl outputs/distill_teacher/verified_rows.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bioparser_ft.blocks import prune_cells
from bioparser_ft.document import load_document
from bioparser_ft.ets_targets import purify_article_records
from bioparser_ft.evidence import index_document, link_records
from bioparser_ft.maprun import GOLD_ARTICLES
from bioparser_ft.rowformat import parse_model_text, to_model_text
from bioparser_ft.schema import NO_RECORDS, PROMPT_VERSION, block_messages
from bioparser_ft.verifier_reward import invented_numbers


def verify_and_format(
    meta: dict[str, Any],
    raw_text: str,
    *,
    cv5_test_articles: set[str],
    min_evidence_rate: float = 0.85,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministically verify a teacher annotation for one non-gold block and return (row, report)."""
    aid = str(meta["article_id"])
    bid = str(meta["id"])
    if aid in GOLD_ARTICLES:
        raise ValueError(f"BLOCKED: article {aid} is in GOLD_ARTICLES")
    if aid in cv5_test_articles and not meta.get("allow_in_cv5_train_only"):
        raise ValueError(f"BLOCKED: article {aid} is in CV5 test articles (not disjoint)")

    text = raw_text.strip()
    block_text = str(meta["block"])
    head = str(meta.get("head", ""))
    zp = Path(meta["zip"])

    if text.casefold() == NO_RECORDS:
        target = NO_RECORDS
        report = {
            "id": bid,
            "article_id": aid,
            "n_raw": 0,
            "n_verified": 0,
            "invented_numbers": 0,
            "evidence_rate": 1.0,
            "status": "ok_no_records",
        }
    else:
        parsed = parse_model_text(text, complete=True, dedupe=True)
        if parsed.malformed_rows > 0:
            raise ValueError(
                f"{bid}: {parsed.malformed_rows} malformed/unknown key fields: {parsed.warnings[:3]}"
            )
        if not parsed.records:
            raise ValueError(f"{bid}: parsed 0 records from non-empty output (use '{NO_RECORDS}' if empty)")
        invented, generated = invented_numbers(parsed.records, f"{block_text}\n{head}")
        if invented > 0:
            raise ValueError(f"{bid}: {invented}/{generated} hallucinated numbers not found in block text!")

        doc = load_document(zp, key=aid)
        doc_idx = index_document(doc)
        evs = link_records(parsed.records, doc_idx)
        linked = sum(1 for ev in evs if ev.kind != "none")
        ev_rate = linked / len(parsed.records)
        if ev_rate < min_evidence_rate:
            unlinked = [
                (
                    r.get("verbatimScientificName", ""),
                    r.get("verbatimTraitName", ""),
                    r.get("verbatimTraitValue", ""),
                )
                for r, ev in zip(parsed.records, evs, strict=True)
                if ev.kind == "none"
            ][:5]
            raise ValueError(
                f"{bid}: evidence link rate {ev_rate:.3f} ({linked}/{len(parsed.records)}) < {min_evidence_rate}; "
                f"unlinked sample: {unlinked}"
            )

        # Purify strictly against PDF-local evidence (zero client-added columns!) and prune to block
        purified, _, pstats = purify_article_records(
            doc, parsed.records, align_traits=False, align_names=False, keep_unlinked_rows=False
        )
        kept: list[dict[str, str]] = []
        for rec in purified:
            pruned, _ = prune_cells(rec, block_text, head)
            if any(
                pruned.get(c) for c in ("verbatimTraitValue", "measurementValue_min", "measurementValue_max")
            ):
                kept.append(pruned)
        if not kept:
            raise ValueError(f"{bid}: 0 records remained after PDF purification and block pruning")

        target = to_model_text(kept, "keyed")
        report = {
            "id": bid,
            "article_id": aid,
            "n_raw": len(parsed.records),
            "n_verified": len(kept),
            "invented_numbers": 0,
            "evidence_rate": round(ev_rate, 4),
            "cells_purified": dict(pstats.cells_removed),
            "status": "ok_records",
        }

    row: dict[str, Any] = {
        "id": f"{bid}#distill",
        "task": "records",
        "two_step": False,
        "article_id": aid,
        "part": int(meta["part"]),
        "parts": int(meta["parts"]),
        "split": "train",
        "prompt_version": PROMPT_VERSION,
        "prompt": "full",
        "output_format": "keyed",
        "block_chars": 36000,
        "glossary": False,
        "doc_header": bool(meta.get("doc_header", True)),
        "distill": "teacher_verified",
        "n_rows": report["n_verified"],
        "messages": block_messages(
            block_text,
            target=target,
            part=int(meta["part"]),
            parts=int(meta["parts"]),
            head=head,
            glossary="",
            prompt="full",
            output_format="keyed",
        ),
    }
    return row, report


_SAFE_STEM_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _load_cv5_test_articles(folds_path: Path | None = None) -> set[str]:
    """Load CV5 test article IDs, failing closed if configs/cv_folds.json is missing or empty."""
    default_folds = Path(__file__).resolve().parents[1] / "configs" / "cv_folds.json"
    cfg_path = folds_path if folds_path is not None else default_folds
    if not cfg_path.is_file():
        raise SystemExit(f"BLOCKED: required CV5 folds file not found: {cfg_path}")
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    folds = data.get("folds")
    if not isinstance(folds, list) or not folds:
        raise SystemExit(f"BLOCKED: invalid or empty folds in {cfg_path}")
    cv5_test: set[str] = {str(aid) for fold in folds if isinstance(fold, list) for aid in fold}
    for k in range(5):
        p = Path(f"data/cv5/base_f{k}/test.jsonl")
        if p.is_file():
            with p.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        cv5_test.add(str(json.loads(line)["article_id"]))
    if not cv5_test:
        raise SystemExit(f"BLOCKED: CV5 test article set is empty ({cfg_path})")
    return cv5_test


def _safe_output_path(out_dir: Path, block_id: str) -> Path:
    safe_id = block_id.replace("#", "_p")
    if not safe_id or safe_id in (".", "..") or not _SAFE_STEM_RE.fullmatch(safe_id):
        raise ValueError(f"unsafe block-id for filename: {block_id!r}")
    root = out_dir.resolve()
    target = (root / f"{safe_id}.json").resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"output path escapes out-dir: {target}")
    return target


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Deterministically verify teacher-distilled block annotations.")
    ap.add_argument("--block-meta", type=Path, required=True)
    ap.add_argument("--block-id", required=True)
    ap.add_argument("--tsv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/distill_teacher/verified"))
    ap.add_argument("--cv-folds", type=Path, default=None, help="override path to configs/cv_folds.json")
    ap.add_argument("--min-evidence-rate", type=float, default=0.85)
    args = ap.parse_args(argv)

    all_meta: dict[str, dict[str, Any]] = json.loads(args.block_meta.read_text(encoding="utf-8"))
    if args.block_id not in all_meta:
        raise SystemExit(f"unknown block-id: {args.block_id}")

    cv5_test = _load_cv5_test_articles(args.cv_folds)

    raw = args.tsv.read_text(encoding="utf-8")
    row, report = verify_and_format(
        all_meta[args.block_id],
        raw,
        cv5_test_articles=cv5_test,
        min_evidence_rate=args.min_evidence_rate,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = _safe_output_path(args.out_dir, args.block_id)
    out_path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
