"""Leak-free 5-fold OOF benchmark for Phase 6A (Block Gate), 6B (Evidence GBDT Reranker), and 6C (Diagnostics).

Evaluates a single deployed 4B model's saved CV5 `samples_test.jsonl` (1 greedy + K samples per block)
with strict out-of-fold fitting (fold k's gate and reranker are trained ONLY on folds != k):

  1. Baseline fixed sample-vote (`min_votes=4` + extract-form pipeline)
  2. Phase 6A: OOF Block Gate (`gate.py`) vs Platt 1-feature `p_no` threshold
  3. Phase 6B: OOF Evidence-Grounded GBDT Fact Reranker (`reranker.py`) + extract-form pipeline
  4. Phase 6C: Zero-label block quality diagnostics (`verify_loop.py`) precision/recall on bad blocks

Usage:
    uv run --offline python scripts/oof_phase6.py --run sqb4aug_s3407 --out outputs/cv5/pred_phase6_sqb4aug.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from bioparser_ft.document import Document, load_document
from bioparser_ft.ensemble import _facts, article_items, drop_repeated_items, drop_taxon_keys, with_taxon_keys
from bioparser_ft.evaluate import aggregate, score_document
from bioparser_ft.evidence import index_document, linked_records
from bioparser_ft.gate import extract_block_features, fit_block_gate
from bioparser_ft.maprun import article_paths, client_records
from bioparser_ft.maptask import article_text, derive_fields
from bioparser_ft.reranker import CandidateFact, extract_article_candidates, fit_fact_reranker
from bioparser_ft.rowformat import parse_model_text
from bioparser_ft.schema import MODEL_COLUMNS, NO_RECORDS
from bioparser_ft.selection import vote_context
from bioparser_ft.taxonnames import article_taxon_names, correct_table_taxa
from bioparser_ft.traitnames import article_trait_names
from bioparser_ft.validate import add_warnings
from bioparser_ft.verify_loop import diagnose_block_output


def _load_gold_client() -> dict[str, list[dict[str, str]]]:
    """Load client reference rows per article (same ground truth as compare_groups.py / bioparser-map-score)."""
    return {art: [dict(r) for r in recs] for art, recs in client_records().items()}


def _extract_form_from_records(
    doc: Document,
    kept_records: list[dict[str, str]],
    *,
    pool: bool = True,
    table_taxa: bool = True,
    context: bool = True,
) -> list[dict[str, str]]:
    """Run the exact same post-vote extract-form pipeline as ensemble.article_items."""
    from bioparser_ft.contextfields import article_context_fields
    from bioparser_ft.ensemble import pool_specimen_items

    text = article_text(doc)
    items: list[dict[str, Any]] = [
        {"record": dict(r), "page": e.page, "table": e.table, "cells": e.cells, "text": e.quote}
        for r, e in linked_records(kept_records, index_document(doc))
    ]
    if table_taxa:
        correct_table_taxa(items, doc)
    article_trait_names(items, doc, text)
    taxon_hints = article_taxon_names(items, doc)
    derive_fields(items, text, hints=taxon_hints)
    if context:
        article_context_fields(items, doc)
    if pool:
        items = pool_specimen_items(items)
    items = drop_repeated_items(items)
    add_warnings(items, text)
    return [item["record"] for item in items]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="CV5 run prefix with <run>_f0..f4/samples_test.jsonl")
    ap.add_argument("--runs-dir", type=Path, default=Path("outputs/cv5"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/cv5"))
    ap.add_argument("--data", default="base", help="test split dataset prefix (default: base -> all 89 articles)")
    ap.add_argument("--links", type=Path, default=Path("outputs/evidence/links.jsonl"))
    ap.add_argument("--min-votes", type=int, default=4, help="baseline fixed vote threshold")
    ap.add_argument("--n-estimators", type=int, default=45)
    ap.add_argument("--max-depth", type=int, default=2)
    ap.add_argument("--l2-leaf", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=None, help="optional output predictions JSONL for compare_groups.py")
    args = ap.parse_args()

    t0 = time.perf_counter()
    paths = article_paths(args.links)
    gold_by_article = _load_gold_client()

    # 1. Load all 5 folds' test blocks, samples, and parsed Documents once
    fold_blocks: dict[int, list[dict[str, Any]]] = {}
    fold_samples: dict[int, dict[str, dict[str, Any]]] = {}
    docs: dict[str, Document] = {}
    for k in range(5):
        test_path = args.data_dir / f"{args.data}_f{k}" / "test.jsonl"
        samp_path = args.runs_dir / f"{args.run}_f{k}" / "samples_test.jsonl"
        if not samp_path.is_file():
            raise SystemExit(f"missing {samp_path}")
        fold_blocks[k] = [json.loads(ln) for ln in test_path.open(encoding="utf-8") if ln.strip()]
        fold_samples[k] = {
            item["id"]: item for item in (json.loads(ln) for ln in samp_path.open(encoding="utf-8") if ln.strip())
        }
        for row in fold_blocks[k]:
            art = row["article_id"]
            if art not in docs and art in paths:
                docs[art] = load_document(paths[art], key=art)

    # 2. Phase 6A: OOF Block Gate vs existing p_no threshold
    gate_feats_by_fold: dict[int, list[list[float]]] = defaultdict(list)
    gate_empty_by_fold: dict[int, list[bool]] = defaultdict(list)
    platt_correct = platt_fn = platt_fp = 0
    oof_gate_correct = oof_gate_fn = oof_gate_fp = 0
    diag_stats: Counter[str] = Counter()

    for k in range(5):
        for row in fold_blocks[k]:
            bid = row["id"]
            samp = fold_samples[k].get(bid)
            if samp is None or "p_no" not in samp:
                continue
            block_text = next((m["content"] for m in reversed(row["messages"]) if m["role"] == "user"), "")
            gold_empty = row["messages"][-1]["content"].strip() == NO_RECORDS
            p_no = float(samp["p_no"])
            thresh = float(samp.get("decision_threshold", 0.5))
            platt_skip = p_no > thresh
            platt_correct += int(platt_skip == gold_empty)
            platt_fn += int(platt_skip and not gold_empty)
            platt_fp += int(not platt_skip and gold_empty)
            gate_feats_by_fold[k].append(extract_block_features(block_text, p_no))
            gate_empty_by_fold[k].append(gold_empty)

            # Phase 6C diagnostic check on greedy output
            art = row["article_id"]
            g_text = samp["outputs"][0]
            g_comp = bool(samp["complete"][0])
            diag = diagnose_block_output(block_text, g_text, complete=g_comp, p_no=p_no, doc=docs.get(art))
            diag_stats["blocks"] += 1
            if diag.needs_pass2:
                diag_stats["flagged"] += 1
                for fl in diag.flags:
                    diag_stats[f"flag:{fl}"] += 1

    total_gate_blocks = sum(len(v) for v in gate_empty_by_fold.values())
    if total_gate_blocks:
        for k in range(5):
            tr_x = [x for j in range(5) if j != k for x in gate_feats_by_fold[j]]
            tr_y = [y for j in range(5) if j != k for y in gate_empty_by_fold[j]]
            gate = fit_block_gate(tr_x, tr_y, fn_cost=3.0, fp_cost=1.0)
            for x, y in zip(gate_feats_by_fold[k], gate_empty_by_fold[k], strict=True):
                skip = gate.predict_proba(x) > gate.threshold
                oof_gate_correct += int(skip == y)
                oof_gate_fn += int(skip and not y)
                oof_gate_fp += int(not skip and y)
        print(
            f"[Phase 6A Gate, {total_gate_blocks} blocks] "
            f"Platt: acc={platt_correct/total_gate_blocks:.4f} FN={platt_fn} FP={platt_fp} | "
            f"OOF Gate(fn_cost=3): acc={oof_gate_correct/total_gate_blocks:.4f} FN={oof_gate_fn} FP={oof_gate_fp}"
        )
    print(f"[Phase 6C Diagnostics] {dict(diag_stats)}")

    # 3. Extract per-article multi-sample candidate facts ONCE (per fold)
    # Build runs[k][article] = list of N_samples record lists across blocks of that article
    article_runs: dict[tuple[int, str], list[list[dict[str, str]]]] = {}
    article_cands: dict[tuple[int, str], list[CandidateFact]] = {}
    article_labels: dict[tuple[int, str], list[bool]] = {}

    for k in range(5):
        by_art: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in fold_blocks[k]:
            by_art[row["article_id"]].append(row)
        for art, rows in sorted(by_art.items()):
            doc = docs[art]
            # Pool block samples into article-level runs (run 0 = greedy, run 1..K = samples)
            width = max(len(fold_samples[k][r["id"]]["outputs"]) for r in rows if r["id"] in fold_samples[k])
            runs: list[list[dict[str, str]]] = [[] for _ in range(width)]
            p_nos: list[float] = []
            for row in rows:
                s = fold_samples[k].get(row["id"])
                if not s:
                    continue
                if "p_no" in s:
                    p_nos.append(float(s["p_no"]))
                texts = s["outputs"]
                comps = s["complete"]
                for m in range(width):
                    idx = 0 if len(texts) == 1 else m
                    recs = parse_model_text(texts[idx], complete=bool(comps[idx])).records
                    runs[m].extend({c: r[c] for c in MODEL_COLUMNS if r.get(c)} for r in recs)
            mean_p_no = sum(p_nos) / len(p_nos) if p_nos else 0.0
            article_runs[(k, art)] = runs
            cands = extract_article_candidates(doc, runs, mean_p_no=mean_p_no)
            article_cands[(k, art)] = cands

            # Label each candidate slot against client gold facts (multiset match!)
            gold_recs = gold_by_article.get(art, [])
            gold_counts: Counter[tuple[str, str, str]] = Counter(
                f for r in gold_recs for _, f in _facts(r)
            )
            left_gold = Counter(gold_counts)
            # Match in decreasing vote_frac order so highest-confidence copy gets the positive label
            order = sorted(range(len(cands)), key=lambda i: cands[i].features[0], reverse=True)
            lbls = [False] * len(cands)
            for i in order:
                f = cands[i].fact
                if left_gold[f] > 0:
                    lbls[i] = True
                    left_gold[f] -= 1
            article_labels[(k, art)] = lbls

    # 4. Strict 5-fold OOF GBDT Fact Reranker (article-balanced, ev_found==1 only, inner-OOF threshold,
    #    masking log_article_facts so giant article 053 size doesn't leak) vs Fixed Vote Baselines (v3, v4)
    ev_found_idx = 4
    art_size_idx = 16

    def _clean_feat(f: tuple[float, ...]) -> list[float]:
        out_f = list(f)
        out_f[art_size_idx] = 0.0  # Disable article-size proxy to prevent overfitting to article 053
        return out_f

    base_scores: list[dict[str, Any]] = []
    v3_scores: list[dict[str, Any]] = []
    rerank_scores: list[dict[str, Any]] = []
    out_lines: list[dict[str, Any]] = []

    for k in range(5):
        tr_feats: list[list[float]] = []
        tr_lbls: list[bool] = []
        tr_weights: list[float] = []
        tr_groups: list[str] = []
        for (fk, art), cs in article_cands.items():
            if fk == k:
                continue
            lbs = article_labels[(fk, art)]
            linked_pairs = [(c, lb) for c, lb in zip(cs, lbs, strict=True) if c.features[ev_found_idx] > 0.5]
            if not linked_pairs:
                continue
            art_w = 1.0 / (len(linked_pairs) ** 0.5)
            for c, lb in linked_pairs:
                tr_feats.append(_clean_feat(c.features))
                tr_lbls.append(lb)
                tr_weights.append(art_w)
                tr_groups.append(art)

        model = fit_fact_reranker(
            tr_feats,
            tr_lbls,
            sample_weights=tr_weights,
            group_ids=tr_groups,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            l2_leaf=args.l2_leaf,
        )
        print(f"  fold {k}: fitted GBDT on {len(tr_feats)} linked facts -> inner-OOF threshold={model.threshold:.3f}", flush=True)
        fold_arts = sorted(art for fk, art in article_runs if fk == k)
        for art in fold_arts:
            doc = docs[art]
            runs = article_runs[(k, art)]
            gold = gold_by_article.get(art, [])

            # Baseline fixed min_votes (4) and min_votes=3 + extract_form
            base_items = article_items(
                doc, runs, min(args.min_votes, len(runs)), pool=True, table_taxa=True, context=True, context_vote=True
            )
            base_recs = [it["record"] for it in base_items]
            base_scores.append(score_document(base_recs, gold))

            v3_items = article_items(
                doc, runs, min(3, len(runs)), pool=True, table_taxa=True, context=True, context_vote=True
            )
            v3_recs = [it["record"] for it in v3_items]
            v3_scores.append(score_document(v3_recs, gold))

            # OOF GBDT Reranker (predict on ev_found==1 candidates) + same extract_form!
            cands = article_cands[(k, art)]
            kept_counts: Counter[tuple[str, str, str]] = Counter()
            linked_cands = [c for c in cands if c.features[ev_found_idx] > 0.5]
            if linked_cands:
                probs = model.predict_proba([_clean_feat(c.features) for c in linked_cands])
                for cand, prob in zip(linked_cands, probs, strict=True):
                    if float(prob) >= model.threshold:
                        kept_counts[cand.fact] += 1
            text = article_text(doc)
            keyed_runs = with_taxon_keys(runs, text)
            left = Counter(kept_counts)
            kept_raw: list[dict[str, str]] = []
            for run in keyed_runs:
                for rec in run:
                    kept = dict(rec)
                    vals = 0
                    for col, fact in _facts(rec):
                        if left[fact] > 0:
                            left[fact] -= 1
                            vals += 1
                        else:
                            kept[col] = ""
                    if vals:
                        kept_raw.append({c: v for c, v in kept.items() if v})
            if kept_raw:
                kept_raw = vote_context(kept_raw, keyed_runs)
            rerank_recs = _extract_form_from_records(doc, drop_taxon_keys(kept_raw))
            rerank_scores.append(score_document(rerank_recs, gold))

            if args.out is not None:
                out_lines.append({"run": f"{args.run}_v{args.min_votes}", "fold": k, "article": art, "records": base_recs})
                out_lines.append({"run": f"{args.run}_v3", "fold": k, "article": art, "records": v3_recs})
                out_lines.append({"run": f"{args.run}_gbdt", "fold": k, "article": art, "records": rerank_recs})

    def _report(label: str, scs: list[dict[str, Any]]) -> None:
        micro = aggregate(scs)
        macro_num = sum(aggregate([s])["numbers"]["f1"] for s in scs) / len(scs)
        macro_vl = sum(aggregate([s])["value_lenient"]["f1"] for s in scs) / len(scs)
        print(
            f"{label:28s} | micro num={micro['numbers']['f1']:.4f} (P={micro['numbers']['precision']:.4f} R={micro['numbers']['recall']:.4f}) "
            f"val_len={micro['value_lenient']['f1']:.4f} | macro num={macro_num:.4f} val_len={macro_vl:.4f}"
        )

    print(f"\n=== Phase 6B Strict 5-Fold OOF Comparison ({len(base_scores)} articles, {time.perf_counter()-t0:.1f}s) ===")
    _report(f"{args.run} vote>=3", v3_scores)
    _report(f"{args.run} vote>={args.min_votes}", base_scores)
    _report(f"{args.run} OOF GBDT v2", rerank_scores)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out_lines)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
