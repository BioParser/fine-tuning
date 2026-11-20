"""Error analysis of a prediction file (stdlib only).  `bioparser-evaluate --analysis`

evaluate.py gives the scores. This module shows where the errors are:

* columns  - each generated row is paired with one gold row of the same block (align_rows). For the
             pairs, the part of the rows in which each column agrees. A column with low agreement
             is the reason why the rows do not match (row F1).
* trait_pairs - the most frequent (generated, gold) trait names that do not agree in the pairs.
* slices   - the scores for table blocks and text blocks, for the parse coverage of the article
             (value_coverage of build_dataset), and for each article.
* intervals - 95% bootstrap intervals over the blocks (BOOTSTRAP_SAMPLES resamples, fixed seed).
             With 19 validation blocks, a difference smaller than the interval is noise.
* compare  - a paired bootstrap of the difference between two prediction files on the same gold.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .blocks import has_table
from .coverage import SUPPORT_COLUMNS, VALUE_COLUMNS
from .evaluate import (
    SCORED_COLUMNS,
    TRAIT,
    _norm,
    _read_jsonl,
    aggregate,
    block_input,
    evaluate_files,
    gold_tsv,
)
from .rowformat import parse_model_text

Record = Mapping[str, str]

BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 0
INTERVAL_METRICS = ("cell", "value", "numbers", "value_lenient")
TOP_TRAIT_PAIRS = 10


def _values(record: Record, columns: Sequence[str]) -> Counter[str]:
    return Counter(v for c in columns if (v := _norm(record.get(c, ""))))


def align_rows(pred: Sequence[Record], gold: Sequence[Record]) -> list[tuple[int, int]]:
    """Pair generated rows with gold rows: (pred index, gold index), each row in one pair at most.

    The pairs with most shared values of the numeric columns come first (greedy), then the pairs with
    the same taxon. A pair needs at least one shared value of coverage.SUPPORT_COLUMNS: a shared
    individualCount alone does not pair two rows.
    """
    candidates = []
    for i, p in enumerate(pred):
        p_support, p_values = _values(p, SUPPORT_COLUMNS), _values(p, VALUE_COLUMNS)
        for j, g in enumerate(gold):
            if not p_support & _values(g, SUPPORT_COLUMNS):
                continue
            shared = sum((p_values & _values(g, VALUE_COLUMNS)).values())
            same_taxon = _norm(p.get("verbatimScientificName", "")) == _norm(
                g.get("verbatimScientificName", "")
            )
            candidates.append((-shared, not same_taxon, i, j))
    candidates.sort()
    used_p: set[int] = set()
    used_g: set[int] = set()
    pairs = []
    for _, _, i, j in candidates:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            pairs.append((i, j))
    return sorted(pairs)


def document_errors(pred: Sequence[Record], gold: Sequence[Record]) -> dict[str, Any]:
    """The column agreement and the trait-name pairs of the aligned rows of one block.

    columns[c] = [agree, compared]: the pairs in which column c is not empty in one of the two rows,
    and how many of them have the same normalised value.
    """
    columns: dict[str, list[int]] = {c: [0, 0] for c in SCORED_COLUMNS}
    trait_pairs: Counter[tuple[str, str]] = Counter()
    pairs = align_rows(pred, gold)
    for i, j in pairs:
        for c in SCORED_COLUMNS:
            p, g = _norm(pred[i].get(c, "")), _norm(gold[j].get(c, ""))
            if p or g:
                columns[c][1] += 1
                columns[c][0] += p == g
        if _norm(pred[i].get(TRAIT, "")) != _norm(gold[j].get(TRAIT, "")):
            trait_pairs[(pred[i].get(TRAIT, ""), gold[j].get(TRAIT, ""))] += 1
    return {"aligned": len(pairs), "columns": columns, "trait_pairs": trait_pairs}


def _f1s(doc_scores: Sequence[dict[str, Any]]) -> dict[str, float]:
    summary = aggregate(doc_scores)
    return {m: summary[m]["f1"] for m in INTERVAL_METRICS}


def bootstrap(doc_scores: Sequence[dict[str, Any]]) -> dict[str, list[float]]:
    """A 95% interval [low, high] of the F1 of each INTERVAL_METRICS level: resample the blocks."""
    if not doc_scores:
        return {}
    rng = random.Random(BOOTSTRAP_SEED)
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOTSTRAP_SAMPLES):
        resample = [doc_scores[rng.randrange(len(doc_scores))] for _ in doc_scores]
        for m, v in _f1s(resample).items():
            samples[m].append(v)
    return {m: _interval(v) for m, v in samples.items()}


def _interval(values: list[float]) -> list[float]:
    values = sorted(values)
    return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]


def paired_bootstrap(a: Mapping[str, dict[str, Any]], b: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """The F1 difference B - A for each INTERVAL_METRICS level, and its 95% interval.

    A and B are the per-block scores of two prediction files on the same gold. Each resample takes
    the same blocks from A and from B, so the difference of the blocks, not of the samples, counts.
    If the interval does not contain 0, B is better (or worse) than the noise of the blocks.
    """
    ids = sorted(a.keys() & b.keys())
    if not ids:
        raise ValueError("the two prediction files have no shared block")
    rng = random.Random(BOOTSTRAP_SEED)
    base_a, base_b = _f1s([a[i] for i in ids]), _f1s([b[i] for i in ids])
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOTSTRAP_SAMPLES):
        chosen = [ids[rng.randrange(len(ids))] for _ in ids]
        fa, fb = _f1s([a[i] for i in chosen]), _f1s([b[i] for i in chosen])
        for m in INTERVAL_METRICS:
            samples[m].append(fb[m] - fa[m])
    return {
        "blocks": len(ids),
        **{
            m: {
                "a": base_a[m],
                "b": base_b[m],
                "difference": base_b[m] - base_a[m],
                "interval": _interval(samples[m]),
            }
            for m in INTERVAL_METRICS
        },
    }


def _coverage_bin(coverage: float | None) -> str:
    if coverage is None:
        return "unknown"
    if coverage >= 1.0:
        return "1.0"
    return "0.9-1.0" if coverage >= 0.9 else "<0.9"


def _slice_scores(groups: Mapping[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    out = {}
    for name in sorted(groups):
        docs = groups[name]
        summary = aggregate(docs)
        out[name] = {"blocks": len(docs), "rows_gold": summary.get("rows_gold", 0), **_f1s(docs)}
    return out


def analyse(dataset: Path, predictions: Path) -> dict[str, Any]:
    """evaluate_files plus the error analysis: columns, trait_pairs, slices and intervals."""
    report = evaluate_files(dataset, predictions)
    per_doc: dict[str, dict[str, Any]] = report["documents"]
    examples = {ex["id"]: ex for ex in _read_jsonl(dataset)}
    preds = {p["id"]: p for p in _read_jsonl(predictions)}

    columns: dict[str, list[int]] = {c: [0, 0] for c in SCORED_COLUMNS}
    trait_pairs: Counter[tuple[str, str]] = Counter()
    aligned = 0
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_coverage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_article: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ex_id, scores in per_doc.items():
        ex = examples[ex_id]
        pred = preds.get(ex_id, {"output": "", "complete": True})
        gold_text = gold_tsv(ex) or ""
        errors = document_errors(
            parse_model_text(pred["output"], complete=pred.get("complete", True)).records,
            parse_model_text(gold_text).records,
        )
        aligned += errors["aligned"]
        trait_pairs += errors["trait_pairs"]
        for c, (agree, compared) in errors["columns"].items():
            columns[c][0] += agree
            columns[c][1] += compared
        by_type["table" if has_table(block_input(ex) or "") else "text"].append(scores)
        by_coverage[_coverage_bin(ex.get("value_coverage"))].append(scores)
        by_article[str(ex.get("article_id", ex_id.split("#")[0]))].append(scores)

    summary = report["summary"]
    report["analysis"] = {
        "aligned_rows": aligned,
        "aligned_share_of_gold": aligned / summary["rows_gold"] if summary.get("rows_gold") else None,
        "columns": {
            c: {"agreement": agree / compared, "compared": compared}
            for c, (agree, compared) in columns.items()
            if compared
        },
        "trait_pairs": [
            {"generated": p, "gold": g, "rows": n} for (p, g), n in trait_pairs.most_common(TOP_TRAIT_PAIRS)
        ],
        "slices": {
            "block_type": _slice_scores(by_type),
            "value_coverage": _slice_scores(by_coverage),
            "article": _slice_scores(by_article),
        },
        "intervals": bootstrap(list(per_doc.values())),
    }
    return report


def format_analysis(analysis: Mapping[str, Any]) -> str:
    """The analysis as text for the terminal."""
    lines = [
        f"aligned rows: {analysis['aligned_rows']} (share of the gold rows: {analysis['aligned_share_of_gold']})"
    ]
    lines.append("column agreement in the aligned rows (lowest first):")
    for c, v in sorted(analysis["columns"].items(), key=lambda kv: kv[1]["agreement"]):
        lines.append(f"  {c:28s} {v['agreement']:.3f}  ({v['compared']} pairs)")
    lines.append("most frequent trait names that do not agree (generated -> gold):")
    for t in analysis["trait_pairs"]:
        lines.append(f"  {t['rows']:4d}  {t['generated']!r} -> {t['gold']!r}")
    lines.append("95% bootstrap intervals of F1:")
    for m, (low, high) in analysis["intervals"].items():
        lines.append(f"  {m:14s} [{low:.3f}, {high:.3f}]")
    for name, groups in analysis["slices"].items():
        lines.append(f"slice {name}:")
        for g, v in groups.items():
            scores = "  ".join(f"{m} {v[m]:.3f}" for m in INTERVAL_METRICS)
            lines.append(f"  {g:10s} {v['blocks']:3d} blocks {v['rows_gold']:5d} gold rows  {scores}")
    return "\n".join(lines)


def format_comparison(result: Mapping[str, Any]) -> str:
    lines = [f"paired bootstrap on {result['blocks']} shared blocks (B - A, 95% interval):"]
    for m in INTERVAL_METRICS:
        r = result[m]
        low, high = r["interval"]
        verdict = "B better" if low > 0 else "A better" if high < 0 else "no clear difference"
        lines.append(
            f"  {m:14s} A {r['a']:.3f}  B {r['b']:.3f}  diff {r['difference']:+.3f}  [{low:+.3f}, {high:+.3f}]  {verdict}"
        )
    return "\n".join(lines)


def compare_files(dataset: Path, predictions_a: Path, predictions_b: Path) -> dict[str, Any]:
    a = evaluate_files(dataset, predictions_a)["documents"]
    b = evaluate_files(dataset, predictions_b)["documents"]
    return paired_bootstrap(a, b)
