"""Row alignment and bootstrap intervals of the scores (stdlib only).

evaluate.py gives the scores. This module adds:

* align_rows: each extracted row with one reference row (the agreement of each field).
* bootstrap: 95% intervals of the scores (BOOTSTRAP_SAMPLES resamples, fixed seed). Each resample
  takes whole articles, because the records of one article are not independent: they have the same
  trait names and tables, and a model often makes the same error in all of them.
* paired_bootstrap: the interval of the difference between two runs on the same references. A
  difference smaller than the interval is noise. The intervals show the noise of the test articles
  only, not the noise between two training runs: compare two training recipes over folds or seeds.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .blocks import has_table
from .coverage import SUPPORT_COLUMNS, VALUE_COLUMNS
from .evaluate import (
    SCORED_COLUMNS,
    TRAIT,
    _field,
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
INTERVAL_METRICS = ("record_lenient", "cell", "value", "numbers", "value_lenient")


def _values(record: Record, columns: Sequence[str]) -> Counter[str]:
    return Counter(v for c in columns if (v := _norm(record.get(c, ""))))


def align_rows(pred: Sequence[Record], gold: Sequence[Record]) -> list[tuple[int, int]]:
    """Pair generated rows with gold rows: (pred index, gold index), each row in one pair at most.

    The pairs with most shared values of the numeric columns come first (greedy), then the pairs with
    the same taxon. A pair needs at least one shared value of coverage.SUPPORT_COLUMNS: a shared
    individualCount alone does not pair two rows.
    """
    if not pred or not gold:
        return []
    g_support = [_values(g, SUPPORT_COLUMNS) for g in gold]
    g_values = [_values(g, VALUE_COLUMNS) for g in gold]
    g_taxon = [_norm(g.get("verbatimScientificName", "")) for g in gold]
    gold_by_val: dict[str, list[int]] = defaultdict(list)
    for j, gs in enumerate(g_support):
        for val in gs:
            gold_by_val[val].append(j)
    candidates = []
    for i, p in enumerate(pred):
        p_support = _values(p, SUPPORT_COLUMNS)
        if not p_support:
            continue
        matched_j: set[int] = set()
        for val in p_support:
            if js := gold_by_val.get(val):
                matched_j.update(js)
        if not matched_j:
            continue
        p_values = _values(p, VALUE_COLUMNS)
        p_taxon = _norm(p.get("verbatimScientificName", ""))
        for j in matched_j:
            shared = sum((p_values & g_values[j]).values())
            same_taxon = p_taxon == g_taxon[j]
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


def f1_from_counts(tp: int, n_pred: int, n_gold: int) -> float:
    precision = tp / n_pred if n_pred else float(n_gold == 0)
    recall = tp / n_gold if n_gold else float(n_pred == 0)
    return 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0


_f1_from_counts = f1_from_counts  # Backwards-compatible alias


def article_metric_counts(
    doc_scores: Mapping[str, dict[str, Any]],
    articles: Sequence[list[str]],
    metrics: Sequence[str],
) -> dict[str, list[tuple[int, int, int]]]:
    """Precompute per-article (tp, n_pred, n_gold) sums once so bootstrap resamples avoid aggregate()."""
    out: dict[str, list[tuple[int, int, int]]] = {m: [] for m in metrics}
    for block_ids in articles:
        for m in metrics:
            tp = np_ = ng = 0
            for bid in block_ids:
                t, p, g = doc_scores[bid][m]
                tp += t
                np_ += p
                ng += g
            out[m].append((tp, np_, ng))
    return out


_article_metric_counts = article_metric_counts  # Backwards-compatible alias


def f1s(doc_scores: Sequence[dict[str, Any]], metrics: Sequence[str] = INTERVAL_METRICS) -> dict[str, float]:
    out: dict[str, float] = {}
    for m in metrics:
        tp = np_ = ng = 0
        for d in doc_scores:
            t, p, g = d[m]
            tp += t
            np_ += p
            ng += g
        out[m] = f1_from_counts(tp, np_, ng)
    return out


_f1s = f1s  # Backwards-compatible alias


def article_of(block_id: str) -> str:
    """The article of a block id: "053#16" -> "053". The id of an article with one block has no "#"."""
    return block_id.split("#", 1)[0]


def group_by_article(block_ids: Iterable[str]) -> list[list[str]]:
    """The block ids grouped by article, in a fixed sequence."""
    groups: dict[str, list[str]] = defaultdict(list)
    for block_id in sorted(block_ids):
        groups[article_of(block_id)].append(block_id)
    return [groups[k] for k in sorted(groups)]


_articles = group_by_article  # Backwards-compatible alias


def _resample(rng: random.Random, articles: Sequence[list[str]]) -> list[str]:
    """The block ids of len(articles) articles, chosen with replacement."""
    return [i for _ in articles for i in articles[rng.randrange(len(articles))]]


def bootstrap(doc_scores: Mapping[str, dict[str, Any]]) -> dict[str, list[float]]:
    """A 95% interval [low, high] of the F1 of each INTERVAL_METRICS level.

    doc_scores maps block ids to their scores. Each resample takes whole articles (article_of).
    """
    if not doc_scores:
        return {}
    articles = _articles(doc_scores)
    n_art = len(articles)
    counts = _article_metric_counts(doc_scores, articles, INTERVAL_METRICS)
    rng = random.Random(BOOTSTRAP_SEED)
    samples: dict[str, list[float]] = {m: [] for m in INTERVAL_METRICS}
    for _ in range(BOOTSTRAP_SAMPLES):
        idxs = [rng.randrange(n_art) for _ in range(n_art)]
        for m in INTERVAL_METRICS:
            cm = counts[m]
            tp = np_ = ng = 0
            for idx in idxs:
                t, p, g = cm[idx]
                tp += t
                np_ += p
                ng += g
            samples[m].append(_f1_from_counts(tp, np_, ng))
    return {m: _interval(v) for m, v in samples.items()}


def percentile_interval(values: list[float]) -> list[float]:
    values = sorted(values)
    return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]


_interval = percentile_interval  # Backwards-compatible alias


def paired_bootstrap(
    a: Mapping[str, dict[str, Any]],
    b: Mapping[str, dict[str, Any]],
    metrics: Sequence[str] = INTERVAL_METRICS,
) -> dict[str, Any]:
    """The F1 difference B - A for each level of metrics, and its 95% interval.

    A and B are the scores of two runs for each article, on the same references. Each resample
    takes the same articles from A and from B, so only the difference of the runs counts. If the
    interval does not contain 0, B is better (or worse) than the noise of the test articles. The
    noise between two training runs is not in the interval.
    """
    ids = sorted(a.keys() & b.keys())
    if not ids:
        raise ValueError("the two prediction files have no shared block")
    articles = _articles(ids)
    n_art = len(articles)
    counts_a = _article_metric_counts(a, articles, metrics)
    counts_b = _article_metric_counts(b, articles, metrics)
    rng = random.Random(BOOTSTRAP_SEED)
    base_a, base_b = _f1s([a[i] for i in ids], metrics), _f1s([b[i] for i in ids], metrics)
    samples: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(BOOTSTRAP_SAMPLES):
        idxs = [rng.randrange(n_art) for _ in range(n_art)]
        for m in metrics:
            ca, cb = counts_a[m], counts_b[m]
            tpa = npa = nga = 0
            tpb = npb = ngb = 0
            for idx in idxs:
                ta, pa, ga = ca[idx]
                tpa += ta
                npa += pa
                nga += ga
                tb, pb, gb = cb[idx]
                tpb += tb
                npb += pb
                ngb += gb
            samples[m].append(_f1_from_counts(tpb, npb, ngb) - _f1_from_counts(tpa, npa, nga))
    return {
        "blocks": len(ids),
        "articles": len(articles),
        "metrics": list(metrics),
        **{
            m: {
                "a": base_a[m],
                "b": base_b[m],
                "difference": base_b[m] - base_a[m],
                "interval": _interval(samples[m]),
            }
            for m in metrics
        },
    }


def format_comparison(result: Mapping[str, Any]) -> str:
    lines = [
        f"paired bootstrap on {result['blocks']} shared blocks of {result['articles']} articles "
        "(whole articles are resampled; B - A, 95% interval):"
    ]
    for m in result["metrics"]:
        r = result[m]
        low, high = r["interval"]
        verdict = "B better" if low > 0 else "A better" if high < 0 else "no clear difference"
        lines.append(
            f"  {m:14s} A {r['a']:.3f}  B {r['b']:.3f}  diff {r['difference']:+.3f}  [{low:+.3f}, {high:+.3f}]  {verdict}"
        )
    return "\n".join(lines)


# The error analysis of the block model (bioparser-evaluate --analysis, --compare).

TOP_TRAIT_PAIRS = 10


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
            p, g = _field(pred[i], c), _field(gold[j], c)
            if p or g:
                columns[c][1] += 1
                columns[c][0] += p == g
        if _norm(pred[i].get(TRAIT, "")) != _norm(gold[j].get(TRAIT, "")):
            trait_pairs[(pred[i].get(TRAIT, ""), gold[j].get(TRAIT, ""))] += 1
    return {"aligned": len(pairs), "columns": columns, "trait_pairs": trait_pairs}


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
        "intervals": bootstrap(per_doc),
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


def compare_files(dataset: Path, predictions_a: Path, predictions_b: Path) -> dict[str, Any]:
    a = evaluate_files(dataset, predictions_a)["documents"]
    b = evaluate_files(dataset, predictions_b)["documents"]
    return paired_bootstrap(a, b)
