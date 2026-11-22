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
from typing import Any

from .coverage import SUPPORT_COLUMNS, VALUE_COLUMNS
from .evaluate import (
    _norm,
    aggregate,
)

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


def _f1s(doc_scores: Sequence[dict[str, Any]], metrics: Sequence[str] = INTERVAL_METRICS) -> dict[str, float]:
    summary = aggregate(doc_scores)
    return {m: summary[m]["f1"] for m in metrics}


def article_of(block_id: str) -> str:
    """The article of a block id: "053#16" -> "053". The id of an article with one block has no "#"."""
    return block_id.split("#", 1)[0]


def _articles(block_ids: Iterable[str]) -> list[list[str]]:
    """The block ids grouped by article, in a fixed sequence."""
    groups: dict[str, list[str]] = defaultdict(list)
    for block_id in sorted(block_ids):
        groups[article_of(block_id)].append(block_id)
    return [groups[k] for k in sorted(groups)]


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
    rng = random.Random(BOOTSTRAP_SEED)
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOTSTRAP_SAMPLES):
        for m, v in _f1s([doc_scores[i] for i in _resample(rng, articles)]).items():
            samples[m].append(v)
    return {m: _interval(v) for m, v in samples.items()}


def _interval(values: list[float]) -> list[float]:
    values = sorted(values)
    return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]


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
    rng = random.Random(BOOTSTRAP_SEED)
    base_a, base_b = _f1s([a[i] for i in ids], metrics), _f1s([b[i] for i in ids], metrics)
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOTSTRAP_SAMPLES):
        chosen = _resample(rng, articles)
        fa, fb = _f1s([a[i] for i in chosen], metrics), _f1s([b[i] for i in chosen], metrics)
        for m in metrics:
            samples[m].append(fb[m] - fa[m])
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
