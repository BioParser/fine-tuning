"""Compare two groups of cross-validation runs, for example the seeds of the 4B and of the 9B.

The F1 of a group is the mean of the F1 of its runs. The paired article bootstrap gives the difference
B - A and its 95% interval (each resample takes the same articles for all the runs), and the part of
the resamples where B is better. The sign test counts the articles where the mean F1 of the runs of B
is higher, and the articles where it is lower (two-sided exact binomial test, without the ties).

    uv run python scripts/collect_cv.py b4_s3407 b4_s3408 b9_s3407 b9_s3408 --out outputs/cv5/predictions.jsonl
    BIOPARSER_PARSED_DIR=fine_tuning_data/parsed uv run python scripts/compare_groups.py \\
        --predictions outputs/cv5/predictions.jsonl --a b4_s3407 b4_s3408 --b b9_s3407 b9_s3408 \\
        --silver outputs/mappings/mappings.jsonl

Client rows: the levels numbers and value_lenient. With --silver, also the silver ETS levels in the
form of bioparser-extract (maprun.silver_scores_of_predictions; no gold articles).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bioparser_ft.analysis import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    INTERVAL_METRICS,
    _articles,
    _f1s,
    _interval,
    _resample,
)
from bioparser_ft.evaluate import CLIENT_METRICS, SCORED_COLUMNS, score_document
from bioparser_ft.maprun import baseline_records, client_records, silver_scores_of_predictions

Scores = Mapping[str, dict[str, Any]]  # article -> the scores of score_document


def sign_test(wins: int, losses: int) -> float:
    """The two-sided exact binomial p-value of wins against losses (p = 0.5)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def compare(
    a: Sequence[Scores],
    b: Sequence[Scores],
    metrics: Sequence[str],
    *,
    macro: bool = False,
) -> dict[str, dict[str, Any]]:
    """The group F1 of A and B (micro-pooled, or macro mean across articles when macro=True), the
    difference, its 95% paired-bootstrap interval, P(B > A) and the article counts."""
    ids = sorted(set.intersection(*(set(s) for s in (*a, *b))))
    if not ids:
        raise ValueError("no shared articles between A and B")
    articles = _articles(ids)

    # Precompute per-article F1 once per run so macro bootstrap is O(B * N) instead of calling aggregate() B*N times
    per_article_a = [{i: _f1s([run[i]], metrics) for i in ids} for run in a]
    per_article_b = [{i: _f1s([run[i]], metrics) for i in ids} for run in b]

    def group(
        runs: Sequence[Scores],
        per_article: Sequence[Mapping[str, dict[str, float]]],
        chosen: Sequence[str],
    ) -> dict[str, float]:
        if macro:
            if not chosen:
                return dict.fromkeys(metrics, 0.0)
            inv = 1.0 / (len(per_article) * len(chosen))
            return {m: sum(pa[i][m] for pa in per_article for i in chosen) * inv for m in metrics}
        f1s = [_f1s([run[i] for i in chosen], metrics) for run in runs]
        return {m: sum(f[m] for f in f1s) / len(f1s) for m in metrics}

    rng = random.Random(BOOTSTRAP_SEED)
    diffs: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(BOOTSTRAP_SAMPLES):
        chosen = _resample(rng, articles)
        fa, fb = group(a, per_article_a, chosen), group(b, per_article_b, chosen)
        for m in metrics:
            diffs[m].append(fb[m] - fa[m])
    fa, fb = group(a, per_article_a, ids), group(b, per_article_b, ids)
    out = {}
    for m in metrics:
        wins = losses = 0
        for i in ids:
            sa = sum(pa[i][m] for pa in per_article_a) / len(per_article_a)
            sb = sum(pb[i][m] for pb in per_article_b) / len(per_article_b)
            wins += sb > sa + 1e-12
            losses += sa > sb + 1e-12
        out[m] = {
            "a": fa[m],
            "b": fb[m],
            "difference": fb[m] - fa[m],
            "interval": _interval(diffs[m]),
            "p_b_better": sum(d > 0 for d in diffs[m]) / len(diffs[m]),
            "articles": (wins, losses),
            "sign_p": sign_test(wins, losses),
        }
    return out


def report(title: str, result: Mapping[str, dict[str, Any]], n_articles: int) -> str:
    lines = [
        f"{title} ({n_articles} articles)",
        f"  {'level':15s} {'A':>6s} {'B':>6s} {'B - A':>7s}  {'95% interval':18s} {'P(B>A)':>6s}  B:A articles (sign p)",
    ]
    for m, r in result.items():
        low, high = r["interval"]
        wins, losses = r["articles"]
        lines.append(
            f"  {m:15s} {r['a']:6.3f} {r['b']:6.3f} {r['difference']:+7.3f}  [{low:+.3f}, {high:+.3f}]  "
            f"{r['p_b_better']:6.2f}  {wins}:{losses} (p {r['sign_p']:.3f})"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--predictions", type=Path, required=True, help="the file of scripts/collect_cv.py")
    ap.add_argument("--a", nargs="+", required=True, help="the runs of group A")
    ap.add_argument("--b", nargs="+", required=True, help="the runs of group B")
    ap.add_argument(
        "--silver", type=Path, help="also the silver ETS levels (outputs/mappings/mappings.jsonl)"
    )
    ap.add_argument(
        "--folds", type=int, nargs="+", help="only the test articles of these folds (configs/cv_folds.json)"
    )
    args = ap.parse_args()
    reference = client_records()
    if args.folds is not None:
        folds = json.loads(Path("configs/cv_folds.json").read_text(encoding="utf-8"))["folds"]
        keep = {x for k in args.folds for x in folds[k]}
        reference = {x: r for x, r in reference.items() if x in keep}

    def client(run: str) -> dict[str, dict[str, Any]]:
        records = baseline_records(args.predictions, run)
        return {
            x: score_document(r, reference[x], SCORED_COLUMNS) for x, r in records.items() if x in reference
        }

    a = [client(r) for r in args.a]
    b = [client(r) for r in args.b]
    print(f"A = {' '.join(args.a)}; B = {' '.join(args.b)}")
    for name, scores in zip([*args.a, *args.b], [*a, *b], strict=True):
        f = _f1s(list(scores.values()), CLIENT_METRICS)
        print(f"  {name}: " + ", ".join(f"{m} {v:.3f}" for m, v in f.items()))
    n = len(set.intersection(*(set(s) for s in (*a, *b))))
    print(report("client rows (micro)", compare(a, b, CLIENT_METRICS), n))
    print(report("client rows (macro)", compare(a, b, CLIENT_METRICS, macro=True), n))
    if args.silver is not None:
        sa = [silver_scores_of_predictions(args.predictions, r, args.silver)[0] for r in args.a]
        sb = [silver_scores_of_predictions(args.predictions, r, args.silver)[0] for r in args.b]
        if args.folds is not None:
            sa = [{x: v for x, v in s.items() if x in reference} for s in sa]
            sb = [{x: v for x, v in s.items() if x in reference} for s in sb]
        n = len(set.intersection(*(set(s) for s in (*sa, *sb))))
        print(report("silver ETS, micro", compare(sa, sb, INTERVAL_METRICS), n))
        print(report("silver ETS, macro", compare(sa, sb, INTERVAL_METRICS, macro=True), n))


if __name__ == "__main__":
    main()
