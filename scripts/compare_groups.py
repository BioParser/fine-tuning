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
    article_metric_counts,
    f1_from_counts,
    f1s,
    group_by_article,
    percentile_interval,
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
    articles = group_by_article(ids)
    n_art = len(articles)

    # Precompute per-article F1 and raw (tp, n_pred, n_gold) counts once per run before bootstrap
    per_article_a = [{i: f1s([run[i]], metrics) for i in ids} for run in a]
    per_article_b = [{i: f1s([run[i]], metrics) for i in ids} for run in b]
    counts_a = [article_metric_counts(run, articles, metrics) for run in a]
    counts_b = [article_metric_counts(run, articles, metrics) for run in b]

    def group_from_indices(
        run_counts: Sequence[Mapping[str, list[tuple[int, int, int]]]],
        per_article: Sequence[Mapping[str, dict[str, float]]],
        art_indices: Sequence[int],
    ) -> dict[str, float]:
        if macro:
            chosen = [bid for idx in art_indices for bid in articles[idx]]
            if not chosen:
                return dict.fromkeys(metrics, 0.0)
            inv = 1.0 / (len(per_article) * len(chosen))
            return {m: sum(pa[i][m] for pa in per_article for i in chosen) * inv for m in metrics}
        inv_runs = 1.0 / len(run_counts)
        out_m: dict[str, float] = {}
        for m in metrics:
            total_f1 = 0.0
            for rc in run_counts:
                cm = rc[m]
                tp = np_ = ng = 0
                for idx in art_indices:
                    t, p, g = cm[idx]
                    tp += t
                    np_ += p
                    ng += g
                total_f1 += f1_from_counts(tp, np_, ng)
            out_m[m] = total_f1 * inv_runs
        return out_m

    rng = random.Random(BOOTSTRAP_SEED)
    diffs: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(BOOTSTRAP_SAMPLES):
        art_idxs = [rng.randrange(n_art) for _ in range(n_art)]
        fa = group_from_indices(counts_a, per_article_a, art_idxs)
        fb = group_from_indices(counts_b, per_article_b, art_idxs)
        for m in metrics:
            diffs[m].append(fb[m] - fa[m])
    all_idxs = list(range(n_art))
    fa = group_from_indices(counts_a, per_article_a, all_idxs)
    fb = group_from_indices(counts_b, per_article_b, all_idxs)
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
            "interval": percentile_interval(diffs[m]),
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
        f = f1s(list(scores.values()), CLIENT_METRICS)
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
