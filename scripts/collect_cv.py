"""Collect the test predictions of cross-validation runs (scripts/cv_fold.sh) into one predictions file.

    uv run python scripts/collect_cv.py b4_s3407 b9_s3407 [--out outputs/cv5/predictions.jsonl]

The file has one line for each run, fold and article (also an article without records):
{"run", "fold", "article", "records"}, as bioparser-map-score --predictions and bioparser-ensemble
read it. The records are the rows of the model output (rowformat.parse_model_text) in the columns
of schema.MODEL_COLUMNS. Only the runs with the predictions of all the test blocks of all 5 folds are
written; the lines of the other runs, and of the folds of a run that are not collected again (--folds),
in the file stay.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bioparser_ft.io_utils import write_atomic
from bioparser_ft.rowformat import parse_model_text
from bioparser_ft.schema import MODEL_COLUMNS

log = logging.getLogger(__name__)
FOLDS = 5


def run_lines(
    run: str, data: str, runs_dir: Path, data_dir: Path, folds: Sequence[int] = range(FOLDS)
) -> list[dict[str, Any]] | None:
    """The lines of one run, or None if a fold is not complete."""
    lines: list[dict[str, Any]] = []
    for k in folds:
        test = data_dir / f"{data}_f{k}" / "test.jsonl"
        preds = runs_dir / f"{run}_f{k}" / "preds_test.jsonl"
        block_article = {}
        with test.open(encoding="utf-8") as fh:
            for line in fh:
                item = json.loads(line)
                block_article[item["id"]] = item["article_id"]
        if not preds.is_file():
            log.warning("%s f%d: no predictions", run, k)
            return None
        with preds.open(encoding="utf-8") as fh:
            done = [json.loads(line) for line in fh]
        if {p["id"] for p in done} != set(block_article):
            log.warning("%s f%d: %d of %d blocks", run, k, len(done), len(block_article))
            return None
        per_article: dict[str, list[dict[str, str]]] = defaultdict(list)
        for p in done:
            records = parse_model_text(p["output"], complete=p.get("complete", True)).records
            per_article[block_article[p["id"]]] += [
                {c: r[c] for c in MODEL_COLUMNS if r.get(c)} for r in records
            ]
        for article in sorted(set(block_article.values())):
            lines.append({"run": run, "fold": k, "article": article, "records": per_article.get(article, [])})
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="the RUN names of scripts/cv_fold.sh")
    ap.add_argument("--out", type=Path, default=Path("outputs/cv5/predictions.jsonl"))
    ap.add_argument("--runs-dir", type=Path, default=Path("outputs/cv5"))
    ap.add_argument("--data-dir", type=Path, default=Path("data/cv5"))
    ap.add_argument(
        "--data", default="base", help="the dataset of the test blocks (all have the same test split)"
    )
    ap.add_argument(
        "--folds", type=int, nargs="+", default=list(range(FOLDS)), help="only these folds (default: all)"
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    new = {run: run_lines(run, args.data, args.runs_dir, args.data_dir, args.folds) for run in args.runs}
    # Only the (run, fold) pairs that are written again replace their old lines
    written = {(run, k) for run, lines in new.items() if lines for k in args.folds}
    kept = []
    if args.out.is_file():
        with args.out.open(encoding="utf-8") as fh:
            for line in fh:
                item = json.loads(line)
                if (item["run"], int(item["fold"])) not in written:
                    kept.append(line)
    out_chunks = list(kept)
    for run, lines in new.items():
        if lines:
            out_chunks.extend(json.dumps(x, ensure_ascii=False) + "\n" for x in lines)
            n_records = sum(len(x["records"]) for x in lines)
            log.info("%s: %d article lines, %d records", run, len(lines), n_records)
    write_atomic(args.out, "".join(out_chunks))


if __name__ == "__main__":
    main()
