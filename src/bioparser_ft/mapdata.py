"""The dataset of the mapping task: one example for each table (plan v2, Phase 3.1; stdlib only).

    uv run bioparser-build-mapping --out-dir data/map/v3

The targets come from the evidence links (bioparser-evidence) and the induced mappings
(bioparser-induce):

* a table with linked label rows: its induced mapping, if the mapping gives MIN_REPRODUCED or more
  of its label rows again (a worse mapping teaches a wrong structure). The mapping must also be
  valid for the current code (maptask.parse_output and read_mapping, as in the inference): for
  example, the limits of the templates refuse some mappings of broken parses;
* a table without linked label rows, in an article whose label rows the links find well
  (MIN_ARTICLE_FOUND): ``{"table": ..., "records": false}``. The curators label all the tables with
  measurements (docs/annotation.md, rule 5), so such a table is a table without trait values;
* a continued table without its own label rows is not an example: the runner gives it the mapping of
  its first table.

The gold articles are never in the dataset. The folds are the folds of the cross-validation of plan
v1 (configs/cv_folds.json). So the scores of the mapping task and of the v10 block model are on the
same articles. Each fold k gets data/map/<name>_f<k>/train.jsonl and test.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .document import load_document
from .maprun import GOLD_ARTICLES
from .maptask import MAPPING_PROMPT_VERSION, mapping_messages, parse_output, read_mapping, tables_to_map

MIN_REPRODUCED = 0.8
# A table without labels whose caption or header has these words is a clear table without trait values
CLEAR_NEGATIVE = re.compile(
    r"loading|eigen|principal comp|\bPCA\b|p-distance|distance|accession|genbank|\bmodels?\b|\bAIC\b|akaike"
    r"|regression|correlat|anova|\btests?\b|p.value|primer|localit|coordinat|confusion|classification|matrix"
    r"|sequenc|haplotype|specimens examined|gazetteer|voucher",
    re.IGNORECASE,
)
# A table without labels whose caption or header has these words (and none of the words above) can be a
# trait table that the curator did not label: it is not a negative example
MEASUREMENT_WORDS = re.compile(
    r"measure|morphometr|\blength|\bwidth|breadth|\bmass\b|weight|cranial|skull|external|dimension|\bsize\b"
    r"|forearm|craniodental|\bdental",
    re.IGNORECASE,
)
MIN_ARTICLE_FOUND = 0.9


def compact(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def fold_articles(path: Path = Path("configs/cv_folds.json")) -> dict[str, int]:
    """The test fold of each article in the cross-validation."""
    folds = json.loads(path.read_text(encoding="utf-8"))["folds"]
    return {article: k for k, articles in enumerate(folds) for article in articles}


def negative_kind(table: Any) -> str:
    """ "clear" (statistics, genetics, localities), "ambiguous" (measurement words only) or "other"."""
    head = " ".join([table.caption, *(" ".join(c.text for c in row) for row in table.grid[:2])])
    if CLEAR_NEGATIVE.search(head):
        return "clear"
    return "ambiguous" if MEASUREMENT_WORDS.search(head) else "other"


def build_examples(
    links_path: Path,
    report_path: Path,
    mappings_path: Path,
    *,
    min_reproduced: float = MIN_REPRODUCED,
    negatives: str = "all",
) -> tuple[dict[str, list[dict[str, Any]]], Counter[str]]:
    """The examples of each article, and the counts of the reasons to use or skip a table.

    negatives: "all" uses all the tables without labels in the articles that the links find well.
    "clear" does not use the ambiguous ones (negative_kind).
    """
    report = json.loads(report_path.read_text())
    paths: dict[str, Path] = {}
    linked: dict[str, set[str]] = defaultdict(set)
    with links_path.open(encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            paths.setdefault(item["article"], Path(item["path"]))
            if item["evidence"]["kind"] == "table":
                linked[item["article"]].add(item["evidence"]["table"])
    induced: dict[tuple[str, str], dict[str, Any]] = {}
    with mappings_path.open(encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            induced[(item["article"], item["table"])] = item
    counts: Counter[str] = Counter()
    out: dict[str, list[dict[str, Any]]] = {}
    for article, info in sorted(report["per_article"].items()):
        if info["excluded"] is not None or article in GOLD_ARTICLES:
            continue
        doc = load_document(paths[article], key=article)
        well_found = (info.get("found_values") or 0) >= MIN_ARTICLE_FOUND
        examples = []
        for table in tables_to_map(doc):
            item = induced.get((article, table.id))
            if item is not None:
                rate = item["reproduced"] / item["rows"] if item["rows"] else 0.0
                if rate < min_reproduced:
                    counts["skipped: mapping under the threshold"] += 1
                    continue
                target = item["mapping"]
                data, error = parse_output(compact(target), table.id)
                if error or read_mapping(data, table)[1]:
                    counts["skipped: the code refuses the mapping"] += 1
                    continue
                counts["mapping"] += 1
            elif table.id in linked[article]:
                counts["skipped: links but no mapping"] += 1
                continue
            elif table.continues is not None:
                counts["skipped: continued table"] += 1
                continue
            elif not well_found:
                counts["skipped: no labels, article not well found"] += 1
                continue
            else:
                kind = negative_kind(table)
                if negatives == "clear" and kind == "ambiguous":
                    counts["skipped: no labels, measurement words in the caption"] += 1
                    continue
                target = {"table": table.id, "records": False}
                counts[f"no records ({kind})"] += 1
            first = doc.table(table.continues) if table.continues else None
            messages = mapping_messages(doc, table, first, examples=False)
            messages.append({"role": "assistant", "content": compact(target)})
            examples.append(
                {
                    "id": f"{article}#{table.id}",
                    "task": "mapping",
                    "article_id": article,
                    "table": table.id,
                    "prompt_version": MAPPING_PROMPT_VERSION,
                    "negative": target.get("records") is False,
                    "negative_kind": negative_kind(table) if target.get("records") is False else "",
                    "messages": messages,
                }
            )
        out[article] = examples
    return out, counts


def cap_negatives(rows: list[dict[str, Any]], ratio: float) -> list[dict[str, Any]]:
    """At most ratio negatives for each positive: the clear negatives first, then a stable order."""
    positives = [r for r in rows if not r["negative"]]
    negatives = sorted(
        (r for r in rows if r["negative"]),
        key=lambda r: (r["negative_kind"] != "clear", hashlib.sha256(r["id"].encode()).hexdigest()),
    )
    keep = {r["id"] for r in negatives[: int(ratio * len(positives))]}
    return [r for r in rows if not r["negative"] or r["id"] in keep]


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Build the dataset of the mapping task (one example for each table)."
    )
    ap.add_argument("--links", type=Path, default=Path("outputs/evidence/links.jsonl"))
    ap.add_argument("--report", type=Path, default=Path("outputs/evidence/report.json"))
    ap.add_argument("--mappings", type=Path, default=Path("outputs/mappings/mappings.jsonl"))
    ap.add_argument("--folds", type=Path, default=Path("configs/cv_folds.json"))
    ap.add_argument(
        "--out-dir", type=Path, default=Path("data/map/v1"), help="the folds go to <out-dir>_f<k>"
    )
    ap.add_argument("--min-reproduced", type=float, default=MIN_REPRODUCED)
    ap.add_argument("--negatives", choices=("all", "clear"), default="all")
    ap.add_argument(
        "--max-negative-ratio",
        type=float,
        default=None,
        help="at most this number of negatives for each positive in the train split (the clear ones first)",
    )
    args = ap.parse_args(argv)
    examples, counts = build_examples(
        args.links, args.report, args.mappings, min_reproduced=args.min_reproduced, negatives=args.negatives
    )
    folds = fold_articles(args.folds)
    missing = sorted(a for a in examples if a not in folds)
    if missing:
        raise SystemExit(f"articles without a fold in {args.folds}: {missing}")
    for k in range(5):
        out = Path(f"{args.out_dir}_f{k}")
        out.mkdir(parents=True, exist_ok=True)
        sizes = {}
        for split in ("train", "test"):
            rows = [
                {**ex, "split": split}
                for article, exs in sorted(examples.items())
                if (folds[article] == k) == (split == "test")
                for ex in exs
            ]
            if split == "train" and args.max_negative_ratio is not None:
                rows = cap_negatives(rows, args.max_negative_ratio)
            with (out / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            sizes[split] = len(rows)
        test_articles = sorted(a for a in examples if folds[a] == k)
        (out / "articles.json").write_text(json.dumps({"test": test_articles}, indent=2))
        print(
            f"fold {k}: train {sizes['train']} tables, test {sizes['test']} tables ({len(test_articles)} articles)"
        )
    print(f"tables: {dict(counts.most_common())}")


if __name__ == "__main__":
    main()
