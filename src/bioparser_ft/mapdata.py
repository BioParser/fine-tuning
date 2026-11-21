"""The dataset of the mapping task: one example for each table (plan v2, Phase 3.1; stdlib only).

    uv run bioparser-build-mapping --out-dir data/map/v1

The targets come from the evidence links (bioparser-evidence) and the induced mappings
(bioparser-induce):

* a table with linked label rows: its induced mapping, if the mapping gives MIN_REPRODUCED or more
  of its label rows again (a worse mapping teaches a wrong structure);
* a table without linked label rows, in an article whose label rows the links find well
  (MIN_ARTICLE_FOUND): ``{"table": ..., "records": false}``. The curators label all the tables with
  measurements (docs/annotation.md, rule 5), so such a table is a table without trait values;
* a continued table without its own label rows is not an example: the runner gives it the mapping of
  its first table.

The gold articles of plan v2 are never in the dataset. The folds are the folds of the v10 block
datasets (data/cv/v10_base_f<k>/test.jsonl), so the scores of the two designs are on the same
articles. Each fold k gets data/map/<name>_f<k>/train.jsonl and test.jsonl.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .document import load_document
from .maprun import GOLD_ARTICLES
from .maptask import MAPPING_PROMPT_VERSION, mapping_messages, tables_to_map
from .schema import PROMPT_VERSION

MIN_REPRODUCED = 0.8
MIN_ARTICLE_FOUND = 0.9


def compact(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def fold_articles(cv_dir: Path, tag: str = "v10", folds: int = 5) -> dict[str, int]:
    """The test fold of each article in the v10 cross-validation."""
    out: dict[str, int] = {}
    for k in range(folds):
        path = cv_dir / f"{tag}_base_f{k}" / "test.jsonl"
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                out[json.loads(line)["article_id"]] = k
    return out


def build_examples(
    links_path: Path, report_path: Path, mappings_path: Path
) -> tuple[dict[str, list[dict[str, Any]]], Counter[str]]:
    """The examples of each article, and the counts of the reasons to use or skip a table."""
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
        well_found = (info.get("builder_found") or 0) >= MIN_ARTICLE_FOUND
        examples = []
        for table in tables_to_map(doc):
            item = induced.get((article, table.id))
            if item is not None:
                rate = item["reproduced"] / item["rows"] if item["rows"] else 0.0
                if rate < MIN_REPRODUCED:
                    counts["skipped: mapping under the threshold"] += 1
                    continue
                target = item["mapping"]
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
                target = {"table": table.id, "records": False}
                counts["no records"] += 1
            first = doc.table(table.continues) if table.continues else None
            messages = mapping_messages(doc, table, first, examples=False)
            messages.append({"role": "assistant", "content": compact(target)})
            examples.append(
                {
                    "id": f"{article}#{table.id}",
                    "task": "mapping",
                    "article_id": article,
                    "table": table.id,
                    "prompt_version": PROMPT_VERSION,
                    "mapping_prompt_version": MAPPING_PROMPT_VERSION,
                    "messages": messages,
                }
            )
        out[article] = examples
    return out, counts


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Build the dataset of the mapping task (one example for each table)."
    )
    ap.add_argument("--links", type=Path, default=Path("outputs/evidence/links.jsonl"))
    ap.add_argument("--report", type=Path, default=Path("outputs/evidence/report.json"))
    ap.add_argument("--mappings", type=Path, default=Path("outputs/mappings/mappings.jsonl"))
    ap.add_argument("--cv-dir", type=Path, default=Path("data/cv"))
    ap.add_argument(
        "--out-dir", type=Path, default=Path("data/map/v1"), help="the folds go to <out-dir>_f<k>"
    )
    args = ap.parse_args(argv)
    examples, counts = build_examples(args.links, args.report, args.mappings)
    folds = fold_articles(args.cv_dir)
    missing = sorted(a for a in examples if a not in folds)
    if missing:
        raise SystemExit(f"articles without a v10 fold: {missing}")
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
