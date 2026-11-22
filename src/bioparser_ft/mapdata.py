"""The dataset of the mapping task: one example for each table (plan v2, Phase 3.1; stdlib only).

    uv run bioparser-build-mapping --out-dir data/map/v3 --variants 2

The targets come from the evidence links (bioparser-evidence) and the induced mappings
(bioparser-induce):

* a table with linked label rows: the target of its induced mapping (the texts as the article
  writes them, induce.article_form), if the mapping gives MIN_REPRODUCED or more of its label rows
  again (a worse mapping teaches a wrong structure). The target must also be valid for the current
  code (maptask.read_output, as in the inference): for example, the limits of the templates refuse
  some mappings of broken parses;
* a table without linked label rows, in an article whose label rows the links find well
  (MIN_ARTICLE_FOUND): ``{"table": ..., "records": false}``. The curators label all the tables with
  measurements (docs/annotation.md, rule 5), so such a table is a table without trait values;
* a continued table without its own label rows is not an example: the runner gives it the mapping of
  its first table.

The gold articles are never in the dataset. The folds are the folds of the cross-validation of plan
v1 (configs/cv_folds.json). So the scores of the mapping task and of the v10 block model are on the
same articles. Each fold k gets data/map/<name>_f<k>/train.jsonl and test.jsonl.

--variants K adds up to K variants of each table with a target to the train split
(mapvariants.variant: the trait lines and the group lines in another sequence, the same records).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .document import Table, load_document
from .maprun import GOLD_ARTICLES
from .maptask import MAPPING_PROMPT_VERSION, mapping_messages, read_output, result_records, tables_to_map
from .mapvariants import variant
from .tables import TableMapping, mapping_to_json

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


def _records(table: Table, mapping: TableMapping) -> list[str]:
    """The records of a mapping without their places, in a fixed sequence."""
    return sorted(json.dumps(r["record"], sort_keys=True) for r in result_records(mapping, table))


def variant_examples(
    table: Table, mapping: TableMapping, count: int, seed: str
) -> list[tuple[Table, dict[str, Any]]]:
    """Up to count variants of a table and its target (mapvariants.variant), the trait lines and the
    group lines in turn. Each variant has other table lines and the same records."""
    out: list[tuple[Table, dict[str, Any]]] = []
    seen = {str(table.grid)}
    want = _records(table, mapping)
    for k in range(count):
        made = variant(table, mapping, ("traits", "groups")[k % 2], random.Random(f"{seed}#{k}"))
        if made is None or str(made[0].grid) in seen or _records(*made) != want:
            continue
        seen.add(str(made[0].grid))
        out.append((made[0], mapping_to_json(made[1])))
    return out


def build_examples(
    links_path: Path,
    report_path: Path,
    mappings_path: Path,
    *,
    min_reproduced: float = MIN_REPRODUCED,
    negatives: str = "all",
    variants: int = 0,
) -> tuple[dict[str, list[dict[str, Any]]], Counter[str]]:
    """The examples of each article, and the counts of the reasons to use or skip a table.

    negatives: "all" uses all the tables without labels in the articles that the links find well.
    "clear" does not use the ambiguous ones (negative_kind). variants: the number of variants of each
    table with a target (variant_examples; the examples have "variant": true, for the train split only).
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
            mapping = None
            if item is not None:
                rate = item["reproduced"] / item["rows"] if item["rows"] else 0.0
                if rate < min_reproduced:
                    counts["skipped: mapping under the threshold"] += 1
                    continue
                target = item.get("target")
                if target is None:  # A file of an older bioparser-induce has no targets
                    counts[f"skipped: no target ({item.get('target_error') or 'no target in the file'})"] += 1
                    continue
                mapping = read_output(compact(target), table)[1]
                if mapping is None:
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
            shown: list[tuple[Table, dict[str, Any]]] = [(table, target)]
            if mapping is not None and variants:
                made = variant_examples(table, mapping, variants, f"{article}#{table.id}")
                counts["variants"] += len(made)
                shown += made
            for k, (shown_table, answer) in enumerate(shown):
                messages = mapping_messages(doc, shown_table, first, examples=False)
                messages.append({"role": "assistant", "content": compact(answer)})
                examples.append(
                    {
                        "id": f"{article}#{table.id}" + (f"#v{k}" if k else ""),
                        "task": "mapping",
                        "article_id": article,
                        "table": table.id,
                        "prompt_version": MAPPING_PROMPT_VERSION,
                        "negative": answer.get("records") is False,
                        "negative_kind": negative_kind(table) if answer.get("records") is False else "",
                        "variant": k > 0,
                        "messages": messages,
                    }
                )
        out[article] = examples
    return out, counts


def cap_negatives(rows: list[dict[str, Any]], ratio: float) -> list[dict[str, Any]]:
    """At most ratio negatives for each positive (not for each variant): the clear negatives first,
    then a stable order."""
    positives = [r for r in rows if not r["negative"] and not r.get("variant")]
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
    ap.add_argument(
        "--variants",
        type=int,
        default=0,
        help="up to this number of variants of each table with a target, in the train split only",
    )
    args = ap.parse_args(argv)
    examples, counts = build_examples(
        args.links,
        args.report,
        args.mappings,
        min_reproduced=args.min_reproduced,
        negatives=args.negatives,
        variants=args.variants,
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
                if split == "train" or not ex["variant"]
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
