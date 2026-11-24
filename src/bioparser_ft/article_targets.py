"""Targets with the names of the article (plan v4, step 3a): bioparser-article-targets.

The targets of the block model come from the delivered labels, so their names have the form of the
curator: a definition after an abbreviation ("HB - head and body length"), a full name for a label
of the table ("Ear length" for "Ear"), the full genus where the table abbreviates it. The ETS output
needs the names as the article writes them, and bioparser-extract changes them after the model
(traitnames.py, taxonnames.py). This step changes the targets of a built dataset with the same rules:
each target row gets its evidence in the article (evidence.link_records), then the trait name and the
taxon name of the article at that place. A row without evidence keeps its names. The model then
learns the form of the output, and no definition that the article does not give.

    uv run bioparser-article-targets --dataset-dir data/cv5/base_f0 --out-dir data/cv5/artn_f0

A simulated example (augment.py) keeps its target: its text is not the text of the article.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from .document import Document, load_document
from .evidence import DocumentIndex, index_document, link_records
from .maptask import article_text
from .rowformat import parse_model_text, to_model_text
from .taxonnames import article_taxon_names
from .traitnames import article_trait_names

SPLIT_FILES = ("train.jsonl", "val.jsonl", "test.jsonl")


def article_form_target(
    target: str, output_format: str, doc: Document, index: DocumentIndex, text: str
) -> tuple[str, Counter[str]]:
    """The target with the names of the article, and the counts of the changes."""
    records = parse_model_text(target).records
    counts: Counter[str] = Counter(rows=len(records))
    if not records:
        return target, counts
    items: list[dict[str, Any]] = []
    for record, evidence in zip(records, link_records(records, index), strict=True):
        if evidence.kind == "none":
            counts["rows without evidence"] += 1
        items.append(
            {"record": dict(record), "table": evidence.table, "cells": evidence.cells, "text": evidence.quote}
        )
    article_trait_names([i for i in items if i["text"] or i["cells"]], doc, text)
    article_taxon_names([i for i in items if i["text"] or i["cells"]], doc)
    for before, item in zip(records, items, strict=True):
        for column in ("verbatimTraitName", "verbatimScientificName"):
            if item["record"].get(column, "") != before.get(column, ""):
                counts[f"{column} changed"] += 1
    return to_model_text([i["record"] for i in items], output_format), counts


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="bioparser-article-targets", description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset-dir", type=Path, required=True, help="a dataset of bioparser-build-dataset")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--links", type=Path, default=Path("outputs/evidence/links.jsonl"), help="the parsed files"
    )
    args = ap.parse_args(argv)
    paths: dict[str, Path] = {}
    with args.links.open(encoding="utf-8") as fh:
        for line in fh:
            link = json.loads(line)
            paths.setdefault(link["article"], Path(link["path"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    docs: dict[str, tuple[Document, DocumentIndex, str]] = {}
    total: Counter[str] = Counter()
    for name in SPLIT_FILES:
        source = args.dataset_dir / name
        if not source.is_file():
            continue
        with source.open(encoding="utf-8") as fh, (args.out_dir / name).open("w", encoding="utf-8") as out:
            for line in fh:
                row = json.loads(line)
                if row.get("task") == "records" and not row.get("augment") and row["article_id"] in paths:
                    article = row["article_id"]
                    if article not in docs:
                        doc = load_document(paths[article], key=article)
                        docs[article] = (doc, index_document(doc), article_text(doc))
                    target = row["messages"][-1]["content"]
                    new, counts = article_form_target(target, row["output_format"], *docs[article])
                    row["messages"][-1] = {**row["messages"][-1], "content": new}
                    row["targets"] = "article-names"
                    total.update(counts)
                    total["examples"] += 1
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    for extra in args.dataset_dir.iterdir():  # The build report and the other files
        if extra.is_file() and extra.name not in SPLIT_FILES:
            shutil.copy2(extra, args.out_dir / extra.name)
    print(f"{args.out_dir}: {dict(total)}")
