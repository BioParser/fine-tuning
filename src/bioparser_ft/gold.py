"""The gold set: label rows checked against the PDF (plan v2, Phase 1.4; stdlib only).

    uv run bioparser-gold sheets --out-dir outputs/gold      # one review sheet for each gold article
    uv run bioparser-gold records --out-dir outputs/gold     # the gold records of the checked articles

The gold of an article is the file outputs/gold/<article>/gold.json, written after a check of each
table and text against the PDF pages:

    {"article": "014", "checked": true, "pages": [5, 6], "rules": ["..."],
     "tables": {"T2": {"mapping": {...tables.py JSON...}, "note": "..."}, "T1": {"records": false}},
     "text_records": [{"record": {...ETS columns...}, "page": 3, "quote": "..."}],
     "notes": ["..."]}

The gold records are the records of the mappings and the text records, with the references and the
rank of the article. tables.expand with verbatim=True makes the records of a mapping: each value
comes from its cell, and each field is as the article writes it. The fields follow
docs/annotation.md section 6: the verbatim names, the accepted names in "sciname" and "traitname",
and "pool": true for a table of specimens.

The review sheet shows each table with its indexes, the induced mapping (bioparser-induce) and the
client rows with their evidence (bioparser-evidence). The check of a gold article starts from it.
The files contain client data: keep them in outputs/.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .document import Document, load_document
from .maprun import GOLD_ARTICLES
from .maptask import read_mapping, result_records, table_definitions
from .postprocess import infer_taxon_rank
from .tables import table_text

SHEET_COLUMNS = (
    ("verbatimScientificName", "taxon"),
    ("verbatimTraitName", "trait"),
    ("verbatimTraitUnit", "unit"),
    ("individualCount", "n"),
    ("verbatimTraitValue", "value"),
    ("measurementValue_min", "min"),
    ("measurementValue_max", "max"),
    ("dispersion", "disp"),
    ("statisticalMethod", "stat"),
    ("sex", "sex"),
    ("lifeStage", "stage"),
    ("verbatimLocality", "locality"),
    ("associatedReferences", "source"),
)


def _row_text(record: Mapping[str, str]) -> str:
    return "; ".join(f"{short}={record[col]}" for col, short in SHEET_COLUMNS if record.get(col))


def review_sheet(
    doc: Document, links: Sequence[Mapping[str, Any]], induced: Mapping[str, Mapping[str, Any]]
) -> str:
    """The review sheet of one article (Markdown)."""
    by_table: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    text_rows, none_rows = [], []
    for item in links:
        kind = item["evidence"]["kind"]
        if kind == "table":
            by_table[item["evidence"]["table"]].append(item)
        elif kind == "text":
            text_rows.append(item)
        else:
            none_rows.append(item)
    references = links[0]["record"].get("references", "") if links else ""
    out = [
        f"# Gold review: {doc.key}",
        "",
        f"Title: {doc.title}",
        f"References (label): {references}",
        f"Pages: {doc.pages}; parse mode: {doc.parse_mode}; tables: {len(doc.tables)}; label rows: {len(links)}",
        "",
    ]
    for table in doc.tables:
        if table.block.back_matter or not table.grid:
            continue
        rows = by_table.get(table.id, [])
        out += [
            f"## {table.id} (page {table.block.page}, section: {table.block.section or '-'})"
            + (f", continues {table.continues}" if table.continues else ""),
            "",
            f"Caption: {table.caption or '-'}",
        ]
        if table.footnotes:
            out.append(f"Footnotes: {' '.join(table.footnotes)}")
        if defs := table_definitions(doc, table):
            out.append(f"Definitions: {defs}")
        out += ["", "```", table_text(table, 40), "```", ""]
        if found := induced.get(table.id):
            out += [
                f"Induced mapping: {found['reproduced']}/{found['rows']} label rows again "
                f"(missing {found['missing']}, extra {found['extra']}; differences {found['differences']})",
                "",
                "```json",
                json.dumps(found["mapping"], ensure_ascii=False),
                "```",
                "",
            ]
        out.append(f"Label rows linked to {table.id}: {len(rows)}")
        for item in rows:
            ev = item["evidence"]
            out.append(f"- row {item['row']} {ev['cells']} {ev['values']}: {_row_text(item['record'])}")
        out.append("")
    if text_rows:
        out += ["## Label rows in the text", ""]
        for item in text_rows:
            ev = item["evidence"]
            out.append(f"- row {item['row']} (page {ev['page']}): {_row_text(item['record'])}")
            out.append(f"  > {ev['quote'][:400]}")
        out.append("")
    if none_rows:
        out += ["## Label rows without evidence", ""]
        for item in none_rows:
            out.append(f"- row {item['row']} ({item['evidence']['reason']}): {_row_text(item['record'])}")
    return "\n".join(out) + "\n"


def _read_links(links_path: Path) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with links_path.open(encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            out[item["article"]].append(item)
    return out


def _read_induced(mappings_path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    with mappings_path.open(encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            out[item["article"]][item["table"]] = item
    return out


def gold_records(gold: Mapping[str, Any], doc: Document, references: str = "") -> list[dict[str, Any]]:
    """The gold records of a checked article: the mappings expanded, and the text records.

    Each item: {"record": ETS columns, "table" or "page", "cells", "text"}. Raises ValueError for a
    mapping that does not agree with its table.
    """
    out: list[dict[str, Any]] = []
    for table_id, entry in sorted(gold.get("tables", {}).items()):
        table = doc.table(table_id)
        data = entry.get("mapping", entry)
        mapping, error = read_mapping(data, table)
        if mapping is None:
            raise ValueError(f"{doc.key} {table_id}: {error}")
        if mapping.records:
            out += result_records(mapping, table, verbatim=True)
        # A cell that no template of the mapping can read (one value of another form): a record by hand
        for item in entry.get("extra_records", []):
            record = dict(item["record"])
            if (
                name := record.get("scientificName") or record.get("verbatimScientificName")
            ) and not record.get("taxonRank"):
                record["taxonRank"] = infer_taxon_rank(name)
            cells = tuple(tuple(c) for c in item["cells"])
            out.append(
                {
                    "record": record,
                    "table": table_id,
                    "page": table.block.page,
                    "cells": cells,
                    "text": " | ".join(table.text_at(r, c) for r, c in cells),
                }
            )
    for item in gold.get("text_records", []):
        record = dict(item["record"])
        if (name := record.get("scientificName") or record.get("verbatimScientificName")) and not record.get(
            "taxonRank"
        ):
            record["taxonRank"] = infer_taxon_rank(name)
        out.append({"record": record, "page": item.get("page"), "text": item.get("quote", "")})
    if references:
        for item in out:
            item["record"].setdefault("references", references)
    return out


def draft(
    doc: Document, links: Sequence[Mapping[str, Any]], induced: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """The start of a gold.json. It has the induced mapping of each linked table, and "records": false
    for the other tables. It also has the client rows that the links find in the text, to check one by
    one."""
    tables: dict[str, Any] = {}
    for table in doc.tables:
        if table.block.back_matter or not table.grid:
            continue
        found = induced.get(table.id)
        if found is not None:
            tables[table.id] = {
                "mapping": found["mapping"],
                "note": f"induced: {found['reproduced']}/{found['rows']}",
            }
        else:
            tables[table.id] = {"records": False, "note": "no linked label rows"}
    text_records = [
        {
            "record": {
                k: v
                for k, v in item["record"].items()
                if v and k not in ("references", "author", "taxonRank")
            },
            "page": item["evidence"]["page"],
            "quote": item["evidence"]["quote"],
            "client_row": item["row"],
        }
        for item in links
        if item["evidence"]["kind"] == "text"
    ]
    return {
        "article": doc.key,
        "checked": False,
        "pages": [],
        "rules": [],
        "tables": tables,
        "text_records": text_records,
        "notes": [],
    }


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="The review sheets and the records of the gold set.")
    ap.add_argument("action", choices=("sheets", "draft", "records"))
    ap.add_argument("--links", type=Path, default=Path("outputs/evidence/links.jsonl"))
    ap.add_argument("--mappings", type=Path, default=Path("outputs/mappings/mappings.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/gold"))
    ap.add_argument("--articles", nargs="*", default=sorted(GOLD_ARTICLES))
    args = ap.parse_args(argv)
    links = _read_links(args.links)
    if args.action == "sheets":
        induced = _read_induced(args.mappings)
        for article in args.articles:
            items = links[article]
            doc = load_document(Path(items[0]["path"]), key=article)
            folder = args.out_dir / article
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "review.md").write_text(
                review_sheet(doc, items, induced.get(article, {})), encoding="utf-8"
            )
            print(f"{article}: {len(items)} label rows -> {folder / 'review.md'}")
        return
    if args.action == "draft":
        induced = _read_induced(args.mappings)
        for article in args.articles:
            path = args.out_dir / article / "gold_draft.json"
            items = links[article]
            doc = load_document(Path(items[0]["path"]), key=article)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(draft(doc, items, induced.get(article, {})), ensure_ascii=False, indent=1)
            )
            print(f"{article}: draft -> {path}")
        return
    for article in args.articles:
        path = args.out_dir / article / "gold.json"
        if not path.is_file():
            continue
        gold = json.loads(path.read_text())
        items = links[article]
        doc = load_document(Path(items[0]["path"]), key=article)
        records = gold_records(gold, doc, items[0]["record"].get("references", "") if items else "")
        with (args.out_dir / article / "gold_records.jsonl").open("w", encoding="utf-8") as fh:
            for item in records:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"{article}: {len(records)} gold records (client rows: {len(items)})")


if __name__ == "__main__":
    main()
