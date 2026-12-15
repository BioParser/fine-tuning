"""A vote over the records of more runs of the extraction (stdlib only).

Two training runs of the same model often give different numbers for the same article, and a wrong
number is less often in two runs than a correct number. vote_values keeps a value of a record only
if min_votes runs give the same value (the same taxon, column and value, as evaluate compares them).
On the client rows of the v10 block model (104 articles), the vote of two seeds gives numbers F1
0.678 (one seed 0.628) and value_lenient F1 0.530 (0.492): the precision goes up more than the
recall goes down.

    uv run bioparser-ensemble --predictions outputs/baseline/v10_predictions.jsonl \\
        --runs base base_s2 --min-votes 2 --name vote2 --out outputs/baseline/vote2.jsonl

--evidence then keeps only the records with evidence in the article (evidence.linked_records).

The predictions file has one line for each run, fold and article:
{"run": ..., "fold": ..., "article": ..., "records": [...]}.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .contextfields import article_context_fields
from .coverage import VALUE_COLUMNS
from .document import Document, load_document
from .evaluate import TRAIT, _field, _norm, _taxon
from .evidence import index_document, linked_records, load_article_paths
from .names import accepted_name, article_text, derive_fields
from .records import CellRecord, pool_records
from .taxonnames import article_taxon_names, correct_table_taxa
from .traitnames import article_trait_names
from .validate import add_warnings

Record = Mapping[str, str]
Records = Sequence[Record]
Fact = tuple[str, str, str]  # (taxon, column, value), in the normalized form of evaluate

# The fields of a record that vote_context votes on (not the taxon, the trait and the values: they
# define the record)
CONTEXT_COLUMNS = (
    "verbatimTraitUnit",
    "statisticalMethod",
    "sex",
    "lifeStage",
    "verbatimLocality",
    "associatedReferences",
)
_SIGNATURE_VALUE_COLUMNS = (
    "verbatimTraitValue",
    "measurementValue_min",
    "measurementValue_max",
    "dispersion",
    "individualCount",
)


def _signature(record: Mapping[str, str]) -> tuple[str, str, tuple[str, ...]]:
    """The taxon, normalized trait, and all numeric value columns of a record."""
    vals = tuple(_field(record, c) for c in _SIGNATURE_VALUE_COLUMNS)
    return _taxon(record), _norm(record.get(TRAIT, "")), vals


def vote_context(kept: Sequence[Mapping[str, str]], outputs: Sequence[Records]) -> list[dict[str, str]]:
    """The kept records, each context field (CONTEXT_COLUMNS) set to the value of most of the records
    of the outputs with the same taxon, trait and numeric values (voting on normalized/canonicalized
    values; a tie keeps the value of the record; an empty field counts as a value)."""
    pool: dict[tuple[str, str, tuple[str, ...]], list[Mapping[str, str]]] = defaultdict(list)
    for output in outputs:
        for record in output:
            pool[_signature(record)].append(record)
    result = []
    for record in kept:
        new = dict(record)
        same = pool.get(_signature(record), [])
        for column in CONTEXT_COLUMNS:
            norm_counts: Counter[str] = Counter()
            raw_by_norm: dict[str, Counter[str]] = defaultdict(Counter)
            for r in same:
                raw = r.get(column, "")
                key = _field(r, column) if raw else ""
                norm_counts[key] += 1
                raw_by_norm[key][raw] += 1
            if not norm_counts:
                continue
            cur_raw = record.get(column, "")
            cur_key = _field(record, column) if cur_raw else ""
            best_key, n = norm_counts.most_common(1)[0]
            if n > norm_counts[cur_key]:
                if best_key:
                    new[column] = raw_by_norm[best_key].most_common(1)[0][0]
                else:
                    new.pop(column, None)
        result.append(new)
    return result


def _facts(record: Record) -> list[tuple[str, Fact]]:
    """The value columns of a record and their facts."""
    taxon = _taxon(record)
    return [(c, (taxon, c, v)) for c in VALUE_COLUMNS if (v := _field(record, c))]


def vote_values(runs: Sequence[Sequence[Record]], min_votes: int) -> list[dict[str, str]]:
    """The records of the runs of one article, with only the values that min_votes runs give.

    A fact that a run gives k times counts k times in that run. The number of the kept copies of a
    fact is the min_votes-th largest count of the runs: with the counts 2, 1 and 0, and min_votes 2,
    one copy stays. The records come from the runs in their sequence. Each record keeps its values
    with a vote that no earlier record used, and loses its other values. A record without a value
    does not stay. The other fields (taxon, trait, unit, sex) are those of the record.
    """
    if not 1 <= min_votes <= len(runs):
        raise ValueError(f"min_votes must be 1 to {len(runs)}, not {min_votes}")
    counts = [Counter(fact for record in run for _, fact in _facts(record)) for run in runs]
    left: Counter[Fact] = Counter()
    for fact in set().union(*counts):
        votes = sorted((c[fact] for c in counts), reverse=True)
        if votes[min_votes - 1]:
            left[fact] = votes[min_votes - 1]
    out: list[dict[str, str]] = []
    for run in runs:
        for record in run:
            kept = dict(record)
            values = 0
            for column, fact in _facts(record):
                if left[fact] > 0:
                    left[fact] -= 1
                    values += 1
                else:
                    kept[column] = ""
            if values:
                out.append({k: v for k, v in kept.items() if v})
    return out


TAXON_KEY = "_taxon_key"  # A record whose scientificName is only the key of the vote


def drop_taxon_keys(records: Sequence[Record]) -> list[dict[str, str]]:
    """The records without the keys of with_taxon_keys: maptask.derive_fields later gives
    scientificName and taxonRank from the name that the record has at the end."""
    out = []
    for record in records:
        kept = dict(record)
        if kept.pop(TAXON_KEY, None):
            kept.pop("scientificName", None)
        out.append(kept)
    return out


def with_taxon_keys(runs: Sequence[Sequence[Record]], text: str) -> list[list[Record]]:
    """The records of the runs with the accepted name of their taxon (maptask.accepted_name) as
    scientificName, if the text of the article gives it. Then the vote counts one taxon in all its
    forms: "S. uralensis" (a model that learned the names of the article) and "Sylvaemus uralensis"
    (a model that learned the names of the delivered labels). A record with such a key also gets
    TAXON_KEY, so drop_taxon_keys can remove the key after the vote."""
    names: dict[str, str] = {}
    out: list[list[Record]] = []
    for run in runs:
        records: list[Record] = []
        for record in run:
            verbatim = record.get("verbatimScientificName", "")
            if verbatim and not record.get("scientificName"):
                if verbatim not in names:
                    names[verbatim] = accepted_name(verbatim, text)
                if names[verbatim]:
                    record = {**record, "scientificName": names[verbatim], TAXON_KEY: "1"}
            records.append(record)
        out.append(records)
    return out


def _trait_lines(members: list[int], items: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    """The members of a group of specimen records by their trait line: by the row of their first value
    cell, or, if each row has only one of them (the traits in the columns), by the column."""

    def split(axis: int) -> list[list[int]]:
        out: dict[int, list[int]] = {}
        for member, item in zip(members, items, strict=True):
            cells = list(item.get("cells") or [])
            out.setdefault(int(cells[0][axis]) if cells else -1, []).append(member)
        return list(out.values())

    rows = split(0)
    return rows if any(len(line) > 1 for line in rows) else split(1)


def pool_specimen_items(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The client rule for tables of specimens (docs/annotation.md section 6) on the records of the block
    model: the records of single specimens of one table with the same other fields become one summary
    record (tables.pool_records: the mean, the sample SD, the minimum, the maximum, n, the warning
    "calculated from n specimen values", and all the specimen cells as evidence).

    Only the records with individualCount "1" (written by the model) and a table as evidence are
    specimen records; a record with a range, a dispersion or a statistic is not one. A group of one
    specimen, or a group with a value that is not a number, stays as it is. The other records do not
    change. A pooled record takes the place of the first record of its group.
    """
    groups: dict[tuple[Any, ...], list[int]] = {}
    for i, item in enumerate(items):
        record = item["record"]
        if record.get("individualCount") == "1" and item.get("table"):
            key = (
                item["table"],
                tuple(
                    sorted(
                        (k, v)
                        for k, v in record.items()
                        if k not in ("verbatimTraitValue", "individualCount") and v
                    )
                ),
            )
            groups.setdefault(key, []).append(i)
    # A group must be on one trait line: the specimens of one trait are in one row (the traits in the
    # rows) or in one column (the traits in the columns). Two traits with the same label stay apart.
    lines: list[list[int]] = []
    for members in groups.values():
        lines += _trait_lines(members, [items[j] for j in members])
    groups = {(n,): line for n, line in enumerate(lines)}
    first = {members[0]: members for members in groups.values()}
    grouped = {i for members in groups.values() for i in members}
    out: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        if i not in grouped:
            out.append(dict(item))
            continue
        if i not in first:
            continue
        specimens = [
            CellRecord(
                dict(items[j]["record"]),
                items[j]["table"],
                items[j]["page"],
                tuple(tuple(c) for c in items[j]["cells"]),
                items[j]["text"],
            )
            for j in first[i]
        ]
        for rec in pool_records(specimens, [0] * len(specimens)):
            out.append(
                {
                    "record": rec.record,
                    "page": rec.page,
                    "table": rec.table,
                    "cells": rec.cells,
                    "text": rec.text,
                }
            )
    return out


def enrich_article_items(
    items: list[dict[str, Any]],
    doc: Document,
    text: str | None = None,
    *,
    table_taxa: bool = False,
    context: bool = False,
    pool: bool = False,
    dedupe: bool = True,
    warnings: bool = True,
) -> list[dict[str, Any]]:
    """Shared block-to-ETS item enrichment pipeline: align table taxa/trait/taxon names, derive
    ``scientificName``/``traitName``, optionally refine context fields, pool single-specimen rows,
    drop duplicate place records, and attach validation warnings."""
    article = text if text is not None else article_text(doc)
    if table_taxa:
        correct_table_taxa(items, doc)
    article_trait_names(items, doc, article)
    taxon_hints = article_taxon_names(items, doc)
    derive_fields(items, article, hints=taxon_hints)
    if context:
        article_context_fields(items, doc, text=article)
    if pool:
        items = pool_specimen_items(items)
    if dedupe:
        items = drop_repeated_items(items)
    if warnings:
        add_warnings(items, article)
    return items


def article_items(
    doc: Document,
    runs: Sequence[Sequence[Record]],
    min_votes: int,
    *,
    pool: bool = False,
    table_taxa: bool = False,
    context: bool = False,
    context_vote: bool = False,
) -> list[dict[str, Any]]:
    """The records of one article from the records of more runs of the block model, with their
    evidence ({"record", "page", "table", "cells", "text"}, as maptask.result_records):

    1. vote_values: the values that min_votes runs give, with the accepted names of the taxa
       (with_taxon_keys), so that the forms of one name count together. With context_vote, each context
       field of a kept record is the value of most member records of its fact (vote_context).
    2. evidence.linked_records: only the records with a place in the article, with that place (the
       page, and the table cells or the sentence).
    3. enrich_article_items: optional table_taxa, traitnames/taxonnames alignment, derive_fields,
       optional context fields & specimen pooling, drop_repeated_items, and validate.add_warnings.
    """
    text = article_text(doc)
    keyed = with_taxon_keys(runs, text)
    kept = vote_values(keyed, min_votes)
    if context_vote:  # Each context field: the value of most member records with the same taxon, trait, value
        kept = vote_context(kept, keyed)
    records = drop_taxon_keys(kept)
    items: list[dict[str, Any]] = [
        {"record": dict(r), "page": e.page, "table": e.table, "cells": e.cells, "text": e.quote}
        for r, e in linked_records(records, index_document(doc))
    ]
    return enrich_article_items(
        items,
        doc,
        text,
        table_taxa=table_taxa,
        context=context,
        pool=pool,
        dedupe=True,
        warnings=True,
    )


def drop_repeated_items(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The records without a record that repeats an earlier one in all its fields and in its evidence (the
    same cells, or the same sentence): one fact that the model wrote two times (evidence.link_records
    gives such a record the place of the first). Records with the same fields at other places (two
    specimens with the same value) stay."""
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for item in items:
        place = (item.get("table", ""), tuple(tuple(c) for c in item.get("cells", ())), item.get("text", ""))
        key = (tuple(sorted(item["record"].items())), place)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def read_runs(path: Path, names: Sequence[str]) -> dict[str, dict[tuple[int, str], list[dict[str, str]]]]:
    """The records of each run of a predictions file, by (fold, article)."""
    out: dict[str, dict[tuple[int, str], list[dict[str, str]]]] = {n: defaultdict(list) for n in names}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            if item["run"] in out:
                out[item["run"]][(int(item["fold"]), item["article"])] += item["records"]
    for name, items in out.items():
        if not items:
            raise SystemExit(f"{path}: no records of the run {name!r}")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="A vote over the records of more runs (vote_values).")
    ap.add_argument("--predictions", type=Path, nargs="+", required=True, help="the files of the runs")
    ap.add_argument("--runs", nargs="+", required=True, help="the names of the runs in the files")
    ap.add_argument("--min-votes", type=int, default=2)
    ap.add_argument("--name", required=True, help="the run name of the result")
    ap.add_argument("--out", type=Path, required=True, help="the predictions file of the result")
    ap.add_argument(
        "--evidence",
        action="store_true",
        help="after the vote, keep only the records with evidence in the article (evidence.linked_records)",
    )
    ap.add_argument(
        "--extract-form",
        action="store_true",
        help="the records of bioparser-extract (article_items): the vote, the evidence, the names of the"
        " article, scientificName and traitName, and the warnings. The scores of bioparser-map-score then"
        " measure the delivered output",
    )
    ap.add_argument(
        "--pool-specimens",
        action="store_true",
        help="with --extract-form: one summary record for the single specimens of each group of a table"
        " (pool_specimen_items, the client rule for tables of specimens)",
    )
    ap.add_argument(
        "--table-taxa",
        action="store_true",
        help="with --extract-form: the taxon of a table value from the labels of its cells, if the model"
        " wrote another taxon (taxonnames.correct_table_taxa)",
    )
    ap.add_argument(
        "--context-fields",
        action="store_true",
        help="with --extract-form: sex, lifeStage and statisticalMethod from the evidence of each record"
        " (contextfields.article_context_fields, the client rules)",
    )
    ap.add_argument(
        "--context-vote",
        action="store_true",
        help="with --extract-form: each context field (unit, statistic, sex, life stage, locality, source) of"
        " a kept record is the value of most member records of its fact (selection.vote_context)",
    )
    ap.add_argument(
        "--links",
        type=Path,
        default=Path("outputs/evidence/links.jsonl"),
        help="the parsed article of each article id (--evidence, --extract-form)",
    )
    args = ap.parse_args(argv)
    runs: dict[str, dict[tuple[int, str], list[dict[str, str]]]] = {}
    for path in args.predictions:
        names = [n for n in args.runs if n not in runs]
        with path.open(encoding="utf-8") as fh:
            present = {json.loads(line)["run"] for line in fh}
        runs.update(read_runs(path, [n for n in names if n in present]))
    missing = [n for n in args.runs if n not in runs]
    if missing:
        raise SystemExit(f"runs not in the files: {missing}")
    keys = sorted(set().union(*(set(r) for r in runs.values())))
    paths: dict[str, Path] = load_article_paths(args.links) if (args.evidence or args.extract_form) else {}
    written: Counter[str] = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for fold, article in keys:
            if (args.evidence or args.extract_form) and article not in paths:
                raise SystemExit(f"{args.links}: no parsed file of the article {article}")
            member_records = [runs[n].get((fold, article), []) for n in args.runs]
            if args.extract_form:
                doc = load_document(paths[article], key=article)
                items = article_items(
                    doc,
                    member_records,
                    args.min_votes,
                    pool=args.pool_specimens,
                    table_taxa=args.table_taxa,
                    context=args.context_fields,
                    context_vote=args.context_vote,
                )
                records = [item["record"] for item in items]
                written["votes"] += len(vote_values(member_records, args.min_votes))
            else:
                records = vote_values(member_records, args.min_votes)
            if args.evidence and not args.extract_form:
                index = index_document(load_document(paths[article], key=article))
                linked = linked_records(records, index)
                written["records without evidence"] += len(records) - len(linked)
                records = [dict(r) for r, _ in linked]
            item: dict[str, Any] = {"run": args.name, "fold": fold, "article": article, "records": records}
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            written["articles"] += 1
            written["records"] += len(records)
    dropped = f", {written['records without evidence']} without evidence dropped" if args.evidence else ""
    if args.extract_form:
        dropped = f", {written['votes'] - written['records']} without evidence dropped (the extract form)"
    print(f"{args.out}: {written['articles']} articles, {written['records']} records ({args.name}){dropped}")


if __name__ == "__main__":
    main()
