"""The mapping task: the model reads one table and writes its mapping (plan v2, Phase 2.7; stdlib only).

The input of the model is one table of the document model with the index of each row and column
(tables.table_text), its caption and footnotes, the title of the article, and the definitions of the
abbreviations of the table (blocks.definitions). The output is one JSON mapping (tables.py). Code then
expands the mapping into records, so each value comes from its cell.

A table that continues the table before it (on the next page) with the taxa in its rows gets the
mapping of the first table: the same trait columns and the same fields from the cells of each row.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .blocks import definitions, is_abbreviation
from .document import Document, Table
from .tables import (
    GroupLine,
    MappingError,
    TableMapping,
    check_mapping,
    clean_cell,
    is_empty_cell,
    mapping_from_json,
    table_text,
)

MAPPING_PROMPT_VERSION = "map-v1"
MAX_DEFINITION_CHARS = 2_500
MAX_CELL_CHARS = 60

SYSTEM_PROMPT = """You read one table of a scientific article about mammals. Write a JSON mapping that tells where the table has trait values of animals. A program then copies the values from the cells. Write only the JSON object.

Keys of the mapping:
- "table": the table id.
- "records": false if the table has no trait values of animals (for example localities, GenBank numbers, test statistics, correlations, PCA loadings). Then write no other keys.
- "traits_in": "rows" if each trait is a row and each taxon or group is a column. "columns" if each trait is a column and each taxon or specimen is a row.
- "template": the form of the value cells. Slots: {mean} {sd} {min} {max} {n}, {_} for a number to skip, {text} for a text value. Example: "{mean} ± {sd} ({min}-{max})".
- "fields": the values for all the records of the table: "unit", "stat" ("SD" or "SE"), "sex", "stage", "locality", "source" ("Original study" for measurements of this article, else the cited source), "taxon" (if the table has one taxon).
- "groups": the columns (traits_in "rows") or the rows (traits_in "columns") with values. Each group: {"index": i, "taxon": "Genus species", "sex": "Male", "n": "12", ...}. For many rows: {"lines": [first, last], "from": {"taxon": 0, "sex": 1}}: each line takes its taxon from the cell in column 0 (rows) or row 0 (columns).
- "traits": each trait: {"index": i, "trait": "the trait name", "unit": "mm"}. Optional "template" for a trait whose cells have another form. A trait with values in more cells: "cells": [[i, "{mean}"], [i, "{sd}", 1]] (index, template, offset on the group axis).

Rules:
- Use the index of the rows (r) and columns (c) of the table.
- Write the full genus name for an abbreviated name ("M. ater" -> "Myotis ater") when the article gives it.
- Write the trait name as the article defines it, with its abbreviation: "greatest length of skull (GLS)".
- Only cells with trait values. Do not calculate values."""

EXAMPLES: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "Article: A new species of Myotis from Somewhere\n"
        "Table T2 (page 4), section: Results\n"
        "Caption: Table 2. External measurements (mm) of Myotis species: mean ± SD (min-max).\n"
        "Definitions: FA = forearm length. GLS = greatest length of skull.\n\n"
        "   | c0 | c1 | c2\n"
        "r0 |  | M. ater (n = 12) | M. nigra (n = 7)\n"
        "r1 | FA | 40.1 ± 1.2 (38.0-42.3) | 41.5 ± 1.1 (39.9-43.0)\n"
        "r2 | GLS | 15.2 ± 0.4 (14.6-15.9) | 15.9 ± 0.3 (15.4-16.3)",
        {
            "table": "T2",
            "traits_in": "rows",
            "template": "{mean} ± {sd} ({min}-{max})",
            "fields": {"unit": "mm", "stat": "SD", "source": "Original study"},
            "groups": [
                {"index": 1, "taxon": "Myotis ater", "n": "12"},
                {"index": 2, "taxon": "Myotis nigra", "n": "7"},
            ],
            "traits": [
                {"index": 1, "trait": "forearm length (FA)"},
                {"index": 2, "trait": "greatest length of skull (GLS)"},
            ],
        },
    ),
    (
        "Article: Body size of bats\n"
        "Table T1 (page 3), section: Methods\n"
        "Caption: Table 1. Body mass of bats from the literature.\n\n"
        "   | c0 | c1 | c2 | c3\n"
        "r0 | Species | Sex | Body mass (g) | Source\n"
        "r1 | Myotis ater | F | 12.5 | Doe 2001\n"
        "r2 | Myotis nigra | M | 13.4 | Roe 1999\n"
        "r3 | Myotis alba | M | 11.9 | Doe 2001",
        {
            "table": "T1",
            "traits_in": "columns",
            "template": "{mean}",
            "groups": [{"lines": [1, 3], "from": {"taxon": 0, "sex": 1, "source": 3}}],
            "traits": [{"index": 2, "trait": "Body mass", "unit": "g"}],
        },
    ),
    (
        "Article: Phylogeny of Myotis\n"
        "Table T3 (page 6), section: Methods\n"
        "Caption: Table 3. GenBank accession numbers of the specimens.\n\n"
        "   | c0 | c1 | c2\n"
        "r0 | Species | Voucher | Cyt b\n"
        "r1 | Myotis ater | ABC 123 | KF778166",
        {"table": "T3", "records": False},
    ),
)


def table_definitions(doc: Document, table: Table, max_chars: int = MAX_DEFINITION_CHARS) -> str:
    """The sentences of the article that define the abbreviations of the table ("FA = forearm length")."""
    text = "\n".join(b.text for b in doc.body() if b.type in ("text", "page_footnote"))
    text += "\n" + "\n".join([table.caption, *table.footnotes])
    found = definitions(text)
    tokens = {tok for cell in table.cells() for tok in re.findall(r"[A-Za-z][A-Za-z0-9]*", cell.text)}
    out: list[str] = []
    size = 0
    for abbreviation in sorted(tokens):
        if not is_abbreviation(abbreviation) or abbreviation not in found:
            continue
        sentence = min(found[abbreviation], key=len)
        if sentence in out:
            continue
        if size + len(sentence) > max_chars:
            break
        out.append(sentence)
        size += len(sentence) + 1
    return " ".join(out)


def table_message(doc: Document, table: Table, first: Table | None = None) -> str:
    """The user message for one table. first: the table that this table continues (its header rows)."""
    lines = [f"Article: {doc.title}"] if doc.title else []
    lines.append(f"Table {table.id} (page {table.block.page}), section: {table.block.section or '-'}")
    if table.caption:
        lines.append(f"Caption: {table.caption}")
    if first is not None:
        lines.append(f"This table continues table {first.id}. Its caption: {first.caption or '-'}")
    if table.footnotes:
        lines.append(f"Footnotes: {' '.join(table.footnotes)}")
    if defs := table_definitions(doc, table):
        lines.append(f"Definitions: {defs}")
    return "\n".join(lines) + "\n\n" + table_text(table, MAX_CELL_CHARS)


def mapping_messages(
    doc: Document, table: Table, first: Table | None = None, *, examples: bool = True
) -> list[dict[str, str]]:
    """The messages of the mapping task. examples=False for a trained model (the training has no examples)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user, answer in EXAMPLES if examples else ():
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)})
    messages.append({"role": "user", "content": table_message(doc, table, first)})
    return messages


def parse_output(text: str, table_id: str) -> tuple[dict[str, Any] | None, str]:
    """The JSON mapping in the model output, and an error message ("" if there is no error).

    The output can have a code fence or text around the JSON object: the first complete object counts.
    """
    start = text.find("{")
    if start < 0:
        return None, "no JSON object"
    decoder = json.JSONDecoder()
    try:
        data, _ = decoder.raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        return None, f"not JSON: {exc.msg}"
    if not isinstance(data, dict):
        return None, "not a JSON object"
    data.setdefault("table", table_id)
    return data, ""


@dataclass
class TableResult:
    table: str
    output: str = ""  # The model output ("" for a mapping from the table before)
    mapping: dict[str, Any] | None = None
    error: str = ""
    from_table: str = ""  # The table whose mapping this table uses (a continued table)
    seconds: float = 0.0
    new_tokens: int = 0
    records: list[dict[str, Any]] = field(default_factory=list)


_EMPTY_VALUES = frozenset({"", "n/a", "na", "none", "null", "-", "unknown?", "not stated", "not given"})
_INDEX = re.compile(r"^\s*[rc]?\s*(\d+)\s*$", re.IGNORECASE)


def _value(value: Any) -> Any:
    """None for an empty value ("N/A", null); an index "c3" or "r2" as the number."""
    if value is None or (isinstance(value, str) and value.strip().casefold() in _EMPTY_VALUES):
        return None
    return value


def _index_value(value: Any) -> Any:
    if isinstance(value, str) and (m := _INDEX.match(value)):
        return int(m.group(1))
    return value


def _clean_fields(fields: Any) -> dict[str, Any]:
    if isinstance(fields, list):  # A list of objects: one object (the first value of a key wins)
        merged: dict[str, Any] = {}
        for item in fields:
            if isinstance(item, Mapping):
                for k, v in item.items():
                    merged.setdefault(k, v)
        fields = merged
    if not isinstance(fields, Mapping):
        return {}
    return {k: v for k, v in fields.items() if _value(v) is not None}


def normalize_model_json(data: Mapping[str, Any]) -> dict[str, Any]:
    """Correct the usual mistakes of a model output before the schema check: a list of field objects,
    "N/A" or null values, an index written as "c3", one object in place of a list."""
    out = dict(data)
    if "fields" in out:
        out["fields"] = _clean_fields(out["fields"])
    for key in ("groups", "traits"):
        items = out.get(key, [])
        if isinstance(items, Mapping):
            items = [items]
        if not isinstance(items, list):
            continue
        clean = []
        for item in items:
            if not isinstance(item, Mapping):
                continue
            item = {k: v for k, v in item.items() if _value(v) is not None}
            if "index" in item:
                item["index"] = _index_value(item["index"])
            if isinstance(item.get("lines"), list):
                item["lines"] = [_index_value(v) for v in item["lines"]]
            if isinstance(item.get("from"), Mapping):
                item["from"] = {k: _index_value(v) for k, v in item["from"].items() if _value(v) is not None}
            if isinstance(item.get("cells"), list):
                item["cells"] = [
                    [_index_value(c[0]), *c[1:]] if isinstance(c, list) and c else c for c in item["cells"]
                ]
            clean.append(item)
        out[key] = clean
    return out


def read_mapping(data: Mapping[str, Any] | None, table: Table) -> tuple[TableMapping | None, str]:
    if data is None:
        return None, "no mapping"
    try:
        mapping = mapping_from_json({**normalize_model_json(data), "table": table.id})
        check_mapping(mapping, table)
    except MappingError as exc:
        return None, str(exc)
    except (TypeError, ValueError, AttributeError, KeyError) as exc:  # The model can write any JSON
        return None, f"bad mapping: {exc}"
    return mapping, ""


def continued_mapping(first_mapping: TableMapping, first: Table, table: Table) -> TableMapping | None:
    """The mapping of a continued table with the taxa in its rows: the trait columns and the fields
    from the cells of the first table, for all the rows of this table that are not a copy of a header
    row of the first table. None if the first mapping does not take the taxon from a cell."""
    if not first_mapping.records:
        return TableMapping(table=table.id, records=False)
    if first_mapping.traits_in != "columns" or table.n_cols != first.n_cols or not first_mapping.groups:
        return None
    template_group = first_mapping.groups[0]
    if "taxon" not in template_group.cells and "taxon" not in first_mapping.fields:
        return None
    header = {
        tuple(clean_cell(c.text) for c in row)
        for row in first.grid[: min(g.index for g in first_mapping.groups)]
    }
    groups = []
    for r, row in enumerate(table.grid):
        texts = tuple(clean_cell(c.text) for c in row)
        if texts in header or all(is_empty_cell(t) for t in texts):
            continue
        groups.append(GroupLine(r, template_group.fields, template_group.cells))
    return TableMapping(
        table=table.id,
        records=bool(groups),
        traits_in=first_mapping.traits_in,
        template=first_mapping.template,
        fields=first_mapping.fields,
        traits=first_mapping.traits,
        groups=groups,
    )


def chain_first(doc: Document, table: Table) -> Table:
    """The first table of a chain of continued tables."""
    while table.continues is not None:
        table = doc.table(table.continues)
    return table


def tables_to_map(doc: Document) -> list[Table]:
    """The tables of the article text with a grid, in the order of the document."""
    return [t for t in doc.tables if t.grid and not t.block.back_matter]


def result_records(mapping: TableMapping, table: Table, *, verbatim: bool = False) -> list[dict[str, Any]]:
    """The records of a mapping, with the rank by rule and the evidence of each record. verbatim: the
    fields as the article writes them (tables.expand)."""
    from .postprocess import infer_taxon_rank
    from .tables import expand

    out = []
    for rec in expand(mapping, table, verbatim=verbatim).records:
        record = dict(rec.record)
        if name := record.get("scientificName") or record.get("verbatimScientificName"):
            record["taxonRank"] = infer_taxon_rank(name)
        out.append(
            {"record": record, "table": rec.table, "page": rec.page, "cells": rec.cells, "text": rec.text}
        )
    return out


MAX_CHAIN_CALLS = 5  # Model calls for the continued tables of one chain without a mapping to continue


def map_article(
    doc: Document, generate: Any, max_new_tokens: int = 2048, *, examples: bool = True
) -> list[TableResult]:
    """Map each table of an article. generate(messages, max_new_tokens) returns an infer.Generation.

    A chain of continued tables (one table over pages) keeps its last valid mapping, and each next table
    of the chain continues it (continued_mapping) when it can. Without such a mapping, the model maps
    at most MAX_CHAIN_CALLS tables of the chain: an article can have hundreds of continued pages.
    """
    results: list[TableResult] = []
    chain_mapping: dict[str, tuple[TableMapping, Table]] = {}  # first table id -> (mapping, its table)
    chain_calls: dict[str, int] = {}
    for table in tables_to_map(doc):
        first = chain_first(doc, table) if table.continues else None
        chain = first.id if first is not None else table.id
        if first is not None and chain in chain_mapping:
            base, base_table = chain_mapping[chain]
            propagated = continued_mapping(base, base_table, table)
            if propagated is not None:
                res = TableResult(table=table.id, mapping=None, from_table=base_table.id)
                if propagated.records:
                    res.records = result_records(propagated, table)
                results.append(res)
                continue
        if first is not None:
            chain_calls[chain] = chain_calls.get(chain, 0) + 1
            if chain_calls[chain] > MAX_CHAIN_CALLS:
                results.append(
                    TableResult(table=table.id, error=f"no mapping to continue in the chain of {chain}")
                )
                continue
        gen = generate(mapping_messages(doc, table, first, examples=examples), max_new_tokens)
        data, error = parse_output(gen.text, table.id)
        mapping, error = read_mapping(data, table) if not error else (None, error)
        res = TableResult(
            table=table.id,
            output=gen.text,
            mapping=data,
            error=error,
            seconds=gen.seconds,
            new_tokens=gen.new_tokens,
        )
        if mapping is not None:
            chain_mapping[chain] = (mapping, table)
            if mapping.records:
                res.records = result_records(mapping, table)
        results.append(res)
    return results


def article_records(results: Sequence[TableResult]) -> list[dict[str, str]]:
    return [r["record"] for res in results for r in res.records]
