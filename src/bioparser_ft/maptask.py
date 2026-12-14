"""The mapping task: the model reads one table and writes its mapping (stdlib only).

The input of the model is one table of the document model, with the index of each row and column
(tables.table_text). It also has the caption, the footnotes and the abbreviation definitions of
the table (abbreviations.definitions), and the title of the article. The
output is one JSON mapping (tables.py). Then code expands the mapping into records, so each value
comes from its cell.

A continued table (on the next page) gets the mapping of the first table if the two tables have the
same columns (continued_mapping).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .abbreviations import definitions, is_abbreviation
from .document import Document, Table
from .postprocess import add_taxon_rank, infer_taxon_rank
from .tables import (
    GroupLine,
    MappingError,
    TableMapping,
    TraitLine,
    check_mapping,
    clean_cell,
    expand,
    is_empty_cell,
    mapping_from_json,
    table_text,
)
from .validate import add_warnings

# map-v2: the fields as the article writes them (docs/annotation.md section 6). Code reads the trait
# name from the label of its line and derives scientificName and traitName; "pool" for specimens.
MAPPING_PROMPT_VERSION = "map-v2"
MAX_DEFINITION_CHARS = 2_500
MAX_CELL_CHARS = 60

SYSTEM_PROMPT = """You read one table of a scientific article about mammals. Write a JSON mapping that tells where the table has trait values of animals. A program then copies the values from the cells. Write only the JSON object.

Keys of the mapping:
- "table": the table id.
- "records": false if the table has no trait values of animals (for example localities, GenBank numbers, test statistics, correlations, PCA loadings). Then write no other keys.
- "traits_in": "rows" if each trait is a row and each taxon or group is a column. "columns" if each trait is a column and each taxon or specimen is a row.
- "template": the form of the value cells. Slots: {mean} {sd} {min} {max} {n}, {_} for a number to skip, {text} for a text value. Example: "{mean} ± {sd} ({min}-{max})".
- "fields": the values for all the records of the table: "taxon" (if the table has one taxon), "unit", "stat" (the word of the article for the dispersion, for example "SD", "SE", "standard deviation"), "sex", "stage", "locality", "n", "source" ("Original study" for the measurements of this article, else the source that the article cites for the values).
- "groups": the columns (traits_in "rows") or the rows (traits_in "columns") with values. Each group: {"index": i, "taxon": "M. ater", "sex": "males", "n": "12"}. A field in a cell of the group line: "from": {"taxon": 0, "sex": 1} (the cell in row 0 and row 1 for a column, or in column 0 and column 1 for a row). Many lines: {"lines": [first, last], "from": {...}}.
- "traits": each trait line: {"index": i}. The program reads the trait name from the label of the line. Add "trait" only if the label is not the name of the trait. Optional: "unit", "template" (cells of another form), "cells": [[i, "{mean}"], [i, "{sd}", 1]] (index, template, offset on the group axis) for a trait with values in more cells, "from": {"n": 1} for a field in a cell of the trait line.
- "pool": true for a table of single specimens (each group is one specimen, and the table gives no mean): the program calculates the summary of the specimens of each taxon, sex and group.

Rules:
- Use the index of the rows (r) and columns (c) of the table.
- Copy each text as the article writes it: "M. ater" stays "M. ater", "males" stays "males". Do not translate or complete a value.
- If a table gives both the values of single specimens and their mean, map only the lines of the means.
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
                {"index": 1, "taxon": "M. ater", "n": "12"},
                {"index": 2, "taxon": "M. nigra", "n": "7"},
            ],
            "traits": [{"index": 1}, {"index": 2}],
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
            "traits": [{"index": 2, "unit": "g"}],
        },
    ),
    (
        "Article: Bats of a cave\n"
        "Table T4 (page 5), section: Results\n"
        "Caption: Table 4. Measurements (mm) of the specimens of Myotis ater.\n\n"
        "   | c0 | c1 | c2 | c3\n"
        "r0 |  | MZUSP 1 | MZUSP 2 | MZUSP 3\n"
        "r1 | Sex | ♂ | ♂ | ♀\n"
        "r2 | FA | 40.1 | 41.3 | 39.0\n"
        "r3 | GLS | 15.2 | 15.6 | 14.9",
        {
            "table": "T4",
            "traits_in": "rows",
            "template": "{mean}",
            "pool": True,
            "fields": {"taxon": "Myotis ater", "unit": "mm", "n": "1", "source": "Original study"},
            "groups": [{"lines": [1, 3], "from": {"sex": 1}}],
            "traits": [{"index": 2}, {"index": 3}],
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


def _body_definitions(doc: Document) -> dict[str, tuple[str, ...]]:
    """Definitions of the body text of an article, cached on the Document (no global memory leak)."""
    cached: dict[str, tuple[str, ...]] | None = doc._cache.get("body_definitions")
    if cached is None:
        body = "\n".join(b.text for b in doc.body() if b.type in ("text", "page_footnote"))
        cached = {abbreviation: tuple(found) for abbreviation, found in definitions(body).items()}
        doc._cache["body_definitions"] = cached
    return cached


def table_definitions(doc: Document, table: Table, max_chars: int = MAX_DEFINITION_CHARS) -> str:
    """The sentences of the article that define the abbreviations of the table ("FA = forearm length")."""
    # definitions splits the text at each line break, so the body and the caption can go separately
    found = {abbreviation: list(s) for abbreviation, s in _body_definitions(doc).items()}
    for abbreviation, sentences in definitions("\n".join([table.caption, *table.footnotes])).items():
        found.setdefault(abbreviation, []).extend(sentences)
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
    except RecursionError:  # A very deep nesting of brackets
        return None, "not JSON: too deep"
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
    first_error: str = ""  # The error of the first output, when the model wrote a second one (retry)


# Omit "na" so real trait abbreviations such as "NA" (Nasal Aperture) are not deleted.
_EMPTY_VALUES = frozenset({"", "n/a", "none", "null", "-", "unknown?", "not stated", "not given"})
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
    """Correct the usual mistakes of a model output before the schema check. The mistakes are a list
    of field objects, "N/A" or null values, an index such as "c3", and one object in place of a list."""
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
            if key == "traits" and "offset" in item and "index" in item and "cells" not in item:
                # {"index": 2, "template": "{min}", "offset": 1}: one cell with an offset
                item["cells"] = [
                    [item.pop("index"), item.pop("template", ""), _index_value(item.pop("offset"))]
                ]
            clean.append(item)
        out[key] = clean
    return out


def read_output(text: str, table: Table) -> tuple[dict[str, Any] | None, TableMapping | None, str]:
    """The JSON of a model output, its mapping (None if it is not valid for the table) and the error
    message ("" if there is no error): parse_output, then read_mapping."""
    data, error = parse_output(text, table.id)
    if error:
        return data, None, error
    mapping, error = read_mapping(data, table)
    return data, mapping, error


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
    """The mapping of a continued table, from the mapping of the first table of its chain.

    The taxa in the rows: each row of this table is a group, with the trait columns and the fields of
    the first mapping. A copy of a header row of the first table is not a group. If the first mapping
    does not take the taxon from a cell, the result is None. The traits in the rows: _continued_rows.
    The result is also None if the two tables do not have the same number of columns.
    """
    if not first_mapping.records:
        return TableMapping(table=table.id, records=False)
    if table.n_cols != first.n_cols or not first_mapping.groups:
        return None
    if first_mapping.traits_in == "rows":
        return _continued_rows(first_mapping, first, table)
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
        groups.append(
            GroupLine(
                r,
                template_group.fields,
                template_group.cells,
                template_group.template,
                template_group.extra,
            )
        )
    return TableMapping(
        table=table.id,
        records=bool(groups),
        traits_in=first_mapping.traits_in,
        template=first_mapping.template,
        fields=first_mapping.fields,
        traits=first_mapping.traits,
        groups=groups,
        pool=first_mapping.pool,
    )


def _continued_rows(first_mapping: TableMapping, first: Table, table: Table) -> TableMapping | None:
    """The traits in the rows: each row of the continued table is a trait. It has the cells of the
    traits of the first mapping (the same templates and offsets), and its label is its name. The
    group columns are the same, with their fields from the cells of the first table. The trait fields
    that all the traits of the first mapping have (for example the unit) stay. The result is None if
    the traits of the first mapping have different cells, or cells in more than one row."""
    patterns = {
        tuple((index - t.cells[0][0], tpl, off) for index, tpl, off in t.cells) for t in first_mapping.traits
    }
    if len(patterns) != 1:
        return None
    pattern = patterns.pop()
    if any(step for step, _, _ in pattern):
        return None
    groups = []
    for g in first_mapping.groups:
        fields = dict(g.fields)
        for key, index in g.cells.items():
            if text := clean_cell(first.text_at(index, g.index)):
                fields[key] = text
        groups.append(GroupLine(g.index, fields, {}, g.template, g.extra))
    common = dict(first_mapping.traits[0].fields)
    for trait in first_mapping.traits[1:]:
        common = {k: v for k, v in common.items() if trait.fields.get(k) == v}
    for key in ("trait", "traitname"):
        common.pop(key, None)
    first_trait = min(t.cells[0][0] for t in first_mapping.traits)
    first_group = min(g.index for g in first_mapping.groups)
    header = {tuple(clean_cell(c.text) for c in row) for row in first.grid[:first_trait]}
    traits = []
    for r, row in enumerate(table.grid):
        texts = tuple(clean_cell(c.text) for c in row)
        if texts in header or all(is_empty_cell(x) for x in texts[first_group:]):
            continue
        traits.append(TraitLine(tuple((r, tpl, off) for _, tpl, off in pattern), common))
    return TableMapping(
        table=table.id,
        records=bool(traits),
        traits_in="rows",
        template=first_mapping.template,
        fields=first_mapping.fields,
        traits=traits,
        groups=groups,
        pool=first_mapping.pool,
    )


def chain_first(doc: Document, table: Table) -> Table:
    """The first table of a chain of continued tables (cycle-safe)."""
    seen: set[str] = {table.id}
    while table.continues is not None and table.continues not in seen:
        seen.add(table.continues)
        table = doc.table(table.continues)
    return table


def tables_to_map(doc: Document) -> list[Table]:
    """The tables of the article text with a grid, in the order of the document."""
    return [t for t in doc.tables if t.grid and not t.block.back_matter]


def result_records(mapping: TableMapping, table: Table) -> list[dict[str, Any]]:
    """The records of a mapping in the verbatim form (tables.expand), with the rank by rule and the
    evidence of each record. A mapping with "records": false gives no records."""
    out = []
    for rec in expand(mapping, table, verbatim=True).records:
        record = dict(rec.record)
        add_taxon_rank(record)
        out.append(
            {"record": record, "table": rec.table, "page": rec.page, "cells": rec.cells, "text": rec.text}
        )
    return out


# Words of open nomenclature: they stay in a name, and the search for the full name skips them
_QUALIFIERS = frozenset({"cf.", "aff.", "sp.", "spp.", "ssp.", "nov.", "nr."})
_ABBREVIATED_WORD = re.compile(r"[A-Z][a-z]?\.|[a-z]\.")  # "M." "Ch." (a genus), "p." (a species)
NEW_NAME = re.compile(
    r"\s+(?:sp\.?\s*nov\.?|n\.\s*sp\.?|sp\.\s*n\.?)$", re.IGNORECASE
)  # "sp. nov." after a new name
_DOMINANCE_RATIO = 3  # Dominant candidate ratio in article text when disambiguating synonyms


def _pick_candidate(counts: Counter[str], hint_word: str = "") -> str:
    if not counts:
        return ""
    if len(counts) == 1:
        return next(iter(counts))
    if hint_word and hint_word in counts:
        return hint_word
    (first, n1), (_, n2) = counts.most_common(2)
    if n1 >= _DOMINANCE_RATIO * n2:
        return first
    return ""


def accepted_name(verbatim: str, text: str, *, hint: str = "") -> str:
    """scientificName for a verbatim name: each abbreviated word in full ("M. ater" -> "Myotis ater").
    The full words come from the text of the article. When multiple full words match (e.g., an
    historical synonym mentioned once in synonymy), `hint` (e.g. the model's pre-replacement full
    name) or a >=3x frequency dominance in `text` disambiguates; true ties still return "". A new
    name loses "sp. nov.", while other open-nomenclature qualifiers ("cf.") stay."""
    words = verbatim.split()
    hint_words = NEW_NAME.sub("", " ".join(hint.split())).split() if hint else []
    out = list(words)
    for i, word in enumerate(words):
        if not _ABBREVIATED_WORD.fullmatch(word):
            continue
        stem = re.escape(word[:-1])
        after = next((w for w in words[i + 1 :] if w.casefold() not in _QUALIFIERS), "")
        skip = r"(?:(?:cf|aff)\.\s+)?"
        found: Counter[str] = Counter()
        if after and not _ABBREVIATED_WORD.fullmatch(after):
            found = Counter(
                m.group(1) for m in re.finditer(rf"\b({stem}[a-z]+)\s+{skip}{re.escape(after)}\b", text)
            )
        if not found and after:  # The next word is abbreviated too ("Ch. p. hilgerti"), or not in the text
            found = Counter(
                m.group(1)
                for m in re.finditer(
                    rf"\b({stem}[a-z]+)\s+{skip}{re.escape(after.rstrip('.'))}[a-z]*\b", text
                )
            )
        if not found and i > 0:  # A species after its genus: "Chlorocebus p." -> "Chlorocebus pygerythrus"
            found = Counter(
                m.group(1) for m in re.finditer(rf"\b{re.escape(out[i - 1])}\s+({stem}[a-z]+)\b", text)
            )
        hint_word = (
            hint_words[i] if i < len(hint_words) and not _ABBREVIATED_WORD.fullmatch(hint_words[i]) else ""
        )
        chosen = _pick_candidate(found, hint_word)
        if not chosen:
            return ""
        out[i] = chosen
    return NEW_NAME.sub("", " ".join(out))


# Words before a name that are not part of it: "we measured the forearm length (FA)", "by subtracting
# the tail length (TL)". Words of a name can be prepositions too: "distance from P4 to M3".
_VERB_WORDS = frozenset(
    {"we", "measured", "measure", "measuring", "measurements", "were", "was", "are", "is", "as"}
    | {"include", "included", "includes", "including", "following", "taken", "recorded", "estimated"}
    | {"estimate", "subtracting", "subtracted", "calculated", "calculating", "obtained", "using", "used"}
    | {"defined", "named", "called"}
)
_LEAD_WORDS = frozenset({"the", "a", "an", "and", "or", "of", "from", "by", "with", "also", "to", "in"})
_MEASUREMENT_WORD = re.compile(
    r"(?i)length|breadth|width|height|depth|mass|weight|diameter|distance|span|frequency|duration"
)


def _trim_name(phrase: str) -> str:
    words = phrase.split()
    cut = max((i + 1 for i, w in enumerate(words) if w.casefold() in _VERB_WORDS), default=0)
    words = words[cut:]
    while words and words[0].casefold() in _LEAD_WORDS:
        words = words[1:]
    return " ".join(words)


def _label_pattern(label: str) -> str:
    """The regex of a label in the text: all dashes match, and "³" matches "3" and "^3"."""
    out = []
    for ch in label:
        if ch in "-–—−":
            out.append("[-–—−]")
        elif ch in "⁰¹²³⁴⁵⁶⁷⁸⁹":
            digit = "⁰¹²³⁴⁵⁶⁷⁸⁹".index(ch)
            out.append(rf"(?:\^?{digit}|{ch})")
        elif ch in "₀₁₂₃₄₅₆₇₈₉":
            digit = "₀₁₂₃₄₅₆₇₈₉".index(ch)
            out.append(rf"(?:_?{digit}|{ch})")
        else:
            out.append(re.escape(ch))
    return "".join(out)


_PAREN_NAME_BEFORE = re.compile(r"([A-Za-z][A-Za-z\- ]{2,80}?)\s*$")
_LIST_DELIM_BEFORE = re.compile(r"(?:^|[;\n.(]\s*|,\s+)$")


def _word_boundary_before(text: str, pos: int) -> bool:
    return pos == 0 or not (text[pos - 1].isascii() and text[pos - 1].isalnum())


def defined_trait_name(label: str, text: str) -> str:
    """traitName for a verbatim trait name: the name that the article defines for the label.

    The definitions can be "FA = forearm length", "FA, forearm length;", "HB (head and body length)"
    or "forearm length (FA)". If the article defines no name, the result is the label if it is a full
    name ("Body weight"), else "". Of the definitions in the text, a definition of a list ("FA = ...")
    comes first. Then comes a name with a measurement word (length, breadth, mass), then the first one.
    """
    if not label:
        return ""
    # A multi-word label whose leading word is not an abbreviation and that already contains a
    # measurement word (e.g. "body mass", "forearm length", "Condyloincisive length (CIL)") is
    # already a full trait name; running abbreviation-expansion regexes on it risks prose matches
    # like "three-dimensional (body mass)" -> "three-dimensional".
    words = label.split()
    if len(words) >= 2 and not is_abbreviation(words[0]) and _MEASUREMENT_WORD.search(label):
        return label
    lab = _label_pattern(label)
    candidates: list[tuple[int, int, str]] = []  # (rank, position, name)
    if re.search(lab, text):
        # Start each regex with a literal prefix (no leading lookbehind) so CPython's re engine
        # uses fast C-level prefix scanning on multi-MB compilation articles.
        for rank, pattern in (
            (0, rf"{lab}\s*[=:]\s*([A-Za-z][^;.\n(),]*)"),
            (1, rf"{lab}\s*\(\s*([a-z][^)]{{2,60}})\)"),
        ):
            for match in re.finditer(pattern, text):
                if not _word_boundary_before(text, match.start()):
                    continue
                name = _trim_name(match.group(1))
                if name and not is_abbreviation(name.split()[0]):
                    measured = 0 if _MEASUREMENT_WORD.search(name) else 2
                    candidates.append((rank + measured, match.start(), name))
        for match in re.finditer(rf"{lab}\s*(?:–|—|-|,)\s*([A-Za-z][^;.\n(),]*)", text):
            if not _word_boundary_before(text, match.start()):
                continue
            prefix = text[max(0, match.start() - 8) : match.start()]
            if not (match.start() == 0 or _LIST_DELIM_BEFORE.search(prefix)):
                continue
            name = _trim_name(match.group(1))
            if name and not is_abbreviation(name.split()[0]):
                measured = 0 if _MEASUREMENT_WORD.search(name) else 2
                candidates.append((0 + measured, match.start(), name))
        for match in re.finditer(rf"\(\s*{lab}\s*\)", text):
            lo = max(0, match.start() - 85)
            prefix = text[lo : match.start()]
            if pm := _PAREN_NAME_BEFORE.search(prefix):
                name = _trim_name(pm.group(1))
                if name and not is_abbreviation(name.split()[0]):
                    measured = 0 if _MEASUREMENT_WORD.search(name) else 2
                    candidates.append((1 + measured, lo + pm.start(), name))
    if candidates:
        return min(candidates)[2]
    if not is_abbreviation(label.split()[0]) and re.search(r"[a-z]{3}", label):
        return label
    return ""


def article_text(doc: Document) -> str:
    """The text in which the derived fields look for names and definitions: the body, the captions,
    the footnotes and the cells of the tables."""
    parts = [b.text for b in doc.body()]
    for table in doc.tables:
        parts += [table.caption, *table.footnotes, *(c.text for c in table.cells())]
    return "\n".join(p for p in parts if p)


_GLUED_ABBREVIATION = re.compile(r"^([A-Z][a-z]{0,2}\.)(?=[a-z])")  # "V.foramena", "Ch.pygerythrus"


def derive_fields(
    items: Sequence[dict[str, Any]],
    text: str,
    *,
    hints: Mapping[int, str] | None = None,
) -> None:
    """Add scientificName (accepted_name), its taxonRank, and traitName (defined_trait_name) to the
    records that do not have them. text: article_text of the document. hints: optional mapping of
    item index -> pre-replacement full taxon name for disambiguating abbreviated genera."""
    names: dict[tuple[str, str], str] = {}
    traits: dict[str, str] = {}
    for i, item in enumerate(items):
        verbatim = item["record"].get("verbatimScientificName", "")
        hint = (hints or {}).get(i, "")
        key = (verbatim, hint)
        if verbatim and key not in names:
            # "V.foramena" as the table writes it: the words of the name are "V." and "foramena"
            names[key] = accepted_name(_GLUED_ABBREVIATION.sub(r"\1 ", verbatim), text, hint=hint)
    # A second pass: the abbreviated words at the start of a resolved name ("Ch. p." of "Ch. p.
    # hilgerti") have the same full words in the other names of the article ("Ch. p. pygerythrus")
    prefixes: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
    for (verbatim, _), name in names.items():
        words, full = verbatim.split(), name.split()
        k = 0
        while k < min(len(words), len(full)) and _ABBREVIATED_WORD.fullmatch(words[k]):
            k += 1
            prefixes.setdefault(tuple(words[:k]), set()).add(tuple(full[:k]))
    for key, name in list(names.items()):
        verbatim, hint = key
        words = verbatim.split()
        for k in range(len(words), 0, -1):
            known = prefixes.get(tuple(words[:k]), set())
            if not name and len(known) == 1:
                rest = " ".join([*next(iter(known)), *words[k:]])
                names[key] = (
                    rest
                    if not any(_ABBREVIATED_WORD.fullmatch(w) for w in words[k:])
                    else accepted_name(rest, text, hint=hint)
                )
                break
    for i, item in enumerate(items):
        record = item["record"]
        verbatim = record.get("verbatimScientificName", "")
        hint = (hints or {}).get(i, "")
        resolved = names.get((verbatim, hint), "")
        if verbatim and not record.get("scientificName") and resolved:
            record["scientificName"] = NEW_NAME.sub("", resolved)
            record["taxonRank"] = infer_taxon_rank(record["scientificName"])
        label = record.get("verbatimTraitName", "")
        if label and not record.get("traitName"):
            if label not in traits:
                traits[label] = defined_trait_name(label, text)
            if traits[label]:
                record["traitName"] = traits[label]


MAX_CHAIN_CALLS = 5  # Model calls for the continued tables of one chain without a mapping to continue


RETRY_PROMPT = "The mapping does not agree with the table: {error}. Write the corrected JSON mapping only."


def map_article(
    doc: Document, generate: Any, max_new_tokens: int = 2048, *, examples: bool = True, retry: bool = True
) -> list[TableResult]:
    """Map each table of an article. generate(messages, max_new_tokens) returns an infer.Generation.

    The records are in the verbatim form (the ETS form of docs/annotation.md section 6).
    derive_fields adds scientificName and traitName for all the records of the article, and
    validate.add_warnings adds the warnings.

    A chain of continued tables (one table over pages) keeps its last valid mapping. Each next table
    of the chain continues it (continued_mapping) if it can. Without such a mapping, the model maps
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
        messages = mapping_messages(doc, table, first, examples=examples)
        gen = generate(messages, max_new_tokens)
        data, mapping, error = read_output(gen.text, table)
        output, seconds, tokens, first_error = gen.text, gen.seconds, gen.new_tokens, ""
        if mapping is None and retry and gen.new_tokens < max_new_tokens:
            # One more call with the error (not for an output that the token limit cut)
            first_error = error
            again = [
                *messages,
                {"role": "assistant", "content": gen.text},
                {"role": "user", "content": RETRY_PROMPT.format(error=error)},
            ]
            gen = generate(again, max_new_tokens)
            data, mapping, error = read_output(gen.text, table)
            output, seconds, tokens = gen.text, seconds + gen.seconds, tokens + gen.new_tokens
        res = TableResult(
            table=table.id,
            output=output,
            mapping=data,
            error=error,
            seconds=seconds,
            new_tokens=tokens,
            first_error=first_error,
        )
        if mapping is not None:
            chain_mapping[chain] = (mapping, table)
            res.records = result_records(mapping, table)
        results.append(res)
    items = [rec for res in results for rec in res.records]
    text = article_text(doc)
    derive_fields(items, text)
    add_warnings(items, text)
    return results
