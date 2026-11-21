"""Model output (rowformat records) -> ETS records (JSON-ready dicts) for the FastAPI service.

Stdlib only. The model writes the records of one block of an article at a time (blocks.py). Use the
settings of the training (infer.prompt_settings), generate each block, and join the outputs::

    from bioparser_ft.infer import generate_article, prompt_settings
    from bioparser_ft.postprocess import block_outputs_to_ets_records
    gens = generate_article(model, processor, markdown, **prompt_settings(adapter_dir), max_new_tokens=16384)
    result = block_outputs_to_ets_records([g.text for g in gens], [g.complete for g in gens],
                                          references=citation_or_None)
    return {"records": result.records, "warnings": result.warnings}

to_ets_records reads the output of one block. Do not give it the output of a whole long article:
the model was trained on blocks, not on long articles.

Deterministic fixes applied here instead of trusting the model:
* ``author`` is always "BioParser" (client rule; never generated);
* ``references`` forward-filled from the first row, or replaced by a citation the
  caller already has (client: it comes from Google Scholar, not from the PDF);
* empty ``taxonRank`` inferred from the name (client rule, see infer_taxon_rank);
* "H. sapiens" expanded to "Homo sapiens" when the genus is unambiguous in the output;
* controlled vocabularies canonicalised exactly as in the training labels.

The table pipeline of plan v2 (tables.py, maptask.py) has its own output: ets_dataset gives the ETS
form of the client decisions (schema.ETS_RECORD_COLUMNS, with the evidence of each record), and
delivered_tsv_records gives the 20 columns of the delivered files (write them with tsv.to_ets_tsv).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .rowformat import parse_model_text
from .schema import CONSTANT_COLUMNS, ETS_COLUMNS, ETS_RECORD_COLUMNS, ORIGINAL_STUDY
from .tsv import Record, canonicalize

_PARENTHESES = re.compile(r"\([^)]*\)")  # "(Subgenus)" or "(Linnaeus, 1758)"
_QUALIFIERS = frozenset({"cf.", "cf", "aff.", "aff", "nr.", "nr", "?"})
_NEW_SPECIES = re.compile(r"\b(?:sp\.?\s*nov|n\.\s*sp|sp\.?\s*n)\b\.?", re.IGNORECASE)
_SP_PLACEHOLDER = re.compile(r"^spp?\.?$", re.IGNORECASE)
_SP_NUMBERED = re.compile(r"^spp?\.?\d+[a-z]?$", re.IGNORECASE)  # "Oligoryzomys sp1" morphospecies
# The client also lists -ina (subtribe); it is not applied because real genera end in
# -ina (Blarina, Murina are labelled Genus in the delivered data).
_RANK_SUFFIXES = (("oidea", "Superfamily"), ("idae", "Family"), ("inae", "Subfamily"), ("ini", "Tribe"))


def infer_taxon_rank(name: str) -> str:
    """Client rule: 1 word Genus, 2 Species, 3 Subspecies; suffixes for higher ranks.

    Refined on the delivered labels (98.8% -> 99.9% agreement): open nomenclature
    ("Myotis cf. ater" is a species, "Rhinolophus sp. nov." and "Soriculus sp. 3"
    are species, "Berylmys sp." is a genus record) and trailing authorship
    ("Canis lupus Linnaeus, 1758"). Returns "" when the name gives no clue.
    """
    if not name.strip():
        return ""
    if _NEW_SPECIES.search(name):
        return "Species"
    words = [w for w in _PARENTHESES.sub(" ", name).split() if w.lower() not in _QUALIFIERS]
    if not words:
        return ""
    if len(words) >= 2 and _SP_NUMBERED.match(words[1]):
        return "Species"
    if len(words) >= 2 and _SP_PLACEHOLDER.match(words[1]):
        return "Species" if len(words) > 2 else "Genus"
    epithets = [words[0]]
    for w in words[1:]:
        if w[:1].isupper() or any(ch.isdigit() for ch in w) or w in {"&", "and", "et", "ex"}:
            break  # authorship begins; epithets are lower case
        epithets.append(w)
    if len(epithets) == 1:
        lowered = epithets[0].lower()
        for suffix, rank in _RANK_SUFFIXES:
            if lowered.endswith(suffix):
                return rank
        return "Genus"
    return {2: "Species", 3: "Subspecies"}.get(len(epithets), "")


_ABBREVIATED = re.compile(r"^([A-Z])\.\s*([a-z].*)$")
_GENUS = re.compile(r"^[A-Z][a-z]+$")


def expand_abbreviated_genera(
    records: Sequence[MutableMapping[str, str]], column: str = "verbatimScientificName"
) -> int:
    """Client rule "H. sapiens" -> "Homo sapiens", using genera spelled out in the same output.

    Only expands when exactly one genus with that initial occurs, so it never guesses.
    Returns the number of changed cells.
    """
    by_initial: dict[str, set[str]] = {}
    for rec in records:
        first = rec.get(column, "").split(" ", 1)[0]
        if _GENUS.match(first):
            by_initial.setdefault(first[0], set()).add(first)
    changed = 0
    for rec in records:
        m = _ABBREVIATED.match(rec.get(column, ""))
        if m and len(candidates := by_initial.get(m[1], set())) == 1:
            rec[column] = f"{next(iter(candidates))} {m[2]}"
            changed += 1
    return changed


@dataclass
class EtsResult:
    records: list[Record]
    warnings: list[str] = field(default_factory=list)
    complete: bool = True  # False: generation was cut by max_new_tokens

    def to_json(self) -> str:
        return json.dumps(
            {"records": self.records, "warnings": self.warnings, "complete": self.complete},
            ensure_ascii=False,
        )


def to_ets_records(
    model_output: str,
    *,
    references: str | None = None,
    complete: bool = True,
    fill_taxon_rank: bool = True,
    expand_genera: bool = True,
) -> EtsResult:
    """Turn raw generated text into full 20-column ETS records (ETS column order).

    references: a verified citation (e.g. from the client's Google Scholar lookup or a
        DOI resolver); when given it replaces whatever the model generated.
    complete:   pass False when generation stopped without EOS (see infer.Generation).
    """
    return block_outputs_to_ets_records(
        [model_output],
        [complete],
        references=references,
        fill_taxon_rank=fill_taxon_rank,
        expand_genera=expand_genera,
    )


def block_outputs_to_ets_records(
    outputs: Sequence[str],
    completes: Sequence[bool],
    *,
    references: str | None = None,
    fill_taxon_rank: bool = True,
    expand_genera: bool = True,
) -> EtsResult:
    """Like to_ets_records, for the outputs of the blocks of one article (blocks.py), in sequence.

    The parser reads each output separately: a DITTO cell in the first row of a block has no cell
    above, and it does not get a value of the block before. The citation of the first block that has
    one is used for all the rows, because the model sees the title and the authors best in the first
    block. complete is False if a block was cut by the token budget.
    """
    if len(outputs) != len(completes):
        raise ValueError("one complete value for each output")
    warnings: list[str] = []
    rows: list[Record] = []
    for part, (output, complete) in enumerate(zip(outputs, completes, strict=True), start=1):
        parsed = parse_model_text(output, complete=complete)
        prefix = f"part {part}: " if len(outputs) > 1 else ""
        warnings += [prefix + w for w in parsed.warnings]
        rows += parsed.records
    citation = next((r["references"] for r in rows if r.get("references")), "")
    if len(outputs) > 1 and citation:
        for rec in rows:
            rec["references"] = citation
    complete = all(completes)
    if expand_genera and (n := expand_abbreviated_genera(rows)):
        warnings.append(f"expanded {n} abbreviated genus names")

    out: list[Record] = []
    rank_disagreements = 0
    for rec in rows:
        full: Record = {}
        for col in ETS_COLUMNS:
            full[col] = CONSTANT_COLUMNS.get(col) or canonicalize(col, rec.get(col, ""))
        if references is not None:
            full["references"] = references
        inferred = infer_taxon_rank(full["verbatimScientificName"])
        if not full["taxonRank"] and fill_taxon_rank:
            full["taxonRank"] = inferred
        elif inferred and full["taxonRank"] != inferred:
            rank_disagreements += 1
        out.append(full)

    if rank_disagreements:
        warnings.append(f"{rank_disagreements} rows: taxonRank differs from the name-based rule")
    if out and not out[0]["references"]:
        warnings.append("no citation in output; pass references= to fill it")
    if not out:
        warnings.append("no records parsed")
    return EtsResult(records=out, warnings=warnings, complete=complete)


def records_from_json(payload: str | bytes) -> list[Record]:
    """Inverse of EtsResult.to_json()['records'] with column validation (for API tests)."""
    data = json.loads(payload)
    records = data["records"] if isinstance(data, Mapping) else data
    return [{c: str(r.get(c, "")) for c in ETS_COLUMNS} for r in records]


def ets_record(record: Mapping[str, str]) -> Record:
    """A record of the table pipeline in the ETS form (schema.ETS_RECORD_COLUMNS).

    The cited source (associatedReferences of the pipeline) becomes references, and ORIGINAL_STUDY
    becomes an empty value. taxonRank is in lowercase.
    """
    out = {column: record.get(column, "") for column in ETS_RECORD_COLUMNS}
    source = record.get("associatedReferences", "")
    out["references"] = "" if source.casefold() == ORIGINAL_STUDY.casefold() else source
    out["taxonRank"] = out["taxonRank"].lower()
    return out


def ets_dataset(items: Sequence[Mapping[str, Any]], citation: str = "") -> dict[str, Any]:
    """The ETS form of the records of one article: the dataset fields (schema.ETS_DATASET_FIELDS) and
    the records, each with its evidence (the page, and the table cells or the sentence).

    items: the records of the pipeline with their evidence, {"record", "page", "table", "cells",
    "text"} (maptask.result_records, gold.gold_records). citation: the citation of the article; if
    it is empty, the column "references" of the first record that has one.
    """
    if not citation:
        citation = next((i["record"]["references"] for i in items if i["record"].get("references")), "")
    records: list[dict[str, Any]] = []
    for item in items:
        record: dict[str, Any] = dict(ets_record(item["record"]))
        evidence: dict[str, Any] = {
            k: item[k] for k in ("page", "table", "text") if item.get(k) not in (None, "")
        }
        if item.get("cells"):
            evidence["cells"] = [list(cell) for cell in item["cells"]]
        record["evidence"] = evidence
        records.append(record)
    return {"bibliographicCitation": citation, "author": CONSTANT_COLUMNS["author"], "records": records}


def delivered_tsv_records(records: Iterable[Mapping[str, str]], citation: str = "") -> list[Record]:
    """The records of the pipeline in the 20 columns of the delivered TSV files (schema.ETS_COLUMNS).

    references is the citation of the article (if citation is empty: the column of the record),
    author is BioParser, associatedReferences is the cited source or ORIGINAL_STUDY, and taxonRank
    is in lowercase. scientificName, traitName and warnings are not in these columns. Write the
    records with tsv.to_ets_tsv.
    """
    out: list[Record] = []
    for record in records:
        row = {column: record.get(column, "") for column in ETS_COLUMNS}
        row["references"] = citation or row["references"]
        row.update(CONSTANT_COLUMNS)
        row["taxonRank"] = row["taxonRank"].lower()
        out.append(row)
    return out
