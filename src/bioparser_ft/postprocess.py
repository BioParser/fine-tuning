"""The taxon rank of a name, and the outputs of the table pipeline (stdlib only).

* infer_taxon_rank: the rank of a name by the rule of the client (one word: genus, two words:
  species, three words: subspecies; the suffix of a higher rank).
* ets_record and ets_dataset: the ETS form of the client decisions (schema.ETS_RECORD_COLUMNS), with
  the evidence of each record.
* delivered_tsv_records: the 20 columns of the delivered files. Write them with tsv.to_ets_tsv.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .schema import CONSTANT_COLUMNS, ETS_COLUMNS, ETS_RECORD_COLUMNS, ORIGINAL_STUDY
from .tsv import Record

_PARENTHESES = re.compile(r"\([^)]*\)")  # "(Subgenus)" or "(Linnaeus, 1758)"
_QUALIFIERS = frozenset({"cf.", "cf", "aff.", "aff", "nr.", "nr", "?"})
_NEW_SPECIES = re.compile(r"\b(?:sp\.?\s*nov|n\.\s*sp|sp\.?\s*n)\b\.?", re.IGNORECASE)
_SP_PLACEHOLDER = re.compile(r"^spp?\.?$", re.IGNORECASE)
_SP_NUMBERED = re.compile(r"^spp?\.?\d+[a-z]?$", re.IGNORECASE)  # "Oligoryzomys sp1" morphospecies
# The client also lists -ina (subtribe); it is not applied because real genera end in
# -ina (Blarina, Murina are labelled Genus in the delivered data).
_RANK_SUFFIXES = (("oidea", "Superfamily"), ("idae", "Family"), ("inae", "Subfamily"), ("ini", "Tribe"))


def add_taxon_rank(record: dict[str, str]) -> None:
    """Set taxonRank by rule (infer_taxon_rank) from scientificName, else from verbatimScientificName,
    if the record has a name and no rank."""
    if (name := record.get("scientificName") or record.get("verbatimScientificName")) and not record.get(
        "taxonRank"
    ):
        record["taxonRank"] = infer_taxon_rank(name)


def infer_taxon_rank(name: str) -> str:
    """The rule of the client: 1 word is Genus, 2 words are Species, 3 words are Subspecies. A suffix
    gives a higher rank.

    The rule also knows open nomenclature. "Myotis cf. ater", "Rhinolophus sp. nov." and "Soriculus
    sp. 3" are species, and "Berylmys sp." is a genus. An authorship at the end does not
    count ("Canis lupus Linnaeus, 1758"). With these additions, the rule agrees with 99.9% of the
    delivered ranks (before: 98.8%). The result is "" if the name gives no rank.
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
    """The ETS form of the records of one article. It has the dataset fields
    (schema.ETS_DATASET_FIELDS) and the records. Each record has its evidence: the page, and the
    table cells or the sentence.

    items: the records of the pipeline with their evidence, {"record", "page", "table", "cells",
    "text"} (maptask.result_records, gold.gold_records).
    citation: the citation of the article. If it is empty, the function uses the column
    "references" of the first record that has one.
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

    * references is the citation of the article. If citation is empty, it is the column of the record.
    * author is BioParser, and taxonRank is in lowercase.
    * associatedReferences is the cited source or ORIGINAL_STUDY.

    scientificName, traitName and warnings are not in these columns. Write the records with
    tsv.to_ets_tsv.
    """
    out: list[Record] = []
    for record in records:
        row = {column: record.get(column, "") for column in ETS_COLUMNS}
        row["references"] = citation or row["references"]
        row.update(CONSTANT_COLUMNS)
        row["taxonRank"] = row["taxonRank"].lower()
        out.append(row)
    return out
