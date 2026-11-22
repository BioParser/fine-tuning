"""Scores of extracted records against reference records (stdlib only).

The scores compare the values after normalization: case and spaces are not important, "5.20" is
"5.2", and a value of a vocabulary has the form of the labels (tables.canonical_field: "males" is
"Male", "standard deviation" is "SD", "F" is "Female"). The client rows and the v10 block model use
the forms of the labels, and the output of the table pipeline uses the words of the article. The
levels:

* row: whole records (all the scored columns are equal).
* record_lenient: whole records, with the lenient trait name. This is the metric of the requirement
  "correct full records".
* cell: facts (taxon, trait, column, value) for the cells that are not empty. One wrong cell does
  not make the other cells of its record wrong.
* value: the cell level for the number columns only.
* numbers: facts (taxon, column, value) for the number columns. This level does not compare the
  trait name, so it shows if the numbers of each taxon are correct.
* value_lenient: the value level with the lenient trait name (trait_keys). "ZYW", "zygomatic width
  (ZYW)", "ZYW - zygomatic width" and "ZYW: zygomatic width" are the same trait.

The taxon of numbers and value_lenient is the accepted name (scientificName) if the record has one,
else the name as written. The client rows write the accepted name in verbatimScientificName, and the
output writes the name of the article there. The other levels compare the name as written.

The scored columns are SCORED_COLUMNS (the delivered columns that the pipeline writes), or
ETS_SCORED_COLUMNS for a reference in the ETS form (the gold set): these also have scientificName and
traitName. Against the client rows, use only the levels of CLIENT_METRICS: the names, sex, lifeStage,
rank and sources of the client rows do not have the form of the output (docs/annotation.md section 6),
but their numbers, taxa and traits are correct.

For each level, TP is the number of extracted items that are also reference items. FP is the number
of the other extracted items, and FN is the number of the other reference items:

* precision = TP / (TP + FP)
* f1 = 2 * precision * recall / (precision + recall), with recall = TP / (TP + FN)
* accuracy = TP / (TP + FP + FN). An extraction has no true negatives, so this is the Jaccard index
  of the two multisets.

aggregate adds the counts of all the articles, then it calculates the scores (micro average). Two
values are the part of the articles that agree (macro average): exact_match (the same records in
any sequence) and references_exact (the same citation).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from decimal import Decimal
from functools import lru_cache
from typing import Any

from .coverage import VALUE_COLUMNS
from .schema import DOCUMENT_COLUMNS, MODEL_COLUMNS
from .tables import canonical_field

SCORED_COLUMNS = tuple(c for c in MODEL_COLUMNS if c not in DOCUMENT_COLUMNS)
# The names of the ETS form (docs/annotation.md section 6). The gold set has them, the client rows not.
ETS_SCORED_COLUMNS = (*SCORED_COLUMNS, "scientificName", "traitName")
TAXON = "verbatimScientificName"
TRAIT = "verbatimTraitName"
KEY_COLUMNS = (TAXON, TRAIT)
METRICS = ("row", "record_lenient", "cell", "value", "numbers", "value_lenient")
CLIENT_METRICS = ("numbers", "value_lenient")  # The levels to use against the client rows


def _norm(value: str) -> str:
    v = " ".join(value.split()).casefold()
    try:
        d = Decimal(v)
        # Model output can contain "1e1000000". Then normalize() raises Overflow, which is not an
        # InvalidOperation, and "f" can write one million digits. Compare these values as text.
        if not d.is_finite() or abs(d.adjusted()) > 100:
            return v
        return format(d.normalize(), "f")
    except ArithmeticError:  # The base class of all decimal errors
        return v


def _field(record: Mapping[str, str], column: str) -> str:
    """The value of a column for a comparison: the form of the labels for a value of a vocabulary
    (tables.canonical_field), then _norm."""
    return _norm(canonical_field(column, record.get(column, "")))


def _taxon(record: Mapping[str, str]) -> str:
    """The taxon of the levels numbers and value_lenient: the accepted name, else the name as written."""
    return _norm(record.get("scientificName", "") or record.get(TAXON, ""))


def _scores(tp: int, n_pred: int, n_gold: int) -> dict[str, float]:
    precision = tp / n_pred if n_pred else float(n_gold == 0)
    recall = tp / n_gold if n_gold else float(n_pred == 0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    union = n_pred + n_gold - tp  # TP + FP + FN
    accuracy = tp / union if union else 1.0  # No generated and no gold items: nothing is wrong
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


def _facts(
    records: Iterable[Mapping[str, str]],
    columns: Sequence[str],
    key: Callable[[Mapping[str, str]], tuple[str, ...]] | None = None,
) -> Counter[tuple[str, ...]]:
    """(key..., column, value) facts for the non-empty cells. The default key is (taxon, trait)."""
    facts: Counter[tuple[str, ...]] = Counter()
    for r in records:
        k = key(r) if key else tuple(_field(r, c) for c in KEY_COLUMNS)
        for col in columns:
            if col not in KEY_COLUMNS and (v := _field(r, col)):
                facts[(*k, col, v)] += 1
    return facts


_PAREN = re.compile(r"\(([^()]*)\)")
_ABBR_FIRST = re.compile(r"^(\S{1,12})\s*(?:-|–|—|:)\s*(.+)$")


def _is_abbreviation(token: str) -> bool:
    """'ZYW', 'UM1M3L', 'CF2', 'HB': one word of letters and digits, with a capital letter or a digit."""
    return (
        0 < len(token) <= 12
        and token.isalnum()
        and token[0].isalpha()
        and any(ch.isupper() or ch.isdigit() for ch in token)
    )


def _name_words(text: str) -> str:
    text = _PAREN.sub(" ", text).split(":", 1)[0]  # "(g)" and the definition after ":" go out
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


@lru_cache(maxsize=65536)
def trait_keys(name: str) -> frozenset[str]:
    """The keys of a trait name: its abbreviation and its full name, for the lenient trait match.

    "zygomatic width (ZYW)", "ZYW - zygomatic width" and "ZYW: zygomatic width" give
    {"abbr:zyw", "name:zygomatic width"}; "ZYW" gives {"abbr:zyw"}. Two names with a shared key are
    the same trait. This is a diagnostic only: "TL: total length" and "TL: tail length" also share a
    key. The gold labels and the strict metrics do not change.
    """
    text = " ".join(name.split())
    keys: set[str] = set()
    paren = next((m for m in _PAREN.finditer(text) if _is_abbreviation(m.group(1).strip())), None)
    first = _ABBR_FIRST.match(text)
    if paren:
        keys.add("abbr:" + paren.group(1).strip().casefold())
        text = text[: paren.start()] + text[paren.end() :]
    elif first and _is_abbreviation(first.group(1)):
        keys.add("abbr:" + first.group(1).casefold())
        text = first.group(2)
    elif _is_abbreviation(text):
        return frozenset({"abbr:" + text.casefold()})
    if words := _name_words(text):
        keys.add("name:" + words)
    return frozenset(keys)


def lenient_trait_groups(names: Iterable[str]) -> dict[str, str]:
    """The id of the group of each trait name. Two names with a shared trait_keys key are in one group.
    A chain of shared keys also puts names in one group."""
    parent: dict[str, str] = {}

    def root(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    names = sorted(set(names))
    for name in names:
        keys = sorted(trait_keys(name)) or [f"raw:{_norm(name)}"]
        for k in keys:
            parent[root(k)] = root(keys[0])
        parent[root(f"trait:{name}")] = root(keys[0])
    return {name: root(f"trait:{name}") for name in names}


def score_document(
    pred: Sequence[Mapping[str, str]],
    gold: Sequence[Mapping[str, str]],
    columns: Sequence[str] = SCORED_COLUMNS,
) -> dict[str, Any]:
    """The counts (tp, n_pred, n_gold) of each metric for the records of one article. columns: the
    columns of the levels row, record_lenient and cell (ETS_SCORED_COLUMNS for the gold set)."""
    rows_p = Counter(tuple(_field(r, c) for c in columns) for r in pred)
    rows_g = Counter(tuple(_field(r, c) for c in columns) for r in gold)
    groups = lenient_trait_groups(r.get(TRAIT, "") for r in (*pred, *gold))

    def taxon_only(r: Mapping[str, str]) -> tuple[str, ...]:
        return (_taxon(r),)

    def lenient(r: Mapping[str, str]) -> tuple[str, ...]:
        return (_taxon(r), groups[r.get(TRAIT, "")])

    def full_record(r: Mapping[str, str]) -> tuple[str, ...]:
        """All the scored columns of a record, with the lenient trait name: a correct full record."""
        return tuple(groups[r.get(c, "")] if c == TRAIT else _field(r, c) for c in columns)

    records_p = Counter(full_record(r) for r in pred)
    records_g = Counter(full_record(r) for r in gold)

    out: dict[str, Any] = {}
    for name, p, g in (
        ("row", rows_p, rows_g),
        ("record_lenient", records_p, records_g),
        ("cell", _facts(pred, columns), _facts(gold, columns)),
        ("value", _facts(pred, VALUE_COLUMNS), _facts(gold, VALUE_COLUMNS)),
        ("numbers", _facts(pred, VALUE_COLUMNS, taxon_only), _facts(gold, VALUE_COLUMNS, taxon_only)),
        ("value_lenient", _facts(pred, VALUE_COLUMNS, lenient), _facts(gold, VALUE_COLUMNS, lenient)),
    ):
        out[name] = (sum((p & g).values()), sum(p.values()), sum(g.values()))
    ref_p = _norm(pred[0].get("references", "")) if pred else ""
    ref_g = _norm(gold[0].get("references", "")) if gold else ""
    out["references_exact"] = bool(ref_g) and ref_p == ref_g
    out["exact_match"] = rows_p == rows_g
    out["rows_pred"], out["rows_gold"] = len(pred), len(gold)
    return out


def aggregate(doc_scores: Sequence[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"documents": len(doc_scores)}
    for name in METRICS:
        tp = sum(d[name][0] for d in doc_scores)
        n_pred = sum(d[name][1] for d in doc_scores)
        n_gold = sum(d[name][2] for d in doc_scores)
        result[name] = _scores(tp, n_pred, n_gold)
    if doc_scores:
        result["exact_match"] = sum(d["exact_match"] for d in doc_scores) / len(doc_scores)
        result["references_exact"] = sum(d["references_exact"] for d in doc_scores) / len(doc_scores)
        result["rows_pred"] = sum(d["rows_pred"] for d in doc_scores)
        result["rows_gold"] = sum(d["rows_gold"] for d in doc_scores)
    return result


def format_summary(summary: Mapping[str, Any], metrics: Sequence[str] | None = None) -> str:
    """One line with the main values of aggregate(), for a progress log. metrics: only the F1 of
    these levels (for example CLIENT_METRICS)."""
    if metrics is not None:
        text = ", ".join(f"{m} F1 {summary[m]['f1']:.3f}" for m in metrics)
    else:
        cell = summary["cell"]
        text = (
            f"cell P {cell['precision']:.3f} F1 {cell['f1']:.3f} acc {cell['accuracy']:.3f}"
            f", value F1 {summary['value']['f1']:.3f}, row F1 {summary['row']['f1']:.3f}"
            f", record F1 (lenient trait) {summary['record_lenient']['f1']:.3f}"
        )
        if "exact_match" in summary:
            text += f", exact match {summary['exact_match']:.3f}"
    return f"{text} ({summary['documents']} documents)"
