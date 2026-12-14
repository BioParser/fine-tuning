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
* recall = TP / (TP + FN)
* f1 = 2 * precision * recall / (precision + recall)
* accuracy = TP / (TP + FP + FN). An extraction has no true negatives, so this is the Jaccard index
  of the two multisets.

aggregate adds the counts of all the articles, then it calculates the scores (micro average). Two
values are the part of the articles that agree (macro average): exact_match (the same records in
any sequence) and references_exact (the same citation).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

from .coverage import VALUE_COLUMNS, invented_numbers
from .rowformat import parse_model_text
from .schema import DOCUMENT_COLUMNS, MODEL_COLUMNS, ORIGINAL_STUDY
from .tables import canonical_field

SCORED_COLUMNS = tuple(c for c in MODEL_COLUMNS if c not in DOCUMENT_COLUMNS)
# The names of the ETS form (docs/annotation.md section 6). The gold set has them, the client rows not.
ETS_SCORED_COLUMNS = (*SCORED_COLUMNS, "scientificName", "traitName")
TAXON = "verbatimScientificName"
TRAIT = "verbatimTraitName"
KEY_COLUMNS = (TAXON, TRAIT)
METRICS = ("row", "record_lenient", "cell", "value", "numbers", "value_lenient")
CLIENT_METRICS = ("numbers", "value_lenient")  # The levels to use against the client rows

_THOUSANDS = re.compile(r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?")
_DECIMAL_COMMA = re.compile(r"^[+-]?\d+,\d+$")


def _norm(value: str) -> str:
    v = " ".join(value.split()).casefold()
    num = v.replace("−", "-")
    if _THOUSANDS.fullmatch(num.lstrip("+-")):
        num = num.replace(",", "")
    elif _DECIMAL_COMMA.fullmatch(num):
        num = num.replace(",", ".")
    if len(num) > 64 or "_" in num:
        return v
    try:
        d = Decimal(num)
        # Model output can contain "1e1000000". Then normalize() raises Overflow, which is not an
        # InvalidOperation, and "f" can write one million digits. Compare these values as text.
        if not d.is_finite() or abs(d.adjusted()) > 100:
            return v
        return format(d.normalize(), "f")
    except ArithmeticError:  # The base class of all decimal errors
        return v


def _str_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    return str(value)


def ets_to_eval_records(
    payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    own_study: str = ORIGINAL_STUDY,
) -> list[dict[str, str]]:
    """Convert delivered ETS v0.10 rows (from ``postprocess.ets_dataset`` or BioParser's
    ``/api/jobs/{id}/ets``) into the evaluation record shape expected by ``score_document``.

    In delivered ETS v0.10 JSON, each row omits ``associatedReferences`` and stores cited sources
    in ``references`` (empty/None for measurements made by the paper itself), while the paper's own
    citation sits on the outer envelope as ``bibliographicCitation``. This helper restores
    ``associatedReferences`` (filling ``own_study`` when the row cites no external source) and
    stringifies ``None``/boolean values without altering internal pipeline records that already
    carry ``associatedReferences``.
    """
    doc_citation = ""
    rows: Sequence[Mapping[str, Any]]
    if isinstance(payload, Mapping):
        doc_citation = _str_value(payload.get("bibliographicCitation"))
        raw_rows = payload.get("records")
        if raw_rows is None:
            raw_rows = payload.get("rows")
        if raw_rows is None or not isinstance(raw_rows, Sequence) or isinstance(raw_rows, (str, bytes)):
            raise ValueError("ETS payload mapping must contain a list of 'records' or 'rows'")
        rows = raw_rows
    else:
        rows = payload

    out: list[dict[str, str]] = []
    for row in rows:
        rec = {str(k): _str_value(v) for k, v in row.items() if k != "evidence"}
        if "associatedReferences" not in rec:
            cited_source = rec.get("references", "").strip()
            rec["associatedReferences"] = cited_source or own_study
            rec["references"] = doc_citation
        out.append(rec)
    return out


def load_ets_records(path: Path, *, own_study: str = ORIGINAL_STUDY) -> list[dict[str, str]]:
    """Load a delivered ETS JSON file (``ets_dataset`` or BioParser ``/ets``) for evaluation."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, (dict, list)):
        raise ValueError(f"{path}: expected JSON object or array")
    return ets_to_eval_records(data, own_study=own_study)


def _field(record: Mapping[str, Any], column: str) -> str:
    """The value of a column for a comparison: the form of the labels for a value of a vocabulary
    (tables.canonical_field), then _norm."""
    return _norm(canonical_field(column, _str_value(record.get(column, ""))))


_NEW_NAME_SUFFIX = re.compile(r"\s+(?:sp\.?\s*nov\.?|n\.\s*sp\.?|sp\.\s*n\.?)$", re.IGNORECASE)


def _taxon(record: Mapping[str, Any]) -> str:
    """The taxon of the levels numbers and value_lenient: the accepted name, else the name as written.
    Strips trailing open-nomenclature markers ("sp. nov.", "sp. nov") so punctuation variants agree."""
    name = _str_value(record.get("scientificName", "")) or _str_value(record.get(TAXON, ""))
    return _norm(_NEW_NAME_SUFFIX.sub("", " ".join(name.split())))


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
# "ZYW - zygomatic width", "ZYW: zygomatic width", "ZYW, zygomatic width". A dash needs a space on each
# side: "Condylo-canine length" and "C1-M3 length" are names, not an abbreviation and its definition
_ABBR_FIRST = re.compile(r"^(\S{1,12})(?:\s+[-–—]\s+|\s*:\s*|,\s+)(.+)$")
# Words in brackets that are not an abbreviation of the trait: units, and words of the measurement
_NOT_ABBREVIATIONS = frozenset(
    {
        "mm",
        "cm",
        "m",
        "km",
        "g",
        "kg",
        "mg",
        "ml",
        "l",
        "hz",
        "khz",
        "mhz",
        "ms",
        "s",
        "db",
        "mm2",
        "mm3",
    }
    | {"cm2", "cm3", "m2", "pc", "bp"}
)
_CAPITALIZED_WORD = re.compile(r"[A-Z][a-z]{2,}")  # "(Male)", "(Total)": a word, not an abbreviation


def _is_abbreviation(token: str) -> bool:
    """'ZYW', 'UM1M3L', 'CF2', 'HB': one word of letters and digits, with a capital letter or a digit.
    Not a unit ("kHz", "mm") and not a capitalized word ("Male")."""
    return (
        0 < len(token) <= 12
        and token.isalnum()
        and token[0].isalpha()
        and any(ch.isupper() or ch.isdigit() for ch in token)
        and token.casefold() not in _NOT_ABBREVIATIONS
        and not _CAPITALIZED_WORD.fullmatch(token)
    )


def _name_words(text: str) -> str:
    text = _PAREN.sub(" ", text).split(":", 1)[0]  # "(g)" and the definition after ":" go out
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


@lru_cache(maxsize=65536)
def trait_keys(name: str) -> frozenset[str]:
    """The keys of a trait name: its abbreviation and its full name, for the lenient trait match.

    "zygomatic width (ZYW)", "ZYW - zygomatic width" and "ZYW: zygomatic width" give
    {"abbr:zyw", "name:zygomatic width"}; "ZYW" gives {"abbr:zyw"}. Two names with a shared key are
    the same trait ("TL: total length" and "TL: tail length" also share a key). The level value_lenient,
    record_lenient, the rewards of GRPO and DPO, MBR and the trait match of the evidence use it; the gold
    labels and the strict metrics do not change. Since 2026-11-27 (metric version 2, review): a unit or a
    capitalized word in brackets is not an abbreviation ("Start frequency (kHz)" and "End frequency (kHz)"
    shared the key "abbr:khz"), and a dash without spaces does not split ("Condylo-canine length").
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


def _collect_doc_counters(
    records: Sequence[Mapping[str, str]],
    columns: Sequence[str],
    groups: Mapping[str, str],
) -> tuple[
    Counter[tuple[str, ...]],
    Counter[tuple[str, ...]],
    Counter[tuple[str, ...]],
    Counter[tuple[str, ...]],
    Counter[tuple[str, ...]],
    Counter[tuple[str, ...]],
]:
    """Single-pass normalization producing all 6 metric Counters without normalizing each cell 6x."""
    col_set = set(columns)
    needed_cols = tuple(dict.fromkeys((*columns, *VALUE_COLUMNS, *KEY_COLUMNS)))
    non_key_cols = tuple(c for c in columns if c not in KEY_COLUMNS)
    non_key_val_cols = tuple(c for c in VALUE_COLUMNS if c not in KEY_COLUMNS)
    has_trait_col = TRAIT in col_set

    rows_c: Counter[tuple[str, ...]] = Counter()
    records_c: Counter[tuple[str, ...]] = Counter()
    cell_c: Counter[tuple[str, ...]] = Counter()
    value_c: Counter[tuple[str, ...]] = Counter()
    numbers_c: Counter[tuple[str, ...]] = Counter()
    vl_c: Counter[tuple[str, ...]] = Counter()

    for r in records:
        norm = {c: _field(r, c) for c in needed_cols}
        raw_trait = _str_value(r.get(TRAIT, ""))
        trait_grp = groups[raw_trait]
        tax = _taxon(r)
        strict_key = tuple(norm[c] for c in KEY_COLUMNS)

        row_tuple = tuple(norm[c] for c in columns)
        rows_c[row_tuple] += 1
        if has_trait_col:
            rec_tuple = tuple(trait_grp if c == TRAIT else norm[c] for c in columns)
        else:
            rec_tuple = row_tuple
        records_c[rec_tuple] += 1

        for c in non_key_cols:
            if v := norm[c]:
                cell_c[(*strict_key, c, v)] += 1
        for c in non_key_val_cols:
            if v := norm[c]:
                value_c[(*strict_key, c, v)] += 1
                numbers_c[(tax, c, v)] += 1
                vl_c[(tax, trait_grp, c, v)] += 1

    return rows_c, records_c, cell_c, value_c, numbers_c, vl_c


def score_document(
    pred: Sequence[Mapping[str, str]],
    gold: Sequence[Mapping[str, str]],
    columns: Sequence[str] = SCORED_COLUMNS,
    *,
    block: str | None = None,
) -> dict[str, Any]:
    """The counts (tp, n_pred, n_gold) of each metric for the records of one article. columns: the
    columns of the levels row, record_lenient and cell (ETS_SCORED_COLUMNS for the gold set).

    block: the input text of the model for this example (the block model). With it, the result
    also has "grounding" = (the generated numbers that are in the block, the generated numbers)."""
    groups = lenient_trait_groups(_str_value(r.get(TRAIT, "")) for r in (*pred, *gold))
    rows_p, records_p, cell_p, value_p, numbers_p, vl_p = _collect_doc_counters(pred, columns, groups)
    rows_g, records_g, cell_g, value_g, numbers_g, vl_g = _collect_doc_counters(gold, columns, groups)

    out: dict[str, Any] = {}
    for name, p, g in (
        ("row", rows_p, rows_g),
        ("record_lenient", records_p, records_g),
        ("cell", cell_p, cell_g),
        ("value", value_p, value_g),
        ("numbers", numbers_p, numbers_g),
        ("value_lenient", vl_p, vl_g),
    ):
        out[name] = (sum((p & g).values()), sum(p.values()), sum(g.values()))
    ref_p = _norm(_str_value(pred[0].get("references", ""))) if pred else ""
    ref_g = _norm(_str_value(gold[0].get("references", ""))) if gold else ""
    out["references_exact"] = bool(ref_g) and ref_p == ref_g
    out["has_gold_references"] = bool(ref_g)
    out["exact_match"] = rows_p == rows_g
    out["rows_pred"], out["rows_gold"] = len(pred), len(gold)
    if block is not None:
        invented, generated = invented_numbers(pred, block)
        out["grounding"] = (generated - invented, generated)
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
        with_refs = [d for d in doc_scores if d.get("has_gold_references", True)]
        result["references_exact"] = (
            sum(d["references_exact"] for d in with_refs) / len(with_refs) if with_refs else 0.0
        )
        result["rows_pred"] = sum(d["rows_pred"] for d in doc_scores)
        result["rows_gold"] = sum(d["rows_gold"] for d in doc_scores)
    grounded = [d["grounding"] for d in doc_scores if "grounding" in d]
    if grounded:
        generated = sum(g[1] for g in grounded)
        result["grounded_share"] = sum(g[0] for g in grounded) / generated if generated else 1.0
        result["generated_numbers"] = generated
    empty = [d for d in doc_scores if d["rows_gold"] == 0]
    result["empty_blocks"] = len(empty)
    if empty:
        result["empty_blocks_with_records"] = sum(d["rows_pred"] > 0 for d in empty) / len(empty)
    return result


def format_summary(summary: Mapping[str, Any], metrics: Sequence[str] | None = None) -> str:
    """One line with the main values of aggregate(), for a progress log. metrics: only the F1 of
    these levels (for example CLIENT_METRICS)."""
    if metrics is not None:
        text = ", ".join(f"{m} F1 {summary[m]['f1']:.3f}" for m in metrics)
    else:
        cell = summary["cell"]
        text = (
            f"cell P {cell['precision']:.3f} R {cell['recall']:.3f}"
            f" F1 {cell['f1']:.3f} acc {cell['accuracy']:.3f}"
            f", value F1 {summary['value']['f1']:.3f}, row F1 {summary['row']['f1']:.3f}"
            f", record F1 (lenient trait) {summary['record_lenient']['f1']:.3f}"
        )
        if "exact_match" in summary:
            text += f", exact match {summary['exact_match']:.3f}"
    return f"{text} ({summary['documents']} documents)"


# The block model (bioparser-evaluate): the scores of the generated outputs of a dataset split.

SCORES = ("precision", "recall", "f1", "accuracy")


# The keys of scalar_metrics(), for example "cell_f1"
SCALAR_METRICS = (
    *(f"{level}_{score}" for level in METRICS for score in SCORES),
    "exact_match",
    "references_exact",
)


def scalar_metrics(summary: Mapping[str, Any]) -> dict[str, float]:
    """Return the aggregate() values as one flat dict for a log, for example {"cell_f1": 0.8}."""
    out = {f"{level}_{score}": float(summary[level][score]) for level in METRICS for score in SCORES}
    for key in ("exact_match", "references_exact"):
        if key in summary:  # Not there for 0 documents
            out[key] = float(summary[key])
    return out


def gold_tsv(example: Mapping[str, Any]) -> str | None:
    """Return the gold records of a dataset example, or None if it has no assistant turn.

    None also for step 1 of two steps (task "traits"): its target is a list of traits, not records.
    """
    if example.get("task") == "traits":
        return None
    messages = example.get("messages") or []
    if messages and messages[-1]["role"] == "assistant":
        content: str = messages[-1]["content"]
        return content
    return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def block_input(example: Mapping[str, Any]) -> str | None:
    """The input text of the model for a dataset example: its last user message (the head of the
    article and the block). None if the example has no user message."""
    users = [m["content"] for m in example.get("messages") or [] if m["role"] == "user"]
    return users[-1] if users else None


def score_output(
    output: str, gold_tsv: str, *, complete: bool = True, block: str | None = None
) -> dict[str, Any]:
    """Counts for the generated records and the gold records of the same block (rowformat)."""
    parsed = parse_model_text(output, complete=complete)
    doc = score_document(parsed.records, parse_model_text(gold_tsv).records, block=block)
    doc["complete"] = complete
    doc["parse_warnings"] = len(parsed.warnings)
    return doc


def evaluate_files(dataset: Path, predictions: Path) -> dict[str, Any]:
    """Score the predictions of a dataset split.

    An article without a prediction counts as an empty table. If the code ignored it, a run that
    stopped early would get a better score. Raises ValueError if no prediction id is in the dataset.
    """
    gold = {ex["id"]: ex for ex in _read_jsonl(dataset)}
    preds: dict[str, dict[str, Any]] = {}
    unknown: set[str] = set()
    duplicates: set[str] = set()
    for pred in _read_jsonl(predictions):
        if pred["id"] not in gold:
            unknown.add(pred["id"])
        elif pred["id"] in preds:
            duplicates.add(pred["id"])
        preds[pred["id"]] = pred  # The last line wins, for example after a second run appended to the file
    if not gold.keys() & preds.keys():
        # Without this check, aggregate() gives the score 1.0 for 0 documents
        raise ValueError(f"no prediction id in {predictions} is in {dataset}: examine the two files")
    per_doc = {}
    for ex_id, ex in gold.items():
        if gold_tsv(ex) is None:
            continue  # Step 1 of two steps, or no gold records
        pred = preds.get(ex_id, {"output": "", "complete": True})
        per_doc[ex_id] = score_output(
            pred["output"],
            ex["messages"][-1]["content"],
            complete=pred.get("complete", True),
            block=block_input(ex),
        )
    summary = aggregate(list(per_doc.values()))
    summary["missing_predictions"] = sorted(per_doc.keys() - preds.keys())
    summary["unknown_predictions"] = sorted(unknown)
    summary["duplicate_predictions"] = sorted(duplicates)
    summary["incomplete_generations"] = sum(not d["complete"] for d in per_doc.values())
    return {"summary": summary, "documents": per_doc}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True, help="split JSONL from bioparser-build-dataset")
    ap.add_argument("--predictions", type=Path, required=True, help="JSONL from bioparser-predict")
    ap.add_argument("--out", type=Path, help="write the full report as JSON")
    ap.add_argument(
        "--analysis",
        action="store_true",
        help="also show the error analysis: column agreement, trait names, slices, bootstrap intervals"
        " (analysis.py; --out then includes it)",
    )
    ap.add_argument(
        "--compare",
        type=Path,
        metavar="PREDICTIONS_B",
        help="a second prediction file on the same dataset: show a paired bootstrap of B - A",
    )
    args = ap.parse_args(argv)
    from . import analysis  # analysis imports this module

    try:
        if args.analysis:
            report = analysis.analyse(args.dataset, args.predictions)
        else:
            report = evaluate_files(args.dataset, args.predictions)
        comparison = (
            analysis.compare_files(args.dataset, args.predictions, args.compare) if args.compare else None
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(report["summary"], indent=2))
    if args.analysis:
        print(analysis.format_analysis(report["analysis"]))
    if comparison:
        report["comparison"] = comparison
        print(analysis.format_comparison(comparison))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
