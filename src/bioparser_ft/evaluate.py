"""Field-level evaluation of generated TSV against the gold labels (stdlib only).

Training loss says little about extraction quality; these metrics do. All are
computed on normalised values (case, whitespace, "5.20" == "5.2"):

* row   - exact match of whole records (all generated columns except references)
* cell  - (taxon, trait, column, value) facts for non-empty cells: robust to row
          order and to one wrong cell spoiling a whole row
* value - cell metric restricted to the numeric columns (the core of the task)
* numbers - (taxon, column, value) facts for the numeric columns. The trait name is not compared,
          so this metric shows if the model copies the correct numbers for the correct taxon.
* value_lenient - the value metric with a lenient trait name: "ZYW", "zygomatic width (ZYW)",
          "ZYW - zygomatic width" and "ZYW: zygomatic width" are the same trait (trait_keys).
          The difference between value and value_lenient is the error from the form of the name.

For each level, TP is the number of generated items that are also gold items, FP the other
generated items, and FN the other gold items:

* precision = TP / (TP + FP): the part of the generated items that are correct
* f1        = 2 * precision * R / (precision + R), with R = TP / (TP + FN)
* accuracy  = TP / (TP + FP + FN). An extraction task has no true negatives, so the usual
              (TP + TN) / all is not defined. This is the Jaccard index of the two multisets.

The code adds the counts of all documents, then it calculates these values (micro average).
Two values are the part of the documents that agree (macro average):

* exact_match      - the generated rows are the gold rows, in any sequence (row P = R = 1)
* references_exact - citation identical

When the input text of each block is known (evaluate_files), the summary also has:

* grounded_share - the part of the generated numbers that are in the input of their block.
          A number that is not in the input is a value that the model invented.
* empty_blocks, empty_blocks_with_records - the blocks with no gold records ("no records"), and
          the part of them for which the model wrote records (it did not abstain).

The false-positive rate of a level is 1 - precision, and the false-negative rate is 1 - recall.

CLI:  bioparser-evaluate --dataset data/processed/test.jsonl --predictions preds.jsonl
      [--analysis] [--compare other_preds.jsonl] [--out report.json]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from .coverage import VALUE_COLUMNS, invented_numbers
from .rowformat import parse_model_text
from .schema import DOCUMENT_COLUMNS, MODEL_COLUMNS

SCORED_COLUMNS = tuple(c for c in MODEL_COLUMNS if c not in DOCUMENT_COLUMNS)
TAXON = "verbatimScientificName"
TRAIT = "verbatimTraitName"
KEY_COLUMNS = (TAXON, TRAIT)
METRICS = ("row", "record_lenient", "cell", "value", "numbers", "value_lenient")
SCORES = ("precision", "f1", "accuracy")
# The keys of scalar_metrics(), for example "cell_f1"
SCALAR_METRICS = (
    *(f"{level}_{score}" for level in METRICS for score in SCORES),
    "exact_match",
    "references_exact",
)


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
        k = key(r) if key else tuple(_norm(r.get(c, "")) for c in KEY_COLUMNS)
        for col in columns:
            if col not in KEY_COLUMNS and (v := _norm(r.get(col, ""))):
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
    """Map each trait name to the id of its group: names with a shared trait_keys key, and names that
    are linked by a chain of shared keys, are in one group."""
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
    pred: Sequence[Mapping[str, str]], gold: Sequence[Mapping[str, str]], block: str | None = None
) -> dict[str, Any]:
    """Counts (tp, n_pred, n_gold) per metric for one article.

    block: the input text of the model for this example. With it, the result also has
    "grounding" = (generated numbers in the block, generated numbers).
    """
    rows_p = Counter(tuple(_norm(r.get(c, "")) for c in SCORED_COLUMNS) for r in pred)
    rows_g = Counter(tuple(_norm(r.get(c, "")) for c in SCORED_COLUMNS) for r in gold)
    groups = lenient_trait_groups(r.get(TRAIT, "") for r in (*pred, *gold))

    def taxon_only(r: Mapping[str, str]) -> tuple[str, ...]:
        return (_norm(r.get(TAXON, "")),)

    def lenient(r: Mapping[str, str]) -> tuple[str, ...]:
        return (_norm(r.get(TAXON, "")), groups[r.get(TRAIT, "")])

    def full_record(r: Mapping[str, str]) -> tuple[str, ...]:
        """All the scored columns of a record, with the lenient trait name: a correct full record."""
        return tuple(groups[r.get(c, "")] if c == TRAIT else _norm(r.get(c, "")) for c in SCORED_COLUMNS)

    records_p = Counter(full_record(r) for r in pred)
    records_g = Counter(full_record(r) for r in gold)

    out: dict[str, Any] = {}
    for name, p, g in (
        ("row", rows_p, rows_g),
        ("record_lenient", records_p, records_g),
        ("cell", _facts(pred, SCORED_COLUMNS), _facts(gold, SCORED_COLUMNS)),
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
        result["references_exact"] = sum(d["references_exact"] for d in doc_scores) / len(doc_scores)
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


def scalar_metrics(summary: Mapping[str, Any]) -> dict[str, float]:
    """Return the aggregate() values as one flat dict for a log, for example {"cell_f1": 0.8}."""
    out = {f"{level}_{score}": float(summary[level][score]) for level in METRICS for score in SCORES}
    for key in ("exact_match", "references_exact"):
        if key in summary:  # Not there for 0 documents
            out[key] = float(summary[key])
    return out


def format_summary(summary: Mapping[str, Any]) -> str:
    """One line with the main values of aggregate(), for a progress log."""
    cell = summary["cell"]
    text = (
        f"cell P {cell['precision']:.3f} F1 {cell['f1']:.3f} acc {cell['accuracy']:.3f}"
        f", value F1 {summary['value']['f1']:.3f}, row F1 {summary['row']['f1']:.3f}"
        f", record F1 (lenient trait) {summary['record_lenient']['f1']:.3f}"
    )
    if "exact_match" in summary:
        text += f", exact match {summary['exact_match']:.3f}"
    return f"{text} ({summary['documents']} documents)"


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
    doc = score_document(parsed.records, parse_model_text(gold_tsv).records, block)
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
