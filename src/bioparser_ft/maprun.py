"""Run the mapping task on articles, and score the records (plan v2).

    uv run bioparser-map --model outputs/map/sft_v3_f0/lora_adapter --no-examples --out-dir outputs/map/sft_v3
    uv run bioparser-map-score --run outputs/map/sft_v3

bioparser-map writes one JSON file for each article: for each table, the model output, the mapping,
the error, and the records with their cells. A second run skips the articles that are done.

bioparser-map-score compares the records of a run with all the client rows of each article
(outputs/evidence/links.jsonl), or with the gold set (--gold-dir). It also scores the fixed
predictions of the v10 block model of plan v1 on the same articles
(outputs/baseline/v10_predictions.jsonl). A paired bootstrap over the articles compares the two. All the scores come from evaluate.score_document.
Against the gold set (the ETS form), all the levels count, also for scientificName and traitName.
The v10 block model does not write these two columns. Against the client rows, only the levels of
evaluate.CLIENT_METRICS count: the numbers with their taxa and traits. --silver scores against the
targets of bioparser-induce (the words of the article), only on the tables with a target.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .document import load_document
from .maptask import MAPPING_PROMPT_VERSION, map_article

log = logging.getLogger(__name__)
# The gold set of plan v2 (Phase 1.4): never in a model run before the gold is made
GOLD_ARTICLES = frozenset(
    {"073", "014", "001", "043", "094", "117", "162", "165", "136", "040", "047", "128", "034", "112", "179"}
)


def cv_articles(report_path: Path = Path("outputs/evidence/report.json")) -> list[str]:
    """The used articles of the evidence report, without the gold articles."""
    report = json.loads(report_path.read_text())
    return sorted(
        a for a, v in report["per_article"].items() if v["excluded"] is None and a not in GOLD_ARTICLES
    )


def article_paths(links_path: Path = Path("outputs/evidence/links.jsonl")) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    with links_path.open(encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            paths.setdefault(item["article"], Path(item["path"]))
    return paths


def load_model(name: str, revision: str | None, max_seq_length: int, load_in_4bit: bool) -> tuple[Any, Any]:
    """A base model of the Hub (zero-shot), or a LoRA adapter of bioparser-train."""
    if (Path(name) / "adapter_config.json").is_file():
        from .infer import load_for_inference

        return load_for_inference(name, max_seq_length=max_seq_length)
    from unsloth import FastLanguageModel  # Import before transformers so that the patches apply

    model, processor = FastLanguageModel.from_pretrained(
        model_name=name,
        revision=revision,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
        use_exact_model_name=load_in_4bit,  # The pinned weights, as in train.load_model
    )
    FastLanguageModel.for_inference(model)
    return model, processor


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Map the tables of articles with a model (zero-shot or an adapter)."
    )
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--revision", default=None, help="default: the pinned revision of a known model")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--max-seq-length", type=int, default=24576)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--articles", nargs="*", default=None, help="default: the CV articles without the gold")
    ap.add_argument("--shard", default="0/1", help="i/n: this process maps every n-th article from i")
    ap.add_argument("--no-examples", action="store_true", help="no examples in the prompt (a trained model)")
    ap.add_argument(
        "--no-retry", action="store_true", help="no second model call with the error of a mapping"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from .infer import generate_from_messages

    articles = args.articles or cv_articles()
    if GOLD_ARTICLES & set(articles):
        raise SystemExit(f"gold articles are not for model runs: {sorted(GOLD_ARTICLES & set(articles))}")
    i, n = (int(x) for x in args.shard.split("/"))
    articles = articles[i::n]
    paths = article_paths()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    from .train import MODEL_REVISIONS  # The same base weights as the training

    revision = args.revision or MODEL_REVISIONS.get(args.model)
    (args.out_dir / "run.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "revision": revision,
                "load_in_4bit": args.load_in_4bit,
                "examples": not args.no_examples,
                "prompt_version": MAPPING_PROMPT_VERSION,
            },
            indent=2,
        )
    )
    model, processor = load_model(args.model, revision, args.max_seq_length, args.load_in_4bit)

    def generate(messages: list[dict[str, str]], max_new_tokens: int) -> Any:
        return generate_from_messages(
            model, processor, messages, max_new_tokens=max_new_tokens, max_seq_length=args.max_seq_length
        )

    for article in articles:
        out = args.out_dir / f"{article}.json"
        if out.exists():
            continue
        doc = load_document(paths[article], key=article)
        results = map_article(
            doc, generate, args.max_new_tokens, examples=not args.no_examples, retry=not args.no_retry
        )
        out.write_text(json.dumps([asdict(r) for r in results], ensure_ascii=False))
        errors = sum(bool(r.error) for r in results)
        records = sum(len(r.records) for r in results)
        log.info("%s: %d tables, %d errors, %d records", article, len(results), errors, records)


Records = list[dict[str, str]]


def baseline_records(path: Path, run: str) -> dict[str, Records]:
    """The records of a fixed baseline run for each article: the v10 block model of plan v1
    (outputs/baseline/v10_predictions.jsonl has the runs "base" and "base_s2")."""
    out: dict[str, Records] = defaultdict(list)
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            if item["run"] == run:
                out[item["article"]] += item["records"]
    if not out:
        raise SystemExit(f"{path}: no records of the run {run!r}")
    return dict(out)


def client_records(links_path: Path = Path("outputs/evidence/links.jsonl")) -> dict[str, Records]:
    """All the client rows of each used article (the articles that the evidence report does not exclude)."""
    out: dict[str, Records] = defaultdict(list)
    with links_path.open(encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            if item["excluded"] is None:
                out[item["article"]].append(item["record"])
    return dict(out)


def gold_set(gold_dir: Path) -> dict[str, Records]:
    """The gold records of each gold article (outputs/gold/<article>/gold_records.jsonl)."""
    return {
        path.parent.name: [json.loads(line)["record"] for line in path.open(encoding="utf-8")]
        for path in sorted(gold_dir.glob("*/gold_records.jsonl"))
    }


def silver_set(
    mappings_path: Path,
    articles: Iterable[str],
    min_reproduced: float = 0.5,
    links_path: Path = Path("outputs/evidence/links.jsonl"),
) -> tuple[dict[str, Records], dict[str, set[str]]]:
    """The records of the targets of bioparser-induce (the words of the article) for each article,
    with the derived fields of the pipeline, and the tables with a target. Only the tables whose
    induced mapping gives min_reproduced or more of its label rows again (as in data/map/v3)."""
    from .maptask import article_text, derive_fields, read_mapping, result_records

    wanted = set(articles)
    targets: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    with mappings_path.open(encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            rate = item["reproduced"] / item["rows"] if item["rows"] else 0.0
            if item["article"] in wanted and item.get("target") and rate >= min_reproduced:
                targets[item["article"]].append((item["table"], item["target"]))
    paths = article_paths(links_path)
    records: dict[str, Records] = {}
    tables: dict[str, set[str]] = {}
    for article, items in sorted(targets.items()):
        doc = load_document(paths[article], key=article)
        out: list[dict[str, Any]] = []
        for table_id, target in items:
            mapping, _ = read_mapping(target, doc.table(table_id))
            if mapping is not None:
                out += result_records(mapping, doc.table(table_id))
        derive_fields(out, article_text(doc))
        records[article] = [item["record"] for item in out]
        tables[article] = {table_id for table_id, _ in items}
    return records, tables


def score_main(argv: Sequence[str] | None = None) -> None:
    from .analysis import INTERVAL_METRICS, format_comparison, paired_bootstrap
    from .evaluate import (
        CLIENT_METRICS,
        ETS_SCORED_COLUMNS,
        SCORED_COLUMNS,
        aggregate,
        format_summary,
        score_document,
    )

    ap = argparse.ArgumentParser(
        description="Score a run of the mapping task and compare it with the v10 block model."
    )
    ap.add_argument("--run", type=Path, required=True, help="the --out-dir of bioparser-map")
    ap.add_argument("--baseline-file", type=Path, default=Path("outputs/baseline/v10_predictions.jsonl"))
    ap.add_argument(
        "--baseline", default="base", choices=("base", "base_s2"), help="the v10 run: seed 3407 or 3408"
    )
    other = ap.add_mutually_exclusive_group()
    other.add_argument(
        "--gold-dir",
        type=Path,
        default=None,
        help="score against the gold set (for example outputs/gold), not against the client rows",
    )
    other.add_argument(
        "--silver",
        type=Path,
        default=None,
        help="score against the targets of bioparser-induce (for example outputs/mappings/mappings.jsonl),"
        " only on the tables with a target, without the block model",
    )
    args = ap.parse_args(argv)
    if args.silver is not None:
        run_articles = [p.stem for p in args.run.glob("*.json") if p.stem != "run"]
        silver, silver_tables = silver_set(args.silver, run_articles)
        scores = {}
        for article, want in silver.items():
            results = json.loads((args.run / f"{article}.json").read_text())
            got = [
                r["record"]
                for res in results
                if res["table"] in silver_tables[article]
                for r in res["records"]
            ]
            scores[article] = score_document(got, want, ETS_SCORED_COLUMNS)
        if not scores:
            raise SystemExit("no mapped article has a table with a target")
        summary = aggregate(list(scores.values()))
        print(f"{len(scores)} articles, {sum(len(t) for t in silver_tables.values())} tables with a target")
        print(f"\n== mapping task ({args.run.name}) against the targets\n{format_summary(summary)}")
        print(format_summary(summary, INTERVAL_METRICS))
        return
    reference = gold_set(args.gold_dir) if args.gold_dir is not None else client_records()
    gold = args.gold_dir is not None
    # The gold set has the ETS form. The client rows give only the numbers with their taxa and traits.
    columns = ETS_SCORED_COLUMNS if gold else SCORED_COLUMNS
    metrics = INTERVAL_METRICS if gold else CLIENT_METRICS
    shown = None if gold else metrics  # format_summary: all the main values, or only these levels
    baseline = baseline_records(args.baseline_file, args.baseline)
    done = sorted(p.stem for p in args.run.glob("*.json") if p.stem != "run" and p.stem in reference)
    if not done:
        raise SystemExit("no mapped article has reference records")
    mapped: dict[str, Any] = {}
    block: dict[str, Any] = {}
    errors = tables = 0
    for article in done:
        results = json.loads((args.run / f"{article}.json").read_text())
        tables += len(results)
        errors += sum(bool(r["error"]) for r in results)
        records = [r["record"] for res in results for r in res["records"]]
        mapped[article] = score_document(records, reference[article], columns)
        block[article] = score_document(baseline.get(article, []), reference[article], columns)
    print(f"{len(done)} articles, {tables} tables, {errors} tables with a bad mapping")
    print(f"\n== block model (v10 {args.baseline})\n{format_summary(aggregate(list(block.values())), shown)}")
    print(f"\n== mapping task ({args.run.name})\n{format_summary(aggregate(list(mapped.values())), shown)}")
    print("\nB = mapping task, A = block model")
    print(format_comparison(paired_bootstrap(block, mapped, metrics)))
