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
targets of bioparser-induce (the words of the article), only on the tables with a target. With
--predictions of the block model, the records first get the ETS form of bioparser-extract (their
evidence, traitnames.article_trait_names and maptask.derive_fields), and the gold articles are not
used:

    uv run bioparser-map-score --predictions outputs/baseline/v10_predictions.jsonl --name base \\
        --silver outputs/mappings/mappings.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import re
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
_SAFE_ARTICLE_ID = re.compile(r"^[^/\\\x00]+$")


def _safe_child_path(base_dir: Path, name: str, suffix: str = "") -> Path:
    """Validate an article ID and verify the resulting path stays strictly inside base_dir."""
    if (
        not name
        or name in (".", "..")
        or ".." in name
        or not _SAFE_ARTICLE_ID.fullmatch(name)
        or Path(name).name != name
    ):
        raise ValueError(f"unsafe article identifier: {name!r}")
    root = base_dir.resolve()
    target = (root / f"{name}{suffix}").resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f"path escapes output directory: {target}")
    return target


def cv_articles(report_path: Path = Path("outputs/evidence/report.json")) -> list[str]:
    """The used articles of the evidence report, without the gold articles."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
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
    from .infer import _write_atomic

    _write_atomic(
        args.out_dir / "run.json",
        json.dumps(
            {
                "model": args.model,
                "revision": revision,
                "load_in_4bit": args.load_in_4bit,
                "examples": not args.no_examples,
                "prompt_version": MAPPING_PROMPT_VERSION,
            },
            indent=2,
        ),
    )
    model, processor = load_model(args.model, revision, args.max_seq_length, args.load_in_4bit)

    def generate(messages: list[dict[str, str]], max_new_tokens: int) -> Any:
        return generate_from_messages(
            model, processor, messages, max_new_tokens=max_new_tokens, max_seq_length=args.max_seq_length
        )

    for article in articles:
        out = _safe_child_path(args.out_dir, article, ".json")
        if out.exists():
            continue
        doc = load_document(paths[article], key=article)
        results = map_article(
            doc, generate, args.max_new_tokens, examples=not args.no_examples, retry=not args.no_retry
        )
        _write_atomic(out, json.dumps([asdict(r) for r in results], ensure_ascii=False))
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
    out: dict[str, Records] = {}
    for path in sorted(gold_dir.glob("*/gold_records.jsonl")):
        with path.open(encoding="utf-8") as fh:
            out[path.parent.name] = [json.loads(line)["record"] for line in fh if line.strip()]
    return out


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


def silver_scores_of_predictions(
    predictions: Path, name: str, mappings: Path, links_path: Path = Path("outputs/evidence/links.jsonl")
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """The scores of a run of the block model (a predictions file) against the silver targets, in the
    ETS form of bioparser-extract: the records with their evidence in a table with a target, with
    the names of the article (traitnames.article_trait_names, taxonnames.article_taxon_names) and the
    derived fields. The gold articles are not used. Also gives the part of the aligned records with
    the same names as the target (verbatimScientificName, scientificName, verbatimTraitName and
    traitName)."""
    from .analysis import align_rows
    from .evaluate import ETS_SCORED_COLUMNS, _field, score_document
    from .evidence import index_document, link_records
    from .maptask import article_text, derive_fields
    from .taxonnames import article_taxon_names
    from .traitnames import article_trait_names

    runs = {a: r for a, r in baseline_records(predictions, name).items() if a not in GOLD_ARTICLES}
    silver, tables = silver_set(mappings, runs, links_path=links_path)
    paths = article_paths(links_path)
    scores: dict[str, dict[str, Any]] = {}
    same = dict.fromkeys(("verbatimScientificName", "scientificName", "verbatimTraitName", "traitName"), 0)
    pairs = 0
    for article, want in sorted(silver.items()):
        doc = load_document(paths[article], key=article)
        records = runs[article]
        items: list[dict[str, Any]] = [
            {"record": dict(r), "table": e.table, "cells": e.cells, "text": e.quote}
            for r, e in zip(records, link_records(records, index_document(doc)), strict=True)
            if e.kind == "table" and e.table in tables[article]
        ]
        text = article_text(doc)
        article_trait_names(items, doc, text)
        taxon_hints = article_taxon_names(items, doc)
        derive_fields(items, text, hints=taxon_hints)
        got = [item["record"] for item in items]
        scores[article] = score_document(got, want, ETS_SCORED_COLUMNS)
        for i, j in align_rows(got, want):
            pairs += 1
            for column in same:
                same[column] += _field(got[i], column) == _field(want[j], column)
    return scores, {column: n / pairs if pairs else 0.0 for column, n in same.items()}


def _ets_files_by_stem(ets_dir: Path) -> dict[str, Path]:
    """Index delivered ETS JSON files by stem (preferring ``*.ets.json`` over plain ``*.json``,
    skipping ``*.job.json`` and non-article metadata files)."""
    by_stem: dict[str, Path] = {}
    for path in sorted(ets_dir.glob("*.json")):
        if path.name.endswith(".job.json") or path.stem in {"run", "jobs", "summary"}:
            continue
        is_ets = path.name.endswith(".ets.json")
        stem = path.name.removesuffix(".ets.json") if is_ets else path.stem
        if is_ets or stem not in by_stem:
            by_stem[stem] = path
    return by_stem


def score_main(argv: Sequence[str] | None = None) -> None:
    from .analysis import INTERVAL_METRICS, format_comparison, paired_bootstrap
    from .evaluate import (
        CLIENT_METRICS,
        ETS_SCORED_COLUMNS,
        SCORED_COLUMNS,
        aggregate,
        format_summary,
        load_ets_records,
        score_document,
    )

    ap = argparse.ArgumentParser(
        description="Score a run (of the mapping task, of a predictions file, or of delivered ETS JSONs) "
        "and compare it with the v10 block model."
    )
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="the --out-dir of bioparser-map")
    source.add_argument(
        "--predictions",
        type=Path,
        help="a predictions file (one line for each run, fold and article, as the baseline file), "
        "for example of the block model or of bioparser-ensemble; --name selects the run",
    )
    source.add_argument(
        "--ets-dir",
        type=Path,
        help="a directory of delivered ETS v0.10 JSON files (from bioparser-extract --out-dir or "
        "BioParser /api/jobs/{id}/ets); filenames match article stems (optionally ending in .ets.json)",
    )
    ap.add_argument("--name", help="the run of --predictions")
    ap.add_argument("--baseline-file", type=Path, default=Path("outputs/baseline/v10_predictions.jsonl"))
    ap.add_argument("--baseline", default="base", help="the run of the baseline file (v10: base or base_s2)")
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
        " only on the tables with a target, without the baseline; with --predictions, in the ETS form of"
        " bioparser-extract and without the gold articles",
    )
    args = ap.parse_args(argv)
    if args.predictions is not None and not args.name:
        ap.error("--predictions needs --name")
    if args.silver is not None and args.predictions is not None:
        scores, same = silver_scores_of_predictions(args.predictions, args.name, args.silver)
        if not scores:
            raise SystemExit("no article of the run has a table with a target")
        summary = aggregate(list(scores.values()))
        print(
            f"{len(scores)} articles (without the gold articles) of the run {args.name!r} against the targets"
        )
        print(format_summary(summary))
        print(format_summary(summary, INTERVAL_METRICS))
        print(
            "aligned records, the same as the target: " + ", ".join(f"{c} {v:.3f}" for c, v in same.items())
        )
        return
    if args.silver is not None and args.ets_dir is not None:
        from .evidence import index_document, link_records

        ets_raw = _ets_files_by_stem(args.ets_dir)
        ets_by_cf = {stem.casefold(): path for stem, path in ets_raw.items()}
        paths = article_paths()
        matched_articles = [a for a in paths if a in ets_raw or a.casefold() in ets_by_cf]
        silver, silver_tables = silver_set(args.silver, matched_articles or list(ets_raw))
        scores = {}
        for article, want in sorted(silver.items()):
            ets_path = ets_raw.get(article) or ets_by_cf.get(article.casefold())
            if ets_path is None:
                continue
            got = load_ets_records(ets_path)
            if article in paths and article in silver_tables:
                doc = load_document(paths[article], key=article)
                got = [
                    r
                    for r, e in zip(got, link_records(got, index_document(doc)), strict=True)
                    if e.kind == "table" and e.table in silver_tables[article]
                ]
            scores[article] = score_document(got, want, ETS_SCORED_COLUMNS)
        if not scores:
            raise SystemExit("no ETS file matches an article with a silver target")
        summary = aggregate(list(scores.values()))
        print(f"{len(scores)} articles of {args.ets_dir} against the silver targets")
        print(format_summary(summary))
        print(format_summary(summary, INTERVAL_METRICS))
        return
    if args.silver is not None:
        run_articles = [p.stem for p in args.run.glob("*.json") if p.stem != "run"]
        silver, silver_tables = silver_set(args.silver, run_articles)
        scores = {}
        for article, want in silver.items():
            results = json.loads((args.run / f"{article}.json").read_text(encoding="utf-8"))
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
    run_records: dict[str, Records] = {}
    if args.predictions is not None:
        run_name = args.name
        run_records = {
            a: r for a, r in baseline_records(args.predictions, args.name).items() if a in reference
        }
        print(f"{len(run_records)} articles of the run {args.name!r}")
    elif args.ets_dir is not None:
        run_name = args.ets_dir.name
        for stem, path in _ets_files_by_stem(args.ets_dir).items():
            key = stem if stem in reference else stem.casefold()
            if key in reference:
                run_records[key] = load_ets_records(path)
        print(f"{len(run_records)} articles of ETS dir {args.ets_dir}")
    else:
        run_name = args.run.name
        errors = tables = 0
        for path in sorted(args.run.glob("*.json")):
            if path.stem == "run" or path.stem not in reference:
                continue
            results = json.loads(path.read_text(encoding="utf-8"))
            tables += len(results)
            errors += sum(bool(r["error"]) for r in results)
            run_records[path.stem] = [r["record"] for res in results for r in res["records"]]
        print(f"{len(run_records)} articles, {tables} tables, {errors} tables with a bad mapping")
    if not run_records:
        raise SystemExit("no article of the run has reference records")
    mapped = {a: score_document(r, reference[a], columns) for a, r in sorted(run_records.items())}
    block = {a: score_document(baseline.get(a, []), reference[a], columns) for a in mapped}
    print(f"\n== baseline ({args.baseline})\n{format_summary(aggregate(list(block.values())), shown)}")
    print(f"\n== run ({run_name})\n{format_summary(aggregate(list(mapped.values())), shown)}")
    print("\nB = run, A = baseline")
    print(format_comparison(paired_bootstrap(block, mapped, metrics)))
