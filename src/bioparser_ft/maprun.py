"""Run the mapping task on articles, and score it against the block model (plan v2, Phase 2.7).

    uv run bioparser-map --model Qwen/Qwen3.5-4B --out-dir outputs/map/qwen4b-zero --shard 0/2
    uv run bioparser-map-score --run outputs/map/qwen4b-zero

bioparser-map writes one JSON file for each article: for each table, the model output, the mapping,
the error, and the records with their cells. A second run skips the articles that are done.

bioparser-map-score compares the records of the mapping task with the label rows of the v10 test
folds (the rows that the builder keeps), and with the predictions of the v10 block model on the
same articles. Both use evaluate.score_document. The gold articles of plan v2 are not used.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .document import load_document
from .maptask import MAPPING_PROMPT_VERSION, map_article
from .rowformat import parse_model_text

log = logging.getLogger(__name__)
# The gold set of plan v2 (Phase 1.4): never in a model run before the gold is made
GOLD_ARTICLES = frozenset(
    {"073", "014", "001", "043", "094", "117", "162", "165", "136", "040", "047", "128", "034", "112", "179"}
)
DEFAULT_REVISIONS = {"Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"}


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
        model_name=name, revision=revision, max_seq_length=max_seq_length, load_in_4bit=load_in_4bit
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
    revision = args.revision or DEFAULT_REVISIONS.get(args.model)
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


def v10_gold_and_predictions(
    cv_dir: Path, run_dir: Path, tag: str, run: str
) -> tuple[dict[str, Records], dict[str, Records]]:
    """The label rows (the targets of the test blocks) and the v10 predictions, for each article."""
    gold: dict[str, list[dict[str, str]]] = defaultdict(list)
    pred: dict[str, list[dict[str, str]]] = defaultdict(list)
    for fold in range(5):
        test = cv_dir / f"{tag}_base_f{fold}" / "test.jsonl"
        preds = run_dir / f"{tag}_{run}_f{fold}" / "preds_test.jsonl"
        if not test.is_file() or not preds.is_file():
            continue
        for line in test.open(encoding="utf-8"):
            ex = json.loads(line)
            target = next(m["content"] for m in ex["messages"] if m["role"] == "assistant")
            gold[ex["article_id"]] += parse_model_text(target).records
        block_article = {
            json.loads(line)["id"]: json.loads(line)["article_id"] for line in test.open(encoding="utf-8")
        }
        for line in preds.open(encoding="utf-8"):
            p = json.loads(line)
            pred[block_article[p["id"]]] += parse_model_text(
                p["output"], complete=p.get("complete", True)
            ).records
    return dict(gold), dict(pred)


def score_main(argv: Sequence[str] | None = None) -> None:
    from .analysis import format_comparison, paired_bootstrap
    from .evaluate import aggregate, format_summary, score_document

    ap = argparse.ArgumentParser(description="Score the mapping task against the v10 block model.")
    ap.add_argument("--run", type=Path, required=True, help="the --out-dir of bioparser-map")
    ap.add_argument("--cv-dir", type=Path, default=Path("data/cv"))
    ap.add_argument("--cv-runs", type=Path, default=Path("outputs/cv"))
    ap.add_argument("--tag", default="v10")
    ap.add_argument("--baseline", default="base", help="the v10 run to compare: base or base_s2")
    ap.add_argument(
        "--gold-dir",
        type=Path,
        default=None,
        help="score against the gold set (outputs/gold/<article>/gold_records.jsonl), not the client rows",
    )
    ap.add_argument(
        "--client-rows",
        action="store_true",
        help="score against all the client rows of each article (links.jsonl), not the pruned v10 targets",
    )
    args = ap.parse_args(argv)
    gold, v10 = v10_gold_and_predictions(args.cv_dir, args.cv_runs, args.tag, args.baseline)
    if args.client_rows:
        # The v10 targets are pruned (blocks.prune_cells empties a cell that is not in the block, for
        # example a locality of the methods). A full record needs the unpruned client rows.
        client: dict[str, Records] = defaultdict(list)
        with Path("outputs/evidence/links.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                item = json.loads(line)
                if item["excluded"] is None and item["article"] in gold:
                    client[item["article"]].append(item["record"])
        gold = dict(client)
    if args.gold_dir is not None:
        gold = {
            path.parent.name: [json.loads(line)["record"] for line in path.open(encoding="utf-8")]
            for path in sorted(args.gold_dir.glob("*/gold_records.jsonl"))
        }
    done = sorted(p.stem for p in args.run.glob("*.json") if p.stem != "run" and p.stem in gold)
    if not done:
        raise SystemExit("no mapped article with gold rows")
    mapped: dict[str, Any] = {}
    block: dict[str, Any] = {}
    errors = tables = 0
    for article in done:
        results = json.loads((args.run / f"{article}.json").read_text())
        tables += len(results)
        errors += sum(bool(r["error"]) for r in results)
        records = [r["record"] for res in results for r in res["records"]]
        mapped[article] = score_document(records, gold[article])
        block[article] = score_document(v10.get(article, []), gold[article])
    print(f"{len(done)} articles, {tables} tables, {errors} tables with a bad mapping")
    print(f"\n== block model ({args.tag} {args.baseline})\n{format_summary(aggregate(list(block.values())))}")
    print(f"\n== mapping task ({args.run.name})\n{format_summary(aggregate(list(mapped.values())))}")
    print("\nB = mapping task, A = block model")
    print(format_comparison(paired_bootstrap(block, mapped)))
