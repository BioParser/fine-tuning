"""CLI: build train/val/test JSONL from client ETS TSVs + parsed PDFs (stdlib only).

    uv run bioparser-build-dataset \\
        --tsv-dir fine_tuning_data/ets_tsv --markdown-dir fine_tuning_data/parsed

Per article (one parsed PDF + all TSVs linked to it) this

1. pairs the TSVs with the parsed PDFs (pairing.py: file name, manifest.tsv, and citation;
   identical parsed texts merge into one article),
2. reads the TSVs quote-aware and normalises cells/vocabularies (tsv.read_ets_tsv), uses one
   citation for the article and removes duplicate rows,
3. checks that the parsed PDF contains the labelled values and taxa (coverage.label_coverage)
   and excludes pairs below --min-coverage / --min-name-coverage / --min-evidence-coverage,
4. removes rows that have no value in the parsed text (coverage.row_support) unless
   --keep-unsupported-rows is set, and prunes cells absent from the block (blocks.prune_cells),
5. splits long articles into blocks of --block-chars characters (blocks.py) and assigns each row
   to its block via blocks.label_blocks (or evidence-based assignment under --ets-targets),
6. serialises targets in key=value or json format (rowformat.to_model_text), optionally with
   --two-step traits examples, --glossary, --doc-header, or --table-form,
7. assigns train/val/test by a hash of the citation so multi-file papers never straddle splits,
8. writes chat-format JSONL plus build_report.json atomically,
9. with --augment-factor F, adds simulated train examples via augment.simulate.

Token-length filtering happens at training time with the real tokenizer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .augment import METHODS as AUGMENT_METHODS
from .augment import Article, simulate
from .blocks import (
    DEFAULT_BLOCK_CHARS,
    LabelledBlocks,
    all_block_glossaries,
    enrich_heads,
    has_table,
    label_blocks,
)
from .coverage import Coverage, label_coverage, numbers_in, row_support
from .document import Document, load_document
from .ets_targets import assign_rows_with_evidence, purify_article_records
from .evidence import Evidence, index_document, link_records
from .gold import GOLD_ARTICLES
from .io_utils import write_atomic
from .pairing import (
    MIN_VALUES_TO_JUDGE as MIN_VALUES_TO_JUDGE,
)
from .pairing import (
    Pairing as Pairing,
)
from .pairing import (
    SourceArticle as SourceArticle,
)
from .pairing import (
    citation_key,
    pair_articles_detailed,
    unique_article_rows_counted,
)
from .pairing import (
    exclusion_reason as exclusion_reason,
)
from .pairing import (
    join_by_citation as join_by_citation,
)
from .pairing import (
    read_article_records as read_article_records,
)
from .rowformat import to_model_text, traits_text
from .schema import (
    DEFAULT_FORMAT,
    DEFAULT_PROMPT,
    OUTPUT_FORMATS,
    PROMPT_VERSION,
    SYSTEM_PROMPTS,
    block_messages,
    traits_messages,
)
from .tableform import DEFAULT_TABLE_FORM, TABLE_FORMS, table_form_text
from .tsv import Record

log = logging.getLogger(__name__)
SPLITS = ("train", "val", "test")
_citation_key = citation_key
pair_articles = pair_articles_detailed
unique_article_rows = unique_article_rows_counted


def stable_fraction(key: str, salt: str) -> float:
    """Deterministic pseudo-random number in [0, 1) for a key (sha256-based)."""
    digest = hashlib.sha256(f"{salt}\x00{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_split(
    key: str, val_fraction: float, test_fraction: float, salt: str, *, folds: int = 0, fold: int = 0
) -> str:
    """Return "train", "val" or "test" for an article.

    With folds = K (cross-validation), the articles go into K folds. Fold `fold` is the test
    split, and test_fraction is not used. After K builds with fold = 0 ... K - 1, each article
    was in the test split one time. val_fraction of the other articles is the val split.
    """
    u = stable_fraction(key, salt)
    if folds:
        if int(u * folds) == fold:
            return "test"
        return "val" if stable_fraction(key, salt + "/val") < val_fraction else "train"
    if u < test_fraction:
        return "test"
    if u < test_fraction + val_fraction:
        return "val"
    return "train"


@dataclass(frozen=True)
class BuildConfig:
    """Configuration for building train/val/test JSONL datasets from ETS TSVs and parsed PDFs."""

    tsv_dir: Path
    markdown_dir: Path
    out_dir: Path
    manifest: Path | None = None
    val_fraction: float = 0.1
    test_fraction: float = 0.1
    min_coverage: float = 0.5
    min_name_coverage: float = 0.5
    min_evidence_coverage: float = 0.0
    salt: str = "bioparser-split-v1"
    keep_unsupported_rows: bool = False
    folds: int = 0
    fold: int = 0
    block_chars: int = DEFAULT_BLOCK_CHARS
    prompt: str = DEFAULT_PROMPT
    two_step: bool = False
    keep_all_cells: bool = False
    output_format: str = DEFAULT_FORMAT
    glossary: bool = False
    augment_factor: float = 1.0
    augment_methods: tuple[str, ...] = AUGMENT_METHODS
    exclude: frozenset[str] = frozenset()
    table_form: str = DEFAULT_TABLE_FORM
    doc_header: bool = False
    ets_targets: bool = False
    align_names: bool = False
    keep_unlinked_rows: bool = False
    drop_references: bool = False
    keep_test_table_blocks: bool = True

    def validate(self) -> None:
        if self.table_form not in TABLE_FORMS:
            raise ValueError(f"unknown table form {self.table_form!r}; use one of {TABLE_FORMS}")
        if self.output_format not in OUTPUT_FORMATS:
            raise ValueError(f"unknown output format {self.output_format!r}; use one of {OUTPUT_FORMATS}")
        if self.prompt not in SYSTEM_PROMPTS:
            raise ValueError(f"unknown prompt {self.prompt!r}; use one of {sorted(SYSTEM_PROMPTS)}")
        if self.folds and not (self.folds >= 2 and 0 <= self.fold < self.folds):
            raise ValueError(f"fold must be 0 ... {self.folds - 1}, and folds must be 2 or more")
        if self.augment_factor < 1.0:
            raise ValueError("augment_factor must be 1.0 (no simulated examples) or more")
        if self.augment_factor > 1.0 and (
            self.two_step or self.glossary or self.keep_unsupported_rows or self.keep_all_cells
        ):
            raise ValueError(
                "simulated examples (augment_factor) are not available with two_step, glossary, "
                "keep_unsupported_rows or keep_all_cells"
            )


@dataclass
class ExampleInfo:
    id: str
    split: str | None
    source_markdown: str
    source_tsvs: list[str]
    n_rows: int
    n_input_chars: int
    value_coverage: float | None
    name_coverage: float | None
    missing_values_sample: list[str]
    excluded_reason: str | None
    warnings: list[str]
    evidence_coverage: float | None = None
    duplicate_rows: int = 0  # Removed: equal to an earlier row
    unsupported_rows: int = 0  # Removed: no value of the row is in the parsed text
    partly_supported_rows: int = 0  # Kept: some values of the row are not in the parsed text
    rows_not_in_block: int = 0  # Removed: the values or the taxon name are not in the block of the row
    cells_not_in_block: dict[str, int] = field(default_factory=dict)  # Emptied cells (blocks.prune_cells)
    duplicate_rows_after_pruning: int = 0
    rows_without_values_after_pruning: int = 0  # Removed: prune_cells emptied all their values
    n_blocks: int = 0  # The number of examples of the article (blocks.split_blocks)
    blocks_without_rows: int = 0  # Blocks of text without label rows: the target is only the header
    table_blocks_without_rows: int = 0  # Not used in train/val: blocks with a table but without label rows


@dataclass
class _EvidenceResolution:
    records: list[Record]
    reason: str | None
    doc: Document | None = None
    ev_ratio: float | None = None
    purified_evidences: list[Evidence] | None = None
    purify_cells_removed: Counter[str] = field(default_factory=Counter)
    unsupported: int = 0
    partly: int = 0


def _resolve_article_evidence(
    article: SourceArticle,
    records: list[Record],
    cov: Coverage,
    cfg: BuildConfig,
    warnings: list[str],
) -> _EvidenceResolution:
    """Run coverage/exclusion checks, optional structured-PDF evidence linking/purification, and row support filtering."""
    example_id = article.id
    markdown = article.markdown
    # Check cheap text-level coverage and --exclude-articles FIRST before loading structured JSON / linking evidence
    reason = exclusion_reason(records, cov, cfg.min_coverage, cfg.min_name_coverage)
    if reason is None and example_id in cfg.exclude:
        reason = "held out (--exclude-articles)"  # For example the gold articles: in no split

    doc: Document | None = None
    ev_ratio: float | None = None
    purified_records: list[Record] | None = None
    purified_evidences: list[Evidence] | None = None
    purify_cells_removed: Counter[str] = Counter()

    if reason is None and (cfg.ets_targets or cfg.min_evidence_coverage > 0) and records:
        if article.pair.markdown.path.suffix != ".zip":
            warnings.append("structured_content unavailable: MinerU .zip required for evidence checks")
            reason = "structured_content unavailable (.zip required)"
        else:
            try:
                doc = load_document(article.pair.markdown.path, key=example_id)
            except (OSError, ValueError) as exc:
                warnings.append(f"structured_content unavailable for evidence check: {exc}")
                reason = f"structured_content unavailable: {exc}"
                doc = None

    if doc is not None:
        if cfg.ets_targets:
            purified_records, purified_evidences, pstats = purify_article_records(
                doc,
                records,
                drop_references=cfg.drop_references,
                align_names=cfg.align_names,
                keep_unlinked_rows=cfg.keep_unlinked_rows,
            )
            ev_ratio = pstats.evidence_ratio
            purify_cells_removed = pstats.cells_removed
        else:
            evs = link_records(records, index_document(doc))
            ev_ratio = sum(e.kind != "none" for e in evs) / len(evs) if evs else None
        reason = exclusion_reason(
            records,
            cov,
            cfg.min_coverage,
            cfg.min_name_coverage,
            evidence_ratio=ev_ratio,
            min_evidence_coverage=cfg.min_evidence_coverage,
        )

    unsupported = partly = 0
    if reason is None:
        if cfg.ets_targets and purified_records is not None:
            if cfg.keep_unlinked_rows and not cfg.keep_unsupported_rows:
                text_numbers = numbers_in(markdown)
                support = [row_support(rec, text_numbers) for rec in purified_records]
                partly = support.count("some")
                kept_pairs = [
                    (rec, ev)
                    for rec, ev, s in zip(purified_records, purified_evidences or [], support, strict=True)
                    if s != "none"
                ]
                unsupported = len(records) - len(kept_pairs)
                records = [r for r, _ in kept_pairs]
                purified_evidences = [e for _, e in kept_pairs]
            else:
                unsupported = len(records) - len(purified_records)
                records = purified_records
            if not records:
                reason = "no label row has PDF evidence"
        else:
            if cfg.drop_references:
                for rec in records:
                    rec["references"] = ""
            text_numbers = numbers_in(markdown)
            support = [row_support(rec, text_numbers) for rec in records]
            partly = support.count("some")
            if not cfg.keep_unsupported_rows:
                kept = [rec for rec, s in zip(records, support, strict=True) if s != "none"]
                unsupported = len(records) - len(kept)
                records = kept
                if not records:
                    reason = "no label row has a value in the parsed text"

    return _EvidenceResolution(
        records=records,
        reason=reason,
        doc=doc,
        ev_ratio=ev_ratio,
        purified_evidences=purified_evidences,
        purify_cells_removed=purify_cells_removed,
        unsupported=unsupported,
        partly=partly,
    )


def _label_article_blocks(
    markdown: str,
    records: Sequence[Mapping[str, str]],
    ev: _EvidenceResolution,
    cfg: BuildConfig,
) -> LabelledBlocks:
    """Split article markdown into blocks and assign/prune label rows using ``blocks.label_blocks``."""
    if cfg.ets_targets and ev.doc is not None and ev.purified_evidences is not None:
        doc = ev.doc
        purified_evs = ev.purified_evidences
        labelled = label_blocks(
            markdown,
            records,
            cfg.block_chars,
            keep_unsupported_rows=cfg.keep_unsupported_rows,
            keep_all_cells=cfg.keep_all_cells,
            assigner=lambda blks, recs, hd: assign_rows_with_evidence(blks, recs, purified_evs, doc, hd),
            prune_when_keeping_unsupported=True,
        )
        labelled.cells_removed.update(ev.purify_cells_removed)
        return labelled
    return label_blocks(
        markdown,
        records,
        cfg.block_chars,
        keep_unsupported_rows=cfg.keep_unsupported_rows,
        keep_all_cells=cfg.keep_all_cells,
    )


def _records_row(
    block_id: str,
    where: dict[str, Any],
    block_rows: Sequence[Mapping[str, str]],
    split: str,
    fields: dict[str, Any],
    cfg: BuildConfig,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one records JSONL example for a block (``extra`` adds simulated-example fields)."""
    return {
        "id": block_id,
        "task": "records",
        "two_step": cfg.two_step,
        "article_id": fields["article_id"],
        "part": where["part"],
        "parts": where["parts"],
        "split": split,
        "prompt_version": PROMPT_VERSION,
        "prompt": cfg.prompt,
        "output_format": cfg.output_format,
        "block_chars": cfg.block_chars,
        "glossary": cfg.glossary,
        "source_markdown": fields["source_markdown"],
        "source_tsvs": fields["source_tsvs"],
        "references": fields["references"],
        "n_rows": len(block_rows),
        "value_coverage": fields["value_coverage"],
        **({"table_form": cfg.table_form} if cfg.table_form != DEFAULT_TABLE_FORM else {}),
        **({"doc_header": True} if cfg.doc_header else {}),
        **(extra or {}),
        # The targets were chosen on the HTML of the block; only the input of the model has the form
        "messages": block_messages(
            **(where | {"block": table_form_text(where["block"], cfg.table_form)}),
            target=to_model_text(block_rows, cfg.output_format),
            prompt=cfg.prompt,
            output_format=cfg.output_format,
            traits=traits_text(block_rows) if cfg.two_step else None,
        ),
    }


def _build_article_examples(
    example_id: str,
    blocks: Sequence[str],
    rows_of_block: Sequence[Sequence[Mapping[str, str]]],
    head: str,
    split: str,
    fields: dict[str, Any],
    cfg: BuildConfig,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Create chat-format examples (and optional step-1 traits examples) for every kept block of an article."""
    # The text is cleaned one time, as at inference (schema.article_blocks). A second clean can
    # give a different text: for example, NFC runs before the code removes zero-width characters.
    block_heads = enrich_heads(blocks, head, doc_header=cfg.doc_header)
    block_gloss = (
        all_block_glossaries(blocks, head) if cfg.glossary and len(blocks) > 1 else [""] * len(blocks)
    )
    examples: list[dict[str, Any]] = []
    glossary_chars: list[int] = []
    for part, (block, block_rows) in enumerate(zip(blocks, rows_of_block, strict=True), start=1):
        if (split != "test" or not cfg.keep_test_table_blocks) and not block_rows and has_table(block):
            continue  # Possibly a table that the curator did not label. Test split matches production 1:1.
        block_id = example_id if len(blocks) == 1 else f"{example_id}#{part}"
        where: dict[str, Any] = {
            "block": block,
            "part": part,
            "parts": len(blocks),
            "head": block_heads[part - 1],
            "glossary": block_gloss[part - 1],
        }
        glossary_chars.append(len(where["glossary"]))
        if cfg.two_step:
            # Step 1: the taxa and the traits. Step 2 gets the gold list (at inference: the list
            # that the model wrote in step 1).
            examples.append(
                {
                    "id": f"{block_id}:traits",
                    "task": "traits",
                    "article_id": example_id,
                    "part": part,
                    "parts": len(blocks),
                    "split": split,
                    "prompt_version": PROMPT_VERSION,
                    "prompt": cfg.prompt,
                    "output_format": cfg.output_format,
                    "two_step": True,
                    "block_chars": cfg.block_chars,
                    "glossary": cfg.glossary,
                    **({"doc_header": True} if cfg.doc_header else {}),
                    "n_rows": len(block_rows),
                    **({"table_form": cfg.table_form} if cfg.table_form != DEFAULT_TABLE_FORM else {}),
                    "messages": traits_messages(
                        **(where | {"block": table_form_text(where["block"], cfg.table_form)}),
                        target=traits_text(block_rows),
                    ),
                }
            )
        examples.append(_records_row(block_id, where, block_rows, split, fields, cfg))
    return examples, glossary_chars


def _write_outputs(
    out_dir: Path,
    rows_by_split: Mapping[str, Sequence[dict[str, Any]]],
    report: Mapping[str, Any],
) -> None:
    """Write ``{split}.jsonl`` files and ``build_report.json`` atomically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in rows_by_split.items():
        # Step 1 of a block before its step 2: inference needs the list of step 1
        ordered = sorted(rows, key=lambda r: (r["article_id"], r["part"], r["task"] != "traits"))
        write_atomic(
            out_dir / f"{split}.jsonl",
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered),
        )
    write_atomic(out_dir / "build_report.json", json.dumps(report, indent=2, ensure_ascii=False))


def build_from_config(cfg: BuildConfig) -> dict[str, Any]:
    """Build train/val/test JSONL datasets and ``build_report.json`` from a ``BuildConfig``."""
    cfg.validate()
    pairing = pair_articles(cfg.tsv_dir, cfg.markdown_dir, cfg.manifest)
    manifest = pairing.manifest
    linked, unmatched, joined = pairing.linked, pairing.unmatched, pairing.joined
    suggestions, same_text = pairing.suggestions, pairing.same_text

    infos: list[ExampleInfo] = []
    rows_by_split: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    glossary_chars: list[int] = []  # The size of the glossary of each example block
    citation_owner: dict[str, str] = {}
    cross_pair_citations: list[str] = []
    train_articles: list[Article] = []  # For the simulated examples
    article_fields: dict[str, dict[str, Any]] = {}

    for article in pairing.articles:
        pair, raw_markdown, markdown, error = (
            article.pair,
            article.raw_markdown,
            article.markdown,
            article.error,
        )
        warnings: list[str] = []
        records = read_article_records(article, cfg.min_coverage, warnings, tsv_cache=pairing.tsv_cache)

        example_id = pair.markdown.key
        if raw_markdown is None:
            # One damaged or too large parsed file must not stop the build of all the other examples
            infos.append(
                ExampleInfo(
                    id=example_id,
                    split=None,
                    source_markdown=pair.markdown.path.name,
                    source_tsvs=[p.name for p in pair.tsv_paths],
                    n_rows=len(records),
                    n_input_chars=0,
                    value_coverage=None,
                    name_coverage=None,
                    missing_values_sample=[],
                    excluded_reason=f"cannot read the parsed file: {error}",
                    warnings=warnings,
                )
            )
            continue

        records, duplicate_rows = unique_article_rows(records, warnings)
        # Preserve original citation for split hashing even if drop_references=True strips ref from targets
        original_citation = _citation_key(records)
        original_reference = next(
            (r["references"] for r in records if r.get("references", "").strip()),
            "",
        )

        cov = label_coverage(markdown, records)
        ev = _resolve_article_evidence(article, records, cov, cfg, warnings)
        records = ev.records
        reason = ev.reason

        labelled = LabelledBlocks([], "", [], [])
        records_before_blocks = records
        if reason is None:
            labelled = _label_article_blocks(markdown, records, ev, cfg)
            records = labelled.records
            if not records:
                reason = "no label row has its values and its taxon in one block"
        blocks = labelled.blocks if reason is None else []
        rows_of_block = labelled.rows if reason is None else []
        head = labelled.head

        citation = original_citation or _citation_key(records)
        if citation:
            owner = citation_owner.setdefault(citation, example_id)
            if owner != example_id:
                cross_pair_citations.append(
                    f"{example_id!r} and {owner!r} have the same references value (check the labels)"
                )
        split = (
            None
            if reason
            else assign_split(
                citation or example_id,
                cfg.val_fraction,
                cfg.test_fraction,
                cfg.salt,
                folds=cfg.folds,
                fold=cfg.fold,
            )
        )
        infos.append(
            ExampleInfo(
                id=example_id,
                split=split,
                source_markdown=pair.markdown.path.name,
                source_tsvs=[p.name for p in pair.tsv_paths],
                n_rows=len(records),
                n_input_chars=len(markdown),
                value_coverage=cov.value_ratio,
                name_coverage=cov.name_ratio,
                missing_values_sample=cov.missing_values,
                excluded_reason=reason,
                warnings=warnings,
                evidence_coverage=ev.ev_ratio,
                duplicate_rows=duplicate_rows,
                unsupported_rows=ev.unsupported,
                partly_supported_rows=ev.partly,
                rows_not_in_block=labelled.not_in_block,
                cells_not_in_block=dict(labelled.cells_removed),
                duplicate_rows_after_pruning=labelled.pruned_duplicates,
                rows_without_values_after_pruning=labelled.no_values_left,
                n_blocks=len(blocks),
                blocks_without_rows=sum(
                    not rows and not has_table(b) for b, rows in zip(blocks, rows_of_block, strict=True)
                ),
                table_blocks_without_rows=sum(
                    not rows and has_table(b) for b, rows in zip(blocks, rows_of_block, strict=True)
                ),
            )
        )
        if split is None:
            continue
        fields = {
            "article_id": example_id,
            "source_markdown": pair.markdown.path.name,
            "source_tsvs": [p.name for p in pair.tsv_paths],
            "references": original_reference,
            "value_coverage": cov.value_ratio,
        }
        if split == "train" and cfg.augment_factor > 1.0:
            article_fields[example_id] = fields
            train_articles.append(Article(example_id, markdown, tuple(records_before_blocks), labelled))
        examples, block_gloss_chars = _build_article_examples(
            example_id, blocks, rows_of_block, head, split, fields, cfg
        )
        rows_by_split[split].extend(examples)
        glossary_chars.extend(block_gloss_chars)

    augment_report: dict[str, Any] | None = None
    if cfg.augment_factor > 1.0:
        variants, augment_report = simulate(
            train_articles,
            real_examples=len(rows_by_split["train"]),
            factor=cfg.augment_factor,
            methods=cfg.augment_methods,
            salt=cfg.salt,
            doc_header=cfg.doc_header,
        )
        for v in variants:
            where = {
                "block": v.block.text,
                "part": v.block.part,
                "parts": v.block.parts,
                "head": v.block.head,
                "glossary": "",
            }
            extra = {"augment": v.method, "source_id": v.source_id}
            rows_by_split["train"].append(
                _records_row(
                    v.id,
                    where,
                    v.block.rows,
                    "train",
                    article_fields[v.block.article_id],
                    cfg,
                    extra,
                )
            )

    excluded = [i for i in infos if i.excluded_reason]
    used = [i for i in infos if i.split]
    report: dict[str, Any] = {
        "prompt_version": PROMPT_VERSION,
        "prompt": cfg.prompt,
        "output_format": cfg.output_format,
        "two_step": cfg.two_step,
        "block_chars": cfg.block_chars,
        "glossary": cfg.glossary,
        "doc_header": cfg.doc_header,
        "ets_targets": cfg.ets_targets,
        "drop_references": cfg.drop_references,
        **({"table_form": cfg.table_form} if cfg.table_form != DEFAULT_TABLE_FORM else {}),
        "manifest": str(manifest) if manifest else None,
        "folds": {"folds": cfg.folds, "fold": cfg.fold} if cfg.folds else None,
        "counts": {s: len(r) for s, r in rows_by_split.items()}
        | {f"{s}_articles": len({r["article_id"] for r in rows}) for s, rows in rows_by_split.items()}
        | {
            "blocks_without_rows": sum(i.blocks_without_rows for i in used),
            "table_blocks_without_rows": sum(i.table_blocks_without_rows for i in used),
            "excluded": len(excluded),
            "unmatched_tsv": len(unmatched),
            "joined_by_citation": len(linked.unmatched_tsv) - len(unmatched),
            "same_text": len(same_text),
            "duplicate_rows": sum(i.duplicate_rows for i in used),
            "unsupported_rows": sum(i.unsupported_rows for i in used),
            "rows_not_in_block": sum(i.rows_not_in_block for i in used),
            "cells_not_in_block": sum(sum(i.cells_not_in_block.values()) for i in used),
            "rows_without_values_after_pruning": sum(i.rows_without_values_after_pruning for i in used),
            "partly_supported_rows": sum(i.partly_supported_rows for i in used),
            "blocks_with_glossary": sum(n > 0 for n in glossary_chars),
            "glossary_chars": sum(glossary_chars),
            "simulated": augment_report["simulated"] if augment_report else 0,
        },
        "augment": augment_report,
        "excluded": {i.id: i.excluded_reason for i in excluded},
        "unmatched_tsv": [p.name for p in unmatched],
        "unmatched_markdown": [s.path.name for s in linked.unmatched_markdown],
        "joined_by_citation": joined,
        "same_text": same_text,
        "manifest_suggestions": suggestions,
        "warnings": linked.warnings + cross_pair_citations,
        "cells_not_in_block": dict(
            sum((Counter(i.cells_not_in_block) for i in used), Counter()).most_common()
        ),
        "examples": [asdict(i) for i in infos],
    }
    _write_outputs(cfg.out_dir, rows_by_split, report)
    return report


def build(
    tsv_dir: Path,
    markdown_dir: Path,
    out_dir: Path,
    *,
    manifest: Path | None = None,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    min_coverage: float = 0.5,
    min_name_coverage: float = 0.5,
    min_evidence_coverage: float = 0.0,
    salt: str = "bioparser-split-v1",
    keep_unsupported_rows: bool = False,
    folds: int = 0,
    fold: int = 0,
    block_chars: int = DEFAULT_BLOCK_CHARS,
    prompt: str = DEFAULT_PROMPT,
    two_step: bool = False,
    keep_all_cells: bool = False,
    output_format: str = DEFAULT_FORMAT,
    glossary: bool = False,
    augment_factor: float = 1.0,
    augment_methods: Sequence[str] = AUGMENT_METHODS,
    exclude: Collection[str] = frozenset(),
    table_form: str = DEFAULT_TABLE_FORM,
    doc_header: bool = False,
    ets_targets: bool = False,
    align_names: bool = False,
    keep_unlinked_rows: bool = False,
    drop_references: bool = False,
    keep_test_table_blocks: bool = True,
) -> dict[str, Any]:
    """Build train/val/test JSONL datasets (backwards-compatible wrapper around ``build_from_config``)."""
    cfg = BuildConfig(
        tsv_dir=tsv_dir,
        markdown_dir=markdown_dir,
        out_dir=out_dir,
        manifest=manifest,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        min_coverage=min_coverage,
        min_name_coverage=min_name_coverage,
        min_evidence_coverage=min_evidence_coverage,
        salt=salt,
        keep_unsupported_rows=keep_unsupported_rows,
        folds=folds,
        fold=fold,
        block_chars=block_chars,
        prompt=prompt,
        two_step=two_step,
        keep_all_cells=keep_all_cells,
        output_format=output_format,
        glossary=glossary,
        augment_factor=augment_factor,
        augment_methods=tuple(augment_methods),
        exclude=frozenset(exclude),
        table_form=table_form,
        doc_header=doc_header,
        ets_targets=ets_targets,
        align_names=align_names,
        keep_unlinked_rows=keep_unlinked_rows,
        drop_references=drop_references,
        keep_test_table_blocks=keep_test_table_blocks,
    )
    return build_from_config(cfg)


def _log_summary(report: dict[str, Any], out_dir: Path) -> None:
    c = report["counts"]
    if report.get("manifest"):
        log.info("manifest: %s", report["manifest"])
    log.info(
        "articles: train=%d val=%d test=%d excluded=%d unmatched_tsv=%d  ->  %s",
        c["train_articles"],
        c["val_articles"],
        c["test_articles"],
        c["excluded"],
        c["unmatched_tsv"],
        out_dir,
    )
    log.info(
        "  examples (blocks of %d characters or less): train=%d val=%d test=%d; "
        "%d blocks of text have no rows; %d blocks with a table but no rows are not used; "
        "system prompt: %s; format: %s",
        report["block_chars"],
        c["train"],
        c["val"],
        c["test"],
        c["blocks_without_rows"],
        c["table_blocks_without_rows"],
        report["prompt"],
        report["output_format"],
    )
    if aug := report.get("augment"):
        log.info(
            "  simulated train examples: %d of %d (in train above): %s; %d without rows; candidates %s",
            aug["simulated"],
            aug["target"],
            aug["by_method"],
            aug["without_rows"],
            aug["candidates"],
        )
    log.info(
        "  TSVs joined by citation: %d; parsed files with the same text: %d",
        c["joined_by_citation"],
        c["same_text"],
    )
    log.info(
        "  rows removed: %d duplicates, %d without a value in the parsed text, "
        "%d without their values and taxon in one block; %d cells emptied (not in the block of the row); "
        "%d rows have some values that are not in the text",
        c["duplicate_rows"],
        c["unsupported_rows"],
        c["rows_not_in_block"],
        c["cells_not_in_block"],
        c["partly_supported_rows"],
    )
    by_reason: dict[str, list[str]] = defaultdict(list)
    for ex_id, reason in report["excluded"].items():
        by_reason[" ".join(reason.split()[:2])].append(ex_id)  # "value coverage", "no label", ...
    for reason, ids in by_reason.items():
        log.info("  excluded (%s): %d  e.g. %s", reason, len(ids), ids[:3])
    if report["unmatched_tsv"]:
        log.info(
            "  %d TSVs without a parsed PDF, e.g. %s",
            len(report["unmatched_tsv"]),
            report["unmatched_tsv"][:3],
        )
    if report["manifest_suggestions"]:
        log.info("  manifest suggestions (verify!): %s", list(report["manifest_suggestions"].items())[:3])
    for w in report["warnings"][:10]:
        log.warning("  warning: %s", w)
    log.info("  details: build_report.json")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tsv-dir", type=Path, default=Path("fine_tuning_data/ets_tsv"))
    ap.add_argument("--markdown-dir", type=Path, default=Path("fine_tuning_data/parsed"))
    ap.add_argument(
        "--manifest",
        type=Path,
        help="tab-separated file with the columns tsv and markdown, for files with different names. "
        "Default: manifest.tsv next to the --tsv-dir folder, if the file is there.",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--test-fraction", type=float, default=0.1)
    ap.add_argument(
        "--min-coverage",
        type=float,
        default=0.5,
        help="min share of labelled numbers found in the parsed PDF (0 disables)",
    )
    ap.add_argument("--min-name-coverage", type=float, default=0.5)
    ap.add_argument(
        "--min-evidence-coverage",
        type=float,
        default=0.0,
        help="min share of label rows linked to PDF evidence (e.g. 0.65 excludes supplement articles; 0 disables)",
    )
    ap.add_argument(
        "--ets-targets",
        action="store_true",
        help="purify training targets against local PDF evidence (ets_targets.py): strip client-added non-PDF columns and align traits to PDF wording",
    )
    ap.add_argument(
        "--align-names",
        action="store_true",
        help="with --ets-targets: also shorten verbatimScientificName to table abbreviations (default: keep full genus matching prompt and taxon_variant)",
    )
    ap.add_argument(
        "--keep-unlinked-rows",
        action="store_true",
        help="with --ets-targets: purify non-PDF context columns without dropping text-supported rows missed by evidence.link_records",
    )
    ap.add_argument(
        "--drop-references",
        action="store_true",
        help="ablation: omit external Harvard references from target lines while preserving split hashing",
    )
    ap.add_argument(
        "--keep-unsupported-rows",
        action="store_true",
        help="keep the label rows that have no value in the parsed text (default: remove them)",
    )
    ap.add_argument(
        "--block-chars",
        type=int,
        default=DEFAULT_BLOCK_CHARS,
        help="the maximum size of a block of an article, in characters (default: %(default)s, "
        "approximately 13,000 tokens). A longer article is split into blocks. Use the same value at "
        "inference: the training records it.",
    )
    ap.add_argument(
        "--prompt",
        choices=sorted(SYSTEM_PROMPTS),
        default=DEFAULT_PROMPT,
        help="the system prompt (schema.SYSTEM_PROMPTS, default: %(default)s). The training records it.",
    )
    ap.add_argument(
        "--format",
        choices=OUTPUT_FORMATS,
        default=DEFAULT_FORMAT,
        help="the output format of the model (rowformat.py, default: %(default)s). The training records it.",
    )
    ap.add_argument(
        "--keep-all-cells",
        action="store_true",
        help="keep the label cells that are not in the block of the row (default: empty them, see "
        "blocks.prune_cells). --keep-unsupported-rows also keeps them.",
    )
    ap.add_argument(
        "--two-step",
        action="store_true",
        help="two examples for each block: first the taxa and their traits, then the records with that "
        "list after the article. Inference then generates the two steps.",
    )
    ap.add_argument(
        "--glossary",
        action="store_true",
        help="give each block the sentences of the other blocks that define its abbreviations "
        "(blocks.block_glossary). The training records it, and inference makes the same glossary.",
    )
    ap.add_argument(
        "--table-form",
        choices=TABLE_FORMS,
        default=DEFAULT_TABLE_FORM,
        help="the form of the HTML tables in the input of the model (tableform.py): html (as parsed), "
        "expanded (no merged cells) or labeled (each value with the labels of its column). The training "
        "records it, and inference makes the same form. The targets do not change.",
    )
    ap.add_argument(
        "--doc-header",
        action="store_true",
        help="enrich non-first blocks' head with compact cross-block context (continued-table parent "
        "captions + Methods locality/unit/stage/dispersion sentences). Recorded in bioparser_ft.json.",
    )
    ap.add_argument(
        "--augment-factor",
        type=float,
        default=1.0,
        metavar="F",
        help="add simulated examples (augment.py) to the train split, until it has F times the real "
        "examples, for example 2.0. Val and test do not change. Default: 1.0 (none).",
    )
    ap.add_argument(
        "--augment-methods",
        default=",".join(AUGMENT_METHODS),
        help="the methods of the simulated examples, separated by commas (default: %(default)s)",
    )
    ap.add_argument("--salt", default="bioparser-split-v1", help="change only to draw a new split")
    ap.add_argument(
        "--folds",
        type=int,
        default=0,
        metavar="K",
        help="cross-validation: put the articles into K folds, and use fold --fold as the test split "
        "(--test-fraction is then not used). Build and train K times, with --fold 0 ... K-1.",
    )
    ap.add_argument("--fold", type=int, default=0, metavar="I", help="the test fold, 0 ... K-1 (default: 0)")
    ap.add_argument(
        "--exclude-articles",
        nargs="+",
        default=[],
        metavar="ID",
        help="articles in no split; 'gold' is the 15 articles of the gold set (gold.GOLD_ARTICLES), "
        "for the final models that the gold set tests",
    )
    args = ap.parse_args(argv)
    if args.folds and not (args.folds >= 2 and 0 <= args.fold < args.folds):
        ap.error("--folds must be 2 or more, and --fold must be 0 ... K-1")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report = build(
        args.tsv_dir,
        args.markdown_dir,
        args.out_dir,
        manifest=args.manifest,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        min_coverage=args.min_coverage,
        min_name_coverage=args.min_name_coverage,
        min_evidence_coverage=args.min_evidence_coverage,
        salt=args.salt,
        keep_unsupported_rows=args.keep_unsupported_rows,
        folds=args.folds,
        fold=args.fold,
        block_chars=args.block_chars,
        prompt=args.prompt,
        two_step=args.two_step,
        keep_all_cells=args.keep_all_cells,
        output_format=args.format,
        glossary=args.glossary,
        augment_factor=args.augment_factor,
        augment_methods=[m.strip() for m in args.augment_methods.split(",") if m.strip()],
        exclude=exclude_articles(args.exclude_articles),
        table_form=args.table_form,
        doc_header=args.doc_header,
        ets_targets=args.ets_targets,
        align_names=args.align_names,
        keep_unlinked_rows=args.keep_unlinked_rows,
        drop_references=args.drop_references,
    )
    _log_summary(report, args.out_dir)


def exclude_articles(ids: Sequence[str]) -> frozenset[str]:
    """The article ids of --exclude-articles. 'gold' gives the articles of the gold set."""
    return frozenset(a for i in ids for a in (GOLD_ARTICLES if i == "gold" else {i}))


if __name__ == "__main__":
    main()
