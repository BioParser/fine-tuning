"""CLI: build train/val/test JSONL from client ETS TSVs + parsed PDFs (stdlib only).

    uv run bioparser-build-dataset \\
        --tsv-dir fine_tuning_data/ets_tsv --markdown-dir fine_tuning_data/parsed

Per article (one parsed PDF + all TSVs linked to it) this

1. pairs the TSVs with the parsed PDFs: by file name, by manifest.tsv, and by citation (a TSV
   without a parsed PDF joins the article whose TSVs have the same ``references`` value). Two
   parsed files with the same text are one article (one PDF under two names),
2. reads the TSVs quote-aware and normalises cells/vocabularies (tsv.read_ets_tsv), uses one
   citation for the article and removes the duplicate rows (e.g. a "part 2" file that repeats rows),
3. checks that the parsed PDF contains the labelled values (coverage.label_coverage)
   and excludes pairs below --min-coverage (wrong PDF, lost tables, supplement data),
4. removes the rows that have no value in the parsed text (coverage.row_support): the model
   cannot learn to copy a value that is not in its input. --keep-unsupported-rows keeps them.
   Later, each row must have a value and its taxon in its block, and the cells that are not in
   the block are emptied (blocks.prune_cells; --keep-all-cells keeps them),
5. splits a long article into blocks of --block-chars characters (blocks.py) and gives each block
   the rows of the values in it, so the target of a block has only rows that the model can see.
   An article that fits in one block is one example. A block of text without label rows has a
   target with only the header: the model learns to write no rows for the introduction or the
   discussion. A block with a table but without label rows is not used: possibly the curator did
   not label that table (e.g. the 67 appendix blocks of a compilation without labels).
   With --glossary, each block also gets the sentences of the other blocks that define its
   abbreviations (blocks.block_glossary), for example "condylobasal length (CBL)" for a table with
   only "CBL",
6. serialises the target in the key=value format of the model (rowformat.to_model_text). With
   --two-step, each block also gets a step-1 example (the taxa and their traits), and the records
   example gets the gold list of step 1 after the article,
7. assigns train/val/test by a hash of the citation, so multi-file papers
   (e.g. "Abraham et al., 2022" + "... part 2") never straddle splits and adding
   new papers later does not reshuffle existing ones. All the blocks of an article are
   in the same split,
8. writes chat-format JSONL plus build_report.json (exclusions, unmatched files),
9. with --augment-factor F, adds simulated examples to the train split until it has F times the
   real examples (augment.py: rule-based changes of real blocks; val and test do not change).

Token-length filtering happens at training time with the real tokenizer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
    article_head,
    enrich_heads,
    has_table,
    in_block,
    index_block,
    label_blocks,
    prune_cells,
    split_blocks,
)
from .coverage import SUPPORT_COLUMNS, Coverage, label_coverage, numbers_in, row_support
from .document import load_document
from .ets_targets import assign_rows_with_evidence, purify_article_records
from .evidence import index_document, link_records
from .linking import LinkResult, Pair, link
from .markdown import clean_markdown
from .rowformat import to_model_text, traits_text
from .schema import (
    DEFAULT_FORMAT,
    DEFAULT_PROMPT,
    MODEL_COLUMNS,
    OUTPUT_FORMATS,
    PROMPT_VERSION,
    SYSTEM_PROMPTS,
    block_messages,
    traits_messages,
)
from .tableform import DEFAULT_TABLE_FORM, TABLE_FORMS, table_form_text
from .tsv import EtsTable, Record, read_ets_tsv

SPLITS = ("train", "val", "test")
MIN_VALUES_TO_JUDGE = 5  # distinct labelled numbers needed before value coverage decides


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


def _citation_key(records: Sequence[Record]) -> str:
    return next(
        (
            " ".join(r.get("references", "").split()).casefold()
            for r in records
            if r.get("references", "").strip()
        ),
        "",
    )


def _citation_of(tsv: Path, tsv_cache: dict[Path, EtsTable] | None = None) -> str:
    """Return the citation key of a TSV file, or "" if the file cannot be read."""
    try:
        parsed = tsv_cache[tsv] if (tsv_cache is not None and tsv in tsv_cache) else read_ets_tsv(tsv)
        if tsv_cache is not None:
            tsv_cache[tsv] = parsed
        return _citation_key(parsed.records)
    except (OSError, ValueError):
        return ""


def _sort_tsvs(paths: list[Path]) -> None:
    paths.sort(key=lambda p: (len(p.stem), p.stem))  # The order of linking.link: "X" before "X part 2"


def join_by_citation(
    pairs: Sequence[Pair],
    unmatched: Sequence[Path],
    *,
    tsv_cache: dict[Path, EtsTable] | None = None,
) -> tuple[list[Path], list[str]]:
    """Add each unmatched TSV file to the article whose TSV files have the same citation.

    The client writes the same citation in all the TSV files of one article, for example
    "Abraham et al., 2022" and "Abraham et al., 2022 part 2". Returns the TSV files that stay
    unmatched, and a message for each file that joined an article or that has two candidates.
    """
    owners: dict[str, set[int]] = defaultdict(set)
    for i, pair in enumerate(pairs):
        for tsv in pair.tsv_paths:
            if citation := _citation_of(tsv, tsv_cache):
                owners[citation].add(i)
    still: list[Path] = []
    notes: list[str] = []
    for tsv in unmatched:
        citation = _citation_of(tsv, tsv_cache)
        found = owners.get(citation, set()) if citation else set()
        if len(found) == 1:
            pair = pairs[next(iter(found))]
            pair.tsv_paths.append(tsv)
            _sort_tsvs(pair.tsv_paths)
            notes.append(f"{tsv.name} -> {pair.markdown.path.name}")
            continue
        if found:
            names = sorted(pairs[i].markdown.path.name for i in found)
            notes.append(f"{tsv.name}: {names} have its citation. Add a row to the manifest.")
        still.append(tsv)
    return still, notes


def _dedupe(records: list[Record]) -> tuple[list[Record], int]:
    """Remove the rows that are equal to an earlier row in all the columns that the model writes."""
    seen: set[tuple[str, ...]] = set()
    unique: list[Record] = []
    for rec in records:
        key = tuple(rec.get(c, "") for c in MODEL_COLUMNS)
        if key not in seen:
            seen.add(key)
            unique.append(rec)
    return unique, len(records) - len(unique)


@dataclass
class SourceArticle:
    """One article: a parsed PDF and the TSV files of its labels (step 1 of the build)."""

    pair: Pair
    raw_markdown: str | None  # None if the parsed file cannot be read
    markdown: str  # The clean text (markdown.clean_markdown), "" if the file cannot be read
    error: str = ""

    @property
    def id(self) -> str:
        return self.pair.markdown.key


@dataclass
class Pairing:
    articles: list[SourceArticle]
    linked: LinkResult
    unmatched: list[Path]  # The TSV files without a parsed PDF
    joined: list[str]  # The messages of join_by_citation
    same_text: list[str]  # Parsed files with the same text as another file (one PDF under two names)
    suggestions: dict[str, str]
    manifest: Path | None  # The manifest that the pairing used
    tsv_cache: dict[Path, EtsTable] = field(default_factory=dict)


def pair_articles(tsv_dir: Path, markdown_dir: Path, manifest: Path | None = None) -> Pairing:
    """Step 1 of the build: pair the TSV files with the parsed PDFs, and read the parsed files.

    Without a manifest, the function uses manifest.tsv next to the TSV folder if it is there.
    """
    if manifest is None:
        # The fetch command writes fine_tuning_data/manifest.tsv. Use it when it is there.
        default = tsv_dir.parent / "manifest.tsv"
        manifest = default if default.is_file() else None
    linked = link(tsv_dir, markdown_dir, manifest)
    tsv_cache: dict[Path, EtsTable] = {}
    unmatched, joined = join_by_citation(linked.pairs, linked.unmatched_tsv, tsv_cache=tsv_cache)
    used_markdown = {p.markdown.path.name for p in linked.pairs}
    # A suggestion for a parsed file that has its own TSV files is a different article: those files
    # have a different citation, else join_by_citation added the TSV file.
    suggestions = {
        tsv: md
        for tsv, md in linked.suggestions.items()
        if tsv in {p.name for p in unmatched} and md not in used_markdown
    }

    # Read the parsed files. Two files with the same text are one PDF under two names: one article.
    articles: list[SourceArticle] = []
    first_with_text: dict[str, Pair] = {}
    same_text: list[str] = []
    # The shortest name is the name of the article, as for the PDF files (fetch.citations.group_papers)
    for pair in sorted(linked.pairs, key=lambda p: (len(p.markdown.key), p.markdown.key)):
        try:
            raw = pair.markdown.read_text()
        except (OSError, ValueError) as exc:
            articles.append(SourceArticle(pair, None, "", str(exc)))
            continue
        markdown = clean_markdown(raw)  # Clean one time: the model input, the coverage check and the report
        first = first_with_text.setdefault(hashlib.sha256(markdown.encode()).hexdigest(), pair)
        if first is not pair:
            first.tsv_paths.extend(pair.tsv_paths)
            _sort_tsvs(first.tsv_paths)
            same_text.append(f"{pair.markdown.path.name} has the same text as {first.markdown.path.name}")
            continue
        articles.append(SourceArticle(pair, raw, markdown))
    return Pairing(articles, linked, unmatched, joined, same_text, suggestions, manifest, tsv_cache)


def read_article_records(
    article: SourceArticle,
    min_coverage: float,
    warnings: list[str],
    *,
    tsv_cache: dict[Path, EtsTable] | None = None,
) -> list[Record]:
    """Step 2 of the build: read the TSV files of an article. Add the problems to warnings.

    In an article with more TSV files, each file has its own coverage check. For example, one file
    has the values of the PDF and the other file has the values of a data set.
    """
    tables: list[tuple[Path, list[Record]]] = []
    for tsv in article.pair.tsv_paths:
        try:
            if tsv_cache is not None and tsv in tsv_cache:
                table = tsv_cache[tsv]
                recs = [dict(r) for r in table.records]
            else:
                table = read_ets_tsv(tsv)
                recs = table.records
        except ValueError as exc:
            warnings.append(str(exc))
            continue
        tables.append((tsv, recs))
        warnings += [f"{tsv.name}: {w}" for w in table.warnings]
    if article.raw_markdown is not None and len(tables) > 1:
        kept_tables = []
        for tsv, recs in tables:
            c = label_coverage(article.markdown, recs)
            judged = c.value_ratio is not None and c.values_total >= MIN_VALUES_TO_JUDGE
            if judged and c.value_ratio is not None and c.value_ratio < min_coverage:
                warnings.append(f"{tsv.name}: value coverage {c.value_ratio:.0%}: rows not used")
                continue
            kept_tables.append((tsv, recs))
        tables = kept_tables or tables  # No file passes: the article check excludes the article
    return [rec for _, recs in tables for rec in recs]


def unique_article_rows(records: list[Record], warnings: list[str]) -> tuple[list[Record], int]:
    """Step 2 of the build: use one citation for the article, and remove the duplicate rows.

    TSV files with different citations come together only through the manifest or a parsed file
    with the same text. The citation of most rows is used. Returns the rows and the number of
    duplicate rows.
    """
    citations = Counter(r["references"] for r in records if r["references"])
    if len(citations) > 1:
        citation = citations.most_common(1)[0][0]
        warnings.append(f"{len(citations)} citations for one article: the citation of most rows is used")
        for rec in records:
            rec["references"] = citation
    return _dedupe(records)


def exclusion_reason(
    records: Sequence[Record],
    cov: Coverage,
    min_coverage: float,
    min_name_coverage: float,
    *,
    evidence_ratio: float | None = None,
    min_evidence_coverage: float = 0.0,
) -> str | None:
    """Step 3 of the build: the reason to exclude an article, or None. cov is label_coverage of its rows.

    Value coverage (when enough numbers exist) and name coverage are checked jointly, so supplement
    datasets whose taxa are absent from the PDF cannot bypass exclusion via coincidental numbers.
    """
    if not records:
        return "no label rows"
    if (
        cov.value_ratio is not None
        and cov.values_total >= MIN_VALUES_TO_JUDGE
        and cov.value_ratio < min_coverage
    ):
        return f"value coverage {cov.value_ratio:.0%} < {min_coverage:.0%}"
    if cov.name_ratio is not None and cov.name_ratio < min_name_coverage:
        return f"name coverage {cov.name_ratio:.0%} < {min_name_coverage:.0%}"
    if evidence_ratio is not None and min_evidence_coverage > 0 and evidence_ratio < min_evidence_coverage:
        return f"evidence coverage {evidence_ratio:.0%} < {min_evidence_coverage:.0%}"
    return None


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
    if table_form not in TABLE_FORMS:
        raise ValueError(f"unknown table form {table_form!r}; use one of {TABLE_FORMS}")
    if output_format not in OUTPUT_FORMATS:
        raise ValueError(f"unknown output format {output_format!r}; use one of {OUTPUT_FORMATS}")
    if prompt not in SYSTEM_PROMPTS:
        raise ValueError(f"unknown prompt {prompt!r}; use one of {sorted(SYSTEM_PROMPTS)}")
    if folds and not (folds >= 2 and 0 <= fold < folds):
        raise ValueError(f"fold must be 0 ... {folds - 1}, and folds must be 2 or more")
    if augment_factor < 1.0:
        raise ValueError("augment_factor must be 1.0 (no simulated examples) or more")
    if augment_factor > 1.0 and (two_step or glossary or keep_unsupported_rows or keep_all_cells):
        raise ValueError(
            "simulated examples (augment_factor) are not available with two_step, glossary, "
            "keep_unsupported_rows or keep_all_cells"
        )
    pairing = pair_articles(tsv_dir, markdown_dir, manifest)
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

    def records_row(
        block_id: str,
        where: dict[str, Any],
        block_rows: Sequence[Mapping[str, str]],
        split: str,
        fields: dict[str, Any],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """The records example of a block. extra: the fields of a simulated example."""
        return {
            "id": block_id,
            "task": "records",
            "two_step": two_step,
            "article_id": fields["article_id"],
            "part": where["part"],
            "parts": where["parts"],
            "split": split,
            "prompt_version": PROMPT_VERSION,
            "prompt": prompt,
            "output_format": output_format,
            "block_chars": block_chars,
            "glossary": glossary,
            "source_markdown": fields["source_markdown"],
            "source_tsvs": fields["source_tsvs"],
            "references": fields["references"],
            "n_rows": len(block_rows),
            "value_coverage": fields["value_coverage"],
            **({"table_form": table_form} if table_form != DEFAULT_TABLE_FORM else {}),
            **({"doc_header": True} if doc_header else {}),
            **(extra or {}),
            # The targets were chosen on the HTML of the block; only the input of the model has the form
            "messages": block_messages(
                **(where | {"block": table_form_text(where["block"], table_form)}),
                target=to_model_text(block_rows, output_format),
                prompt=prompt,
                output_format=output_format,
                traits=traits_text(block_rows) if two_step else None,
            ),
        }

    for article in pairing.articles:
        pair, raw_markdown, markdown, error = (
            article.pair,
            article.raw_markdown,
            article.markdown,
            article.error,
        )
        warnings: list[str] = []
        records = read_article_records(article, min_coverage, warnings, tsv_cache=pairing.tsv_cache)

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
        # Check cheap text-level coverage and --exclude-articles FIRST before loading structured JSON / linking evidence
        reason = exclusion_reason(records, cov, min_coverage, min_name_coverage)
        if reason is None and example_id in exclude:
            reason = "held out (--exclude-articles)"  # For example the gold articles: in no split

        doc = None
        ev_ratio: float | None = None
        purified_records: list[dict[str, str]] | None = None
        purified_evidences = None
        purify_cells_removed: Counter[str] = Counter()
        if reason is None and (ets_targets or min_evidence_coverage > 0) and records:
            if pair.markdown.path.suffix != ".zip":
                warnings.append("structured_content unavailable: MinerU .zip required for evidence checks")
                reason = "structured_content unavailable (.zip required)"
            else:
                try:
                    doc = load_document(pair.markdown.path, key=example_id)
                except (OSError, ValueError) as exc:
                    warnings.append(f"structured_content unavailable for evidence check: {exc}")
                    reason = f"structured_content unavailable: {exc}"
                    doc = None
        if doc is not None:
            if ets_targets:
                purified_records, purified_evidences, pstats = purify_article_records(
                    doc,
                    records,
                    drop_references=drop_references,
                    align_names=align_names,
                    keep_unlinked_rows=keep_unlinked_rows,
                )
                ev_ratio = pstats.evidence_ratio
                purify_cells_removed = pstats.cells_removed
            else:
                evs = link_records(records, index_document(doc))
                ev_ratio = sum(e.kind != "none" for e in evs) / len(evs) if evs else None
            reason = exclusion_reason(
                records,
                cov,
                min_coverage,
                min_name_coverage,
                evidence_ratio=ev_ratio,
                min_evidence_coverage=min_evidence_coverage,
            )

        unsupported = partly = 0
        if reason is None:
            if ets_targets and purified_records is not None:
                if keep_unlinked_rows and not keep_unsupported_rows:
                    text_numbers = numbers_in(markdown)
                    support = [row_support(rec, text_numbers) for rec in purified_records]
                    partly = support.count("some")
                    kept_pairs = [
                        (rec, ev)
                        for rec, ev, s in zip(
                            purified_records, purified_evidences or [], support, strict=True
                        )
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
                if drop_references:
                    for rec in records:
                        rec["references"] = ""
                text_numbers = numbers_in(markdown)
                support = [row_support(rec, text_numbers) for rec in records]
                partly = support.count("some")
                if not keep_unsupported_rows:
                    kept = [rec for rec, s in zip(records, support, strict=True) if s != "none"]
                    unsupported = len(records) - len(kept)
                    records = kept
                    if not records:
                        reason = "no label row has a value in the parsed text"

        # Split into blocks, and give each row to a block (blocks.label_blocks). A row that its block
        # does not support (no value, or a value without the name of the taxon) teaches the model to
        # write a row that is not in its input: remove it, as the rows without a value above. Then
        # empty the cells that are not in the block (curator methods, URLs, calculated numbers).
        labelled = LabelledBlocks([], "", [], [])
        records_before_blocks = records
        if reason is None:
            if ets_targets and doc is not None and purified_evidences is not None:
                part_blocks = split_blocks(markdown, block_chars)
                part_head = article_head(markdown) if len(part_blocks) > 1 else ""
                block_of_row = assign_rows_with_evidence(
                    part_blocks, records, purified_evidences, doc, part_head
                )
                labelled = LabelledBlocks(part_blocks, part_head, [], list(records))
                labelled.cells_removed.update(purify_cells_removed)
                kept_rows: list[dict[str, str]] = []
                kept_blocks: list[int] = []
                seen_block_rows: set[tuple[int, tuple[str, ...]]] = set()
                part_indices = [index_block(b, part_head) for b in part_blocks]
                for orig, b in zip(records, block_of_row, strict=True):
                    if not keep_unsupported_rows and not in_block(
                        orig, part_blocks[b], part_head, _index=part_indices[b]
                    ):
                        labelled.not_in_block += 1
                        continue
                    if not keep_all_cells:
                        rec, removed = prune_cells(orig, part_blocks[b], part_head, _index=part_indices[b])
                        labelled.cells_removed.update(removed)
                        if any(orig.get(c) for c in SUPPORT_COLUMNS) and not any(
                            rec.get(c) for c in SUPPORT_COLUMNS
                        ):
                            labelled.no_values_left += 1
                            continue
                    else:
                        rec = dict(orig)
                    key = (b, tuple(rec.get(c, "") for c in MODEL_COLUMNS))
                    if key in seen_block_rows:
                        labelled.pruned_duplicates += 1
                        continue
                    seen_block_rows.add(key)
                    kept_rows.append(rec)
                    kept_blocks.append(b)
                labelled.records = kept_rows
                labelled.rows = [
                    [r for r, b in zip(kept_rows, kept_blocks, strict=True) if b == i]
                    for i in range(len(part_blocks))
                ]
            else:
                labelled = label_blocks(
                    markdown,
                    records,
                    block_chars,
                    keep_unsupported_rows=keep_unsupported_rows,
                    keep_all_cells=keep_all_cells,
                )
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
                citation or example_id, val_fraction, test_fraction, salt, folds=folds, fold=fold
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
                evidence_coverage=ev_ratio,
                duplicate_rows=duplicate_rows,
                unsupported_rows=unsupported,
                partly_supported_rows=partly,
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
        if split == "train" and augment_factor > 1.0:
            article_fields[example_id] = fields
            train_articles.append(Article(example_id, markdown, tuple(records_before_blocks), labelled))
        # The text is cleaned one time, as at inference (schema.article_messages). A second clean can
        # give a different text: for example, NFC runs before the code removes zero-width characters.
        block_heads = enrich_heads(blocks, head, doc_header=doc_header)
        block_gloss = (
            all_block_glossaries(blocks, head) if glossary and len(blocks) > 1 else [""] * len(blocks)
        )
        for part, (block, block_rows) in enumerate(zip(blocks, rows_of_block, strict=True), start=1):
            if (split != "test" or not keep_test_table_blocks) and not block_rows and has_table(block):
                continue  # Possibly a table that the curator did not label. Test split matches production 1:1.
            block_id = example_id if len(blocks) == 1 else f"{example_id}#{part}"
            block_head = block_heads[part - 1]
            where: dict[str, Any] = {
                "block": block,
                "part": part,
                "parts": len(blocks),
                "head": block_head,
                "glossary": block_gloss[part - 1],
            }
            glossary_chars.append(len(where["glossary"]))
            if two_step:
                # Step 1: the taxa and the traits. Step 2 gets the gold list (at inference: the list
                # that the model wrote in step 1).
                rows_by_split[split].append(
                    {
                        "id": f"{block_id}:traits",
                        "task": "traits",
                        "article_id": example_id,
                        "part": part,
                        "parts": len(blocks),
                        "split": split,
                        "prompt_version": PROMPT_VERSION,
                        "prompt": prompt,
                        "output_format": output_format,
                        "two_step": True,
                        "block_chars": block_chars,
                        "glossary": glossary,
                        **({"doc_header": True} if doc_header else {}),
                        "n_rows": len(block_rows),
                        **({"table_form": table_form} if table_form != DEFAULT_TABLE_FORM else {}),
                        "messages": traits_messages(
                            **(where | {"block": table_form_text(where["block"], table_form)}),
                            target=traits_text(block_rows),
                        ),
                    }
                )
            rows_by_split[split].append(records_row(block_id, where, block_rows, split, fields))

    augment_report: dict[str, Any] | None = None
    if augment_factor > 1.0:
        variants, augment_report = simulate(
            train_articles,
            real_examples=len(rows_by_split["train"]),
            factor=augment_factor,
            methods=augment_methods,
            salt=salt,
            doc_header=doc_header,
        )
        for v in variants:
            where = {
                "block": v.block.text,
                "part": v.block.part,
                "parts": v.block.parts,
                "head": v.block.head,
            }
            extra = {"augment": v.method, "source_id": v.source_id}
            row = records_row(
                v.id,
                where | {"glossary": ""},
                v.block.rows,
                "train",
                article_fields[v.block.article_id],
                extra,
            )
            rows_by_split["train"].append(row)

    from .infer import _write_atomic

    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in rows_by_split.items():
        # Step 1 of a block before its step 2: inference needs the list of step 1
        ordered = sorted(rows, key=lambda r: (r["article_id"], r["part"], r["task"] != "traits"))
        _write_atomic(
            out_dir / f"{split}.jsonl",
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered),
        )

    excluded = [i for i in infos if i.excluded_reason]
    used = [i for i in infos if i.split]
    report = {
        "prompt_version": PROMPT_VERSION,
        "prompt": prompt,
        "output_format": output_format,
        "two_step": two_step,
        "block_chars": block_chars,
        "glossary": glossary,
        "doc_header": doc_header,
        "ets_targets": ets_targets,
        "drop_references": drop_references,
        **({"table_form": table_form} if table_form != DEFAULT_TABLE_FORM else {}),
        "manifest": str(manifest) if manifest else None,
        "folds": {"folds": folds, "fold": fold} if folds else None,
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
    _write_atomic(out_dir / "build_report.json", json.dumps(report, indent=2, ensure_ascii=False))
    return report


def _print_summary(report: dict[str, Any], out_dir: Path) -> None:
    c = report["counts"]
    if report.get("manifest"):
        print(f"manifest: {report['manifest']}")
    print(
        f"articles: train={c['train_articles']} val={c['val_articles']} test={c['test_articles']} "
        f"excluded={c['excluded']} unmatched_tsv={c['unmatched_tsv']}  ->  {out_dir}"
    )
    print(
        f"  examples (blocks of {report['block_chars']} characters or less): train={c['train']} "
        f"val={c['val']} test={c['test']}; {c['blocks_without_rows']} blocks of text have no rows; "
        f"{c['table_blocks_without_rows']} blocks with a table but no rows are not used; "
        f"system prompt: {report['prompt']}; format: {report['output_format']}"
    )
    if aug := report.get("augment"):
        print(
            f"  simulated train examples: {aug['simulated']} of {aug['target']} (in train above): "
            f"{aug['by_method']}; {aug['without_rows']} without rows; candidates {aug['candidates']}"
        )
    print(
        f"  TSVs joined by citation: {c['joined_by_citation']}; parsed files with the same text: "
        f"{c['same_text']}"
    )
    print(
        f"  rows removed: {c['duplicate_rows']} duplicates, {c['unsupported_rows']} without a value in the "
        f"parsed text, {c['rows_not_in_block']} without their values and taxon in one block; "
        f"{c['cells_not_in_block']} cells emptied (not in the block of the row); "
        f"{c['partly_supported_rows']} rows have some values that are not in the text"
    )
    by_reason: dict[str, list[str]] = defaultdict(list)
    for ex_id, reason in report["excluded"].items():
        by_reason[" ".join(reason.split()[:2])].append(ex_id)  # "value coverage", "no label", ...
    for reason, ids in by_reason.items():
        print(f"  excluded ({reason}): {len(ids)}  e.g. {ids[:3]}")
    if report["unmatched_tsv"]:
        print(
            f"  {len(report['unmatched_tsv'])} TSVs without a parsed PDF, e.g. {report['unmatched_tsv'][:3]}"
        )
    if report["manifest_suggestions"]:
        print(f"  manifest suggestions (verify!): {list(report['manifest_suggestions'].items())[:3]}")
    for w in report["warnings"][:10]:
        print(f"  warning: {w}")
    print("  details: build_report.json")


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
        help="articles in no split; 'gold' is the 15 articles of the gold set (maprun.GOLD_ARTICLES), "
        "for the final models that the gold set tests",
    )
    args = ap.parse_args(argv)
    if args.folds and not (args.folds >= 2 and 0 <= args.fold < args.folds):
        ap.error("--folds must be 2 or more, and --fold must be 0 ... K-1")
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
    _print_summary(report, args.out_dir)


def exclude_articles(ids: Sequence[str]) -> frozenset[str]:
    """The article ids of --exclude-articles. 'gold' gives the articles of the gold set."""
    from .maprun import GOLD_ARTICLES

    return frozenset(a for i in ids for a in (GOLD_ARTICLES if i == "gold" else {i}))


if __name__ == "__main__":
    main()
