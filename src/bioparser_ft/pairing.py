"""The pairs of client TSV files and parsed PDF files, and the label rows of each article (stdlib only).

Single source of truth shared by ``build_dataset`` and ``evidence``:

1. ``pair_articles_detailed`` / ``pair_articles`` pair the TSV files with the parsed PDF files: by
   file name, by ``manifest.tsv``, and by citation. A TSV file without a parsed file joins the
   article whose TSV files have the same ``references`` value. Two parsed files with the same text
   are one article (one PDF under two names).
2. ``read_article_records`` reads the TSV files (``tsv.read_ets_tsv``) and checks per-file coverage
   when an article has multiple TSVs. ``unique_article_rows`` / ``unique_article_rows_counted``
   standardise the article citation and remove duplicate rows (e.g. a "part 2" file repeating rows).
3. ``exclusion_reason`` excludes an article if less than ``min_coverage`` of its label values or
   ``min_name_coverage`` of its taxon names (or ``min_evidence_coverage`` of its linked rows) are
   found in the parsed text.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .coverage import Coverage, label_coverage
from .linking import LinkResult, Pair, link
from .markdown import clean_markdown
from .schema import MODEL_COLUMNS
from .tsv import EtsTable, Record, read_ets_tsv

MIN_VALUES_TO_JUDGE = 5  # distinct labelled numbers needed before value coverage decides


def citation_key(records: Sequence[Record]) -> str:
    """Return the casefolded, whitespace-collapsed first non-empty ``references`` cell, or ``""``."""
    return next(
        (
            " ".join(r.get("references", "").split()).casefold()
            for r in records
            if r.get("references", "").strip()
        ),
        "",
    )


_citation_key = citation_key  # Backwards-compatible alias


def _citation_of(tsv: Path, tsv_cache: dict[Path, EtsTable] | None = None) -> str:
    """Return the citation key of a TSV file, or "" if the file cannot be read."""
    try:
        parsed = tsv_cache[tsv] if (tsv_cache is not None and tsv in tsv_cache) else read_ets_tsv(tsv)
        if tsv_cache is not None:
            tsv_cache[tsv] = parsed
        return citation_key(parsed.records)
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
    unmatched and a message for each file that joined an article or that has two candidates.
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


def dedupe_records(records: list[Record]) -> tuple[list[Record], int]:
    """Remove rows equal to an earlier row across all ``MODEL_COLUMNS``. Returns ``(unique, n_dupes)``."""
    seen: set[tuple[str, ...]] = set()
    unique: list[Record] = []
    for rec in records:
        key = tuple(rec.get(c, "") for c in MODEL_COLUMNS)
        if key not in seen:
            seen.add(key)
            unique.append(rec)
    return unique, len(records) - len(unique)


_dedupe = dedupe_records  # Backwards-compatible alias


@dataclass
class SourceArticle:
    """One article: a parsed PDF and the TSV files of its labels."""

    pair: Pair
    raw_markdown: str | None  # None if the parsed file cannot be read
    markdown: str  # The clean text (markdown.clean_markdown), "" if the file cannot be read
    error: str = ""
    _tsv_cache: dict[Path, EtsTable] = field(default_factory=dict, repr=False, compare=False)

    @property
    def id(self) -> str:
        return self.pair.markdown.key


@dataclass
class Pairing:
    """Detailed pairing result used by ``build_dataset`` for reporting and caching."""

    articles: list[SourceArticle]
    linked: LinkResult
    unmatched: list[Path]  # The TSV files without a parsed PDF
    joined: list[str]  # The messages of join_by_citation
    same_text: list[str]  # Parsed files with the same text as another file (one PDF under two names)
    suggestions: dict[str, str]
    manifest: Path | None  # The manifest that the pairing used
    tsv_cache: dict[Path, EtsTable] = field(default_factory=dict)


def pair_articles_detailed(tsv_dir: Path, markdown_dir: Path, manifest: Path | None = None) -> Pairing:
    """Pair TSV files with parsed PDFs, deduplicate identical parsed texts, and return a ``Pairing``.

    Without a manifest, uses ``manifest.tsv`` next to ``tsv_dir`` if present.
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
            articles.append(SourceArticle(pair, None, "", error=str(exc), _tsv_cache=tsv_cache))
            continue
        markdown = clean_markdown(raw)  # Clean one time: the model input, the coverage check and the report
        first = first_with_text.setdefault(hashlib.sha256(markdown.encode()).hexdigest(), pair)
        if first is not pair:
            first.tsv_paths.extend(pair.tsv_paths)
            _sort_tsvs(first.tsv_paths)
            same_text.append(f"{pair.markdown.path.name} has the same text as {first.markdown.path.name}")
            continue
        articles.append(SourceArticle(pair, raw, markdown, _tsv_cache=tsv_cache))
    return Pairing(articles, linked, unmatched, joined, same_text, suggestions, manifest, tsv_cache)


def pair_articles(tsv_dir: Path, markdown_dir: Path, manifest: Path | None = None) -> list[SourceArticle]:
    """Pair TSV files with parsed PDFs and return the list of ``SourceArticle`` entries."""
    return pair_articles_detailed(tsv_dir, markdown_dir, manifest).articles


def read_article_records(
    article: SourceArticle,
    min_coverage: float,
    warnings: list[str] | None = None,
    *,
    tsv_cache: dict[Path, EtsTable] | None = None,
) -> list[Record]:
    """Read the TSV files of an article. Appends any file/coverage diagnostics to ``warnings`` if given.

    In an article with more TSV files, each file has its own coverage check. For example, one file
    has the values of the PDF and the other file has the values of a data set.
    """
    cache = tsv_cache if tsv_cache is not None else article._tsv_cache
    tables: list[tuple[Path, list[Record]]] = []
    for tsv in article.pair.tsv_paths:
        try:
            if tsv in cache:
                table = cache[tsv]
                recs = [dict(r) for r in table.records]
            else:
                table = read_ets_tsv(tsv)
                recs = table.records
        except ValueError as exc:
            if warnings is not None:
                warnings.append(str(exc))
            continue
        tables.append((tsv, recs))
        if warnings is not None:
            warnings += [f"{tsv.name}: {w}" for w in table.warnings]
    if article.raw_markdown is not None and len(tables) > 1:
        kept_tables = []
        for tsv, recs in tables:
            c = label_coverage(article.markdown, recs)
            judged = c.value_ratio is not None and c.values_total >= MIN_VALUES_TO_JUDGE
            if judged and c.value_ratio is not None and c.value_ratio < min_coverage:
                if warnings is not None:
                    warnings.append(f"{tsv.name}: value coverage {c.value_ratio:.0%}: rows not used")
                continue
            kept_tables.append((tsv, recs))
        tables = kept_tables or tables  # No file passes: the article check excludes the article
    return [rec for _, recs in tables for rec in recs]


def unique_article_rows_counted(
    records: list[Record], warnings: list[str] | None = None
) -> tuple[list[Record], int]:
    """Unify the article citation to the majority citation and deduplicate rows.

    Returns ``(unique_records, duplicate_count)``.
    """
    citations = Counter(r["references"] for r in records if r["references"])
    if len(citations) > 1:
        citation = citations.most_common(1)[0][0]
        if warnings is not None:
            warnings.append(f"{len(citations)} citations for one article: the citation of most rows is used")
        for rec in records:
            rec["references"] = citation
    return dedupe_records(records)


def unique_article_rows(records: list[Record], warnings: list[str] | None = None) -> list[Record]:
    """Unify the article citation and deduplicate rows, returning the unique records."""
    unique, _ = unique_article_rows_counted(records, warnings)
    return unique


def exclusion_reason(
    records: Sequence[Record],
    cov: Coverage,
    min_coverage: float,
    min_name_coverage: float,
    *,
    evidence_ratio: float | None = None,
    min_evidence_coverage: float = 0.0,
) -> str | None:
    """Return the reason to exclude an article, or ``None``.

    Both value coverage (when enough numbers exist) and name coverage are enforced jointly, so a
    supplement dataset with coincidental numbers but missing taxa (e.g. name_cov=0.04) is excluded.
    Optional ``evidence_ratio`` enforces PDF-evidence link coverage when a structured MinerU zip is used.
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
