"""The pairs of client TSV files and parsed PDF files, and the label rows of each article (stdlib only).

bioparser-evidence (evidence.link_articles) does these steps for each article, that is, for one
parsed PDF and all the TSV files of its labels:

1. pair_articles pairs the TSV files with the parsed PDF files: by the file name, by manifest.tsv,
   and by the citation. A TSV file without a parsed file joins the article whose TSV files have
   the same ``references`` value. Two parsed files with the same text are one article (one PDF
   under two names).
2. read_article_records reads the TSV files (tsv.read_ets_tsv) and uses one citation for the
   article. unique_article_rows removes the duplicate rows, for example the rows of a "part 2" file
   that are also in the first file.
3. exclusion_reason excludes an article if less than min_coverage of its label values are in the
   parsed text (a wrong PDF, lost tables, or values from supplementary material), or if its taxon
   names are not in the text.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .coverage import Coverage, label_coverage
from .linking import LinkResult, Pair, link
from .markdown import clean_markdown
from .schema import (
    MODEL_COLUMNS,
)
from .tsv import Record, read_ets_tsv

MIN_VALUES_TO_JUDGE = 5  # distinct labelled numbers needed before value coverage decides


def _citation_key(records: Sequence[Record]) -> str:
    return " ".join(records[0]["references"].split()).casefold() if records else ""


def _citation_of(tsv: Path) -> str:
    """Return the citation key of a TSV file, or "" if the file cannot be read."""
    try:
        return _citation_key(read_ets_tsv(tsv).records)
    except (OSError, ValueError):
        return ""


def _sort_tsvs(paths: list[Path]) -> None:
    paths.sort(key=lambda p: (len(p.stem), p.stem))  # The order of linking.link: "X" before "X part 2"


def join_by_citation(pairs: Sequence[Pair], unmatched: Sequence[Path]) -> tuple[list[Path], list[str]]:
    """Add each unmatched TSV file to the article whose TSV files have the same citation.

    The client writes the same citation in all the TSV files of one article. An example is
    "Abraham et al., 2022" and "Abraham et al., 2022 part 2". The result has the TSV files without a
    pair, and a message for each file that joined an article or that has two candidates.
    """
    owners: dict[str, set[int]] = defaultdict(set)
    for i, pair in enumerate(pairs):
        for tsv in pair.tsv_paths:
            if citation := _citation_of(tsv):
                owners[citation].add(i)
    still: list[Path] = []
    notes: list[str] = []
    for tsv in unmatched:
        citation = _citation_of(tsv)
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
    """One article: a parsed PDF and the TSV files of its labels."""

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


def pair_articles(tsv_dir: Path, markdown_dir: Path, manifest: Path | None = None) -> Pairing:
    """Step 1: pair the TSV files with the parsed PDFs, and read the parsed files.

    Without a manifest, the function uses manifest.tsv next to the TSV folder if it is there.
    """
    if manifest is None:
        # The fetch command writes fine_tuning_data/manifest.tsv. Use it when it is there.
        default = tsv_dir.parent / "manifest.tsv"
        manifest = default if default.is_file() else None
    linked = link(tsv_dir, markdown_dir, manifest)
    unmatched, joined = join_by_citation(linked.pairs, linked.unmatched_tsv)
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
    return Pairing(articles, linked, unmatched, joined, same_text, suggestions, manifest)


def read_article_records(article: SourceArticle, min_coverage: float, warnings: list[str]) -> list[Record]:
    """Step 2: read the TSV files of an article. Add the problems to warnings.

    In an article with more TSV files, each file has its own coverage check. For example, one file
    has the values of the PDF and the other file has the values of a data set.
    """
    tables: list[tuple[Path, list[Record]]] = []
    for tsv in article.pair.tsv_paths:
        try:
            table = read_ets_tsv(tsv)
        except ValueError as exc:
            warnings.append(str(exc))
            continue
        tables.append((tsv, table.records))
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
    records: Sequence[Record], cov: Coverage, min_coverage: float, min_name_coverage: float
) -> str | None:
    """Step 3 of the build: the reason to exclude an article, or None. cov is label_coverage of its rows."""
    if not records:
        return "no label rows"
    if cov.value_ratio is not None and cov.values_total >= MIN_VALUES_TO_JUDGE:
        if cov.value_ratio < min_coverage:
            return f"value coverage {cov.value_ratio:.0%} < {min_coverage:.0%}"
        return None
    # The names are a weaker sign (a curator can change the taxonomy), so they decide only when the
    # numbers are too few.
    if cov.name_ratio is not None and cov.name_ratio < min_name_coverage:
        return f"name coverage {cov.name_ratio:.0%} < {min_name_coverage:.0%}"
    return None
