"""Link each ETS label row to its evidence in the parsed PDF (stdlib only).

    uv run bioparser-evidence --out-dir outputs/evidence

The evidence of a row is the place of its values in the document model (document.py):

* ``table``: a table, its page and section, and the cells that hold the values of the row;
* ``text``: a block, its page and section, and the sentence that holds the values;
* ``none``: no place holds a value of the row. The reason tells why.

The rules are the rules of the builder (blocks.in_block). The values of a row are the numbers of
coverage.SUPPORT_COLUMNS: decimals, and integers of 10 or more. A small integer such as "3" is in
almost every table, so it cannot find a place. A row without such a number (a category such as
"Insectivore", or a small count) needs a cell or a sentence with the same text, and its taxon on the
same line.

A place holds the values in one cell, in the cells of one table row, in a few cells of one column
(taxa in the columns: mean, SD and range under each other), or in one sentence. When more places
hold the values, these decide, in this sequence:

1. the taxon: in the same line (row, column header or sentence), in the table (or the paragraph),
   in the article, or not found;
2. all the values of the row are at the place, or only some of them;
3. the trait name is in the column header, the row label or the sentence (evaluate.trait_keys);
4. more values, fewer cells, and then the first place in the document.

The links are the base of the silver labels and of the gold set (plan v2, Phase 1).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .blocks import is_abbreviation, label_blocks
from .coverage import _NUMBER, MAX_NUMBER_CHARS, SUPPORT_COLUMNS, _name_key, numbers_in, row_support
from .document import Block, Document, Table, load_document
from .evaluate import trait_keys
from .tsv import Record

# The block types that can hold measurements in their text. Titles and page parts cannot.
TEXT_TYPES = frozenset({"text", "page_footnote", "index", "code", "equation"})
COLUMN_WINDOW = 6  # Taxa in the columns: the values of one row are in this number of table rows or fewer
MAX_LETTERS_IN_NUMBER_CELL = 2  # "40.1 ± 1.2" and "n = 5" are number cells; "Males (n = 5)" is not
MIN_TEXT_VALUE_LETTERS = 4  # A shorter text value ("No") must be the full text of its cell
_SENTENCE_END = re.compile(r"(?<=[.;!?])\s+(?=[A-Z(\[])|\n+")
_WORD = re.compile(r"[a-z]+")
_LETTER = re.compile(r"[^\W\d_]")
TAXON_LEVELS = ("", "article", "table", "line")  # Weak to strong


@dataclass(frozen=True)
class Evidence:
    """The place of the values of one label row."""

    kind: str  # "table", "text" or "none"
    reason: str = ""  # For "none": why no place holds the row
    values: str = ""  # "all" or "some": the part of the values of the row at the place
    taxon: str = ""  # Where the taxon is: "line", "table", "article", or "" (not found)
    trait: bool = False  # The trait name is in the header, the row label or the sentence
    page: int = 0  # The PDF page, from 1
    section: str = ""
    block: int = -1  # The index of the block (the table block for a table)
    table: str = ""  # The table id, for example "T3"
    cells: tuple[tuple[int, int], ...] = ()  # (row, column) of each cell with a value
    quote: str = ""  # The texts of the cells (" | "), or the sentence
    header: str = ""  # The column header of the first value cell (table)
    row_label: str = ""  # The text cells of the row of the first value cell (table)


@dataclass
class _TableInfo:
    table: Table
    header_rows: int
    col_headers: list[str]
    row_labels: list[str]
    row_words: list[set[str]]
    header_words: list[set[str]]  # For each column: the words of its header
    words: set[str]  # All the words of the table, its caption and its footnotes
    numbers: dict[tuple[int, int], set[str]] = field(default_factory=dict)  # Of each cell (row, column)


@dataclass(frozen=True)
class _Sentence:
    block: Block
    text: str
    words: frozenset[str]
    paragraph_words: frozenset[str]


@dataclass
class DocumentIndex:
    """The numbers of each cell and sentence of a document, for the links of all its rows."""

    doc: Document
    tables: dict[str, _TableInfo] = field(default_factory=dict)
    cells_of: dict[str, list[tuple[str, int, int]]] = field(default_factory=lambda: defaultdict(list))
    sentences: list[_Sentence] = field(default_factory=list)
    sentences_of: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    words: set[str] = field(default_factory=set)  # The words of the whole document


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.casefold()))


def is_number_cell(text: str) -> bool:
    """A cell with a number and almost no letters: "40.1 ± 1.2", "12 (3)", "n = 5"."""
    marks = re.sub(r"\^\S*", "", text)  # Footnote marks ("41.3^a") are not letters of the value
    return bool(numbers_in(marks, min_value=0)) and len(_LETTER.findall(marks)) <= MAX_LETTERS_IN_NUMBER_CELL


def header_rows(table: Table) -> int:
    """The number of rows at the top of the table without a number cell."""
    for r, row in enumerate(table.grid):
        if any(is_number_cell(cell.text) for cell in row):
            return r
    return table.n_rows


def _table_info(table: Table) -> _TableInfo:
    top = header_rows(table)
    col_headers = []
    for c in range(table.n_cols):
        texts: list[str] = []
        for r in range(top):
            text = table.grid[r][c].text
            if text and text not in texts:
                texts.append(text)
        col_headers.append(" ".join(texts))
    row_labels = []
    for row in table.grid:
        labels: list[str] = []
        for cell in row:
            if cell.text and not is_number_cell(cell.text) and cell.text not in labels:
                labels.append(cell.text)
        row_labels.append(" ".join(labels))
    words = _words(" ".join([table.caption, *table.footnotes, *(c.text for c in table.cells())]))
    return _TableInfo(
        table=table,
        header_rows=top,
        col_headers=col_headers,
        row_labels=row_labels,
        row_words=[_words(" ".join(c.text for c in row)) for row in table.grid],
        header_words=[_words(h) for h in col_headers],
        words=words,
        numbers={(c.row, c.col): numbers_in(c.text, min_value=0) for c in table.cells()},
    )


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def index_document(doc: Document) -> DocumentIndex:
    """Index the numbers of the cells, the sentences, the captions and the footnotes."""
    index = DocumentIndex(doc)
    for table in doc.tables:
        if table.block.back_matter:
            continue
        index.tables[table.id] = _table_info(table)
        for cell in table.cells():
            for number in numbers_in(cell.text, min_value=0):
                index.cells_of[number].append((table.id, cell.row, cell.col))
    # A text block that continues the block before it (a paragraph over a page break) joins it: one
    # sentence can start on one page and end on the next page
    texts: list[tuple[Block, str]] = []
    for b in doc.body():
        if b.type not in TEXT_TYPES:
            continue
        if b.continues_prev and texts and texts[-1][0].type == b.type:
            texts[-1] = (texts[-1][0], f"{texts[-1][1]} {b.text}")
        else:
            texts.append((b, b.text))
    for table in doc.tables:
        if not table.block.back_matter:
            texts += [(table.block, t) for t in (table.caption, *table.footnotes) if t]
    for block, text in texts:
        paragraph = frozenset(_words(text))
        for sentence in sentences(text):
            index.sentences.append(_Sentence(block, sentence, frozenset(_words(sentence)), paragraph))
            for number in numbers_in(sentence, min_value=0):
                index.sentences_of[number].append(len(index.sentences) - 1)
    for block in doc.body():
        index.words |= _words(block.text)
    for table in doc.tables:
        index.words |= _words(" ".join([table.caption, *table.footnotes]))
    return index


def row_numbers(record: Mapping[str, str]) -> set[str]:
    """The numbers that find the place of a row: as blocks._row_numbers, and also the decimals that
    end in zeros. "2.0" is the number 2, but it is written as a decimal, so it is not a small count."""
    numbers: set[str] = set()
    for column in SUPPORT_COLUMNS:
        value = record.get(column, "")
        numbers |= numbers_in(value)
        for token in _NUMBER.findall(value):
            if "." in token and len(token) <= MAX_NUMBER_CHARS:
                numbers |= numbers_in(token, min_value=0)
    return numbers


def _taxon_words(record: Mapping[str, str]) -> set[str]:
    """The most specific epithet of the name (or the genus): "Myotis ater" -> {"ater"}."""
    key = _name_key(record.get("verbatimScientificName", ""))
    return {key} if key else set()


_TRAIT_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_UNIT_TOKENS = frozenset({"mm", "cm", "m", "kg", "g", "mg", "ml", "hz", "khz", "s", "ms"})


def _trait_tokens(text: str) -> list[str]:
    return [t for t in _TRAIT_TOKEN.findall(text) if t.casefold() not in _UNIT_TOKENS]


def trait_parts(name: str) -> tuple[frozenset[str], str]:
    """The abbreviations and the name phrase of a trait name, casefolded.

    "Ear height - EH" -> ({"eh"}, "ear height"); "Tr - Tragus" -> ({"tr"}, "tragus");
    "GLS: greatest length of skull" -> ({"gls"}, "greatest length of skull"). An abbreviation is a
    token of blocks.is_abbreviation, or a token of 1 or 2 letters with a capital ("Tr"). The phrase is
    the other tokens in their sequence. Units ("mm", "g") are not part of a trait name.
    """
    abbreviations: set[str] = set()
    words: list[str] = []
    for token in _trait_tokens(name):
        if is_abbreviation(token) or (len(token) <= 2 and token[0].isupper()):
            abbreviations.add(token.casefold())
        else:
            words.append(token.casefold())
    return frozenset(abbreviations), " ".join(words)


def trait_in(record: Mapping[str, str], text: str) -> bool:
    """True if a header, a row label or a sentence names the trait of the row."""
    name = record.get("verbatimTraitName", "")
    if not name or not text:
        return False
    if trait_keys(name) & trait_keys(text):
        return True
    abbreviations, phrase = trait_parts(name)
    tokens = [t.casefold() for t in _trait_tokens(text)]
    if abbreviations & set(tokens):
        return True
    return len(phrase) >= 4 and f" {phrase} " in f" {' '.join(tokens)} "


def _trait_match(record: Mapping[str, str], texts: Iterable[str]) -> bool:
    return any(trait_in(record, t) for t in texts)


def _sentence_has_trait(record: Mapping[str, str], sentence: str) -> bool:
    return trait_in(record, sentence)


def _level(taxon: set[str], line: set[str], near: set[str], article: set[str]) -> str:
    if not taxon:
        return "article"  # A row without a name: its name cannot decide
    if taxon & line:
        return "line"
    if taxon & near:
        return "table"
    if taxon & article:
        return "article"
    return ""


@dataclass(frozen=True)
class _Candidate:
    key: tuple[Any, ...]
    evidence: Evidence


def _table_candidates(record: Mapping[str, str], main: set[str], index: DocumentIndex) -> list[_Candidate]:
    taxon = _taxon_words(record)
    by_row: dict[tuple[str, int], dict[tuple[int, int], set[str]]] = defaultdict(lambda: defaultdict(set))
    by_col: dict[tuple[str, int], dict[tuple[int, int], set[str]]] = defaultdict(lambda: defaultdict(set))
    for number in main:
        for table_id, r, c in index.cells_of.get(number, ()):
            by_row[(table_id, r)][(r, c)].add(number)
            by_col[(table_id, c)][(r, c)].add(number)
    out: list[_Candidate] = []
    for (table_id, r), found in by_row.items():
        info = index.tables[table_id]
        cover_sets = [_fewest_cells(found, main, info)]
        # Each other cell of the row with all the values is also a place: when two label rows have the
        # same values, link_records gives each row its own cell
        cover_sets += [
            ([rc], set(main))
            for rc, numbers in sorted(found.items())
            if numbers >= main and [rc] != cover_sets[0][0]
        ]
        for cells, cover in cover_sets:
            first = min(cells)
            # One row of the table: the taxon is in the row, or in the header of a value cell (a cell of
            # a table with the taxa in the columns)
            line = info.row_words[r].union(*(info.header_words[c] for _, c in cells))
            level = _level(taxon, line, info.words, index.words)
            trait = _trait_match(record, [info.col_headers[c] for _, c in cells] + [info.row_labels[r]])
            out.append(_candidate(record, main, index, info, sorted(cells), cover, level, trait, first))
    for (table_id, c), found in by_col.items():
        info = index.tables[table_id]
        rows = sorted({r for r, _ in found})
        # The densest window of COLUMN_WINDOW rows: one row of the label has its values close together
        best: list[tuple[int, int]] = []
        best_cover: set[str] = set()
        for start in rows:
            window = {rc: n for rc, n in found.items() if start <= rc[0] < start + COLUMN_WINDOW}
            chosen, cover = _fewest_cells(window, main, info)
            if len(cover) > len(best_cover) or (len(cover) == len(best_cover) and len(chosen) < len(best)):
                best, best_cover = chosen, cover
        if len(best) < 2:
            continue  # One cell: the row candidate has it
        line = info.header_words[c].union(*(info.row_words[r] for r, _ in best))
        level = _level(taxon, line, info.words, index.words)
        trait = _trait_match(record, [info.col_headers[c]] + [info.row_labels[r] for r, _ in best])
        out.append(_candidate(record, main, index, info, sorted(best), best_cover, level, trait, min(best)))
    return out


def _fewest_cells(
    found: Mapping[tuple[int, int], set[str]], main: set[str], info: _TableInfo
) -> tuple[list[tuple[int, int]], set[str]]:
    """The fewest cells that hold the values of the row (a greedy cover), and the values that they hold.

    A cell with more values of the row comes first. Then a cell with fewer other numbers: for the
    value "62", the cell "62" and not the cell "64.8 (62 - 73) 5". Then the cell on the left.
    """
    remaining = set(main)
    chosen: list[tuple[int, int]] = []
    while remaining:
        best = max(
            found,
            key=lambda rc: (
                len(found[rc] & remaining),
                -len(info.numbers.get(rc, set()) - main),
                -rc[1],
                -rc[0],
            ),
        )
        gain = found[best] & remaining
        if not gain:
            break
        chosen.append(best)
        remaining -= gain
    return sorted(chosen), set(main) - remaining


_N_CELL = re.compile(r"^\s*(?:[nN]\s*=?\s*)?\(?\[?\s*\d+\s*\]?\)?\s*$")


def _with_n_cell(
    record: Mapping[str, str], info: _TableInfo, cells: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Add the cell of individualCount ("N=28", "(28)", "28") if the value cells do not hold it.

    The cell must be in the row of a value cell, or under a value cell in the same column (a sub-row
    "N=28"), and hold only the number n.
    """
    n = numbers_in(record.get("individualCount", ""), min_value=0)
    if len(n) != 1 or any(n <= info.numbers.get(c, set()) for c in cells):
        return cells
    table = info.table
    rows = {r for r, _ in cells}
    cols = {c for _, c in cells}
    near = [(r, c) for r in rows for c in range(table.n_cols)]
    near += [(r, c) for c in cols for r in range(max(rows) + 1, min(table.n_rows, min(rows) + COLUMN_WINDOW))]
    for r, c in near:
        cell = table.grid[r][c]
        origin = (cell.row, cell.col)
        if origin in cells or not _N_CELL.match(cell.text):
            continue
        if info.numbers.get(origin) == n:
            return sorted([*cells, origin])
    return cells


def _candidate(
    record: Mapping[str, str],
    main: set[str],
    index: DocumentIndex,
    info: _TableInfo,
    cells: list[tuple[int, int]],
    cover: set[str],
    level: str,
    trait: bool,
    first: tuple[int, int],
) -> _Candidate:
    table = info.table
    value_cells = len(cells)  # The ranking counts the value cells, not the cell of n
    cells = _with_n_cell(record, info, cells)
    evidence = Evidence(
        kind="table",
        values="all" if cover >= main else "some",
        taxon=level,
        trait=trait,
        page=table.block.page,
        section=table.block.section,
        block=table.block.index,
        table=table.id,
        cells=tuple(cells),
        quote=" | ".join(table.text_at(r, c) for r, c in cells),
        header=info.col_headers[first[1]],
        row_label=info.row_labels[first[0]],
    )
    key = (
        TAXON_LEVELS.index(level),
        cover >= main,
        trait,
        len(cover),
        -value_cells,
        -table.block.index,
        -first[0],
    )
    return _Candidate(key, evidence)


def _text_candidates(record: Mapping[str, str], main: set[str], index: DocumentIndex) -> list[_Candidate]:
    taxon = _taxon_words(record)
    found: dict[int, set[str]] = defaultdict(set)
    for number in main:
        for i in index.sentences_of.get(number, ()):
            found[i].add(number)
    out = []
    for i, cover in found.items():
        s = index.sentences[i]
        level = _level(taxon, set(s.words), set(s.paragraph_words), index.words)
        trait = _sentence_has_trait(record, s.text)
        evidence = Evidence(
            kind="text",
            values="all" if cover >= main else "some",
            taxon=level,
            trait=trait,
            page=s.block.page,
            section=s.block.section,
            block=s.block.index,
            quote=s.text,
        )
        key = (TAXON_LEVELS.index(level), cover >= main, trait, len(cover), 0, -s.block.index, -i)
        out.append(_Candidate(key, evidence))
    return out


def _normal(text: str) -> str:
    return " ".join(re.sub(r"\^\S*", "", text).casefold().split())


def _text_value_candidates(record: Mapping[str, str], index: DocumentIndex) -> list[_Candidate]:
    """A row without a number that can find a place: the same text in a cell or a sentence."""
    value = _normal(record.get("verbatimTraitValue", ""))
    if not value:
        return []
    taxon = _taxon_words(record)
    long_value = len(_LETTER.findall(value)) >= MIN_TEXT_VALUE_LETTERS
    out: list[_Candidate] = []
    for info in index.tables.values():
        table = info.table
        for cell in table.cells():
            text = _normal(cell.text)
            if not (text == value or (long_value and f" {value} " in f" {text} ")):
                continue
            line = info.row_words[cell.row] | info.header_words[cell.col]
            level = _level(taxon, line, info.words, index.words)
            if level != "line":
                continue  # A text value is in many cells: only its taxon on the same line can decide
            trait = _trait_match(record, [info.col_headers[cell.col], info.row_labels[cell.row]])
            out.append(
                _candidate(
                    record,
                    set(),
                    index,
                    info,
                    [(cell.row, cell.col)],
                    set(),
                    level,
                    trait,
                    (cell.row, cell.col),
                )
            )
    if long_value:
        for i, s in enumerate(index.sentences):
            if value in s.text.casefold() and taxon & s.words:
                evidence = Evidence(
                    kind="text",
                    values="all",
                    taxon="line",
                    trait=_sentence_has_trait(record, s.text),
                    page=s.block.page,
                    section=s.block.section,
                    block=s.block.index,
                    quote=s.text,
                )
                out.append(_Candidate((3, True, evidence.trait, 0, 0, -s.block.index, -i), evidence))
    return out


def _row_candidates(record: Mapping[str, str], index: DocumentIndex) -> list[_Candidate] | Evidence:
    """The places of one label row, or an Evidence of kind "none" with the reason."""
    main = row_numbers(record)
    if main:
        candidates = _table_candidates(record, main, index) + _text_candidates(record, main, index)
        if not candidates:
            return Evidence(kind="none", reason="values not in the PDF")
        return candidates
    if not any(record.get(c) for c in SUPPORT_COLUMNS):
        return Evidence(kind="none", reason="no value")  # For example only individualCount
    candidates = _text_value_candidates(record, index)
    return candidates or Evidence(kind="none", reason="text value not found")


def link_row(record: Mapping[str, str], index: DocumentIndex) -> Evidence:
    """The evidence of one label row, alone (link_records also uses the other rows)."""
    found = _row_candidates(record, index)
    return found if isinstance(found, Evidence) else max(found, key=lambda c: c.key).evidence


def _claim(ev: Evidence, record: Mapping[str, str], index: DocumentIndex) -> set[tuple[str, int, int]]:
    """The cells that a link takes: the cells with a value of the row. A cell of n is not taken (all the
    traits of a row can share a column "Sample size")."""
    if ev.kind != "table":
        return set()
    main = row_numbers(record)
    numbers = index.tables[ev.table].numbers
    return {(ev.table, r, c) for r, c in ev.cells if numbers.get((r, c), set()) & main}


def _rank(candidate: _Candidate) -> tuple[int, bool, bool, int]:
    """The quality of a place: the taxon level, all the values, the trait name, the number of values."""
    level, complete, trait, cover = candidate.key[:4]
    return (level, complete, trait, cover)


def link_records(records: Sequence[Mapping[str, str]], index: DocumentIndex) -> list[Evidence]:
    """The evidence of all the label rows of an article. One value cell belongs to one row.

    Two label rows with the same values (for example GNB 10 and ZB 10) can find the same cell. The
    rows with the better places (the taxon, all the values, the trait name) take their cells first.
    Each other row then takes its best place without the cells that are taken.
    """
    found = [_row_candidates(r, index) for r in records]
    out: list[Evidence] = [f if isinstance(f, Evidence) else Evidence(kind="none") for f in found]
    best = {i: max(f, key=lambda c: c.key) for i, f in enumerate(found) if not isinstance(f, Evidence)}
    taken: set[tuple[str, int, int]] = set()
    for i in sorted(best, key=lambda i: _rank(best[i]), reverse=True):  # stable: a tie keeps the row order
        record = records[i]
        candidates = found[i]
        assert not isinstance(candidates, Evidence)
        chosen = best[i]
        if _claim(chosen.evidence, record, index) & taken:
            free = [c for c in candidates if not (_claim(c.evidence, record, index) & taken)]
            if free:
                chosen = max(free, key=lambda c: c.key)
        out[i] = chosen.evidence
        taken |= _claim(chosen.evidence, record, index)
    return out


def link_rows(doc: Document, records: Sequence[Mapping[str, str]]) -> list[Evidence]:
    return link_records(records, index_document(doc))


# The report (plan v2, Phase 1.3)


def value_kind(record: Mapping[str, str]) -> str:
    if record.get("dispersion"):
        return "mean with dispersion"
    lo, hi = record.get("measurementValue_min", ""), record.get("measurementValue_max", "")
    if lo and hi and lo != hi:
        return "range"
    if lo or hi or numbers_in(record.get("verbatimTraitValue", ""), min_value=0):
        return "one number"
    return "category or text" if record.get("verbatimTraitValue") else "no value"


def name_form(record: Mapping[str, str], doc_text: str, doc_words: set[str]) -> str:
    """Why a label name is or is not written as-is in the article."""
    name = " ".join(record.get("verbatimScientificName", "").split())
    if not name:
        return "no name"
    if name in doc_text:
        return "as-is"
    words = name.split()
    if len(words) >= 2 and f"{words[0][0]}. {' '.join(words[1:])}" in doc_text:
        return "abbreviated genus"
    if _taxon_words(record) & doc_words:
        return "other form (epithet found)"
    return "not in the PDF"


def article_kind(records: Sequence[Mapping[str, str]]) -> str:
    own = sum(
        r.get("associatedReferences", "").casefold() in ("original study", "this study") for r in records
    )
    return "original study" if own * 2 >= len(records) else "compilation"


@dataclass
class ArticleLinks:
    id: str
    path: Path  # The parsed zip file
    kind: str
    rows: list[Record]
    evidence: list[Evidence]
    excluded: str | None
    builder_rows: list[Record]
    builder_evidence: list[Evidence]


def link_articles(
    tsv_dir: Path,
    markdown_dir: Path,
    manifest: Path | None = None,
    *,
    min_coverage: float = 0.5,
    min_name_coverage: float = 0.5,
    only: Sequence[str] = (),
) -> list[ArticleLinks]:
    """Link the rows of each article, as the builder pairs and selects them (build_dataset)."""
    from .build_dataset import exclusion_reason, pair_articles, read_article_records, unique_article_rows
    from .coverage import label_coverage

    out = []
    pairing = pair_articles(tsv_dir, markdown_dir, manifest)
    for article in pairing.articles:
        if only and article.id not in only:
            continue
        if article.raw_markdown is None or article.pair.markdown.path.suffix != ".zip":
            continue
        warnings: list[str] = []
        records = read_article_records(article, min_coverage, warnings)
        records, _ = unique_article_rows(records, warnings)
        doc = load_document(article.pair.markdown.path, key=article.id)
        index = index_document(doc)
        evidence = link_records(records, index)
        reason = exclusion_reason(
            records, label_coverage(article.markdown, records), min_coverage, min_name_coverage
        )
        builder_rows: list[Record] = []
        if reason is None:
            text_numbers = numbers_in(article.markdown)
            supported = [r for r in records if row_support(r, text_numbers) != "none"]
            if supported:
                builder_rows = label_blocks(article.markdown, supported).records
        out.append(
            ArticleLinks(
                id=article.id,
                path=article.pair.markdown.path,
                kind=article_kind(records),
                rows=records,
                evidence=evidence,
                excluded=reason,
                builder_rows=builder_rows,
                builder_evidence=link_records(builder_rows, index),
            )
        )
    return out


def _share(counter: Counter[str], total: int) -> dict[str, float]:
    return {k: round(v / total, 4) for k, v in counter.most_common()} if total else {}


def report(articles: Sequence[ArticleLinks]) -> dict[str, Any]:
    rows = [(a, r, e) for a in articles for r, e in zip(a.rows, a.evidence, strict=True)]
    used = [(a, r, e) for a, r, e in rows if a.excluded is None]
    # The gate counts the rows with a value: a row with only individualCount has nothing to link
    builder = [e for a in articles for e in a.builder_evidence if e.reason != "no value"]
    found = [e for e in builder if e.kind != "none"]
    out: dict[str, Any] = {
        "articles": len(articles),
        "articles_excluded": sum(a.excluded is not None for a in articles),
        "rows": len(rows),
        "rows_of_used_articles": len(used),
        "builder_rows": sum(len(a.builder_rows) for a in articles),
        "builder_rows_with_a_value": len(builder),
        "gate": {
            "builder_rows_found": round(len(found) / len(builder), 4) if builder else None,
            "builder_rows_found_all_values": (
                round(sum(e.values == "all" for e in found) / len(builder), 4) if builder else None
            ),
            "builder_rows_taxon_on_line": (
                round(sum(e.taxon == "line" for e in found) / len(builder), 4) if builder else None
            ),
        },
    }
    for name, group in (("all_rows", rows), ("used_articles", used)):
        n = len(group)
        out[name] = {
            "kind": _share(Counter(e.kind for _, _, e in group), n),
            "reason": _share(Counter(e.reason for _, _, e in group if e.kind == "none"), n),
            "values": _share(Counter(e.values for _, _, e in group if e.kind != "none"), n),
            "taxon": _share(Counter(e.taxon or "not found" for _, _, e in group if e.kind != "none"), n),
            "trait_found": round(sum(e.trait for _, _, e in group) / n, 4) if n else None,
            "by_article_kind": {
                k: _share(
                    Counter(e.kind for a, _, e in group if a.kind == k), sum(a.kind == k for a, _, _ in group)
                )
                for k in ("original study", "compilation")
            },
            "by_value_kind": {
                vk: _share(Counter(e.kind for _, r, e in group if value_kind(r) == vk), c)
                for vk, c in Counter(value_kind(r) for _, r, _ in group).most_common()
            },
        }
    forms: Counter[str] = Counter()
    for a in articles:
        doc = load_document(a.path, key=a.id)
        text = " ".join(" ".join(b.text.split()) for b in doc.blocks)
        text += " " + " ".join(" ".join(f"{t.caption} {' '.join(t.footnotes)}".split()) for t in doc.tables)
        words = _words(text)
        for r in a.rows:
            forms[name_form(r, text, words)] += 1
    out["name_forms"] = _share(forms, len(rows))
    out["per_article"] = {
        a.id: {
            "kind": a.kind,
            "rows": len(a.rows),
            "excluded": a.excluded,
            "found": round(sum(e.kind != "none" for e in a.evidence) / len(a.rows), 3) if a.rows else None,
            "builder_rows": len(a.builder_rows),
            "builder_found": (
                round(sum(e.kind != "none" for e in a.builder_evidence) / len(a.builder_rows), 3)
                if a.builder_rows
                else None
            ),
        }
        for a in articles
    }
    return out


def write_links(articles: Sequence[ArticleLinks], path: Path) -> None:
    """One JSON line for each label row: the article, the row and its evidence."""
    with path.open("w", encoding="utf-8") as fh:
        for a in articles:
            for i, (row, ev) in enumerate(zip(a.rows, a.evidence, strict=True)):
                line = {
                    "article": a.id,
                    "path": str(a.path),
                    "row": i,
                    "excluded": a.excluded,
                    "record": row,
                    "evidence": asdict(ev),
                }
                fh.write(json.dumps(line, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Link the ETS label rows to their evidence in the parsed PDFs.")
    ap.add_argument("--tsv-dir", type=Path, default=Path("fine_tuning_data/ets_tsv"))
    ap.add_argument("--markdown-dir", type=Path, default=Path("fine_tuning_data/parsed"))
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/evidence"))
    ap.add_argument(
        "--only", nargs="*", default=[], help="only these articles (parsed file names without .zip)"
    )
    args = ap.parse_args(argv)
    articles = link_articles(args.tsv_dir, args.markdown_dir, args.manifest, only=args.only)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_links(articles, args.out_dir / "links.jsonl")
    result = report(articles)
    (args.out_dir / "report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    gate = result["gate"]
    print(
        f"{result['articles']} articles ({result['articles_excluded']} excluded), {result['rows']} label rows, "
        f"{result['builder_rows']} rows that the builder keeps ({result['builder_rows_with_a_value']} with a value)"
    )
    print(
        f"gate: builder rows with evidence {gate['builder_rows_found']}, with all values "
        f"{gate['builder_rows_found_all_values']}, taxon on the same line {gate['builder_rows_taxon_on_line']}"
    )
    for name in ("all_rows", "used_articles"):
        part = result[name]
        print(f"{name}: kind {part['kind']}; reasons {part['reason']}; taxon {part['taxon']}")
    print(f"name forms: {result['name_forms']}")
    print(f"wrote {args.out_dir / 'links.jsonl'} and {args.out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
