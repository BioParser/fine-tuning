"""Split a long article into blocks, and give each block the label rows of its values. Stdlib only.

A long article does not fit in the context of the model, and the training dropped it: with
32,768 tokens, 21 of 100 articles were too long, and they had 56% of all the label rows. Now the
model gets one block of the article at a time, and it writes the rows of the measurements in that
block. The labels of a block are only the rows whose values are in the block. The target then
contains no row that the model cannot see in its input, and no row of the article is lost.

An article that fits in one block is one block, with the same text as before.

Training (build_dataset) and inference (infer, the FastAPI service) must split the same text with
the same block size. For this reason, both use split_blocks() on the text of clean_markdown(), and
the training writes the block size to bioparser_ft.json.

The blocks after the first block also get the head of the article (the title, the authors, the
journal), so the model can write the citation and knows the subject of the article.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .coverage import SUPPORT_COLUMNS, all_numbers_in, numbers_in
from .schema import MODEL_COLUMNS, EnrichedHead, sanitize_untrusted_text

# Approximately 13,000 tokens of the Qwen3.5 tokenizer for typical parsed text (2.6 to 3.0 characters
# for each token). With the system prompt, the head and the rows of the block, a block fits in 32,768
# tokens (configs/rtx3090x2.toml). build_dataset --block-chars changes it.
DEFAULT_BLOCK_CHARS = 36_000
HEAD_CHARS = 1_500  # The maximum size of the head of the article
# A character of a table counts as this number of characters for the size of a block. The model
# writes one row for each value of a table, so a table gives much more output than text: a block of
# 36,000 characters of tables (a compilation) gave 26,000 tokens of rows, and with its input it did
# not fit in 32,768 tokens. With the weight, such a block has 18,000 characters.
TABLE_WEIGHT = 2
# A block ends at a heading if it is already this part of the maximum size, so that a section is
# not split without need.
_HEADING_BREAK = 0.6

_HEADING = re.compile(r"#{1,6}[ \t]")
# A paragraph that starts the text after the head of the article: a heading or a bold or plain label
_HEAD_END = re.compile(
    r"(?:#{1,6}[ \t]+)?[*_]*(?:\d+\.?\s*)?(?:abstract|summary|introduction|background|key ?words|"
    r"resumen|resumo|r[ée]sum[ée]|materials? and methods|methods)\b",
    re.IGNORECASE,
)
_CAPTION = re.compile(r"(?:\*\*)?(?:table|tab\.|tabla|tabela|tableau)\s*[A-Z]?\d*", re.IGNORECASE)
_TABLE_ROW_START = re.compile(r"<tr[\s>]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _is_table(unit: str) -> bool:
    return unit.lstrip().lower().startswith("<table") or unit.lstrip().startswith("|")


_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _table_rows(table: str) -> tuple[str, list[str], str]:
    """Split an HTML table into the text before the first row, the rows and the text after them.

    Each row starts at "<tr". Uses length-preserving ASCII lowercasing so indices stay exact even
    for Unicode characters whose .lower() changes string length (e.g. 'İ').
    """
    lower = table.translate(_ASCII_LOWER)
    starts = [m.start() for m in _TABLE_ROW_START.finditer(lower)]
    if not starts:
        return table, [], ""
    end = lower.rfind("</tr>")
    end = end + len("</tr>") if end > starts[-1] else len(table)
    bounds = [*starts, end]
    rows = [table[a:b] for a, b in itertools.pairwise(bounds)]
    return table[: starts[0]], rows, table[end:]


_HTML_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+[^<>]{0,200})?/?>")
_MAX_HTML_HEADER_ROWS = 4


def extract_html_cells(row: str) -> list[str]:
    """Extract inner HTML of <td>...</td> and <th>...</th> cells in linear O(N) time."""
    lower = row.translate(_ASCII_LOWER)
    cells: list[str] = []
    pos = 0
    n = len(lower)
    while pos < n:
        i_td = lower.find("<td", pos)
        i_th = lower.find("<th", pos)
        if i_td < 0 and i_th < 0:
            break
        start = i_td if i_th < 0 or (0 <= i_td < i_th) else i_th
        after = start + 3
        if after < n and (lower[after].isalnum() or lower[after] == "_"):
            pos = after
            continue
        gt = lower.find(">", after)
        if gt < 0:
            break
        end_td = lower.find("</td>", gt + 1)
        end_th = lower.find("</th>", gt + 1)
        if end_td < 0 and end_th < 0:
            break
        end = end_td if end_th < 0 or (0 <= end_td < end_th) else end_th
        cells.append(row[gt + 1 : end])
        pos = end + 5
    return cells


def _html_header_rows(rows: Sequence[str]) -> int:
    """Number of leading header rows (1.._MAX_HTML_HEADER_ROWS) without numeric data cells."""
    from .evidence import is_number_cell

    limit = min(_MAX_HTML_HEADER_ROWS, len(rows) - 1)
    n_head = 0
    for r in range(limit):
        cells = [re.sub(r"\s+", " ", _HTML_TAG.sub(" ", c)).strip() for c in extract_html_cells(rows[r])]
        if any(is_number_cell(c) for c in cells):
            break
        n_head += 1
    return max(1, n_head)


def _split_html_table(table: str, max_chars: int) -> list[str]:
    """Split an HTML table between its rows. Each part repeats its leading header rows."""
    start, rows, end = _table_rows(table)  # start is "<table>" or "<table><tbody>"
    if len(rows) < 2:
        return _split_text(table, max_chars)
    n_head = _html_header_rows(rows)
    header = "".join(rows[:n_head])
    end = end or "</table>"
    if len(start) + len(header) + len(end) > max_chars // 2:
        n_head = 1
        header = rows[0]
    parts: list[str] = []
    current: list[str] = []
    size = len(start) + len(header) + len(end)
    for row in rows[n_head:]:
        if current and size + len(row) > max_chars:
            parts.append(start + header + "".join(current) + end)
            current, size = [], len(start) + len(header) + len(end)
        current.append(row)
        size += len(row)
    parts.append(start + header + "".join(current) + end)
    return _no_longer_than(parts, max_chars)


def _split_pipe_table(table: str, max_chars: int) -> list[str]:
    """Split a Markdown table between its lines. Each part repeats the header and the |---| line."""
    lines = table.split("\n")
    head = lines[:2] if len(lines) > 2 and set(lines[1].replace("|", "").strip()) <= set("-: ") else lines[:1]
    parts: list[str] = []
    current: list[str] = []
    size = sum(len(x) + 1 for x in head)
    for line in lines[len(head) :]:
        if current and size + len(line) + 1 > max_chars:
            parts.append("\n".join(head + current))
            current, size = [], sum(len(x) + 1 for x in head)
        current.append(line)
        size += len(line) + 1
    parts.append("\n".join(head + current))
    return _no_longer_than(parts, max_chars)


def _no_longer_than(parts: list[str], max_chars: int) -> list[str]:
    """Split each part that is longer than max_chars (a table with one very long row) as text.

    The table structure of such a part is lost, but its text stays: a cut would remove the text
    from the model input and its label rows from the targets.
    """
    out: list[str] = []
    for part in parts:
        out += [part] if len(part) <= max_chars else _split_text(part, max_chars)
    return out


def _hard_cut(text: str, max_chars: int) -> list[str]:
    """Cut a text without sentence ends into parts of max_chars or less, at a space if possible.

    The cut goes at the last space of a part if that space is in the last fifth of the part, so a
    word (or a number) is not split. The parts joined with one space give the text again.
    """
    parts: list[str] = []
    while len(text) > max_chars:
        cut = text.rfind(" ", 0, max_chars + 1)
        if cut < max_chars * 4 // 5:
            parts.append(text[:max_chars])
            text = text[max_chars:]
        else:
            parts.append(text[:cut])
            text = text[cut + 1 :]
    return [*parts, text] if text else parts


def _split_text(text: str, max_chars: int) -> list[str]:
    """Split a long paragraph at line ends, then at sentence ends, then at max_chars."""
    pieces: list[str] = []
    for line in text.split("\n"):
        if len(line) <= max_chars:
            pieces.append(line)
            continue
        for sentence in _SENTENCE_END.split(line):
            pieces += _hard_cut(sentence, max_chars) or [""]
    parts: list[str] = []
    current = ""
    for piece in pieces:
        joined = f"{current}\n{piece}" if current else piece
        if current and len(joined) > max_chars:
            parts.append(current)
            joined = piece
        current = joined
    if current:
        parts.append(current)
    return parts


def _cost(unit: str) -> int:
    """The size of a paragraph for the size of a block (TABLE_WEIGHT)."""
    return len(unit) * (TABLE_WEIGHT if _is_table(unit) else 1)


def _units(text: str, max_chars: int) -> list[str]:
    """The paragraphs of the text. A paragraph with a cost above max_chars is split."""
    units: list[str] = []
    for paragraph in text.split("\n\n"):
        if _cost(paragraph) <= max_chars:
            units.append(paragraph)
        elif paragraph.lstrip().lower().startswith("<table"):
            units += _split_html_table(paragraph, max_chars // TABLE_WEIGHT)
        elif paragraph.lstrip().startswith("|"):
            units += _split_pipe_table(paragraph, max_chars // TABLE_WEIGHT)
        else:
            units += _split_text(paragraph, max_chars)
    return units


def split_blocks(text: str, max_chars: int = DEFAULT_BLOCK_CHARS) -> list[str]:
    """Split the cleaned text of an article into blocks of max_chars characters or less.

    The characters of a table count TABLE_WEIGHT times. A block ends between two paragraphs, before a
    heading if possible. A table caption stays with its
    table. A table longer than a block is split between its rows, and each part repeats the column
    names. The blocks joined with a blank line give the text again, except for the repeated column
    names of a split table.
    """
    if max_chars < 1_000:
        raise ValueError(f"max_chars must be 1000 or more, not {max_chars}")
    text = text.strip()
    if not text:
        return []
    units = _units(text, max_chars)
    if sum(_cost(u) + 2 for u in units) - 2 <= max_chars:
        return [text]
    blocks: list[str] = []
    current: list[str] = []
    size = 0
    for i, unit in enumerate(units):
        needed = _cost(unit) + 2
        # A caption and the table after it go into the same block
        nxt = units[i + 1] if i + 1 < len(units) else ""
        if _CAPTION.match(unit) and len(unit) < 1_000 and _is_table(nxt):
            needed += _cost(nxt) + 2
        full = size + needed > max_chars
        at_heading = _HEADING.match(unit) is not None and size > _HEADING_BREAK * max_chars
        if current and (full or at_heading):
            blocks.append("\n\n".join(current))
            current, size = [], 0
        size += _cost(unit) + (2 if current else 0)
        current.append(unit)
    if current:
        blocks.append("\n\n".join(current))
    return blocks


def article_head(text: str, max_chars: int = HEAD_CHARS) -> str:
    """The start of the article (title, authors, journal) up to the abstract or the first section.

    The blocks after the first block get it, so the model can write the citation. It ends before a
    paragraph that starts a known section (_HEAD_END, for example "Abstract" or "# Introduction"),
    at the end of a paragraph, and it is max_chars characters or less. MinerU can write a line such as
    "Original Article" as a heading before the title, so the head does not stop at a heading as such.
    """
    head: list[str] = []
    size = 0
    for paragraph in text.strip().split("\n\n"):
        if head and _HEAD_END.match(paragraph):
            break
        if size + len(paragraph) > max_chars:
            if not head:
                head.append(paragraph[:max_chars])
            break
        head.append(paragraph)
        size += len(paragraph) + 2
    return "\n\n".join(head)


DOC_CONTEXT_CHARS = 1_200
_CONTINUED_TABLE_RE = re.compile(
    r"^\s*(?:\*\*|#+\s*)?(?:table|tab\.|tabla|tabela|tableau)\s*([A-Z]?\d+)\b.*?(?:continued|cont\.|contd\.?)",
    re.IGNORECASE,
)
_TABLE_CAP_NUM_RE = re.compile(
    r"^\s*(?:\*\*|#+\s*)?(?:table|tab\.|tabla|tabela|tableau)\s*([A-Z]?\d+)\b",
    re.IGNORECASE,
)
_DOC_CONTEXT_CUES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:study area|study site|collected (?:in|at|from)|trapped (?:in|at|from)|captured (?:in|at|from)|sampling site|locality|localities)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:millimet(?:er|re)s?|centimet(?:er|re)s?|grams?|in\s+mm\b|\(mm\)|\(g\)|measured (?:to|in|with))\b",
        re.I,
    ),
    re.compile(r"\b(?:adults?|sub-?adults?|juveniles?|both sexes|males? and females?)\b", re.I),
    re.compile(
        r"(?:±|\b(?:standard deviations?|standard errors?(?: of the mean)?|S\.E\.M\.|S\.D\.|S\.E\.|SD|SE)\b)",
        re.I,
    ),
)


def block_doc_context(
    blocks: Sequence[str], index: int, head: str = "", max_chars: int = DOC_CONTEXT_CHARS
) -> str:
    """Compact cross-block context for blocks[index] (index > 0): continued-table parent captions
    plus up to 3 high-signal Methods/locality/unit/stage sentences from earlier blocks."""
    if index <= 0 or index >= len(blocks):
        return ""
    prev_paragraphs = [p.strip() for b in blocks[:index] for p in b.split("\n\n") if p.strip()]
    cur_paragraphs = [p.strip() for p in blocks[index].split("\n\n") if p.strip()]

    parts: list[str] = []
    used_chars = 0

    # 1. Resolve 'Table N. Continued' captions from earlier blocks
    seen_tables: set[str] = set()
    for p in cur_paragraphs:
        if _is_table(p) or len(p) > 400:
            continue
        m_cont = _CONTINUED_TABLE_RE.match(p)
        if not m_cont:
            continue
        tnum = m_cont.group(1).casefold()
        if tnum in seen_tables:
            continue
        for prev in prev_paragraphs:
            if _is_table(prev) or _CONTINUED_TABLE_RE.match(prev):
                continue
            m_prev = _TABLE_CAP_NUM_RE.match(prev)
            if m_prev and m_prev.group(1).casefold() == tnum:
                snippet = prev[:500].strip()
                parts.append(f"Continued table caption: {snippet}")
                used_chars += len(parts[-1]) + 1
                seen_tables.add(tnum)
                break

    # 2. High-signal Methods / study-site / unit / life-stage / dispersion sentences from earlier blocks
    candidates: list[tuple[int, int, str]] = []
    seen_sents: set[str] = set()
    pos = 0
    for p in prev_paragraphs:
        if _is_table(p) or p in head or _TABLE_CAP_NUM_RE.match(p):
            continue
        for sent in _SENTENCE_END.split(p):
            s = " ".join(sent.split()).strip()
            pos += 1
            if not (25 <= len(s) <= 380) or s in seen_sents or s in head:
                continue
            score = sum(1 for pat in _DOC_CONTEXT_CUES if pat.search(s))
            if score > 0:
                seen_sents.add(s)
                candidates.append((score, pos, s))
    # Pick up to 3 top-scoring sentences (breaking ties by earliest occurrence), then keep document order
    chosen: list[tuple[int, str]] = []
    budget = max(0, max_chars - used_chars)
    for _score, s_pos, s in sorted(candidates, key=lambda x: (-x[0], x[1])):
        if len(chosen) >= 3:
            break
        if len(s) + 1 <= budget:
            chosen.append((s_pos, s))
            budget -= len(s) + 1
    chosen.sort(key=lambda x: x[0])
    parts.extend(s for _, s in chosen)
    return "\n".join(parts).strip()


def all_block_doc_contexts(
    blocks: Sequence[str], head: str = "", max_chars: int = DOC_CONTEXT_CHARS
) -> list[str]:
    """Compute block_doc_context for every block in O(sum(|b|)) instead of O(B^2 * |b|)."""
    n = len(blocks)
    if n == 0:
        return []
    out = [""]
    if n == 1:
        return out
    first_caption_by_tnum: dict[str, str] = {}
    candidates: list[tuple[int, int, str]] = []
    seen_sents: set[str] = set()
    pos = 0
    block_paras = [[p.strip() for p in b.split("\n\n") if p.strip()] for b in blocks]

    for index in range(1, n):
        # Ingest newly-preceding block (index - 1) once
        for prev in block_paras[index - 1]:
            if not _is_table(prev) and not _CONTINUED_TABLE_RE.match(prev):
                m_prev = _TABLE_CAP_NUM_RE.match(prev)
                if m_prev:
                    first_caption_by_tnum.setdefault(m_prev.group(1).casefold(), prev[:500].strip())
            if _is_table(prev) or prev in head or _TABLE_CAP_NUM_RE.match(prev):
                continue
            for sent in _SENTENCE_END.split(prev):
                s = " ".join(sent.split()).strip()
                pos += 1
                if not (25 <= len(s) <= 380) or s in seen_sents or s in head:
                    continue
                score = sum(1 for pat in _DOC_CONTEXT_CUES if pat.search(s))
                if score > 0:
                    seen_sents.add(s)
                    candidates.append((score, pos, s))

        parts: list[str] = []
        used_chars = 0
        seen_tables: set[str] = set()
        for p in block_paras[index]:
            if _is_table(p) or len(p) > 400:
                continue
            m_cont = _CONTINUED_TABLE_RE.match(p)
            if not m_cont:
                continue
            tnum = m_cont.group(1).casefold()
            if tnum in seen_tables:
                continue
            if snippet := first_caption_by_tnum.get(tnum):
                parts.append(f"Continued table caption: {snippet}")
                used_chars += len(parts[-1]) + 1
                seen_tables.add(tnum)

        chosen: list[tuple[int, str]] = []
        budget = max(0, max_chars - used_chars)
        for _score, s_pos, s in sorted(candidates, key=lambda x: (-x[0], x[1])):
            if len(chosen) >= 3:
                break
            if len(s) + 1 <= budget:
                chosen.append((s_pos, s))
                budget -= len(s) + 1
        chosen.sort(key=lambda x: x[0])
        parts.extend(s for _, s in chosen)
        out.append("\n".join(parts).strip())
    return out


def enrich_heads(blocks: Sequence[str], head: str, *, doc_header: bool = False) -> list[str]:
    """Return enriched heads for all blocks in O(sum(|b|)) total time."""
    if not doc_header or len(blocks) <= 1:
        return [head] * len(blocks)
    safe_head = sanitize_untrusted_text(head.strip())
    contexts = all_block_doc_contexts(blocks, head)
    out: list[str] = []
    for index, ctx in enumerate(contexts):
        if index <= 0 or not ctx:
            out.append(head)
            continue
        safe_ctx = sanitize_untrusted_text(ctx.strip())
        out.append(
            EnrichedHead(
                f"{safe_head}\n\n<context>\n{safe_ctx}\n</context>"
                if safe_head
                else f"<context>\n{safe_ctx}\n</context>"
            )
        )
    return out


def enrich_head(blocks: Sequence[str], index: int, head: str, *, doc_header: bool = False) -> str:
    """Return article head, optionally enriched with compact cross-block <context> for blocks > 0."""
    if not doc_header or index <= 0:
        return head
    ctx = block_doc_context(blocks, index, head)
    if not ctx:
        return head
    safe_head = sanitize_untrusted_text(head.strip())
    safe_ctx = sanitize_untrusted_text(ctx.strip())
    return EnrichedHead(
        f"{safe_head}\n\n<context>\n{safe_ctx}\n</context>"
        if safe_head
        else f"<context>\n{safe_ctx}\n</context>"
    )


# The glossary of a block: the definitions of its abbreviations that are in other blocks.
# In the labels, 17% of the trait names (41% in the validation split) are the definition of a table
# abbreviation, as the article writes it in another block, for example "condylobasal length (CBL)"
# in the methods and only "CBL" in the table. Without the glossary, the model cannot write these
# names. With GLOSSARY_CHARS = 3000, 78% instead of 63% of the label trait names are in the input
# of the model (dataset v8). The median glossary has approximately 940 characters.
GLOSSARY_CHARS = 3_000
_ABBR = r"[A-Za-z][A-Za-z0-9]{0,11}"
_ABBR_TOKEN = re.compile(rf"(?<![A-Za-z0-9]){_ABBR}(?![A-Za-z0-9])")
_PAREN_DEFINITION = re.compile(rf"\(\s*({_ABBR})\s*\)")  # "condylobasal length (CBL)"
# "CBL - condylobasal length", "CBL: ...", "CBL = ...", at the start of a sentence, a line or a list item
_LIST_DEFINITION = re.compile(rf"(?:^|[;\n]|\.\s)\s*({_ABBR})\s*(?:=|:|–|—| - |-)\s*[A-Za-z]", re.MULTILINE)
_GLOSSARY_SENTENCE_END = re.compile(r"(?<=[.;])\s+(?=[A-Z(])|\n+")
_MAX_DEFINITION_CHARS = 1_200  # A longer "sentence" is a table or a parse error


def is_abbreviation(token: str) -> bool:
    """'CBL', 'FA', 'E', 'M3M3', 'Cm3', 'FmaxE': all capitals, a digit, or a capital after the first letter.

    'Table' and 'Mean' are not abbreviations.
    """
    return bool(re.fullmatch(_ABBR, token)) and (
        token.isupper() or any(c.isdigit() for c in token) or any(c.isupper() for c in token[1:])
    )


def definitions(text: str) -> dict[str, list[str]]:
    """Map each abbreviation that the text defines to the sentences (or list items) that define it.

    Table rows (lines that start with "|" or "<") are not definitions.
    """
    out: dict[str, list[str]] = {}
    for sentence in _GLOSSARY_SENTENCE_END.split(text):
        sentence = sentence.strip()
        if not sentence or len(sentence) > _MAX_DEFINITION_CHARS or sentence[0] in "|<":
            continue
        found = {m.group(1) for m in _PAREN_DEFINITION.finditer(sentence)}
        found |= {m.group(1) for m in _LIST_DEFINITION.finditer(sentence)}
        for abbreviation in sorted(a for a in found if is_abbreviation(a)):
            out.setdefault(abbreviation, []).append(sentence)
    return out


def all_block_glossaries(blocks: Sequence[str], head: str = "", max_chars: int = GLOSSARY_CHARS) -> list[str]:
    """Compute block_glossary for every block in O(sum(|b|)) instead of O(B^2 * |b|)."""
    n = len(blocks)
    if n <= 1:
        return [""] * n
    defs_by_block = [definitions(b) for b in blocks]
    # Inverted index: abbreviation -> list of (block_idx, sentence)
    abbr_occurrences: dict[str, list[tuple[int, str]]] = {}
    sent_positions: dict[str, list[tuple[int, int]]] = {}
    for j, dmap in enumerate(defs_by_block):
        blk = blocks[j]
        for abbr, sents in dmap.items():
            occ = abbr_occurrences.setdefault(abbr, [])
            for s in sents:
                occ.append((j, s))
                if s not in sent_positions:
                    sent_positions[s] = []
                # Record first offset in block j once
                pos_list = sent_positions[s]
                if not pos_list or pos_list[-1][0] != j:
                    pos_list.append((j, blk.find(s)))

    out: list[str] = []
    for index, block in enumerate(blocks):
        used = {t for t in _ABBR_TOKEN.findall(block) if is_abbreviation(t)} - set(defs_by_block[index])
        if not used:
            out.append("")
            continue
        score: dict[str, int] = {}
        for abbr in sorted(used):
            for j, sentence in abbr_occurrences.get(abbr, ()):
                if j != index and sentence not in head:
                    score[sentence] = score.get(sentence, 0) + 1
        if not score:
            out.append("")
            continue
        first_order: dict[str, tuple[int, int]] = {}
        for s in score:
            first_order[s] = next((p for p in sent_positions[s] if p[0] != index), (n, 0))
        chosen: list[str] = []
        size = 0
        for sentence in sorted(score, key=lambda s: (-score[s], first_order[s])):
            if size + len(sentence) <= max_chars:
                chosen.append(sentence)
                size += len(sentence) + 1
        out.append("\n".join(sorted(chosen, key=first_order.__getitem__)))
    return out


def block_glossary(blocks: Sequence[str], index: int, head: str = "", max_chars: int = GLOSSARY_CHARS) -> str:
    """The sentences of the other blocks that define the abbreviations of blocks[index].

    An abbreviation that the block defines itself gets no sentence, and a sentence of the head is not
    repeated (the model gets the head). The sentences that define more abbreviations of the block
    come first, until max_chars. They are in the sequence of the article, one on each line. The
    glossary has only text of the article, so inference gives the same glossary as the training.
    """
    block = blocks[index]
    used = {t for t in _ABBR_TOKEN.findall(block) if is_abbreviation(t)} - set(definitions(block))
    if not used:
        return ""
    other = "\n\n".join(b for i, b in enumerate(blocks) if i != index)
    defined = definitions(other)
    score: dict[str, int] = {}
    for abbreviation in sorted(used):
        for sentence in defined.get(abbreviation, []):
            if sentence not in head:
                score[sentence] = score.get(sentence, 0) + 1
    chosen: list[str] = []
    size = 0
    for sentence in sorted(score, key=lambda s: (-score[s], other.find(s))):
        if size + len(sentence) <= max_chars:
            chosen.append(sentence)
            size += len(sentence) + 1
    return "\n".join(sorted(chosen, key=other.find))


_PIPE_TABLE_ROW = re.compile(r"^\|.*\|.*\|", re.MULTILINE)


def has_table(text: str) -> bool:
    """True if the text contains an HTML table or a Markdown table."""
    return "<table" in text.lower() or _PIPE_TABLE_ROW.search(text) is not None


def _row_numbers(record: Mapping[str, str]) -> set[str]:
    numbers: set[str] = set()
    for column in SUPPORT_COLUMNS:
        numbers |= numbers_in(record.get(column, ""))
    return numbers


def _name_words(record: Mapping[str, str]) -> list[str]:
    return [w.casefold() for w in re.findall(r"[A-Za-z]{3,}", record.get("verbatimScientificName", ""))]


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", text.casefold()))


@dataclass
class BlockIndex:
    """Precomputed token, word, and number sets for a (block, head) pair to avoid O(R * |block|) rescans."""

    block: str
    head: str
    combined: str
    lower: str
    block_numbers: frozenset[str]
    all_numbers: frozenset[str]
    name_words: frozenset[str]
    text_words: frozenset[str]
    vocab_cache: dict[str, bool] = field(default_factory=dict)


def index_block(block: str, head: str = "") -> BlockIndex:
    """Precompute number and word indices once for a (block, head) pair."""
    combined = f"{block}\n{head}"
    lower = combined.casefold()
    return BlockIndex(
        block=block,
        head=head,
        combined=combined,
        lower=lower,
        block_numbers=frozenset(numbers_in(block)),
        all_numbers=frozenset(numbers_in(combined, min_value=0)),
        name_words=frozenset(_words(block) | _words(head)),
        text_words=frozenset(_TEXT_WORD.findall(lower)),
    )


def in_block(
    record: Mapping[str, str], block: str, head: str = "", *, _index: BlockIndex | None = None
) -> bool:
    """True if the model can find the row in the block: a value of the row and the name of its taxon.

    The model sees the head of the article before the block (schema.user_message), so a name in the
    title also counts: an article about one species often does not repeat the name in its tables.
    A row without a number that the check can use passes the value check; a row without a name
    passes the name check. Small decimals such as 0.6 are in almost every large table, so the name
    stops a row of another source from matching a table by chance.
    """
    numbers = _row_numbers(record)
    block_nums = _index.block_numbers if _index is not None else numbers_in(block)
    if numbers and not numbers & block_nums:
        return False
    names = _name_words(record)
    if not names:
        return True
    words = _index.name_words if _index is not None else (_words(block) | _words(head))
    return any(w in words for w in names)


def assign_rows(blocks: Sequence[str], records: Sequence[Mapping[str, str]], head: str = "") -> list[int]:
    """Return the index of the block for each record: the block that contains most values of the row.

    The values are the numbers of coverage.SUPPORT_COLUMNS. A block with the name of the taxon (in the
    block or in the head of the article) wins over a block without it. Then individualCount decides,
    then the block of the row before (the labels follow the tables of the article), then the first
    block. A row without a value in any block goes to the block of the row before it (or after it, for
    the first rows). Every record gets exactly one block, so no row is in two targets. Use in_block to
    find the rows that their block does not support.
    """
    if not blocks:
        raise ValueError("no blocks")
    if len(blocks) == 1:
        return [0] * len(records)
    block_numbers = [numbers_in(b) for b in blocks]
    head_words = _words(head)
    block_words = [_words(b) | head_words for b in blocks]
    chosen: list[int | None] = []
    previous: int | None = None
    for rec in records:
        main = _row_numbers(rec)
        count = numbers_in(rec.get("individualCount", ""))
        names = _name_words(rec)
        keys = [
            (
                int(bool(main & block_numbers[b]))
                and int(not names or any(w in block_words[b] for w in names)),
                len(main & block_numbers[b]),
                len(count & block_numbers[b]),
                sum(w in block_words[b] for w in names),
                int(b == previous),
                -b,  # The first block wins a tie
            )
            for b in range(len(blocks))
        ]
        if not main or max(k[1] for k in keys) == 0:
            chosen.append(None)  # Decided below, from the rows around it
            continue
        previous = max(range(len(blocks)), key=keys.__getitem__)
        chosen.append(previous)
    # The rows without a value: the block of the row before, else the block of the row after
    out: list[int] = []
    last: int | None = None
    for i, b in enumerate(chosen):
        if b is None:
            b = last if last is not None else next((c for c in chosen[i + 1 :] if c is not None), 0)
        out.append(b)
        last = b
    return out


# The columns that prune_cells does not change. The model can write them without a copy in the text:
# the citation of Google Scholar, the name and the trait of the row (its key), and controlled values
# that follow from the text (taxonRank from the name, SD/SE, the unit convention "UNITLESS").
KEEP_COLUMNS = frozenset(
    {
        "references",
        "verbatimScientificName",
        "taxonRank",
        "verbatimTraitName",
        "verbatimTraitUnit",
        "statisticalMethod",
    }
)
_OWN_STUDY = frozenset({"original study", "this study"})
# A controlled value of sex or lifeStage is in the text if one of these is in it (casefolded)
# Whole words: "male" is in "female", and "adult" is in "subadult".
_VOCABULARY_EVIDENCE: Mapping[str, re.Pattern[str]] = {
    "male": re.compile(r"\bmales?\b|♂"),
    "female": re.compile(r"\bfemales?\b|♀"),
    "mixed": re.compile(r"\b(?:both sexes|sexes (?:combined|pooled)|(?:combined|pooled) sexes|mixed)\b"),
    "unknown": re.compile(r"\bunknown\b"),
    "adult": re.compile(r"\badults?\b"),
    "juvenile": re.compile(r"\bjuveniles?\b|\byoung\b"),
    "subadult": re.compile(r"\bsub-?adults?\b"),
}
_TEXT_WORD = re.compile(r"[a-zà-ÿ]{3,}")
_SEX_CELL_CODES = {
    "male": re.compile(r"<t[dh]\b[^>]*>\s*(?:m|♂+)\s*</t[dh]>", re.IGNORECASE),
    "female": re.compile(r"<t[dh]\b[^>]*>\s*(?:f|♀+)\s*</t[dh]>", re.IGNORECASE),
}


def _has_vocab_evidence(value: str, lower: str, raw_text: str) -> bool:
    if not any(c.isalpha() for c in value):
        return False
    key = value.casefold()
    evidence = _VOCABULARY_EVIDENCE.get(key)
    if evidence is None:
        return True
    if evidence.search(lower) is not None:
        return True
    if key == "mixed":
        has_m = (
            _VOCABULARY_EVIDENCE["male"].search(lower) is not None
            or _SEX_CELL_CODES["male"].search(raw_text) is not None
        )
        has_f = (
            _VOCABULARY_EVIDENCE["female"].search(lower) is not None
            or _SEX_CELL_CODES["female"].search(raw_text) is not None
        )
        return has_m and has_f
    if key in _SEX_CELL_CODES:
        return _SEX_CELL_CODES[key].search(raw_text) is not None
    return False


MIN_TEXT_SHARE = 0.5  # A text cell is in the block if this share of its words and numbers is in it


def prune_cells(
    record: Mapping[str, str], block: str, head: str = "", *, _index: BlockIndex | None = None
) -> tuple[dict[str, str], list[str]]:
    """Empty the cells of a row that are not in its block. Return the row and the emptied columns.

    The curator added information from outside the article: methods ("digital calipers"),
    remarks (URLs), the accuracy, ORCIDs, and numbers that the curator calculated (an SD from an
    SE). The model cannot copy them from its input, so they teach it to invent values.

    * A number column keeps its value if all its numbers are in the block (small integers too).
    * sex and lifeStage keep a value if the block mentions it (e.g. "males", "♂", "adults"). A value
      without a letter is a label error (one lifeStage is "55").
    * associatedReferences keeps "Original study" (the article's own data).
    * Another text column keeps its value if MIN_TEXT_SHARE of its words and numbers are in the block.
    * KEEP_COLUMNS do not change, but statisticalMethod (SD or SE: the type of the dispersion) goes
      with the dispersion. If the row has no dispersion (for example, the curator calculated an SD
      that is not in the text), the method goes too: else the model learns to write SD without a value.
    """
    from .coverage import VALUE_COLUMNS

    if _index is not None:
        text = _index.combined
        lower = _index.lower
        words: set[str] | frozenset[str] = _index.text_words
        numbers: set[str] | frozenset[str] = _index.all_numbers
        vocab_cache: dict[str, bool] | None = _index.vocab_cache
    else:
        text = f"{block}\n{head}"
        lower = text.casefold()
        words = set(_TEXT_WORD.findall(lower))
        numbers = numbers_in(text, min_value=0)
        vocab_cache = None
    out = dict(record)
    removed: list[str] = []
    for col, value in record.items():
        if not value or col in KEEP_COLUMNS or col not in MODEL_COLUMNS:
            continue  # The model does not write the other columns, for example author
        if col in VALUE_COLUMNS:
            cell_numbers = numbers_in(value, min_value=0)
            ok = not cell_numbers or all_numbers_in(value, numbers, min_value=0)
            if ok and not cell_numbers:  # A text value, e.g. "AEI, aerial insectivores"
                ok = _text_share(value, words, numbers) >= MIN_TEXT_SHARE
        elif col in ("sex", "lifeStage"):
            if vocab_cache is not None:
                if value not in vocab_cache:
                    vocab_cache[value] = _has_vocab_evidence(value, lower, text)
                ok = vocab_cache[value]
            else:
                ok = _has_vocab_evidence(value, lower, text)
        elif col == "associatedReferences" and value.casefold() in _OWN_STUDY:
            ok = True
        else:
            ok = _text_share(value, words, numbers) >= MIN_TEXT_SHARE
        if not ok:
            out[col] = ""
            removed.append(col)
    if out.get("statisticalMethod") and not out.get("dispersion"):
        out["statisticalMethod"] = ""
        removed.append("statisticalMethod")
    return out, removed


def _text_share(value: str, words: set[str] | frozenset[str], numbers: set[str] | frozenset[str]) -> float:
    found = [w in words for w in _TEXT_WORD.findall(value.casefold())]
    found += [n in numbers for n in numbers_in(value, min_value=0)]
    return sum(found) / len(found) if found else 1.0


@dataclass
class LabelledBlocks:
    """The blocks of an article and the label rows of each block (label_blocks)."""

    blocks: list[str]
    head: str
    rows: list[list[dict[str, str]]]  # The rows of each block, in the sequence of the labels
    records: list[dict[str, str]]  # All the rows that stay, in the sequence of the labels
    not_in_block: int = 0  # Removed: the values or the taxon name are not in the block of the row
    cells_removed: Counter[str] = field(default_factory=Counter)  # Emptied cells (prune_cells)
    pruned_duplicates: int = 0  # Removed: equal to a row of the same block after prune_cells
    no_values_left: int = 0  # Removed: prune_cells emptied all their values


def label_blocks(
    markdown: str,
    records: Sequence[Mapping[str, str]],
    block_chars: int = DEFAULT_BLOCK_CHARS,
    *,
    keep_unsupported_rows: bool = False,
    keep_all_cells: bool = False,
) -> LabelledBlocks:
    """Split the text into blocks, and give each block its label rows (build_dataset step 5).

    A row that its block does not support (no value, or a value without the name of the taxon)
    teaches the model to write a row that is not in its input: it is removed. Then prune_cells
    empties the cells that are not in the block, and the rows that became equal are removed.
    keep_unsupported_rows keeps all rows and cells; keep_all_cells keeps all cells.
    """
    blocks = split_blocks(markdown, block_chars)
    head = article_head(markdown) if len(blocks) > 1 else ""
    kept = [dict(r) for r in records]
    block_of_row = assign_rows(blocks, kept, head)
    out = LabelledBlocks(blocks, head, [], kept)
    if not keep_unsupported_rows:
        block_indices = [index_block(b, head) for b in blocks]
        keep = [
            in_block(r, blocks[b], head, _index=block_indices[b])
            for r, b in zip(kept, block_of_row, strict=True)
        ]
        out.not_in_block = keep.count(False)
        kept = [r for r, k in zip(kept, keep, strict=True) if k]
        block_of_row = [b for b, k in zip(block_of_row, keep, strict=True) if k]
        if not keep_all_cells:
            seen: set[tuple[int, tuple[str, ...]]] = set()
            pruned_records, pruned_blocks = [], []
            for original, b in zip(kept, block_of_row, strict=True):
                rec, removed = prune_cells(original, blocks[b], head, _index=block_indices[b])
                out.cells_removed.update(removed)
                if any(original.get(c) for c in SUPPORT_COLUMNS) and not any(
                    rec.get(c) for c in SUPPORT_COLUMNS
                ):
                    # A row with a taxon and a trait but no value teaches the model to write such rows
                    out.no_values_left += 1
                    continue
                key = (b, tuple(rec.get(c, "") for c in MODEL_COLUMNS))
                if key in seen:
                    out.pruned_duplicates += 1
                    continue
                seen.add(key)
                pruned_records.append(rec)
                pruned_blocks.append(b)
            kept, block_of_row = pruned_records, pruned_blocks
    out.records = kept
    out.rows = [[r for r, b in zip(kept, block_of_row, strict=True) if b == i] for i in range(len(blocks))]
    return out
