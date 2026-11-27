"""Simulated training examples: rule-based changes of real train blocks. Stdlib only.

bioparser-build-dataset --augment-factor F adds simulated examples to the train split, until it has
F times the real examples. Each simulated example is a real block of a train article, changed with
one method, and its label rows are changed in the same way. No text comes from a language model.

* cut      - the article split into blocks of CUT_CHARS characters, a second block size. The text
             is real, with other block boundaries. The rows come from blocks.label_blocks.
* value    - the decimal values of the rows multiplied by one factor for the block (VALUE_FACTOR),
             with the same number of decimals, in the block, the head and the rows. Integers do not
             change (sample sizes, years, page numbers). The model must copy the numbers.
* taxon    - each genus and species of the rows replaced with a real genus and species of another
             train article, in the block, the head and the rows ("Genus epithet", "G. epithet",
             "Genus"). The model must read the names.
* negative - the tables with the values of the rows removed from the block. The target is the rows
             that stay in the block, or "no records". The model must not write rows that are not
             in its input.

A simulated example keeps the article of its source, so it is in the same split and fold. It must
pass the checks of a real example (finish): prune_cells, each row in its block (blocks.in_block),
and each number of the target in the input. An example that fails is dropped, and the build report
counts the reason. At most NEGATIVE_SHARE of the simulated examples have no rows.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from .blocks import LabelledBlocks, has_table, in_block, label_blocks, prune_cells
from .coverage import SUPPORT_COLUMNS, VALUE_COLUMNS, numbers_in
from .schema import MODEL_COLUMNS

METHODS = ("cut", "value", "taxon", "negative")
CUT_CHARS = 24_000
VALUE_FACTOR = (0.85, 1.15)  # The range of the factor of the value method
MIN_VALUE_CHANGE = 0.03  # The factor is at least this far from 1, so that most values change
NEGATIVE_SHARE = 0.3
MIN_GENUS_MENTIONS = 3  # A genus of the species pool is this many times in the text of its article
TAXON_CHOICES = 5  # The new genus is one of the genera with the most trait words of the block
MIN_NEGATIVE_CHARS = 300  # A block that is shorter without its tables is not used

Row = Mapping[str, str]

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")  # The number tokens of coverage.numbers_in
_DECIMAL = re.compile(r"(\d+)([.,])(\d+)")
_BINOMIAL = re.compile(r"([A-Z][a-z]{2,}) ([a-z]{3,})")
_GENUS = re.compile(r"[A-Z][a-z]{2,}")
_HTML_TABLE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)
_PIPE_TABLE = re.compile(r"(?:^[ \t]*\|.*(?:\n|$))+", re.MULTILINE)


@dataclass(frozen=True)
class Block:
    """The input and the target of one example: a block of an article and its label rows."""

    article_id: str
    part: int
    parts: int
    text: str
    head: str
    rows: tuple[Row, ...]


@dataclass(frozen=True)
class Article:
    """A train article, as simulate needs it."""

    id: str
    markdown: str
    records: tuple[Row, ...]  # The label rows before blocks.label_blocks (for the cut method)
    labelled: LabelledBlocks  # The real blocks and their rows


@dataclass(frozen=True)
class Variant:
    id: str
    source_id: str  # The real example that the variant comes from (the article, for cut)
    method: str
    block: Block


def real_blocks(article: Article) -> list[tuple[str, Block]]:
    """The examples that build_dataset made of the article, as (id, block)."""
    lab = article.labelled
    out = []
    for part, (text, rows) in enumerate(zip(lab.blocks, lab.rows, strict=True), start=1):
        if not rows and has_table(text):
            continue  # build_dataset does not use these blocks
        block_id = article.id if len(lab.blocks) == 1 else f"{article.id}#{part}"
        out.append((block_id, Block(article.id, part, len(lab.blocks), text, lab.head, tuple(rows))))
    return out


def finish(block: Block, rows: Iterable[Row], *, strict: bool = True) -> Block | str:
    """Apply the checks of a real example. Return the block with the rows, or why it is dropped.

    strict: the rows come from a change of rows that passed the checks, so prune_cells must not
    remove a cell. A removed cell shows that the text and the rows did not change in the same way.
    """
    out: list[Row] = []
    seen: set[tuple[str, ...]] = set()
    for original in rows:
        rec, removed = prune_cells(original, block.text, block.head)
        if removed and strict:
            return "a cell of the target is not in the input"
        if any(original.get(c) for c in SUPPORT_COLUMNS) and not any(rec.get(c) for c in SUPPORT_COLUMNS):
            continue  # No value stays, as in blocks.label_blocks
        key = tuple(rec.get(c, "") for c in MODEL_COLUMNS)
        if key in seen:
            continue
        seen.add(key)
        if not in_block(rec, block.text, block.head):
            return "a row is not in the block"
        out.append(rec)
    allowed = numbers_in(f"{block.text}\n{block.head}", min_value=0)
    for row in out:
        for col in VALUE_COLUMNS:
            if not numbers_in(row.get(col, ""), min_value=0) <= allowed:
                return "a number of the target is not in the input"
    if not out and has_table(block.text):
        return "a table without rows"  # As build_dataset: perhaps a table that the curator did not label
    return replace(block, rows=tuple(out))


def _decimal(token: str) -> tuple[Decimal, int] | None:
    """'12.40' -> (12.40, 2), also with a decimal comma ('12,4'). None for an integer, for more than
    one separator, and for '1,234' (perhaps a thousands separator)."""
    m = _DECIMAL.fullmatch(token)
    if m is None or (m.group(2) == "," and len(m.group(3)) == 3):
        return None
    return Decimal(f"{m.group(1)}.{m.group(3)}"), len(m.group(3))


def _single_number(cell: str) -> Decimal | None:
    tokens = _NUMBER.findall(cell)
    if len(tokens) != 1:
        return None
    parsed = _decimal(tokens[0])
    return parsed[0] if parsed else (Decimal(tokens[0]) if tokens[0].isdigit() else None)


def _in_order(rec: Row) -> bool:
    """min <= value <= max for the cells that are one number."""
    values = [
        _single_number(rec.get(c, ""))
        for c in ("measurementValue_min", "verbatimTraitValue", "measurementValue_max")
    ]
    numbers = [v for v in values if v is not None]
    return numbers == sorted(numbers)


def value_variant(block: Block, rng: random.Random) -> Block | str:
    """Multiply the decimal values of the rows by one factor, in the text, the head and the rows."""
    low, high = VALUE_FACTOR
    factor = Decimal(1)
    while abs(factor - 1) < Decimal(str(MIN_VALUE_CHANGE)):
        factor = Decimal(str(round(rng.uniform(low, high), 4)))
    places: dict[Decimal, int] = {}  # Each decimal value of the rows, and its most decimals there
    for rec in block.rows:
        for col in SUPPORT_COLUMNS:
            for token in _NUMBER.findall(rec.get(col, "")):
                if parsed := _decimal(token):
                    places[parsed[0]] = max(places.get(parsed[0], 0), parsed[1])
    if not places:
        return "no decimal value in the rows"
    new = {v: (v * factor).quantize(Decimal(1).scaleb(-p), rounding=ROUND_HALF_UP) for v, p in places.items()}
    # A value that the text writes with a point: its comma forms have another meaning, for
    # example the affiliations "<sup>2,3</sup>" of the authors
    with_point = {
        parsed[0]
        for token in _NUMBER.findall(f"{block.text}\n{block.head}")
        if "." in token and (parsed := _decimal(token)) and parsed[0] in new
    }

    def one(m: re.Match[str]) -> str:
        token = m.group(0)
        parsed = _decimal(token)
        if parsed is None or parsed[0] not in new or ("," in token and parsed[0] in with_point):
            return token
        value, token_places = parsed
        out = f"{new[value]:.{max(token_places, places[value])}f}"
        return out.replace(".", ",") if "," in token else out

    rows = [
        {c: (_NUMBER.sub(one, v) if c in SUPPORT_COLUMNS else v) for c, v in rec.items()}
        for rec in block.rows
    ]
    if any(_in_order(old) and not _in_order(rec) for old, rec in zip(block.rows, rows, strict=True)):
        return "min, value and max out of order"
    text, head = _NUMBER.sub(one, block.text), _NUMBER.sub(one, block.head)
    if text == block.text:
        return "no value of the rows is in the block"
    return finish(replace(block, text=text, head=head), rows)


@dataclass(frozen=True)
class Genus:
    """A genus of the species pool: its epithets, and the trait words of its articles."""

    epithets: tuple[str, ...]
    trait_words: frozenset[str]


_TRAIT_STOPWORDS = frozenset({"length", "width", "breadth", "height", "depth", "total", "greatest", "least"})


def _trait_words(rows: Iterable[Row]) -> frozenset[str]:
    """The words of the trait names, for example {"forearm"} for the bats."""
    words = {w for rec in rows for w in re.findall(r"[a-z]{4,}", rec.get("verbatimTraitName", "").casefold())}
    return frozenset(words - _TRAIT_STOPWORDS)


def species_pool(articles: Iterable[Article]) -> dict[str, Genus]:
    """Genus -> its epithets and the trait words of its articles.

    The names come from the label rows of rank species with a name "Genus epithet". The genus must
    be MIN_GENUS_MENTIONS times in the text of the article, and the epithet in it: not a typo. The
    labels have no family or order. Thus taxon_variant uses the trait words to find a similar
    animal: the bats have "forearm", for example.
    """
    epithets: dict[str, set[str]] = defaultdict(set)
    words: dict[str, set[str]] = defaultdict(set)
    for article in articles:
        article_words = _trait_words(article.records)
        # A typo of the label is not in the text, and a typo of the text is rare in it
        text_words = Counter(re.findall(r"[A-Za-z]+", article.markdown))
        for rec in article.records:
            m = _BINOMIAL.fullmatch(rec.get("verbatimScientificName", "").strip())
            if (
                m
                and rec.get("taxonRank", "").casefold() == "species"
                and text_words[m.group(1)] >= MIN_GENUS_MENTIONS
                and text_words[m.group(2)] > 0
            ):
                epithets[m.group(1)].add(m.group(2))
                words[m.group(1)] |= article_words
    return {g: Genus(tuple(sorted(e)), frozenset(words[g])) for g, e in sorted(epithets.items())}


def _same_case(new: str, old: str) -> str:
    return new.upper() if old.isupper() and any(c.isalpha() for c in old) else new


def taxon_variant(
    block: Block,
    pool: Mapping[str, Genus],
    article_genera: set[str],
    rng: random.Random,
) -> Block | str:
    """Replace the genera and species of the rows with real names of other train articles.

    The new genus is not in the article (article_genera) and not in the text. It is one of the
    TAXON_CHOICES genera whose articles have the most trait words of the block. Each "Genus epithet"
    of the rows gets a species of the new genus. In the text, "Genus epithet", "G. epithet" and
    "Genus" change (in title case and in capital letters). The citation of the rows (references) changes in the
    same way: the title often names the genus, and the target must not name a genus that is not in
    the input. The example is dropped if an old genus or epithet stays in the text or the citation.
    """
    species: dict[str, set[str]] = defaultdict(set)  # Old genus -> old epithets
    for rec in block.rows:
        name = rec.get("verbatimScientificName", "").strip()
        if m := _BINOMIAL.fullmatch(name):
            species[m.group(1)].add(m.group(2))
        elif _GENUS.fullmatch(name):
            species.setdefault(name, set())
        else:
            return "a name that is not 'Genus' or 'Genus epithet'"
    citations = "\n".join(sorted({rec.get("references", "") for rec in block.rows}))
    words = set(re.findall(r"[a-z]+", f"{block.text}\n{block.head}\n{citations}".casefold()))
    block_words = _trait_words(block.rows)
    genus_of: dict[str, str] = {}
    epithet_of: dict[tuple[str, str], str] = {}
    for genus in sorted(species):
        epithets = sorted(species[genus])
        choices = [
            g
            for g in pool
            if g not in article_genera
            and g.casefold() not in words
            and g not in genus_of.values()
            and len(pool[g].epithets) >= len(epithets)
        ]
        if not choices:
            return "no other genus with enough species"

        def overlap(g: str) -> float:
            union = block_words | pool[g].trait_words
            return len(block_words & pool[g].trait_words) / len(union) if union else 0.0

        best = sorted(choices, key=lambda g: (-overlap(g), g))[:TAXON_CHOICES]
        genus_of[genus] = rng.choice(best)
        for old, new in zip(
            epithets, rng.sample(list(pool[genus_of[genus]].epithets), len(epithets)), strict=True
        ):
            epithet_of[(genus, old)] = new
    if any(n > 1 for n in Counter((g[0], e) for g, e in epithet_of).values()):
        return "two species of the rows have the same short form ('G. epithet')"

    forms: dict[str, str] = {}  # The text form without spaces, casefolded -> the new form
    patterns: list[str] = []
    for (genus, old), new in epithet_of.items():
        forms[f"{genus}{old}".casefold()] = f"{genus_of[genus]} {new}"
        forms[f"{genus[0]}.{old}".casefold()] = f"{genus_of[genus][0]}. {new}"
        for g, e in ((genus, old), (genus.upper(), old.upper())):
            patterns += [rf"{g}\s+{e}", rf"{g[0]}\.\s*{e}"]
    for genus, new in genus_of.items():
        forms[genus.casefold()] = new
        patterns += [genus, genus.upper()]
    # The long forms first: "Myotis ater" is one match, not "Myotis" and then "ater". Not in lower
    # case: "molossus" is the epithet of Molossus molossus, not the genus.
    pattern = re.compile(
        r"(?<![A-Za-z])(?:" + "|".join(sorted(patterns, key=len, reverse=True)) + r")(?![A-Za-z])"
    )

    def one(m: re.Match[str]) -> str:
        return _same_case(forms[re.sub(r"\s+", "", m.group(0)).casefold()], m.group(0))

    text, head, new_citations = (pattern.sub(one, s) for s in (block.text, block.head, citations))
    new_words = set(re.findall(r"[a-z]+", f"{text}\n{head}\n{new_citations}".casefold()))
    new_epithets = set(epithet_of.values())
    old_words = {g.casefold() for g in species} | {e for _, e in epithet_of if e not in new_epithets}
    if old_words & new_words:
        return "an old genus or epithet stays in the text or the citation"
    rows = []
    for rec in block.rows:
        name = rec.get("verbatimScientificName", "").strip()
        if m := _BINOMIAL.fullmatch(name):
            name = f"{genus_of[m.group(1)]} {epithet_of[(m.group(1), m.group(2))]}"
        else:
            name = genus_of[name]
        rows.append(
            {**rec, "verbatimScientificName": name, "references": pattern.sub(one, rec.get("references", ""))}
        )
    return finish(replace(block, text=text, head=head), rows)


def _table_spans(text: str) -> list[tuple[int, int]]:
    spans = [m.span() for m in _HTML_TABLE.finditer(text)]
    spans += [m.span() for m in _PIPE_TABLE.finditer(text) if not any(a <= m.start() < b for a, b in spans)]
    return sorted(spans)


_SENTENCE_END = re.compile(r"(?<=[.;!?])\s+(?=[A-Z(\[])|\n+")
_VALUE_TEXT = re.compile(r"\d+(?:[.,]\d+)?")


def _stated_in_a_sentence(record: Mapping[str, str], text: str) -> bool:
    """True if one sentence (or line) of the text has all the values of the row as the row writes them
    ("17.0", not "17") and a word of the name of its taxon: the text states the row again."""
    values = {v for c in SUPPORT_COLUMNS for v in _VALUE_TEXT.findall(record.get(c, ""))}
    names = {w.casefold() for w in re.findall(r"[A-Za-z]{3,}", record.get("verbatimScientificName", ""))}
    if not values or not names:
        return False
    for sentence in _SENTENCE_END.split(text):
        found = set(_VALUE_TEXT.findall(sentence))
        words = {w.casefold() for w in re.findall(r"[A-Za-z]{3,}", sentence)}
        if values <= found and names & words:
            return True
    return False


def negative_variant(block: Block) -> Block | str:
    """Remove the tables with the values of the rows. The target is the rows that stay in the block."""
    values: set[str] = set()
    for rec in block.rows:
        for col in SUPPORT_COLUMNS:
            values |= numbers_in(rec.get(col, ""))
    spans = [(a, b) for a, b in _table_spans(block.text) if numbers_in(block.text[a:b]) & values]
    if not spans:
        return "no table with the values of the rows"
    pieces, last = [], 0
    for a, b in spans:
        pieces.append(block.text[last:a])
        last = b
    pieces.append(block.text[last:])
    text = re.sub(r"\n{3,}", "\n\n", "".join(pieces)).strip()
    if len(text) < MIN_NEGATIVE_CHARS:
        return "the block is too short without the tables"
    # A row with a value in a removed table came from that table: it goes, also if the text has
    # its numbers ("17.0" is also in "part 2/4, 17 May"), unless one sentence of the text that stays
    # states the row again (_stated_in_a_sentence: a footnote "A. cultrata: FA 41.2 (40.1-42.5)").
    # Another row stays only if all its values are in the text that stays.
    removed: set[str] = set()
    for a, b in spans:
        removed |= numbers_in(block.text[a:b])
    allowed = numbers_in(f"{text}\n{block.head}", min_value=0)
    rows = []
    for rec in block.rows:
        cells = [rec.get(c, "") for c in SUPPORT_COLUMNS]
        if any(numbers_in(cell) & removed for cell in cells):
            if _stated_in_a_sentence(rec, text):
                rows.append(rec)
            continue
        if all(numbers_in(cell, min_value=0) <= allowed for cell in cells) and in_block(
            rec, text, block.head
        ):
            rows.append(rec)
    return finish(replace(block, text=text), rows, strict=False)


def cut_blocks(article: Article, cut_chars: int = CUT_CHARS) -> list[tuple[str, Block]]:
    """The blocks of the article with the block size cut_chars that are not real blocks, as (id, block)."""
    lab = label_blocks(article.markdown, article.records, cut_chars)
    real = set(article.labelled.blocks)
    out = []
    for part, (text, rows) in enumerate(zip(lab.blocks, lab.rows, strict=True), start=1):
        if text in real or (not rows and has_table(text)):
            continue
        out.append(
            (
                f"{article.id}~cut#{part}",
                Block(article.id, part, len(lab.blocks), text, lab.head, tuple(rows)),
            )
        )
    return out


def _select(candidates: Mapping[str, list[Variant]], n: int, salt: str) -> list[Variant]:
    """n variants: one of each method in turn, at most NEGATIVE_SHARE of n without rows."""
    queues = {m: random.Random(f"{salt}:select:{m}").sample(c, len(c)) for m, c in candidates.items()}
    max_negative = int(NEGATIVE_SHARE * n)
    chosen: list[Variant] = []
    negatives = 0
    while len(chosen) < n and any(queues.values()):
        for queue in queues.values():
            while queue and len(chosen) < n:
                variant = queue.pop()
                if not variant.block.rows:
                    if negatives >= max_negative:
                        continue
                    negatives += 1
                chosen.append(variant)
                break
    return chosen


def simulate(
    articles: Sequence[Article],
    *,
    real_examples: int,
    factor: float,
    methods: Sequence[str] = METHODS,
    salt: str = "",
    cut_chars: int = CUT_CHARS,
) -> tuple[list[Variant], dict[str, Any]]:
    """The simulated examples for the train articles: (factor - 1) * real_examples of them, or all
    the variants that pass the checks if there are fewer. The same salt gives the same result."""
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown augment methods {sorted(unknown)}; use some of {METHODS}")
    candidates: dict[str, list[Variant]] = {m: [] for m in METHODS if m in methods}
    dropped: dict[str, Counter[str]] = {m: Counter() for m in candidates}
    pool = species_pool(articles) if "taxon" in candidates else {}

    def add(method: str, variant_id: str, source_id: str, result: Block | str) -> None:
        if isinstance(result, str):
            dropped[method][result] += 1
        else:
            candidates[method].append(Variant(variant_id, source_id, method, result))

    for article in articles:
        if "cut" in candidates:
            for variant_id, block in cut_blocks(article, cut_chars):
                add("cut", variant_id, article.id, finish(block, block.rows))
        genera = {r.get("verbatimScientificName", "").split(" ")[0] for r in article.records}
        for block_id, block in real_blocks(article):
            if not block.rows:
                continue  # A block of text without rows: nothing to change
            for method in ("value", "taxon", "negative"):
                if method not in candidates:
                    continue
                rng = random.Random(f"{salt}:{method}:{block_id}")
                if method == "value":
                    result = value_variant(block, rng)
                elif method == "taxon":
                    result = taxon_variant(block, pool, genera, rng)
                else:
                    result = negative_variant(block)
                add(method, f"{block_id}~{method}", block_id, result)
    target = max(0, round((factor - 1) * real_examples))
    chosen = _select(candidates, target, salt)
    report = {
        "factor": factor,
        "methods": list(candidates),
        "real_examples": real_examples,
        "target": target,
        "simulated": len(chosen),
        "without_rows": sum(not v.block.rows for v in chosen),
        "by_method": dict(Counter(v.method for v in chosen)),
        "candidates": {m: len(c) for m, c in candidates.items()},
        "dropped": {m: dict(c.most_common()) for m, c in dropped.items() if c},
    }
    return chosen, report
