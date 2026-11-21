"""Deterministic cleaning of PDF-parser output (MinerU markdown).

Used by schema.build_messages(), i.e. identically at training and inference time.
Only lossless-for-the-task changes are made: HTML tables, <sup>/<sub> and LaTeX are
kept because trait values live in them. The reference list and the administrative back
matter (acknowledgements, funding, ...) are removed: they are about a fifth of the tokens
of an article, and on the delivered data they contain 1 of 10,020 labelled numbers.
"""

from __future__ import annotations

import re
import unicodedata

# C0/C1 control characters except TAB (\x09) and LF (\x0a); CR is normalised below.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
# Zero-width characters that only waste tokens or break word matching.
_ZERO_WIDTH = re.compile(r"[​-‍⁠﻿]")
# ![alt](images/page_0_image_9.jpg): the image itself is not available to a text model.
# The alt text cannot contain "[", and the path cannot contain "(". For this reason, each search
# stops at the next "[" or "(", and the time is linear also for hostile input.
_IMAGE = re.compile(r"!\[([^\[\]]*)\]\([^()]*\)")
_BLANK_RUNS = re.compile(r"\n{3,}")
# MinerU writes the numbers in a formula with spaces between the digits, for example
# "$3 7 . 4 2 \pm 0 . 8 3$". LaTeX ignores spaces in math mode, so "$37.42 \pm 0.83$" is the same
# formula: the number is easy to copy, it uses fewer tokens, and the coverage check finds it.
_MATH = re.compile(r"\$([^$\n]+)\$")
_MATH_DIGIT_SPACE = re.compile(r"(?<=\d) (?=[\d.])|(?<=\.) (?=\d)")

# MinerU writes the section titles as Markdown headings ("# " or "## ").
_HEADING = re.compile(r"#{1,6}[ \t]+(.+)")
# "7. ", "7.1 " or "VII. " before the title. A roman numeral needs its period: the "Li" of
# "Literature Cited" and the "C" of "Conflict of interest" are not numbers.
_NUMBERING = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.)\s+")
# The sections without trait data. "Appendix" and "Supplementary ..." are not in the list:
# they often contain the measurement tables.
_BACK_MATTER = re.compile(
    r"(?:references?(?: cited)?|literature(?: cited)?|cited literature|works cited|bibliography"
    r"|refer[eê]ncias?(?: bibliogr[aá]ficas)?|literatura citada|bibliograf[ií]a"
    r"|acknowledge?ments?|agradecimientos|agradecimentos"
    r"|funding(?: information)?|conflicts? of interests?|competing interests?"
    r"|declarations? of (?:competing )?interests?|authors?[’']? contributions?|participation of authors"
    r"|credit authorship contribution statement|ethics(?: statement)?|ethical approval"
    r"|data availability(?: statement)?|data accessibility|data resources|orcid|copyright|published by)"
    # "References (Supplementary Table S1)": the list of the sources of a table. The table cites them
    # with the names and the years, and these stay in the table.
    r"(?: ?\([^()]*\))?"
)
# One entry of a reference list: "Smith, J. A. 2020.", "Ammerman L. K., D. N. Lee ... 2019",
# "[3] Bobek, B., ... (1990)" or "12. Fryxell, J. M., ... (1988)". The surname, then the initials.
_REFERENCE_ENTRY = re.compile(
    r"(?:\[\d{1,4}\]|\d{1,4}\.)?\s*(?:\*\*)?[A-ZÀ-Þ][\w'’\-]+(?: [A-ZÀ-Þ][\w'’\-]+)?,?"
    r"\s+(?:[A-ZÀ-Þ]\.\s?-?){1,4}[,; ].*?\b(?:1[6-9]\d\d|20\d\d)[a-z]?\b"
)
# MinerU does not always write the heading of the reference list, for example when the list follows
# the supplementary figures. A run of this number of entries is a reference list without a heading.
MIN_REFERENCE_RUN = 5
_MAX_ENTRY_CHARS = 1_000
# MinerU does not always write a heading for an appendix after the references, for example
# "APPENDIX 1. List of ..." and then the tables. The removal stops at such a line.
_KEEP_FROM = re.compile(r"<table|(?:appendix|table|supplementary)\b", re.IGNORECASE)


def section_key(title: str) -> str:
    """Return the normalized form of a section title: no numbering, lower case, single spaces."""
    name = _NUMBERING.sub("", title.strip(" *_"), count=1)
    return " ".join(name.casefold().rstrip(" .:*_").split())


def is_back_matter(title: str) -> bool:
    """Return True for the title of a section without trait data (references, funding and others)."""
    return _BACK_MATTER.fullmatch(section_key(title)) is not None


def ends_back_matter(text: str) -> bool:
    """Return True if a line or a block after a back-matter title starts the article text again.

    Examples: a table, or "APPENDIX 1. List of ..." after the references.
    """
    return _KEEP_FROM.match(text) is not None


def _section_name(line: str) -> str | None:
    """Return the normalized title of a heading line, or None for a line that is not a heading."""
    m = _HEADING.fullmatch(line)
    if m is None:
        return None
    return section_key(m.group(1))


def remove_back_matter(text: str) -> str:
    """Remove the reference list and the administrative sections, from the heading to the next heading."""
    kept: list[str] = []
    removing = False
    for line in text.split("\n"):
        name = _section_name(line)
        if name is not None:
            removing = _BACK_MATTER.fullmatch(name) is not None
        elif removing and ends_back_matter(line):
            removing = False
        if not removing:
            kept.append(line)
    return "\n".join(kept)


def _is_reference_entry(paragraph: str) -> bool:
    p = paragraph.strip()
    return len(p) <= _MAX_ENTRY_CHARS and "<table" not in p and _REFERENCE_ENTRY.match(p) is not None


def remove_reference_runs(text: str, min_run: int = MIN_REFERENCE_RUN) -> str:
    """Remove each run of min_run or more paragraphs that are all entries of a reference list.

    This finds the reference lists without a heading. A paragraph of a table or of the text is not
    an entry: an entry starts with a surname and initials ("Smith, J. A.") and contains a year.
    """
    paragraphs = text.split("\n\n")
    is_entry = [_is_reference_entry(p) for p in paragraphs]
    kept: list[str] = []
    i = 0
    while i < len(paragraphs):
        j = i
        while j < len(paragraphs) and is_entry[j]:
            j += 1
        if j - i >= min_run:
            i = j  # A reference list: remove it
            continue
        kept += paragraphs[i : max(j, i + 1)]
        i = max(j, i + 1)
    return "\n\n".join(kept)


def join_math_digits(text: str) -> str:
    """Remove the spaces between the digits of the numbers in inline formulas ($...$)."""
    return _MATH.sub(lambda m: "$" + _MATH_DIGIT_SPACE.sub("", m.group(1)) + "$", text)


def clean_markdown(text: str, *, drop_images: bool = True, drop_back_matter: bool = True) -> str:
    """Normalise Unicode/newlines, drop image links (keep alt text) and the back matter, squeeze blank lines."""
    t = unicodedata.normalize("NFC", text)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = _ZERO_WIDTH.sub("", _CONTROL.sub("", t))
    if drop_images:
        t = _IMAGE.sub(lambda m: m.group(1).strip(), t)
    # Remove the spaces and TABs at the end of each line. Do not use a regex such as [ \t]+\n:
    # its time is quadratic on a long run of spaces without a line break.
    t = "\n".join(line.rstrip(" \t") for line in t.split("\n"))
    t = join_math_digits(t)
    if drop_back_matter:
        t = remove_back_matter(t)
    t = _BLANK_RUNS.sub("\n\n", t)
    if drop_back_matter:
        t = remove_reference_runs(t)  # After _BLANK_RUNS: the paragraphs are separated by one blank line
    return t.strip()
