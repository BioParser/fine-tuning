"""The abbreviations of an article and the sentences that define them (stdlib only).

The mapping task gives the model the sentences that define the abbreviations of a table
(maptask.table_definitions). Then the model knows the traits of labels such as "FA" or "GLS".
"""

from __future__ import annotations

import re

ABBR = r"[A-Za-z][A-Za-z0-9]{0,11}"
_ABBR = ABBR
_PAREN_DEFINITION = re.compile(rf"\(\s*({_ABBR})\s*\)")  # "condylobasal length (CBL)"
# "CBL - condylobasal length", "CBL: ...", "CBL = ...": at the start of a sentence, a line or a list item
_LIST_DEFINITION = re.compile(rf"(?:^|[;\n]|\.\s)\s*({_ABBR})\s*(?:=|:|–|—| - |-)\s*[A-Za-z]", re.MULTILINE)
_GLOSSARY_SENTENCE_END = re.compile(r"(?<=[.;])\s+(?=[A-Z(])|\n+")
_MAX_DEFINITION_CHARS = 1_200  # A longer "sentence" is a table or a parse error


def is_abbreviation(token: str) -> bool:
    """True for "CBL", "FA", "E", "M3M3", "Cm3" and "FmaxE": all capitals, a digit, or a capital after
    the first letter. "Table" and "Mean" are not abbreviations."""
    return bool(re.fullmatch(_ABBR, token)) and (
        token.isupper() or any(c.isdigit() for c in token) or any(c.isupper() for c in token[1:])
    )


def definitions(text: str) -> dict[str, list[str]]:
    """Each abbreviation that the text defines, with the sentences (or list items) that define it.

    A table row (a line that starts with "|" or "<") is not a definition.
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
