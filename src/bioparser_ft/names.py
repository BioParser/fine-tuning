"""Production taxon-name, trait-definition, and article-text derivation utilities (stdlib only).

Extracted from ``maptask.py`` so production inference, ensembling, augmentation, and ETS target
purification do not depend on the table-mapping subsystem.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from .abbreviations import is_abbreviation
from .document import Document
from .postprocess import infer_taxon_rank
from .schema import NEW_SPECIES_SUFFIX

# Words of open nomenclature: they stay in a name, and the search for the full name skips them
_QUALIFIERS = frozenset({"cf.", "aff.", "sp.", "spp.", "ssp.", "nov.", "nr."})
_ABBREVIATED_WORD = re.compile(r"[A-Z][a-z]?\.|[a-z]\.")  # "M." "Ch." (a genus), "p." (a species)
NEW_NAME = NEW_SPECIES_SUFFIX  # "sp. nov." after a new name
_DOMINANCE_RATIO = 3  # Dominant candidate ratio in article text when disambiguating synonyms


def _pick_candidate(counts: Counter[str], hint_word: str = "") -> str:
    if not counts:
        return ""
    if len(counts) == 1:
        return next(iter(counts))
    if hint_word and hint_word in counts:
        return hint_word
    (first, n1), (_, n2) = counts.most_common(2)
    if n1 >= _DOMINANCE_RATIO * n2:
        return first
    return ""


def accepted_name(verbatim: str, text: str, *, hint: str = "") -> str:
    """scientificName for a verbatim name: each abbreviated word in full ("M. ater" -> "Myotis ater").
    The full words come from the text of the article. When multiple full words match (e.g., an
    historical synonym mentioned once in synonymy), ``hint`` (e.g. the model's pre-replacement full
    name) or a >=3x frequency dominance in ``text`` disambiguates; true ties still return "". A new
    name loses "sp. nov.", while other open-nomenclature qualifiers ("cf.") stay."""
    words = verbatim.split()
    hint_words = NEW_NAME.sub("", " ".join(hint.split())).split() if hint else []
    out = list(words)
    for i, word in enumerate(words):
        if not _ABBREVIATED_WORD.fullmatch(word):
            continue
        stem = re.escape(word[:-1])
        after = next((w for w in words[i + 1 :] if w.casefold() not in _QUALIFIERS), "")
        skip = r"(?:(?:cf|aff)\.\s+)?"
        found: Counter[str] = Counter()
        if after and not _ABBREVIATED_WORD.fullmatch(after):
            found = Counter(
                m.group(1) for m in re.finditer(rf"\b({stem}[a-z]+)\s+{skip}{re.escape(after)}\b", text)
            )
        if not found and after:  # The next word is abbreviated too ("Ch. p. hilgerti"), or not in the text
            found = Counter(
                m.group(1)
                for m in re.finditer(
                    rf"\b({stem}[a-z]+)\s+{skip}{re.escape(after.rstrip('.'))}[a-z]*\b", text
                )
            )
        if not found and i > 0:  # A species after its genus: "Chlorocebus p." -> "Chlorocebus pygerythrus"
            found = Counter(
                m.group(1) for m in re.finditer(rf"\b{re.escape(out[i - 1])}\s+({stem}[a-z]+)\b", text)
            )
        hint_word = (
            hint_words[i] if i < len(hint_words) and not _ABBREVIATED_WORD.fullmatch(hint_words[i]) else ""
        )
        chosen = _pick_candidate(found, hint_word)
        if not chosen:
            return ""
        out[i] = chosen
    return NEW_NAME.sub("", " ".join(out))


# Words before a name that are not part of it: "we measured the forearm length (FA)", "by subtracting
# the tail length (TL)". Words of a name can be prepositions too: "distance from P4 to M3".
_VERB_WORDS = frozenset(
    {"we", "measured", "measure", "measuring", "measurements", "were", "was", "are", "is", "as"}
    | {"include", "included", "includes", "including", "following", "taken", "recorded", "estimated"}
    | {"estimate", "subtracting", "subtracted", "calculated", "calculating", "obtained", "using", "used"}
    | {"defined", "named", "called"}
)
_LEAD_WORDS = frozenset({"the", "a", "an", "and", "or", "of", "from", "by", "with", "also", "to", "in"})
_MEASUREMENT_WORD = re.compile(
    r"(?i)length|breadth|width|height|depth|mass|weight|diameter|distance|span|frequency|duration"
)


def _trim_name(phrase: str) -> str:
    words = phrase.split()
    cut = max((i + 1 for i, w in enumerate(words) if w.casefold() in _VERB_WORDS), default=0)
    words = words[cut:]
    while words and words[0].casefold() in _LEAD_WORDS:
        words = words[1:]
    return " ".join(words)


def _label_pattern(label: str) -> str:
    """The regex of a label in the text: all dashes match, and "³" matches "3" and "^3"."""
    out = []
    for ch in label:
        if ch in "-–—−":
            out.append("[-–—−]")
        elif ch in "⁰¹²³⁴⁵⁶⁷⁸⁹":
            digit = "⁰¹²³⁴⁵⁶⁷⁸⁹".index(ch)
            out.append(rf"(?:\^?{digit}|{ch})")
        elif ch in "₀₁₂₃₄₅₆₇₈₉":
            digit = "₀₁₂₃₄₅₆₇₈₉".index(ch)
            out.append(rf"(?:_?{digit}|{ch})")
        else:
            out.append(re.escape(ch))
    return "".join(out)


_PAREN_NAME_BEFORE = re.compile(r"([A-Za-z][A-Za-z\- ]{2,80}?)\s*$")
_LIST_DELIM_BEFORE = re.compile(r"(?:^|[;\n.(]\s*|,\s+)$")


def _word_boundary_before(text: str, pos: int) -> bool:
    return pos == 0 or not (text[pos - 1].isascii() and text[pos - 1].isalnum())


def defined_trait_name(label: str, text: str) -> str:
    """traitName for a verbatim trait name: the name that the article defines for the label.

    The definitions can be "FA = forearm length", "FA, forearm length;", "HB (head and body length)"
    or "forearm length (FA)". If the article defines no name, the result is the label if it is a full
    name ("Body weight"), else "". Of the definitions in the text, a definition of a list ("FA = ...")
    comes first. Then comes a name with a measurement word (length, breadth, mass), then the first one.
    """
    if not label:
        return ""
    # A multi-word label whose leading word is not an abbreviation and that already contains a
    # measurement word (e.g. "body mass", "forearm length", "Condyloincisive length (CIL)") is
    # already a full trait name; running abbreviation-expansion regexes on it risks prose matches
    # like "three-dimensional (body mass)" -> "three-dimensional".
    words = label.split()
    if len(words) >= 2 and not is_abbreviation(words[0]) and _MEASUREMENT_WORD.search(label):
        return label
    lab = _label_pattern(label)
    candidates: list[tuple[int, int, str]] = []  # (rank, position, name)
    if re.search(lab, text):
        # Start each regex with a literal prefix (no leading lookbehind) so CPython's re engine
        # uses fast C-level prefix scanning on multi-MB compilation articles.
        for rank, pattern in (
            (0, rf"{lab}\s*[=:]\s*([A-Za-z][^;.\n(),]*)"),
            (1, rf"{lab}\s*\(\s*([a-z][^)]{{2,60}})\)"),
        ):
            for match in re.finditer(pattern, text):
                if not _word_boundary_before(text, match.start()):
                    continue
                name = _trim_name(match.group(1))
                if name and not is_abbreviation(name.split()[0]):
                    measured = 0 if _MEASUREMENT_WORD.search(name) else 2
                    candidates.append((rank + measured, match.start(), name))
        for match in re.finditer(rf"{lab}\s*(?:–|—|-|,)\s*([A-Za-z][^;.\n(),]*)", text):
            if not _word_boundary_before(text, match.start()):
                continue
            prefix = text[max(0, match.start() - 8) : match.start()]
            if not (match.start() == 0 or _LIST_DELIM_BEFORE.search(prefix)):
                continue
            name = _trim_name(match.group(1))
            if name and not is_abbreviation(name.split()[0]):
                measured = 0 if _MEASUREMENT_WORD.search(name) else 2
                candidates.append((0 + measured, match.start(), name))
        for match in re.finditer(rf"\(\s*{lab}\s*\)", text):
            lo = max(0, match.start() - 85)
            prefix = text[lo : match.start()]
            if pm := _PAREN_NAME_BEFORE.search(prefix):
                name = _trim_name(pm.group(1))
                if name and not is_abbreviation(name.split()[0]):
                    measured = 0 if _MEASUREMENT_WORD.search(name) else 2
                    candidates.append((1 + measured, lo + pm.start(), name))
    if candidates:
        return min(candidates)[2]
    if not is_abbreviation(label.split()[0]) and re.search(r"[a-z]{3}", label):
        return label
    return ""


def article_text(doc: Document) -> str:
    """The text in which the derived fields look for names and definitions: the body, the captions,
    the footnotes and the cells of the tables."""
    parts = [b.text for b in doc.body()]
    for table in doc.tables:
        parts += [table.caption, *table.footnotes, *(c.text for c in table.cells())]
    return "\n".join(p for p in parts if p)


_GLUED_ABBREVIATION = re.compile(r"^([A-Z][a-z]{0,2}\.)(?=[a-z])")  # "V.foramena", "Ch.pygerythrus"


def derive_fields(
    items: Sequence[dict[str, Any]],
    text: str,
    *,
    hints: Mapping[int, str] | None = None,
) -> None:
    """Add scientificName (accepted_name), its taxonRank, and traitName (defined_trait_name) to the
    records that do not have them. text: article_text of the document. hints: optional mapping of
    item index -> pre-replacement full taxon name for disambiguating abbreviated genera."""
    names: dict[tuple[str, str], str] = {}
    traits: dict[str, str] = {}
    for i, item in enumerate(items):
        verbatim = item["record"].get("verbatimScientificName", "")
        hint = (hints or {}).get(i, "")
        key = (verbatim, hint)
        if verbatim and key not in names:
            # "V.foramena" as the table writes it: the words of the name are "V." and "foramena"
            names[key] = accepted_name(_GLUED_ABBREVIATION.sub(r"\1 ", verbatim), text, hint=hint)
    # A second pass: the abbreviated words at the start of a resolved name ("Ch. p." of "Ch. p.
    # hilgerti") have the same full words in the other names of the article ("Ch. p. pygerythrus")
    prefixes: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
    for (verbatim, _), name in names.items():
        words, full = verbatim.split(), name.split()
        k = 0
        while k < min(len(words), len(full)) and _ABBREVIATED_WORD.fullmatch(words[k]):
            k += 1
            prefixes.setdefault(tuple(words[:k]), set()).add(tuple(full[:k]))
    for key, name in list(names.items()):
        verbatim, hint = key
        words = verbatim.split()
        for k in range(len(words), 0, -1):
            known = prefixes.get(tuple(words[:k]), set())
            if not name and len(known) == 1:
                rest = " ".join([*next(iter(known)), *words[k:]])
                names[key] = (
                    rest
                    if not any(_ABBREVIATED_WORD.fullmatch(w) for w in words[k:])
                    else accepted_name(rest, text, hint=hint)
                )
                break
    for i, item in enumerate(items):
        record = item["record"]
        verbatim = record.get("verbatimScientificName", "")
        hint = (hints or {}).get(i, "")
        resolved = names.get((verbatim, hint), "")
        if verbatim and not record.get("scientificName") and resolved:
            record["scientificName"] = NEW_NAME.sub("", resolved)
            record["taxonRank"] = infer_taxon_rank(record["scientificName"])
        label = record.get("verbatimTraitName", "")
        if label and not record.get("traitName"):
            if label not in traits:
                traits[label] = defined_trait_name(label, text)
            if traits[label]:
                record["traitName"] = traits[label]
