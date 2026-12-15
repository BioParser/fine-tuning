"""The columns of the delivered ETS files and of the ETS form of the output (stdlib only).

The records of the pipeline use the names of the delivered files (MODEL_COLUMNS), and three more
columns (RECORD_EXTRA_COLUMNS). The output functions of postprocess.py change them to the ETS form.
The prompt of the model is in maptask.py, with its version MAPPING_PROMPT_VERSION.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

# The columns of the client ETS TSV files, in their order (all the delivered files have this header).
ETS_COLUMNS: tuple[str, ...] = (
    "references",
    "verbatimScientificName",
    "taxonRank",
    "verbatimTraitName",
    "verbatimTraitUnit",
    "individualCount",
    "measurementValue_min",
    "measurementValue_max",
    "dispersion",
    "statisticalMethod",
    "verbatimTraitValue",
    "sex",
    "lifeStage",
    "measurementMethod",
    "measurementRemarks",
    "measurementAccuracy",
    "measurementDeterminedBy",
    "verbatimLocality",
    "author",
    "associatedReferences",
)

# The columns with one value. The client: the author is always "BioParser". (The delivered labels have
# the ORCID of the curator in this column.)
CONSTANT_COLUMNS: Mapping[str, str] = MappingProxyType({"author": "BioParser"})

# The columns with one value for each article. `references` is the Harvard citation of the article in
# the form of Google Scholar ("Cite > Harvard"). The client does not copy it from the PDF.
DOCUMENT_COLUMNS: tuple[str, ...] = ("references",)

# The columns that the curator mostly wrote from outside the article. Of the filled cells, 55% of
# measurementMethod (for example "digital calipers"), 47% of measurementRemarks (for example URLs) and
# 29% of measurementAccuracy are not in the text of the article. The pipeline does not fill them.
CURATOR_COLUMNS: tuple[str, ...] = ("measurementMethod", "measurementRemarks", "measurementAccuracy")

# The columns of a record of the pipeline (the names of the delivered files)
MODEL_COLUMNS: tuple[str, ...] = tuple(
    c for c in ETS_COLUMNS if c not in CONSTANT_COLUMNS and c not in CURATOR_COLUMNS
)


# The separator of the values of a list. The reader joins the lines of a client cell with it (for
# example more associatedReferences). Darwin Core recommends " | " for lists.
LIST_SEPARATOR = " | "

# One form for each value of a controlled vocabulary of the delivered labels, by the casefolded value.
# The labels have more forms: "Species" and "species" (2,926 rows), "Male", "male" and "Males", the
# typing error "Famale", "both" and "sexes combined" for samples of both sexes. A value that is not in
# the table does not change. The silver targets use these forms. The ETS output does not
# (tables.verbatim_field). The scores (evaluate.py) compare the values in these forms, because the
# client rows use them and the output uses the words of the article.
CANONICAL_VALUES: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "taxonRank": MappingProxyType(
            {
                "superfamily": "Superfamily",
                "family": "Family",
                "subfamily": "Subfamily",
                "tribe": "Tribe",
                "subtribe": "Subtribe",
                "genus": "Genus",
                "species": "Species",
                "subspecies": "Subspecies",
            }
        ),
        "sex": MappingProxyType(
            {
                "male": "Male",
                "males": "Male",
                "female": "Female",
                "females": "Female",
                "famale": "Female",
                "mixed": "Mixed",
                "both": "Mixed",
                "sexes combined": "Mixed",
                "unknown": "Unknown",
            }
        ),
        "lifeStage": MappingProxyType(
            {"adult": "Adult", "adults": "Adult", "juvenile": "Juvenile", "subadult": "Subadult"}
        ),
        # The labels write a number without a unit (a ratio, an index) as "UNITLESS" or "unitless".
        # "NA" is a different value: a trait without a number, for example a foraging guild.
        "verbatimTraitUnit": MappingProxyType({"unitless": "UNITLESS"}),
        "statisticalMethod": MappingProxyType(
            {
                "sd": "SD",
                "s.d.": "SD",
                "standard deviation": "SD",
                "standard deviations": "SD",
                "se": "SE",
                "s.e.": "SE",
                "sem": "SE",
                "s.e.m.": "SE",
                "standard error": "SE",
                "standard errors": "SE",
                "error of the mean": "SE",
                "standard error of the mean": "SE",
            }
        ),
    }
)

# Single source of truth for controlled ETS field vocabularies (validate.py, tables.py, blocks.py).
ETS_VOCABULARIES: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "sex": frozenset({"male", "female", "mixed", "hermaphrodite", "unknown"}),
        "lifeStage": frozenset({"adult", "subadult", "juvenile", "unknown"}),
    }
)

# Table header/cell codes that map to controlled vocabulary values (records.py, contextfields.py, tables.py).
CELL_CODES: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "sex": MappingProxyType(
            {
                "f": "Female",
                "m": "Male",
                "♀": "Female",
                "♂": "Male",
                "♀♀": "Female",
                "♂♂": "Male",
                "fem.": "Female",
            }
        ),
        "lifeStage": MappingProxyType(
            {"ad.": "Adult", "ad": "Adult", "juv.": "Juvenile", "juv": "Juvenile", "subad.": "Subadult"}
        ),
    }
)

# Words naming a summary statistic in a table label ("Mean ± SD", "x̄ (min-max)", "n"):
# such labels describe the value format rather than the trait itself.
STATISTIC_WORDS: frozenset[str] = frozenset(
    {"mean", "x", "average", "sd", "se", "sem", "std", "range", "min", "max", "minimum", "maximum"}
    | {"n", "cv", "median", "standard", "deviation", "error", "of", "the"}
)

# Phrases indicating the article's own measurements rather than a cited external source.
OWN_STUDY_PHRASES: frozenset[str] = frozenset(
    {"original study", "this study", "present study", "this paper", "present paper"}
)


def is_own_study(source: str) -> bool:
    """True for a source referring to the study itself ("Original study", "This study", '"Original study"'):
    casefolded text stripped of surrounding quotes, brackets, spaces, and trailing period."""
    return source.strip().strip("\"'“”‘’()[] ").rstrip(".").strip().casefold() in OWN_STUDY_PHRASES


# Shared open-nomenclature "new species" markers ("sp. nov.", "n. sp.", "sp. n.").
_NEW_SPECIES_TERMS = r"(?:sp\.?\s*nov\.?|n\.\s*sp\.?|sp\.\s*n\.?)"
NEW_SPECIES_SUFFIX: re.Pattern[str] = re.compile(rf"\s+{_NEW_SPECIES_TERMS}$", re.IGNORECASE)
NEW_SPECIES_MARKER: re.Pattern[str] = re.compile(r"\b(?:sp\.?\s*nov|n\.\s*sp|sp\.?\s*n)\b\.?", re.IGNORECASE)


# The short keys of the fields of a table mapping (tables.FIELD_COLUMNS), in the order of
# MODEL_COLUMNS.
OUTPUT_KEYS: Mapping[str, str] = MappingProxyType(
    {
        "references": "ref",
        "verbatimScientificName": "taxon",
        "taxonRank": "rank",
        "verbatimTraitName": "trait",
        "verbatimTraitUnit": "unit",
        "individualCount": "n",
        "measurementValue_min": "min",
        "measurementValue_max": "max",
        "dispersion": "disp",
        "statisticalMethod": "stat",
        "verbatimTraitValue": "value",
        "sex": "sex",
        "lifeStage": "stage",
        "measurementDeterminedBy": "by",
        "verbatimLocality": "locality",
        "associatedReferences": "source",
    }
)
assert tuple(OUTPUT_KEYS) == MODEL_COLUMNS, "one key for each generated column, in the same order"

# The ETS form of the table pipeline (the client decisions of 2026-11-17 and 2026-11-21,
# docs/annotation.md section 6). The records of the pipeline (tables.expand, maptask.result_records,
# gold.gold_records) use the names of MODEL_COLUMNS and RECORD_EXTRA_COLUMNS. The ETS form
# (postprocess.ets_dataset) is different in three points:
# - "references" is the source that the article cites for the value: the column associatedReferences
#   of the pipeline. The pipeline writes ORIGINAL_STUDY for the measurements of the study, and the ETS
#   form writes an empty value for them.
# - bibliographicCitation (the article) and author are one value for the dataset, not columns of the
#   records. The column "references" of the pipeline holds the citation of the article.
# - taxonRank is in lowercase (species, genus, subspecies), as in the ETS examples.
# postprocess.delivered_tsv_records gives the 20 columns of the delivered files (ETS_COLUMNS).
ORIGINAL_STUDY = "Original study"
ETS_RECORD_COLUMNS: tuple[str, ...] = (
    "verbatimScientificName",
    "scientificName",
    "taxonRank",
    "verbatimTraitName",
    "traitName",
    "verbatimTraitUnit",
    "individualCount",
    "measurementValue_min",
    "measurementValue_max",
    "dispersion",
    "statisticalMethod",
    "verbatimTraitValue",
    "sex",
    "lifeStage",
    "measurementMethod",
    "measurementRemarks",
    "measurementAccuracy",
    "measurementDeterminedBy",
    "verbatimLocality",
    "references",
    "warnings",
)
assert set(ETS_RECORD_COLUMNS) == (set(ETS_COLUMNS) - {"author", "associatedReferences"}) | {
    "scientificName",
    "traitName",
    "warnings",
}, "the ETS form has the terms of the delivered files, without author and associatedReferences"


# The block model (build_dataset.py, infer.generate_article): the prompts, the output formats and the
# messages of a block of an article. PROMPT_VERSION is the version of these prompts (the mapping task
# has its own: maptask.MAPPING_PROMPT_VERSION).

# v2: clean_markdown removes the references and the back matter, and joins the digits in formulas.
# The model writes DITTO for a text cell that repeats the cell above.
# v3: a long article is split into blocks (blocks.py), and the labels of a block are the rows of its
# values. clean_markdown also removes the reference lists without a heading. The system prompt is
# one of SYSTEM_PROMPTS.
# v4: the model writes key=value fields (rowformat.py), not a TSV with 19 positions: 55% of the
# generated v3 rows had a wrong number of TABs. Optional two steps: first the traits, then the records.
# v5: the model does not write CURATOR_COLUMNS, the builder empties the label cells that are not in
# the block (blocks.prune_cells), and the output format is keyed or json (OUTPUT_FORMATS).
# v6: DITTO only for the long text columns (DITTO_COLUMNS). The model wrote unit=DITTO in 891 of 926
# unit fields, and one wrong unit went on to the end of the table (284 rows "g" for lengths in one
# validation block). The trait name is the definition as the article writes it. Optional
# <definitions> (blocks.block_glossary): the sentences of other blocks that define the abbreviations
# of the block. Labels: "unitless" is "UNITLESS"; a statisticalMethod without a dispersion and a
# sex or lifeStage without a letter (a label error such as "55") are emptied (blocks.prune_cells).
PROMPT_VERSION = "ets-v6"


# The columns with numbers. The model writes each number in full, also when it repeats.
NUMBER_COLUMNS: tuple[str, ...] = (
    "individualCount",
    "measurementValue_min",
    "measurementValue_max",
    "dispersion",
    "verbatimTraitValue",
)


# In the long text columns, a cell with only DITTO has the value of the cell above. 42% of the tokens
# of the delivered tables repeat the cell above (name, trait, locality, source): the mark makes the
# tables shorter, so more of them fit in the generation budget. No delivered cell is '"'.
# Not for the short controlled values (rank, unit, SD/SE, sex, life stage): they are 1 or 2 tokens
# (the targets of dataset v9 are 6% longer than with DITTO), and a DITTO after a wrong value spreads
# the error to the end of the table.
DITTO = '"'


DITTO_COLUMNS: tuple[str, ...] = (
    "verbatimScientificName",
    "verbatimTraitName",
    "measurementDeterminedBy",
    "verbatimLocality",
    "associatedReferences",
)


# The parsers read DITTO in all the text columns: the models of ets-v5 and before also wrote it for
# rank, unit, SD/SE, sex and life stage, and '"' is not a valid value of these columns.
DITTO_READ_COLUMNS: tuple[str, ...] = tuple(
    c for c in MODEL_COLUMNS if c not in NUMBER_COLUMNS and c not in DOCUMENT_COLUMNS
)


# Field definitions, from the client's specification (translated from Finnish) and
# checked against the delivered labels (e.g. statisticalMethod holds SD/SE, i.e. the
# type of `dispersion`, not "mean"). Kept short: the prompt is part of every example.
FIELD_DEFINITIONS: Mapping[str, str] = MappingProxyType(
    {
        "references": (
            'Harvard citation of this article in Google Scholar "Cite > Harvard" style, e.g. '
            '"Abi-Said, M.R. and El Haddad, E., 2023. The first documented record of Acomys '
            "dimidiatus (Cretzschmar, 1826), Eastern Spiny Mouse (Rodentia, Muridae) from "
            'Lebanon. Check List, 19(6), pp.1061-1064." Write it on the first data row only.'
        ),
        "verbatimScientificName": (
            "full scientific name of the measured taxon. Expand abbreviated genus names "
            '(e.g. "H. sapiens" -> "Homo sapiens").'
        ),
        "taxonRank": (
            "Genus (one word: Canis), Species (two words: Canis lupus) or Subspecies "
            "(three words: Canis lupus familiaris); for higher taxa by suffix: -oidea "
            "Superfamily, -idae Family, -inae Subfamily, -ini Tribe."
        ),
        "verbatimTraitName": (
            "trait name as written. If the article defines the abbreviation of a table (also in "
            '<definitions>), write the definition as the article writes it, e.g. "Head and body '
            'length (HB)" or "HB - head and body length".'
        ),
        "verbatimTraitUnit": (
            "unit as written, e.g. mm, g, kHz. UNITLESS for a number without a unit (e.g. a ratio), "
            "NA for a trait without a number (e.g. a guild)."
        ),
        "individualCount": "number of individuals the value is based on (n).",
        "measurementValue_min": "minimum of the reported range.",
        "measurementValue_max": "maximum of the reported range.",
        "dispersion": "the variation value, e.g. the SD or SE number.",
        "statisticalMethod": "type of the dispersion value: SD or SE, only with disp and if the article states it.",
        "verbatimTraitValue": "the reported value (usually the mean), as written.",
        "sex": "Male, Female, Mixed or Unknown.",
        "lifeStage": "e.g. Adult, Juvenile, Subadult.",
        "measurementDeterminedBy": "who took the measurement, if stated.",
        "verbatimLocality": "sampling locality as written.",
        "associatedReferences": (
            'the source the article cites for this value (e.g. "Darwin et al., 1830"); '
            '"Original study" when the article reports its own measurement.'
        ),
    }
)


NO_RECORDS = "no records"  # The output for a block without measurements


_TASK = (
    "You are BioParser. Extract every trait measurement reported in the scientific "
    "article (Markdown converted from a PDF) as records.\n"
)


# The model gets a long article in blocks (blocks.py). The blocks after the first start with the
# head of the article.
_PARTS_RULE = (
    '- A long article comes in parts, for example <article part="2/5">. A part after the first '
    "starts with the title and the authors of the article, then [...]. A part can then have "
    "<definitions>: sentences from other parts that define the abbreviations of this part. "
    "Extract only the measurements in this part, not in <definitions>. If this part has no "
    f"measurements, write only: {NO_RECORDS}\n"
)


# Rules from the labels of the client. The labels copy the values. They do not calculate them.
_GUIDANCE = (
    "\n"
    "Extraction rules:\n"
    "- Copy each number exactly as the article writes it. Do not convert units, round or "
    "calculate values.\n"
    '- "mean ± SD (n)" -> value, disp, stat and n. "min–max" -> min and max.\n'
    "- Also extract the values that the article cites from other sources, with the source in source.\n"
    "- Measurements only: no statistics such as P values, correlations or model coefficients.\n"
)


_TRAITS_RULE = (
    "- After the article, <traits> lists the taxa and the traits of this part, one taxon on each "
    "line. Write the records of these traits.\n"
)


# The output formats that bioparser-build-dataset --format can use (rowformat.py). The training
# records the format, and inference uses the format of the training.
#   keyed:       key=value fields with TABs between them, and DITTO for a text field that repeats
#   keyed_taxon: keyed, but the taxon in full on each line. With keyed, the model sometimes writes
#                taxon=DITTO on all the lines of a table with a new taxon on each row (E0 4B,
#                2026-11-25: 25 of 174 test blocks with two or more taxa got one taxon for all rows)
#   json:        JSON Lines, one object for each record, all values in full (about 1.9 times the tokens)
OUTPUT_FORMATS: tuple[str, ...] = ("keyed", "keyed_taxon", "json")


DEFAULT_FORMAT = "keyed"


def ditto_columns(output_format: str = DEFAULT_FORMAT) -> tuple[str, ...]:
    """The columns that a format writes as DITTO when the value is the value of the line above."""
    if output_format == "keyed":
        return DITTO_COLUMNS
    if output_format == "keyed_taxon":
        return tuple(c for c in DITTO_COLUMNS if c != "verbatimScientificName")
    if output_format == "json":
        return ()
    raise ValueError(f"unknown output format {output_format!r}; use one of {OUTPUT_FORMATS}")


def _output_rules(output_format: str = DEFAULT_FORMAT) -> str:
    keys = " ".join(OUTPUT_KEYS.values())
    if output_format == "json":
        fields = (
            "- Write each record as one JSON object on one line, with the fields that have a value. "
            "Leave out a field when the article does not state it. Write each value as a JSON "
            "string, exactly as the article writes it. Use the keys in this order:\n"
            f"{keys}\n"
            "- Write ref in the first record only. Write all the other values in full in each record.\n"
        )
    elif output_format in ("keyed", "keyed_taxon"):
        ditto_keys = ", ".join(OUTPUT_KEYS[c] for c in ditto_columns(output_format))
        fields = (
            "- Write each field that has a value as key=value, and separate the fields with one TAB. "
            "Leave out a field when the article does not state it. Use the keys in this order:\n"
            f"{keys}\n"
            "- Never put a TAB or a line break inside a value.\n"
            f"- Write ref on the first line only. When {ditto_keys} has the same value as in the line "
            f"above, write key={DITTO}. Write all the other fields in full on each line.\n"
        )
    else:
        raise ValueError(f"unknown output format {output_format!r}; use one of {OUTPUT_FORMATS}")
    return (
        "\n"
        "Output rules:\n"
        "- One line per record: one taxon, one trait, one reported value group "
        "(e.g. per sex, life stage or locality as reported).\n"
        f"{fields}"
        f"{_PARTS_RULE}"
        "- Output only the records: no Markdown, no code fences, no comments.\n"
    )


def _definitions() -> str:
    return "\nKeys:\n" + "\n".join(
        f"- {OUTPUT_KEYS[col]} ({col}): {FIELD_DEFINITIONS[col]}" for col in MODEL_COLUMNS
    )


def _prompts(output_format: str) -> Mapping[str, str]:
    rules = _output_rules(output_format)
    return MappingProxyType(
        {
            "full": _TASK + rules + _definitions(),
            "compact": _TASK + rules.rstrip("\n"),
            "guided": _TASK + rules + _GUIDANCE + _definitions(),
        }
    )


# The system prompts that bioparser-build-dataset --prompt can use. The training records the name
# (bioparser_ft.json), and inference uses the prompt of the training. scripts/compare_prompts.py
# compares them.
#   full:    the task, the output rules and a definition of each key
#   compact: the task and the output rules. After the fine-tuning, the model knows the keys from
#            the labels, and each example is approximately 500 tokens shorter. With dataset v3,
#            compact gave a better cell F1 than full (0.067 and 0.050, 4B, 2 epochs), but with the
#            keyed format (v4, 4 epochs) full found more values: F1 of the numbers 0.43 and 0.33.
#   guided:  full, and the extraction rules of the labels (copy, do not calculate)
PROMPTS_OF_FORMAT: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {f: _prompts(f) for f in OUTPUT_FORMATS}
)


SYSTEM_PROMPTS: Mapping[str, str] = PROMPTS_OF_FORMAT[DEFAULT_FORMAT]


DEFAULT_PROMPT = "full"


SYSTEM_PROMPT: str = SYSTEM_PROMPTS[DEFAULT_PROMPT]


# Two steps (build_dataset --two-step): first the model lists the taxa and the traits of the block,
# then it writes the records with that list after the article (step 2 uses the prompt + _TRAITS_RULE).
TRAITS_PROMPT = (
    "You are BioParser. List every taxon with trait measurements in the scientific article "
    "(Markdown converted from a PDF), and the measured traits of each taxon.\n"
    "\n"
    "Output rules:\n"
    "- One line per taxon: taxon=<full scientific name><TAB>traits=<trait>; <trait>; ...\n"
    "- Write each trait name as the article writes it, with its abbreviation, e.g. "
    '"Forearm length (FA)".\n'
    f"{_PARTS_RULE}"
    "- Output only these lines."
)


def system_prompt(
    name: str = DEFAULT_PROMPT, *, two_step: bool = False, output_format: str = DEFAULT_FORMAT
) -> str:
    """The system prompt of the records. two_step: the user message also has the <traits> list."""
    if output_format not in PROMPTS_OF_FORMAT:
        raise ValueError(f"unknown output format {output_format!r}; use one of {OUTPUT_FORMATS}")
    try:
        prompt = PROMPTS_OF_FORMAT[output_format][name]
    except KeyError:
        raise ValueError(f"unknown system prompt {name!r}; use one of {sorted(SYSTEM_PROMPTS)}") from None
    if two_step:
        prompt = prompt.replace(_PARTS_RULE, _PARTS_RULE + _TRAITS_RULE)
    return prompt


_SPECIAL_TOKEN = re.compile(r"<\|([^|>\n]{1,64})\|>")
_RESERVED_WRAPPER_TAG = re.compile(r"<(/?)(article|context|definitions|traits)\b", re.IGNORECASE)


class EnrichedHead(str):
    """Article head string constructed by blocks.enrich_head with an already-sanitized <context> block."""


def neutralize_special_tokens(text: str) -> str:
    """Break literal ChatML/Qwen special-token markers (<|...|>) in untrusted text."""
    return _SPECIAL_TOKEN.sub(r"< |\1| >", text)


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize ChatML special tokens and escape reserved prompt wrapper tags in untrusted text."""
    cleaned = neutralize_special_tokens(text)
    return _RESERVED_WRAPPER_TAG.sub(r"&lt;\1\2", cleaned)


def user_message(markdown: str, *, part: int = 1, parts: int = 1, head: str = "", glossary: str = "") -> str:
    """User turn. `markdown` must already be cleaned with markdown.clean_markdown.

    For an article in more than one block, part is the number of the block (1 ... parts), and head is
    blocks.article_head() of the article. The blocks after the first block start with the head.
    glossary (blocks.block_glossary) comes after the head, in <definitions>.
    """
    safe_md = sanitize_untrusted_text(markdown.strip())
    if parts == 1:
        return f"<article>\n{safe_md}\n</article>"
    if not 1 <= part <= parts:
        raise ValueError(f"part must be 1 ... {parts}, not {part}")
    pieces = []
    if part > 1 and head.strip():
        pieces.append(str(head) if isinstance(head, EnrichedHead) else sanitize_untrusted_text(head.strip()))
    if glossary.strip():
        pieces.append(f"<definitions>\n{sanitize_untrusted_text(glossary.strip())}\n</definitions>")
    pieces.append(safe_md)
    body = "\n\n[...]\n\n".join(pieces)
    return f'<article part="{part}/{parts}">\n{body}\n</article>'


def block_messages(
    block: str,
    target: str | None = None,
    *,
    part: int = 1,
    parts: int = 1,
    head: str = "",
    glossary: str = "",
    prompt: str = DEFAULT_PROMPT,
    traits: str | None = None,
    output_format: str = DEFAULT_FORMAT,
) -> list[dict[str, str]]:
    """Chat messages of the records of one block of cleaned text (see user_message).

    traits: the list of step 1 of two steps (traits_messages). It follows the article in <traits>.
    target: the records (rowformat.to_model_text), for a training example.
    """
    user = user_message(block, part=part, parts=parts, head=head, glossary=glossary)
    if traits is not None:
        user += f"\n<traits>\n{sanitize_untrusted_text(traits.strip())}\n</traits>"
    messages = [
        {
            "role": "system",
            "content": system_prompt(prompt, two_step=traits is not None, output_format=output_format),
        },
        {"role": "user", "content": user},
    ]
    if target is not None:
        messages.append({"role": "assistant", "content": target})
    return messages


def traits_messages(
    block: str,
    target: str | None = None,
    *,
    part: int = 1,
    parts: int = 1,
    head: str = "",
    glossary: str = "",
) -> list[dict[str, str]]:
    """Chat messages of step 1 of two steps: the taxa and the traits of the block (rowformat.traits_text)."""
    user = user_message(block, part=part, parts=parts, head=head, glossary=glossary)
    messages = [
        {"role": "system", "content": TRAITS_PROMPT},
        {"role": "user", "content": user},
    ]
    if target is not None:
        messages.append({"role": "assistant", "content": target})
    return messages


def article_blocks(
    markdown: str,
    *,
    block_chars: int | None = None,
    glossary: bool = False,
    table_form: str = "html",
    doc_header: bool = False,
) -> list[dict[str, Any]]:
    """The blocks of a parsed article, as bioparser-build-dataset makes them, for inference.

    Each item has the keys block, part, parts, head and glossary: the arguments of block_messages
    and traits_messages. Cleans the text one time. Use the block_chars and the glossary setting of
    the training. glossary: give each block the definitions of its abbreviations from the other
    blocks (blocks.block_glossary); else the glossary of each block is "". table_form: the form of the
    HTML tables of each block for the model (tableform.table_form_text; the setting of the training).
    doc_header: enrich non-first blocks' head with compact cross-block context (blocks.enrich_head).
    """
    from .blocks import (
        DEFAULT_BLOCK_CHARS,
        all_block_glossaries,
        article_head,
        enrich_heads,
        split_blocks,
    )
    from .markdown import clean_markdown
    from .tableform import table_form_text

    text = clean_markdown(markdown)
    blocks = split_blocks(text, block_chars or DEFAULT_BLOCK_CHARS) or [""]
    head = article_head(text) if len(blocks) > 1 else ""
    heads = enrich_heads(blocks, head, doc_header=doc_header)
    glossaries = all_block_glossaries(blocks, head) if glossary and len(blocks) > 1 else [""] * len(blocks)
    return [
        {
            "block": table_form_text(b, table_form),
            "part": i,
            "parts": len(blocks),
            "head": heads[i - 1],
            "glossary": glossaries[i - 1],
        }
        for i, b in enumerate(blocks, start=1)
    ]
