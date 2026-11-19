"""Output contract shared by dataset building, training, inference and the FastAPI service.

Everything that must be byte-identical between training and production lives here:
column order, which columns the model generates, the system prompt and the label
normalisation. Stdlib only, so the API service can import or vendor it.

If you change anything that alters model input or output (columns, prompt text,
normalisation maps), bump ``PROMPT_VERSION``, rebuild the dataset and retrain.
Adapters record the version they were trained with (see ``train.py``).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

# v2: clean_markdown removes the references and the back matter, and joins the digits in formulas.
# The model writes DITTO for a text cell that repeats the cell above.
# v3: a long article is split into blocks (blocks.py), and the labels of a block are the rows of its
# values. clean_markdown also removes the reference lists without a heading. The system prompt is
# one of SYSTEM_PROMPTS.
PROMPT_VERSION = "ets-tsv-v3"

# Column order of the client's ETS TSV exports (identical header in all delivered files).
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

# Columns the model never generates. Client: author is always "BioParser".
# (The delivered labels contain the curator's ORCID here, which must not be learned.)
CONSTANT_COLUMNS: Mapping[str, str] = MappingProxyType({"author": "BioParser"})

# Columns that hold one value per article. The model writes them on the first data
# row only; an empty cell on a later row means "same as the row above" and
# post-processing forward-fills it. `references` is the Google Scholar
# "Cite -> Harvard" citation (client: it is NOT copied from the PDF); repeating it on
# every row costs ~60 tokens/row, about half of all output tokens.
DOCUMENT_COLUMNS: tuple[str, ...] = ("references",)

# What the model emits: header line + one line per record, in this order.
MODEL_COLUMNS: tuple[str, ...] = tuple(c for c in ETS_COLUMNS if c not in CONSTANT_COLUMNS)

# The columns with numbers. The model writes each number in full, also when it repeats.
NUMBER_COLUMNS: tuple[str, ...] = (
    "individualCount",
    "measurementValue_min",
    "measurementValue_max",
    "dispersion",
    "verbatimTraitValue",
)
# In the other columns, a cell with only DITTO has the value of the cell above. 42% of the tokens
# of the delivered tables repeat the cell above (name, trait, unit, locality, method, source): the
# mark makes the tables shorter, so more of them fit in the generation budget. No delivered cell is '"'.
DITTO = '"'
DITTO_COLUMNS: tuple[str, ...] = tuple(
    c for c in MODEL_COLUMNS if c not in NUMBER_COLUMNS and c not in DOCUMENT_COLUMNS
)

# Separator for list values. Client cells with embedded line breaks (e.g. several
# associatedReferences) are joined with it; Darwin Core recommends " | " for lists.
LIST_SEPARATOR = " | "

# Label normalisation for controlled vocabularies, keyed by casefolded value.
# Measured on the delivered data: "Species" vs "species" (2,926 rows), "Male" vs
# "male" vs "Males", typo "Famale", "both"/"sexes combined" for mixed-sex samples.
# Unknown values pass through unchanged. Remove an entry to keep values verbatim.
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
        "statisticalMethod": MappingProxyType(
            {
                "sd": "SD",
                "standard deviation": "SD",
                "se": "SE",
                "sem": "SE",
                "standard error": "SE",
                "error of the mean": "SE",
                "standard error of the mean": "SE",
            }
        ),
    }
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
            "trait name as written. If a table abbreviation is defined elsewhere in the "
            'article, write "Full name (ABBR)", e.g. "Head and body length (HB)".'
        ),
        "verbatimTraitUnit": "unit as written, e.g. mm, g, kHz.",
        "individualCount": "number of individuals the value is based on (n).",
        "measurementValue_min": "minimum of the reported range.",
        "measurementValue_max": "maximum of the reported range.",
        "dispersion": "the variation value, e.g. the SD or SE number.",
        "statisticalMethod": "type of the dispersion value: SD or SE.",
        "verbatimTraitValue": "the reported value (usually the mean), as written.",
        "sex": "Male, Female, Mixed or Unknown.",
        "lifeStage": "e.g. Adult, Juvenile, Subadult.",
        "measurementMethod": "how the trait was measured, as written.",
        "measurementRemarks": "other notes on the measurement or the specimens.",
        "measurementAccuracy": "stated precision of the measurement, e.g. 0.1 mm.",
        "measurementDeterminedBy": "who took the measurement, if stated.",
        "verbatimLocality": "sampling locality as written.",
        "associatedReferences": (
            'the source the article cites for this value (e.g. "Darwin et al., 1830"); '
            '"Original study" when the article reports its own measurement.'
        ),
    }
)

assert set(FIELD_DEFINITIONS) == set(MODEL_COLUMNS), "every generated column needs a definition"

MODEL_HEADER = "\t".join(MODEL_COLUMNS)

_TASK = (
    "You are BioParser. Extract every trait measurement reported in the scientific "
    "article (Markdown converted from a PDF) into a TSV table.\n"
)
# The model gets a long article in blocks (blocks.py). The blocks after the first start with the
# head of the article.
_PARTS_RULE = (
    '- A long article comes in parts, for example <article part="2/5">. A part after the first '
    "starts with the title and the authors of the article, then [...]. Extract only the "
    "measurements in this part. If this part has no measurements, write only the header.\n"
)
# Rules from the labels of the client. The labels copy the values. They do not calculate them.
_GUIDANCE = (
    "\n"
    "Extraction rules:\n"
    "- Copy each number exactly as the article writes it. Do not convert units, round or "
    "calculate values.\n"
    '- "mean ± SD (n)" -> verbatimTraitValue, dispersion, statisticalMethod and individualCount. '
    '"min–max" -> measurementValue_min and measurementValue_max.\n'
    "- Also extract the values that the article cites from other sources, with the source in "
    "associatedReferences.\n"
    "- Measurements only: no statistics such as P values, correlations or model coefficients.\n"
)


def _output_rules() -> str:
    return (
        "\n"
        "Output rules:\n"
        f"- The first line is exactly this header ({len(MODEL_COLUMNS)} tab-separated columns):\n"
        f"{MODEL_HEADER}\n"
        "- Then one line per record: one taxon, one trait, one reported value group "
        "(e.g. per sex, life stage or locality as reported).\n"
        "- Separate cells with one TAB. Never put a TAB or line break inside a cell. "
        "Leave a cell empty when the article does not state it.\n"
        f"- When a cell has the same value as the cell above, write only {DITTO} in it. Not in the "
        f"columns {', '.join(NUMBER_COLUMNS)}: write each number in full.\n"
        f"{_PARTS_RULE}"
        "- Output only the TSV: no Markdown, no code fences, no comments.\n"
    )


def _definitions() -> str:
    return "\nColumns:\n" + "\n".join(f"- {col}: {FIELD_DEFINITIONS[col]}" for col in MODEL_COLUMNS)


# The system prompts that bioparser-build-dataset --prompt can use. The training records the name
# (bioparser_ft.json), and inference uses the prompt of the training. scripts/compare_prompts.py
# compares them.
#   full:    the task, the output rules and a definition of each column (the prompt of v2)
#   compact: the task and the output rules. After the fine-tuning, the model knows the columns from
#            the labels, and each example is approximately 600 tokens shorter.
#   guided:  full, and the extraction rules of the labels (copy, do not calculate)
SYSTEM_PROMPTS: Mapping[str, str] = MappingProxyType(
    {
        "full": _TASK + _output_rules() + _definitions(),
        "compact": _TASK + _output_rules().rstrip("\n"),
        "guided": _TASK + _output_rules() + _GUIDANCE + _definitions(),
    }
)
DEFAULT_PROMPT = "full"
SYSTEM_PROMPT: str = SYSTEM_PROMPTS[DEFAULT_PROMPT]


def system_prompt(name: str = DEFAULT_PROMPT) -> str:
    try:
        return SYSTEM_PROMPTS[name]
    except KeyError:
        raise ValueError(f"unknown system prompt {name!r}; use one of {sorted(SYSTEM_PROMPTS)}") from None


def user_message(markdown: str, *, part: int = 1, parts: int = 1, head: str = "") -> str:
    """User turn. `markdown` must already be cleaned with markdown.clean_markdown.

    For an article in more than one block, part is the number of the block (1 ... parts), and head is
    blocks.article_head() of the article. The blocks after the first block start with the head.
    """
    if parts == 1:
        return f"<article>\n{markdown.strip()}\n</article>"
    if not 1 <= part <= parts:
        raise ValueError(f"part must be 1 ... {parts}, not {part}")
    body = markdown.strip() if part == 1 or not head else f"{head.strip()}\n\n[...]\n\n{markdown.strip()}"
    return f'<article part="{part}/{parts}">\n{body}\n</article>'


def build_messages(
    markdown: str, target_tsv: str | None = None, *, prompt: str = DEFAULT_PROMPT
) -> list[dict[str, str]]:
    """Chat messages for a whole article in one block; add the assistant turn for training examples.

    Applies markdown.clean_markdown, so training, offline inference and the FastAPI
    service cannot diverge on input preprocessing. For an article that can be longer than one
    block, use article_messages().
    """
    from .markdown import clean_markdown  # local import keeps schema import-light

    return block_messages(clean_markdown(markdown), target_tsv, prompt=prompt)


def block_messages(
    block: str,
    target_tsv: str | None = None,
    *,
    part: int = 1,
    parts: int = 1,
    head: str = "",
    prompt: str = DEFAULT_PROMPT,
) -> list[dict[str, str]]:
    """Chat messages for one block of cleaned text (see user_message for part, parts and head)."""
    messages = [
        {"role": "system", "content": system_prompt(prompt)},
        {"role": "user", "content": user_message(block, part=part, parts=parts, head=head)},
    ]
    if target_tsv is not None:
        messages.append({"role": "assistant", "content": target_tsv})
    return messages


def article_messages(
    markdown: str, *, block_chars: int | None = None, prompt: str = DEFAULT_PROMPT
) -> list[list[dict[str, str]]]:
    """The chat messages of each block of a parsed article, for inference (no assistant turn).

    Cleans the text one time and splits it as bioparser-build-dataset does. Use the block_chars and
    the prompt of the training (infer.read_training_metadata).
    """
    from .blocks import DEFAULT_BLOCK_CHARS, article_head, split_blocks
    from .markdown import clean_markdown

    text = clean_markdown(markdown)
    blocks = split_blocks(text, block_chars or DEFAULT_BLOCK_CHARS) or [""]
    head = article_head(text) if len(blocks) > 1 else ""
    return [
        block_messages(b, part=i, parts=len(blocks), head=head, prompt=prompt)
        for i, b in enumerate(blocks, start=1)
    ]
