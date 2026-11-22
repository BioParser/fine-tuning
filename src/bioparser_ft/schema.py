"""The columns of the delivered ETS files and of the ETS form of the output (stdlib only).

The records of the pipeline use the names of the delivered files (MODEL_COLUMNS), and three more
columns (RECORD_EXTRA_COLUMNS). The output functions of postprocess.py change them to the ETS form.
The prompt of the model is in maptask.py, with its version MAPPING_PROMPT_VERSION.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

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
RECORD_EXTRA_COLUMNS: tuple[str, ...] = ("scientificName", "traitName", "warnings")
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
ETS_DATASET_FIELDS: tuple[str, ...] = ("bibliographicCitation", "author")
assert set(ETS_RECORD_COLUMNS) == (set(ETS_COLUMNS) - {"author", "associatedReferences"}) | set(
    RECORD_EXTRA_COLUMNS
), "the ETS form has the terms of the delivered files, without author and associatedReferences"
