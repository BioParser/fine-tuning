# Annotation guide for the ETS trait labels

This guide tells how to write the ETS labels of an article, so that all the curators write the
same labels for the same text. The model learns only what the labels do in the same way each time.
If two curators label the same table in two different ways, the model cannot learn either way.

Each rule shows what the delivered labels do now. The counts are for dataset v9 (ets-v6: 100
articles, 11,871 label rows) or for all the delivered rows (50,060). A rule with **Open** is not
consistent in the labels. The client must decide it. The list of the open questions, with the
articles and the examples, is in `fine_tuning_data/client_questions.md`. That file contains client
data, so it is not in git.

## 1. The main rules

1. **Copy, do not calculate.** Write each value as the article writes it. Do not convert units,
   round, or calculate a value (for example, an SD from an SE). The builder removes the values that
   are not in the text (`blocks.prune_cells`), so a calculated value is lost.
2. **One record is one value group.** One taxon, one trait, and one reported value group: for
   example one row of a table, or one value for each sex, life stage or locality as the article
   reports it.
3. **Only what the article states.** If the article does not state a value, leave the cell empty.
   An empty cell is better than a guessed value: the model learns to guess from the guessed labels.
4. **Use the same rule in all the articles.** A rule that is used in some articles only (for
   example, `lifeStage = Adult` when the methods say "adult specimens") is noise for the model.
5. **Label all the tables that have measurements.** The builder does not use a block with a table
   but without labels, because it cannot know if the table has no measurements or no labels.

## 2. The columns

Note: section 6 (the client decisions of 2026-11-17) replaces the rules of this table for
`verbatimScientificName`, `taxonRank`, `verbatimTraitName`, `statisticalMethod`, `sex`, `lifeStage`,
`references`, `author` and `associatedReferences`. This table gives the rules of the delivered labels
(the training data of the block model).

| Column | Rule | Labels now |
|---|---|---|
| `references` | The Google Scholar "Cite > Harvard" citation. Not copied from the PDF. | Consistent |
| `verbatimScientificName` | The name of the measured taxon, as written. Write the full genus name for an abbreviation ("M. ater" → "Myotis ater"). | Consistent |
| `taxonRank` | From the name: Species (two words), Subspecies (three words), Genus (one word). | Consistent |
| `verbatimTraitName` | The trait name as the article writes it. If the article defines the abbreviation of a table, write the definition as the article writes it, in its form: "zygomatic width (ZYW)", "HB - head and body length", "FA: forearm length" or "BM = body mass in grams". Do not make a new form. | 81% of the names are exact text of the article. **Open:** 14% are not in the parsed text: the curator's own words (for example, a column name of a database), or text that the PDF parser lost. |
| `verbatimTraitUnit` | The unit as written: mm, g, kHz. `UNITLESS` for a number without a unit (a ratio, an index, a count). `NA` for a trait without a number (a guild, a dental formula). | Consistent after `unitless` → `UNITLESS`. **Open:** a percentage is `NA` in 3 articles and `UNITLESS` in 2 articles. |
| `individualCount` | The number of individuals of the value (n), as the article states it. | **Open:** a value without a range or a dispersion (often one specimen) has `1` in 1,005 rows and no n in 756 rows. |
| `measurementValue_min`, `measurementValue_max` | The range ("min–max"). | Consistent |
| `dispersion` | The SD or SE number, as written. | Some SDs are calculated (removed by the builder). |
| `statisticalMethod` | `SD` or `SE`, only with a `dispersion` value and only if the article states it. | The builder removes a method without a dispersion (473 rows). |
| `verbatimTraitValue` | The reported value (usually the mean), as written. | Consistent |
| `sex` | `Male`, `Female`, `Mixed` or `Unknown`. | **Open:** filled in 20% of the rows. In 31 articles that mention males or females, no row has a sex. |
| `lifeStage` | `Adult`, `Juvenile` or `Subadult`. | **Open:** the same problem as `sex`. One value is `55` (removed by the builder). |
| `measurementDeterminedBy` | The person who took the measurements, if the article states it. | **Open:** 4% filled, some with an ORCID. |
| `verbatimLocality` | The sampling locality, as written. | 78% are exact text of the block; the other values are shorter or changed. |
| `associatedReferences` | `Original study` for the article's own measurements. Else the source that the article cites for the value. | **Open:** "4 references listed" (101 rows); no value in 3,176 rows; the curator changes the citation form ("O. Thomas (1920)" → "Thomas 1920"). |
| `measurementMethod`, `measurementRemarks`, `measurementAccuracy` | Curator columns: the model does not write them (`schema.CURATOR_COLUMNS`). | Mostly not in the text |
| `author` | Always `BioParser`. | Constant |

## 3. When to write no records

- A block without measurements: the model writes `no records`. The model does this correctly in
  all the test blocks without labels (5 of 5).
- A value that is not in the article (a calculation, a value of a supplement that is not parsed):
  no record.
- Statistics that are not trait values (P values, correlations, model coefficients, the variance of a
  principal component): no record.

## 4. How to check a new delivery

1. Build the dataset (`uv run bioparser-build-dataset`). Look at `build_report.json`: the excluded
   articles (`excluded`) and the emptied cells (`cells_not_in_block`). A high count of emptied cells
   in a column shows values that are not in the text.
2. After the training, run `uv run bioparser-evaluate ... --analysis`. The column agreement shows
   the columns in which the model and the labels do not agree. A column with a low agreement can
   show a label rule that is not consistent.

## 5. The rules of the gold set

The gold set (plan v2) has 15 articles that were checked against the PDF pages (the table images
of the parsed files, and the text). Each gold record has its evidence: the cells of its table, or
its sentence. The gold uses these rules. Some rules differ from the delivered labels.
Section 6 (the client decisions of 2026-11-17) changes the rules for the names, sex and life
stage, the source, the rank and the tables of specimens (R3, R4). The gold set must be changed to section 6.

- **R1. Each stated value is a record.** A value that the article states for a specimen or for a
  group is one record, in a table or in the text.
- **R2. A repeat is not a new record.** A sentence that repeats the numbers of a table, and a
  summary table that repeats another table, give no records. The first table is the evidence.
- **R3. Copy, do not calculate.** A table of specimens gives one record for each specimen value. A
  mean, an SD or a range that the article does not state is not a record (the delivered labels
  often have summaries that the curator calculated over specimen columns).
- **R4. Specimens and stated summaries.** If a table states both the specimen values and their
  mean ± SD, both are records.
- **Copy errors of the article as written.** For example a mean that is outside its range. The
  validator can mark such a record.
- **One value of one specimen:** the value only (`verbatimTraitValue`), with `individualCount` 1.
  Not `min` = `max` = the value.
- **Sex and life stage** when the table, its caption or the sentence states them for the values,
  or for each specimen in a list ("adult males"). `Mixed` when the article states one value for
  both sexes. A code that the article does not define (for example "H") gives no sex.
- **Source.** `Original study` for the measurements of the article. Else the citation that the
  table, its caption, a footnote mark or the sentence gives for the values, without the footnote
  mark. A header text that is not a citation ("from literature") stays as written.
- **n** as stated: in the cell, in a column or row of sample sizes, in the header ("n = 13"), or in
  the text. The number of the specimens that a table lists counts as stated.
- **Not records:** descriptions with approximate values ("~4.5 mm"), limits ("shorter than 5 mm",
  ">47 mm"), pelage lengths, and statistics (loadings, distances, tests).
- **Trait names:** the definition of the article (methods, caption or a definition table) in the
  form of the delivered labels. Obvious typos of the labels are corrected.

## 6. The output format (client decisions, 2026-11-17)

On 2026-11-17 the client accepted the rules below. With them, the output follows the ETS standard,
so that the tool works also for other articles and other traits. The output does not copy the
special forms of the delivered TSV files. It uses only the terms that the delivered files use
(about 20), and `scientificName`, `traitName` and `warnings`. Where these rules differ from
sections 2 and 5, these rules apply.

- **Values as stated, with evidence.** Each value is a value that the article states. Each value
  has a reference to its exact place in the article: the page and the table cells, or the
  sentence.
- **Derived values.** A value that the article does not state (for example `taxonRank` from the
  name) comes from a rule or from a taxonomy. If the result is not certain, the row gets a warning
  (`warnings`).
- **Fields with an ETS vocabulary** (`sex`, `lifeStage` and the other fields with a vocabulary):
  write the value that the article states, so that no information is lost. If the value is not in
  the ETS vocabulary, the row gets a warning. The earlier rule (an empty field for a value that is
  not in the vocabulary) is not used.
  A code of the article for a sex or a life stage (`F`, `M`, `♀`, `♂`, `ad.`, `juv.`) is written as
  its ETS word (`female`, `male`, `adult`, `juvenile`). A sample of both sexes has the words of
  the article ("2 females, 1 male", "both sexes"). If the article does not state the sexes, `sex`
  is empty.
- **`taxonRank`** in lowercase, as in the ETS examples: `species`, `genus`, `subspecies`.
- **`statisticalMethod`:** empty if the article does not state the method. Else the words of the
  article (for example `SD`, `SE`, `standard deviation`, `error of the mean`), with the reference
  to its place. Do not write `unspecified`. `individualCount` and `dispersion` are also empty if
  the article does not state them.
- **Citations (the ETS form):**
  - `bibliographicCitation`: one value for the dataset. It is the article that the data comes
    from, as a Harvard citation from the metadata of the article (if time permits).
  - `author`: one value for the dataset. It is the author of the dataset (default `BioParser`).
  - `references` (in each row): the source that the article cites for the value, for example
    "Smith 1990". It is empty if the article cites no source. The delivered files use
    `Original study` for the measurements that the study made. In the ETS form, `references` of
    these rows is empty.
  - The columns of the delivered TSV files can be made from this form: `references` from
    `bibliographicCitation`, and `associatedReferences` from the `references` of the row
    (`Original study` for the measurements of the study).
- **Names:** `verbatimScientificName` as the article writes it (for example "H. sapiens").
  `scientificName` is the accepted name ("Homo sapiens") if it can be found from the text of the
  article or from a taxonomy. Else it is empty. `verbatimTraitName` and `traitName` have the same
  split: the trait name as the article writes it ("HB"), and the accepted name ("head and body
  length") if it can be found.
  - The verbatim trait name of a table is its label without the unit ("FA (mm)": `FA`, unit `mm`).
    Superscripts and subscripts stay as they are written (`CM³L` and `CM₃L` are different traits).
  - `traitName` is the name that the article defines for the trait, without the abbreviation and
    without the description of the measurement. If the label is a full name, it is the same name.
  - A sentence of a species account that does not repeat the name: `verbatimScientificName` is the
    name of the account.
- **Similar to the manual samples.** Where these rules leave a choice, follow the practice of the
  delivered samples (the client, 2026-11-21: "as you see fit, so that the values are similar to
  the samples").
- **Tables of specimens** (this replaces R3 and R4 of section 5). One record for each taxon, trait
  and group (sex, life stage, locality), as in the samples:
  - If the article states a summary (mean, SD, range, n), the record copies it. The values of the
    single specimens of that group give no records.
  - If the article gives only the values of the specimens, code calculates the summary of the
    specimens of each group: the mean, the SD (the sample SD, n - 1), the minimum, the maximum and
    n. The record gets a warning ("calculated from n specimen values"), and its evidence is the
    specimen cells.
  - One specimen gives one record with its value and n = 1.
- **Life stages.** Records for each life stage that the article states (for example adult,
  subadult, juvenile), with `lifeStage` as written. For numbered age classes (for example dental
  age classes 1-6), use only the groups that the article gives for the adults or for all the
  specimens, as in the samples.
- **Supplementary files.** A supplement is part of the input only if it is given with the article.
  Then its values have their evidence in the supplement (the file, the page, the cells). The tool
  does not download supplements.
