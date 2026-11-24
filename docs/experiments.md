# Experiments: the methods and their scores

This file records each method that we tried, its result, and where to find it again. Add a row
when an experiment ends. **The best method is marked with ★.** To go back to a method, use its
commit, its recipe and its adapters (the adapters and the predictions are in `outputs/`, not in git).

## The scores

- **Client rows** (cross-validation): the numbers of the delivered TSV rows of the test articles.
  `numbers` = the numbers with their taxon; `value_lenient` = the values with their taxon and a
  lenient trait name. Command: `bioparser-map-score --predictions FILE --name RUN`.
- **Silver ETS** (cross-validation): the targets of `bioparser-induce` in the words of the article,
  on the tables with a target, in the ETS form of `bioparser-extract`. `value` and `cell` need the
  names of the article; `record_lenient` needs all the fields. Command: `bioparser-map-score
  --predictions FILE --name RUN --silver outputs/mappings/mappings.jsonl`.
- **Gold** (15 articles, checked against the PDFs, `outputs/gold/`): all the levels of the ETS form.
  The gold articles are in no training split and no cross-validation split (protocol v4). The gold
  set is looked at rarely and never used to select a method.
- All the differences use the paired bootstrap over the articles (95% interval).

## Protocols

| Protocol | Articles | Notes |
|---|---|---|
| v10 CV (plans v1-v3) | 104 articles, 5 folds of `configs/cv_folds.json` | The gold articles were in the folds (the gold set was made later). Old parse. |
| CV5-nogold (plan v4) | 89 articles: the same 5 folds without the 15 gold articles | Repaired parse (d8c6f0e). `data/cv5/<data>_f<k>`, `scripts/cv_fold.sh`, `scripts/collect_cv.py`. |

## The current best system

★ **B1** (2026-11-24): the vote of 6 block-model adapters (`outputs/final/v2`: 4B seeds 3407, 3408,
3409; 4B on simulated data, seeds 3407 and 3408; 9B QLoRA seed 3407), 3 of 6 votes, only the
records with evidence, the trait and taxon names of the article (commits `9750810`, `f8eef18`).

    bioparser-extract --articles A.zip ... --models outputs/final/v2/{b4_s3408,b9_s3407,b4aug_s3407,b4_s3407,b4_s3409,b4aug_s3408}/lora_adapter --min-votes 3 --out-dir OUT

Gold: numbers 0.668, value_lenient 0.620, value 0.531, cell 0.490, record_lenient 0.025.

## History

### Plan v1: the block model (v10 CV, client rows)

| Method | numbers | value_lenient | value | Result |
|---|---|---|---|---|
| v10 base, 4B LoRA r16, lr 1e-4, 3 epochs, seed 3407 | 0.630 | 0.497 | 0.314 | baseline |
| v10 base, seed 3408 | 0.673 | 0.537 | 0.346 | a seed alone gives about +0.04 |
| Glossary (definitions of other blocks) | | | | no clear difference: off |
| Simulated examples (augment 2.0), 2 seeds | +0.055 | +0.015 | +0.036 | not clear; fewer invented numbers (4.7% -> 3.3%) |
| GRPO with a sparse reward | | | | failed its go/no-go test |

Noise: one run differs from the next by about +-0.15 value F1 on one fold.

### Plan v2: table mappings (the model writes a mapping, code copies the cells)

| Method | numbers (client rows) | Result |
|---|---|---|
| Mapping SFT v1 | 0.223 (block model 0.646) | too many "records": false |
| Mapping SFT v2 | 0.401 (block model 0.646) | better, still far below |
| Mapping v3, 4B and 9B | 0.502 and 0.404 (block model 0.777; recall 0.39 against 0.82) | stopped: back to the block model |

### Plan v3: the block model with votes (v10 CV, client rows)

| Method | numbers | value_lenient | Result |
|---|---|---|---|
| One seed (104 articles) | 0.628 | 0.492 | |
| Vote of 2 seeds, 2 of 2 | 0.678 | 0.530 | all levels up |
| 9B QLoRA, one seed (4 folds) | 0.662 | | 4B seeds 0.618 / 0.676 on the same articles: not clearly better |
| Vote of 4 (2 x 4B v10, 4B s3409, 9B) | 0.705 | | best single run 0.671 |
| + evidence filter | 0.714 | | +0.009 |
| Round 1: vote of 5 (+4B simulated data), 2 of 5, evidence (folds 0, 2, 4) | 0.760 | 0.611 | vote of 4: 0.747 / 0.597 |
| Round 2: GRPO (fold 0, 54 short blocks, 1 prompt per step, temperature 1.0) | 0.529 | 0.401 | SFT 0.595 / 0.466: rejected (more lines, lower precision) |
| Round 3: vote of 6 (+4B simulated data, seed 3408), 3 of 6 | 0.780 | 0.638 | +0.020 / +0.027, articles 31:9 better: accepted |
| Round 3: vote of 6, 2 of 6 | 0.754 | 0.607 | worse |

### Finals and gold

| System | numbers | value_lenient | value | cell | record_lenient |
|---|---|---|---|---|---|
| v10 one model (CV predictions of the gold articles) | 0.508 | 0.449 | 0.095 | 0.088 | 0.000 |
| B0: vote of 6 (final v2), 3 of 6, evidence | 0.668 | 0.598 | 0.111 | 0.106 | 0.000 |
| ★ B1: B0 + the names of the article | 0.668 | 0.620 | 0.531 | 0.490 | 0.025 |

Gold fields of B1 (the aligned records, the part with the same value as the gold): trait name 0.81
(B0 0.17), traitName 0.64 (0.17), taxon name 0.80 (0.66), scientificName 0.88, locality 0.44, n 0.76,
sex 0.76, life stage 0.75.

Silver ETS (v10 CV, 57 non-gold articles), names of the article, one v10 run: verbatimTraitName
0.27 -> 0.91, traitName 0.33 -> 0.92, verbatimScientificName 0.46 -> 0.90; value F1 0.07 -> 0.72.
With the label fix of commit `2fa2004` (other range marks are values; "kg min" is not a label):
verbatimTraitName 0.935, traitName 0.942, value F1 0.743, cell F1 0.705 (B1 + this fix = B2; the gold
set was not scored again).
Keyed vote (commit `0877fac`, the accepted name as the taxon key of the vote): CV vote of 6 in the
delivered form numbers 0.763 -> 0.764 (no clear difference); kept, it allows members with other
target forms. Rejected: the full name of the model as scientificName when the article gives only the
genus (client rows +0.001; silver scientificName 0.909 -> 0.887, numbers 0.793 -> 0.773).

## Plan v4 (protocol CV5-nogold)

Rows are added when the runs end.

| Id | Method | numbers | value_lenient | silver value | Result |
|---|---|---|---|---|---|
| E0-4B | 4B LoRA, v10 recipe, seeds 3407 and 3408 | | | | running |
| E0-9B | 9B QLoRA, v10 recipe, seeds 3407 and 3408 | | | | running |
