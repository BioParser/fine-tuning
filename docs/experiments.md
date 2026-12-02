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

★ **b4v5** (2026-11-30, plan v5): **one single deployed 4B model** (`Qwen/Qwen3.5-4B`, single `r=32` LoRA
adapter at `outputs/final/b4v5/lora_adapter` and standalone 16-bit checkpoint at
`outputs/final/b4v5/merged_16bit`, 8.5 GiB). Built strictly on non-gold data (`data/final/etsclean_nogold`:
88 non-gold articles, non-destructive PDF-only column purification via `--ets-targets --keep-unlinked-rows`,
`2.0x` augmentation) by Exact Thin QR-SVD merging (`bioparser-soup --method svd --out-rank 32`, mean SVD
energy `0.7594`) of three SWA-averaged views: View 1 weighted SFT v2 (`rtx3090x2_4b_v2.toml`, seed 3407),
View 2 uniform SFT v2 (`rtx3090x2_4b_v2_clean.toml`, seed 3408), and View 3 verified on-policy RFT
(`data/final/etsclean_rft_nogold`, +109 verified zero-hallucination trajectories, seed 3409). Every component
and post-processing flag was selected strictly on 5-fold CV5-nogold (`E23`), and replaced 7-model 4B+9B B3
by the pre-registered rule in `outputs/final/b4v5/gold_look5.sh` (see "Gold look 5").

    # 1. single 4B adapter through one vLLM server (scripts/vllm_server.sh 0 8000 Qwen/Qwen3.5-4B "" --language-model-only)
    uv run --offline python scripts/vllm_extract.py --server http://127.0.0.1:8000 \
        --adapter outputs/final/b4v5/lora_adapter --articles A.zip ... \
        --cache-dir CACHE --samples 8 --min-votes 5 --temperature 1.0 --min-p 0.2 --decision-threshold 0.50
    # 2. article-level sample vote + PDF evidence + names + context fields (from cache)
    uv run --offline bioparser-extract --articles A.zip ... \
        --models outputs/final/b4v5/lora_adapter --expand-samples --min-votes 5 \
        --decision-threshold 0.50 --table-taxa --context-fields --context-vote \
        --cache-dir CACHE --cache-only --out-dir OUT

Gold (15 held-out articles, metric version 2): **numbers 0.716, value_lenient 0.683, value 0.569, cell 0.543,
record_lenient 0.123** (macro: `0.672 / 0.608 / 0.545 / 0.538 / 0.100`). Beat 7-model 4B+9B **B3 now** on all
10 micro and macro gold levels (`+0.037 / +0.036 / +0.030 / +0.034 / +0.092` micro; **3.97x** `record_lenient`)
and beat 6-model **B1** on all levels including statistically significant `value_lenient +0.062 [+0.009, +0.125]`,
at 1/7th the models and zero 9B weights. CV5-nogold (`E23`, 89 client / 57 silver): client micro `0.782 / 0.605`,
client macro `0.711 / 0.488`, silver micro `0.229 rec_len / 0.791 cell / 0.819 val / 0.841 num`.

The previous best, **B3** (2026-11-26, plan v4): the vote of 7 block-model adapters (`outputs/final/v4`: 4B seeds 3407,
3408, 3409; 4B on simulated data, seeds 3407 and 3408; 9B QLoRA seeds 3407 and 3408). Each adapter gives
its sample vote (calibrated decision; greedy + 8 samples, T 1.0, min_p 0.2, 4 of 9 votes; vLLM). Then 4 of
7 votes, only the records with evidence, and the trait and taxon names of the article. It was chosen on
CV5-nogold only (rule 4 of `outputs/cv5/eval_b1s.sh`). It replaced B1 by the rule that was fixed before
the gold look (commit `736c583`; see "The gold look of plan v4").

    # 1. each adapter: its sample vote through a vLLM server (scripts/vllm_server.sh GPU PORT [MODEL] ...;
    #    the 4B adapters on a 4B server, the 9B adapters on a 9B server)
    uv run python scripts/vllm_extract.py --server URL --adapter outputs/final/v4/MODEL/lora_adapter \
        --articles A.zip ... --cache-dir CACHE --samples 8 --min-votes 4
    # 2. the vote of the 7 adapters, from the cache
    bioparser-extract --articles A.zip ... --models outputs/final/v4/{b4_s3408,b9_s3407,b4aug_s3407,b4_s3407,b4_s3409,b4aug_s3408,b9_s3408}/lora_adapter \
        --min-votes 4 --context-vote --cache-dir CACHE --cache-only --out-dir OUT

`--context-vote` (E12) and the extract code after the review (E10) were accepted on CV and checked in gold
look 4 (2026-11-27): the same member outputs give gold numbers 0.679, value_lenient
0.646, value 0.538, cell 0.510, record_lenient 0.031 (metric version 2; the old B3 output: 0.679 / 0.647 /
0.539 / 0.507 / 0.022). No level is clearly worse, so this was the delivered form of B3 (`B3 now`).

Gold: numbers 0.679, value_lenient 0.646, value 0.538, cell 0.510, record_lenient 0.031 (B3 old vs B1: +0.011
[-0.065, +0.082] / +0.027 [-0.045, +0.097]; no level is clearly different). CV5-nogold, delivered form (metric v2):
numbers 0.768, value_lenient 0.569.

Earlier best, **B1** (2026-11-24): the vote of 6 block-model adapters (`outputs/final/v2`: the 7
adapters above without 9B s3408), greedy, 3 of 6 votes, only the records with evidence, the trait and
taxon names of the article (commits `9750810`, `f8eef18`).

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
| B1: B0 + the names of the article | 0.668 | 0.620 | 0.531 | 0.490 | 0.025 |
| plan v4: 4B pair, sample vote, 1 of 2 | 0.727 | 0.695 | 0.581 | 0.542 | 0.013 |
| plan v4: 9B pair, sample vote, 1 of 2 | 0.687 | 0.655 | 0.529 | 0.511 | 0.029 |
| plan v4: 4B aug pair, sample vote, 1 of 2 (reported only) | 0.711 | 0.610 | 0.559 | 0.551 | 0.082 |
| plan v4: 4 models (9B first), sample vote, 2 of 4 | 0.712 | 0.684 | 0.548 | 0.529 | 0.025 |
| B3 now: 7 models, sample vote, 4 of 7 (`--context-vote`, metric v2) | 0.679 | 0.646 | 0.538 | 0.510 | 0.031 |
| plan v5: `b4v5` 1x1 greedy (single 4B, bookkeeping only, metric v2) | 0.656 | 0.627 | 0.526 | 0.499 | **0.135** |
| ★ **b4v5**: single `r=32` 4B (3-view QR-SVD Soup, `1+8 v5`, metric v2) | **0.716** | **0.683** | **0.569** | **0.543** | **0.123** |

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
| E0-4B | 4B LoRA, v10 recipe, seeds 3407 / 3408 (89 articles) | 0.436 / 0.592 | 0.294 / 0.455 | | NO_RECORDS collapse in folds 3 and 4 (see below) |
| E0-9B | 9B QLoRA, v10 recipe, seeds 3407 / 3408 (89 articles) | 0.427 / 0.512 | 0.304 / 0.314 | | NO_RECORDS collapse in folds 3 and 4 |
| E0-4B-cal | E0-4B with the calibrated decision (vLLM), seeds 3407 / 3408 | 0.611 / 0.624 | 0.448 / 0.481 | 0.720 | **accepted**: +0.123 [+0.047, +0.196] numbers against greedy on vLLM (0.430 / 0.560); see "The calibrated decision" |
| E0-4B-vote | E0-4B s3407, calibrated (Platt), greedy + 8 samples (T 1.0, min_p 0.2), vote 4 of 9 (vLLM) | 0.708 (greedy 0.636) | 0.533 (greedy 0.481) | | **accepted**: +0.071 [+0.043, +0.106] (50:17) / +0.052 [+0.026, +0.079] (40:18); see "Selection from several outputs" |
| E2d | keyed_taxon (the taxon in full on each line), 4B s3407, vote 4 of 9 (vLLM) | 0.702 (base 0.708) | 0.494 (base 0.533) | | rejected: -0.006 / -0.039 [-0.067, -0.003] |
| E0-9B-vote | E0 9B s3407, calibrated (Platt), greedy + 8 samples, vote 4 of 9 (vLLM bf16) | 0.694 (greedy 0.640) | 0.499 (greedy 0.464) | 0.736 (greedy 0.684) | the vote helps the 9B too: +0.054 [+0.016, +0.084] / +0.035 [+0.012, +0.056]; against the 4B s3407 vote (0.708 / 0.533 / 0.779): -0.014 [-0.062, +0.046] / -0.033 [-0.096, +0.021] / -0.043 [-0.097, +0.004]: the 9B is not better alone |
| E0-9B-vote s3408 | the same, seed 3408 | 0.671 (greedy 0.597) | 0.465 (greedy 0.413) | | the vote: +0.075 [+0.016, +0.120] / +0.052 [-0.001, +0.091]; the 9B pair: see "Two 9B members" |
| E0, folds 0-2 only | 4B (mean of 2 seeds) against 9B (mean of 2 seeds), 46 articles | 0.702 / 0.691 | 0.474 / 0.443 | 0.793 / 0.734 | 9B not better: numbers -0.011 [-0.062, +0.045], value_lenient -0.031 [-0.082, +0.012]; silver value -0.060 [-0.119, -0.016] (31 articles, sign test 12:12) |
| E4b | GRPO on the best 4B (4B aug s3407, 5 folds): only the blocks with records, the outputs after "ref=", 8 outputs at T 1.0 / min_p 0.2, one pass, lr 1e-5; vote 4 of 9 | 0.750 (SFT 0.767) | 0.539 (SFT 0.567) | 0.794 (SFT 0.800) | **rejected**: -0.017 [-0.041, +0.009] / -0.028 [-0.099, +0.064]; silver record_lenient -0.078 [-0.164, -0.010]; see "E4b" |
| E6a | the species of a table value from the labels of its cells (`--table-taxa`), variant 2: only a taxon that is not in the table; the best 4B alone, delivered form | 0.739 (without 0.748) | 0.462 (0.468) | 0.811 (0.804) | not accepted: client rows -0.009 [-0.023, +0.003] / -0.006; silver numbers +0.008 [+0.001, +0.019]; see "E6" |
| E7 | the vLLM paths force only the token "ref" after the decision, not "ref" and "=" (a fault of the review, commit `b0e5825`); the best 4B alone, raw names | 0.757 (vote; before 0.767), greedy 0.735 (0.712) | 0.569 (0.567), greedy 0.551 (0.536) | 0.814 (0.815) | **kept** (a fault fix; the rule: kept unless the vote is clearly worse): vote -0.010 [-0.020, +0.001] / +0.003; greedy **+0.022 [+0.003, +0.046]** / +0.015; see "E7" |
| E8 | the tables of the input in the form "labeled" / "expanded" (`--table-form`, commit `880a14a`), the best 4B recipe trained again (5 folds), vote 4 of 9 | 0.768 / 0.760 (HTML 0.757) | 0.563 / 0.584 (0.569) | 0.812 / 0.810 (0.814) | **not accepted**: no interval above 0; silver record_lenient -0.043 [-0.108, -0.003] / -0.037 [-0.090, +0.000]; see "E8" |
| E9 | metric version 2 of value_lenient (commit `7e91145`): a unit in brackets is not an abbreviation, a dash needs spaces | (no change) | B3 CV 0.494 -> 0.523 | | the scorer; all the systems +0.03 to +0.04, the same ranking; see "E9" |
| E10 | the extract code after the review (the same 7 member outputs of B3) | 0.749 (x7m4 0.739): **+0.010 [+0.001, +0.024]** | 0.554 (0.523): **+0.030 [+0.009, +0.062]** | 0.822 (0.818) | **better** (the faults of the review); see "E10" |
| E11 | sex, lifeStage, statisticalMethod from the evidence (`--context-fields`), best 4B / B3 | (no change) | (no change) | (no change) | not accepted: silver record_lenient -0.006 / +0.026 (no interval above 0); silver cell +0.010 / +0.007 (sign test p < 0.001); an option |
| E12 | the vote of the context fields over the 7 members of B3 (`--context-vote`, commit `babf031`) | (no change) | (no change) | (no change) | **accepted**: silver record_lenient 0.045 -> 0.082, **+0.036 [+0.001, +0.088]** (5:0), cell **+0.009 [+0.005, +0.014]** (27:4); see "E12" |
| E5b-aug | 4B on simulated examples (augment 2.0, the recipe of B1), seeds 3407 / 3408, calibrated, vote 4 of 9 | 0.767 / 0.749 (greedy 0.712 / 0.686) | 0.567 / 0.543 (greedy 0.536 / 0.527) | | **accepted for the 4B**: the mean of 2 seeds against the 4B: +0.064 [+0.007, +0.118] (55:25) / +0.031 [-0.062, +0.108]; see "The models of B1 with the sample vote" |
| E5b-s3409 | 4B s3409, calibrated, vote 4 of 9 | 0.679 (greedy 0.576) | 0.508 (greedy 0.430) | | a member of B1 |
| E5b-vote7 | the 7 models (B1 + 9B s3408), each vote 4 of 9, then 4 of 7 votes, delivered form | 0.739 | 0.494 | 0.797 | **the final system of plan v4** (rule 4 of eval_b1s.sh); against the 4B pair: +0.037 [+0.005, +0.059] / +0.023 [-0.006, +0.041] |

**The NO_RECORDS collapse (found 2026-11-24 in E0).** The blocks with target rows that a run calls
NO_RECORDS ("no records"), for each fold (of 19, 20, 19, 32 and 38 such test blocks):

| Run | f0 | f1 | f2 | f3 | f4 |
|---|---|---|---|---|---|
| 4B s3407 | 4 | 1 | 1 | 32 | 38 |
| 4B s3408 | 4 | 1 | 1 | 32 | 0 |
| 9B s3407 | 2 | 0 | 1 | 32 | 38 |
| 9B s3408 | 4 | 1 | 1 | 32 | 27 |

Cause (measured with the first-token probability of "no" through the vLLM server): the first answer
token is the decision ("ref" for records, "no" for NO_RECORDS). The SFT loss is the mean over all
the target tokens of a step (about 16,000), so the decision of each example is one of these tokens
and is barely trained. It drifts with small changes of the data. In fold 3 the mean P("no") on the
training blocks with records goes from 0.11 (the base model with the prompt) to 0.33 (epoch 2) and
0.93 (epoch 3): the adapter calls all its own training blocks NO_RECORDS. The v10 adapter of the same
fold gives 0.09. Not the cause: the parse (the v10 adapter on the new text: 5 of 32), the label masking
(all examples train "<think>...</think>ref=" or "...no records"), the loss normalization (the trainer
passes num_items_in_batch), the packages (installed 2026-11-19, before both). Even the final v2
members (trained on these blocks) have a mean P("no") of 0.12 to 0.38 on their own training blocks
with records. Fix: the decision loss (`decision.py`, `bioparser-train --decision-weight`).

Decision loss, weight 0.01 (W=1 gives a gradient norm of 32 against about 0.1 of the SFT, so the clip
and AdamW would slow the content learning): the decision loss of fold 3 falls from 2.2 to about 0.003,
the gradient norm stays 0.05-0.7. Fold 3 (vLLM predictions for both runs):

| Fold 3 (26 articles) | row blocks called empty (test) | own training row blocks called empty | numbers | value_lenient | silver value |
|---|---|---|---|---|---|
| E0 4B s3407 | 32 of 32 | 96 of 96 | 0.000 | 0.000 | 0.000 |
| decision weight 0.01, s3407 | 4 of 32 | 0 of 96 | 0.391 | 0.261 | 0.534 |

Other folds (vLLM; A = the mean of the E0 seeds where E0 is healthy):

| Fold | E0 | decision weight 0.01 | Result |
|---|---|---|---|
| f4 (17 articles) | s3407 0.000 / 0.000; s3408 0.583 / 0.524 | 0.486 / 0.255 | rescued against s3407 (16:0); against s3408 -0.098 numbers, articles 7:9. 053 (25% of all client rows): the first trait name "kg min" in all 17 blocks, value_lenient 0 (the delivered form does not repair it) |
| f0 (15 articles) | 0.533 / 0.408 | 0.500 / 0.371 | -0.033 [-0.098, +0.029], articles 4:7 |
| f1 (16 articles) | 0.723 / 0.501 (seeds 0.726, 0.721) | 0.626 / 0.364 | -0.097 [-0.185, -0.020], articles 3:11: a content cost (070#3 stops after 30 of 202 lines; 139: more wrong values and groups) |

(numbers / value_lenient.) All folds, decision weight 0.01 against the mean of the E0 seeds (vLLM):
f2 +0.008 / -0.058; folds 0-2 (46 articles) numbers -0.047 [-0.108, +0.010] (articles 11:27, p 0.014),
value_lenient -0.082 [-0.154, -0.014]; all 89 articles numbers +0.030 [-0.030, +0.119] (articles 49:28,
p 0.022), value_lenient -0.059 [-0.152, +0.069].

The cost is recall: on the 49 test blocks where all three runs write rows, the output has 0.83 times
the target lines with the decision loss, 1.18 times without it (both E0 seeds); 9 blocks with less than
half of the target lines against 3 and 4 (070#3: 30 of 202 lines). The first trait name is not worse
(right in 0.71 of the blocks against 0.65 and 0.63). The decision loss falls in all folds (last third
of the training 0.05-0.20) but dominates the gradient early (first third 0.46-0.57; RMS gradient norm
0.34-0.36 against 0.11-0.29 without it). Two possible causes: the decision "records or not" at the
first token is like the decision "more records or stop" at each line end, so its weight makes the
model stop sooner; or the larger gradients (the second moment of AdamW) slow the content learning.

Weight 0.003: fold 3 numbers 0.502 / value_lenient 0.323 (weight 0.01: 0.391 / 0.261); fold 1 0.633 /
0.432 (E0 0.723 / 0.501; weight 0.01 0.626 / 0.364), output 0.91 times the target lines (weight 0.01:
0.90). The cost does not fall with the weight: rejected as the fix.

**The calibrated decision (commit `a2eb65c`).** An adapter with the drift still ranks the blocks:
P("no") of E0 4B s3407 fold 3, test blocks with rows median 0.941, without rows 0.993 (training blocks
0.937 and 0.992). So each adapter gets a threshold from its own training blocks
(`bioparser-calibrate`, `decision.calibrated_threshold`: the most right decisions, not under 0.5,
because a missed block with records costs more than records of an empty block). Test blocks, E0 4B
s3407: fold 3 threshold 0.967: 25 of 32 blocks with records kept (0 at 0.5), 23 of 23 empty; fold 4
threshold 0.986: 36 of 38 and 13 of 14 (0 of 38 at 0.5); fold 1: as at 0.5. Without the floor, fold 0
gets 0.345 and two more blocks with records become NO_RECORDS. Forcing "ref=" for all blocks (no
threshold): fold 3 numbers 0.510 (better than the decision loss, +0.120 [+0.040, +0.201]), but fold 1
0.644 against 0.726 (records for 13 of 14 empty blocks): the threshold is needed.

The empty test blocks stay NO_RECORDS (23 of 23). The v10 runs on the same 26 articles: numbers 0.616
and 0.580 (other parse, gold articles in the training data, HF inference): fold 3 still has content
errors in a few articles (121: an output with a loop in one line; 041: another group of the table).

All 5 folds, E0 4B, both seeds, vLLM (`vllm_predict.py --calibrate-on`; thresholds s3407: 0.5, 0.5,
0.5, 0.970, 0.988; s3408: 0.5, 0.614, 0.5, 0.992, 0.581):

| E0 4B, 89 articles (vLLM) | numbers | value_lenient | silver value (57 articles) |
|---|---|---|---|
| greedy (seeds 3407 / 3408) | 0.430 / 0.560 (mean 0.495) | 0.294 / 0.446 (0.370) | 0.594 |
| calibrated decision (seeds 3407 / 3408) | 0.611 / 0.624 (mean 0.618) | 0.448 / 0.481 (0.465) | 0.720 |
| difference | +0.123 [+0.047, +0.196], articles 48:15 | +0.094 [+0.027, +0.158], 40:11 | +0.126 [+0.030, +0.243] |

For each fold (numbers): f0 -0.031, f1 -0.038, f2 +0.000, f3 +0.539 (23:0 articles), f4 +0.329 (16:0).
On folds 0-2 the threshold is 0.5 (one is 0.614) and no decision changes; the small differences are
vLLM noise: the greedy text of the same adapter changes with the other requests on the server (here
the GRPO samples), for example the author order of the reference ("Benda, P., Uvizl, M." against
"Uvizl, M., Benda, P."); 15-20 of 28-34 blocks keep the same text. The same adapter and rule on a
server without other load: fold 0 numbers 0.483 and 0.508. **Accepted: the calibrated decision is the
default of all the runs from now on** (`scripts/cv_fold.sh` runs `bioparser-calibrate` after the
training).

Where the calibrated E0 4B loses (pooled numbers facts): precision 0.58-0.60, recall 0.64-0.66. The
training targets as the output (the "oracle") get numbers 0.974 and value_lenient 0.974 on the client
rows, so the errors are model errors. Fold 0 examples: a block with 101 target lines called NO_RECORDS
by both seeds (171, P("no") 0.62 and 0.69: above the threshold of a healthy fold); early stops with the
same line count in both seeds (132: 54 of 106 lines; 081: 20 of 59); one taxon for all 239 rows of 012
(seed 3407 keeps the ditto `taxon="`; seed 3408 gets the taxa); the provisional names of the table
("Soriculus sp. 1") where the client rows have the species names (033, both seeds).

**The inference engine.** The vLLM server (`scripts/vllm_predict.py`) and the HF inference
(`bioparser-predict`) give the same text for most blocks, but the scores of the same adapters differ:
E0 4B, folds 0-2, numbers 0.671 (vLLM) against 0.702 (HF), [-0.073, +0.005], articles 7:20;
value_lenient 0.470 against 0.474. A few articles change much (a greedy path goes apart early: 016
-0.508 for s3408). The two engines use other kernels (for example the fused gated norm of the linear
attention in vLLM), so a near tie can go the other way; the cause of the small mean difference is not
measured. Rule: the runs of a comparison use the same engine.

**E4: GRPO with 8 samples (vLLM server, `bioparser-grpo-vllm`, commit `a6b1d76`).** From E0 4B s3407
fold 0: 38 steps of 4 training blocks, 8 samples each, temperature 0.8, lr 5e-6, mean-only advantages,
DAPO token loss, no KL; 2 h 12 min on both GPUs (the server on one, the trainer on the other). The
mean reward of the samples does not go up (steps 1-10 0.62, 11-19 0.68, 20-29 0.58, 30-38 0.60; best
of 8: 0.81, 0.83, 0.74, 0.75). Fold 0 test, vLLM, calibrated decision, against the E0 adapter on the
same server without other load (numbers 0.508, value_lenient 0.381):

| Fold 0 (15 articles) | numbers | value_lenient | silver value | fitted threshold |
|---|---|---|---|---|
| E0 4B s3407 | 0.508 | 0.381 | 0.545 | 0.360 |
| GRPO step 19 | 0.520 (+0.012 [-0.014, +0.050]) | 0.372 (-0.010) | 0.577 (+0.032) | 0.686 |
| GRPO step 38 | 0.504 (-0.004 [-0.049, +0.044]) | 0.363 (-0.018) | 0.579 (+0.034) | 0.876 |

The differences are inside the vLLM noise (the same E0 adapter: 0.483 and 0.508). GRPO moves the
decision toward NO_RECORDS (the fitted threshold 0.36 -> 0.69 -> 0.88; the training set has the empty
blocks and the blocks with records; the cause is not measured). The calibrated decision corrects it.
**Not continued**: no gain on the client rows, and one fold costs 2.2 hours of both GPUs.

**The decision threshold: a logistic fit (commit `4e31c15`).** The first rule (the threshold with the
most right decisions on the training blocks, the middle one of the ties) is not stable: on E0 4B fold 0
two separate ranges, (0.345, 0.373) and (0.615, 0.644), have about the same accuracy, so a small change
of the probabilities (vLLM noise) moves the threshold from 0.36 (two runs) to 0.63 (a third run). Block
171#2 (101 target lines, P("no") 0.617) changes side with it: greedy fold 0 numbers 0.508 against 0.544.
`decision.platt_threshold` fits P(no records) on logit P("no") with all the training blocks (Platt
scaling, with Platt's targets). On the probes of E0 4B s3407: fold 0 0.43 (floor: 0.5), fold 1 0.43
(0.5), fold 3 0.979 (first rule 0.970), fold 4 0.990 (0.987). On the test blocks it keeps more blocks
with records (fold 3: 27 of 32 against 25; fold 4: 38 of 38 against 37) and as many empty blocks (23 of
23; 12 of 14). bioparser-calibrate keeps the probe in the adapter ("probe"), so a later rule needs no
GPU. The runs before 2026-11-25 06:20 used the first rule.

**Selection from several outputs (MBR; commit `3f0c0e2`).** For each block with records, the greedy
output and 8 samples (vLLM); `selection.mbr_index` selects the output with the highest summed agreement
with the others (agreement = the GRPO reward with the other output as the target); the vote keeps the
values that k of the 9 outputs give. All variants of a row come from one samples file (the same engine
state). E0 4B s3407, fold 0 (15 articles), numbers / value_lenient against the greedy output of the file:

| Fold 0 | T 0.7 | T 1.0, min_p 0.2 |
|---|---|---|
| greedy | 0.544 / 0.408 | 0.549 / 0.412 |
| one sample | -0.194 / -0.157 | -0.077 / -0.063 |
| MBR (greedy and 8 samples) | +0.020 / +0.014 | **+0.058 [+0.008, +0.116] / +0.042 [-0.001, +0.085]**, articles 5:0 |
| MBR (8 samples) | +0.053 / -0.036 | +0.052 / +0.031 |
| vote, 2 of 9 | +0.016 / -0.008 | -0.004 / -0.017 |
| vote, 3 of 9 | +0.045 / +0.013 | +0.054 / +0.023 |
| vote, 5 of 9 | -0.013 / -0.011 | +0.005 / -0.009 |

Without min_p a sample stops early (660 records against 915 of greedy): a small P(end) at each line end
is never the greedy choice, but over 100 lines a sample takes it once. min_p 0.2 (no token under 0.2
times the most probable token) removes these tails and keeps the real near ties.

The same settings again with the Platt threshold (run `sq`; fold 0 threshold 0.5, so 3 blocks fewer
with records than in the run above): fold 0 MBR -0.010 / -0.030, vote 3 of 9 +0.028 / -0.001. MBR is
not stable on fold 0: it loses where most candidates have the ditto collapse (below; 012#2: 5 of 9
candidates with one taxon, F1 0.00-0.08 against the block target; the others 0.28-0.48). Fold 4 (17
articles): MBR +0.087 [-0.007, +0.245] / +0.081 [+0.007, +0.202] (articles 8:1); vote 3 of 9 +0.100
[+0.030, +0.257] (articles 14:2) / +0.058 [+0.010, +0.197]. Folds 0 and 4 (32 articles), vote 3 of 9
against greedy: **numbers 0.573 -> 0.656, +0.083 [+0.032, +0.172], articles 20:5 (p 0.004);
value_lenient 0.498 -> 0.543, +0.045 [+0.008, +0.121]**; silver value +0.121 [+0.019, +0.289]. k = 3 was
chosen on fold 0 before fold 4; folds 1-3 are the check (running). The cost: 8 samples for each block
with records (fold 4: 55 minutes on the server against about 10 for greedy).

**The ditto collapse.** In 25 of 174 test blocks with two or more taxa (both seeds), the output has one
taxon for all its rows: after the first line the model writes the ditto `taxon="` (the value of the
line above) on each line. Examples: 053 (blocks with 150-200 taxa and separate Genus and Species
columns; the values are right, the taxon is the first one for all rows; 053 has 25% of all the client
rows), 012 seed 3407 (239 rows of "Uropsilus fansipanensis"), 145, 088, 013, 026. Without the taxon key
the numbers F1 is about 0.10 higher (0.575 -> 0.687 and 0.604 -> 0.703 as the mean of the articles), so
the taxon is a large part of the errors. Test (running): the ditto token (`="`, one token) forbidden at
the decoding (`vllm_predict.py --no-ditto`, logit bias -100); if it helps, targets without the taxon
ditto are the training fix.

**E2d: the format keyed_taxon (the taxon in full on each line; commit `c8f3246`), 4B s3407, vLLM,
Platt, greedy and 8 samples (run `b4ktx`; the base: run `sq` of E0 4B s3407 with the same settings).**
Partial results (numbers / value_lenient):

| Fold | base greedy | keyed_taxon greedy | base vote 4 of 9 | keyed_taxon vote 4 of 9 |
|---|---|---|---|---|
| f0 (15 articles) | 0.508 / 0.384 | 0.635 / 0.469 (+0.128 [-0.009, +0.316], 7:2) | 0.546 / 0.390 | 0.619 / 0.444 |
| f1 (16 articles) | 0.752 / 0.530 | 0.665 / 0.479 (-0.087 [-0.169, +0.013], 5:8) | 0.791 / 0.566 | 0.715 / 0.516 |
| f0+f1 | 0.654 / 0.471 | 0.652 / 0.475 (-0.002) | 0.695 / 0.497 | 0.675 / 0.486 (-0.020) |

The format removes the target error: 012 (783 client facts) 0.082 -> 0.804 (base: one taxon for all
rows). The losses on fold 1 are other choices of the run: 146#1 "Oecomys jamari" without the "sp.
nov." of the client rows (30 rows), 067#3 fewer rows (176 against 220 target rows). All 5 folds (89 articles), keyed_taxon against base: greedy numbers -0.016 [-0.060, +0.031] /
value_lenient -0.039 [-0.077, +0.010]; vote 4 of 9 -0.006 [-0.041, +0.023] / -0.039 [-0.067, -0.003]
(f2 -0.024 / -0.045, f3 -0.046 / -0.064, f4 +0.034 / -0.049). **Rejected: the base format (keyed)
stays.** The fold-3 adapter of keyed_taxon also drifts toward NO_RECORDS (threshold 0.982): the drift
comes from the fold-3 data, not from the format. The decoding test (the ditto token forbidden, E0 adapter): in 012#2 and 063#2 all 9 outputs
have the right taxa (before: 7 of 9 and 2 of 9 with one taxon), but fold 0 greedy +0.002 / -0.036
(the ban also forces trait, locality and source in full); stopped after fold 0.

Sample vote, fold 1 (the first fold after the choice of k): vote 3 of 9 +0.027 [-0.014, +0.066] /
+0.029; vote 4 of 9 +0.040 [+0.004, +0.071] / +0.036 [+0.004, +0.068]; MBR +0.030 / +0.029.

**The 9B on the vLLM server (GPU 0, port 8002).** `scripts/vllm_server.sh 0 8002 Qwen/Qwen3.5-9B
c202236235762e1c871ad0ccb60c8ee5ba337b9a --language-model-only --gpu-memory-utilization 0.95
--max-num-seqs 32`: bf16 weights 19.3 GB, KV cache 94,029 tokens (2.9 requests of 32,768 tokens); the
default max_num_seqs 256 fails (142 state blocks of the linear-attention layers). The image has no
bitsandbytes, so the QLoRA adapters run on the bf16 base. E0 9B s3407 fold 0, calibrated greedy: 573 s
for 28 blocks; numbers 0.604 / value_lenient 0.450 (HF, threshold 0.5: 0.554 / 0.441; 4B greedy of the
same settings 0.508 / 0.384). With --quantization fp8 (weights only): KV cache 280,665 tokens, 430 s,
numbers 0.575 / 0.440 (-0.029 against bf16), 14 of 28 blocks with the same text, the fitted threshold
0.609 against 0.545: the comparisons use bf16.

**4B against 9B, E0 seed 3407, vLLM bf16, Platt, greedy** (9B thresholds: f0 0.545, f1 0.658, f2
0.631, f3 0.985, f4 0.986), folds 0, 1, 2, 4 (63 articles; fold 3 of the 4B is running again): numbers
0.652 (4B) / 0.683 (9B), +0.030 [-0.033, +0.127], articles 28:20; value_lenient 0.503 / 0.502, -0.001
[-0.056, +0.055]; silver value 0.741 / 0.739 (42 articles). No clear difference, as with HF on folds
0-2. The 9B costs about two times the GPU time in training and in inference.

**The sample vote on all 5 folds (E0 4B s3407, vLLM, Platt; 89 articles; run `sq`).** Numbers /
value_lenient against the greedy output of the same runs (0.636 / 0.481):

| Selection | numbers | value_lenient |
|---|---|---|
| vote 3 of 9 (chosen on fold 0) | 0.692, +0.056 [+0.025, +0.091], articles 49:22 | 0.511, +0.031 [+0.008, +0.058] |
| **vote 4 of 9** | **0.708, +0.071 [+0.043, +0.106], 50:17** | **0.533, +0.052 [+0.026, +0.079], 40:18** |
| vote 5 of 9 | 0.699, +0.063 [+0.032, +0.100] | 0.523, +0.042 [+0.013, +0.074] |
| MBR | 0.681, +0.044 [+0.009, +0.081] | 0.513, +0.032 [-0.001, +0.062] |

k = 4 was preferred after folds 0 and 4; on the folds after that choice (1-3, 50 articles) vote 4
against vote 3: +0.019 [-0.002, +0.035] (26:13) / +0.016 [+0.005, +0.027] (24:10), and vote 4 against
greedy +0.051 [+0.026, +0.075] / +0.033 [+0.012, +0.053]. **Accepted: greedy + 8 samples, 4 of 9
votes** (`scripts/vllm_predict.py --samples 8 --temperature 1.0 --min-p 0.2`, `scripts/select_samples.py
--method vote --min-votes 4`; for articles `scripts/vllm_extract.py`). The cost: 8 samples for each
block with records, about 5 times the server time of greedy.

E0 9B s3407 greedy on all 5 folds (same settings): numbers 0.641 against 0.636 of the 4B (+0.004
[-0.049, +0.087], 36:31), value_lenient 0.463 against 0.481 (-0.017 [-0.078, +0.036]).

**The vote of the context fields (`selection.vote_context`, `select_samples.py --context`).** In the
facts with 4 or more of 9 votes, the outputs often have other context fields (E0 4B s3407: locality
82%, life stage 65%, reference 46%, sex 43% of the facts). With context, each kept record takes the
field of most records of the outputs with the same taxon, trait and value. All folds, against vote 4
of 9: client record_lenient +0.004 [+0.000, +0.011] (6:1), cell -0.000; silver record_lenient +0.005
[+0.000, +0.015], cell +0.003 [+0.000, +0.006] (15:6, p 0.078); the value levels do not change. Below
the bar of the protocol: **not accepted** (an option, off by default).

**Two members with the sample vote (E0 4B s3407 and s3408, all folds; `outputs/cv5/eval_members.sh`).**
s3408: greedy 0.626 / 0.482 -> vote 4 of 9 0.680 / 0.515 (+0.054 [+0.022, +0.079] / +0.034 [-0.001,
+0.060]). The vote of the two members (each with its sample vote), numbers / value_lenient:

| System | numbers | value_lenient |
|---|---|---|
| one member (mean of s3407 and s3408) | 0.694 | 0.524 |
| **1 of 2, with evidence (the union)** | **0.711** (+0.017 [-0.002, +0.035], 44:31) | **0.530** (+0.006 [-0.004, +0.018]) |
| 2 of 2, with evidence | 0.695 | 0.524 |
| pooled block vote, 8 of 18 outputs | 0.693 | 0.518 |
| one member, greedy (mean of the seeds) | 0.631 | 0.481 |

The union against greedy: +0.080 [+0.045, +0.106] (54:19) / +0.049 [+0.020, +0.069] (45:21); silver
levels as one member (cell -0.008 [-0.022, +0.004]). A second member adds little to the sample vote, but
the union is not worse than the better seed (+0.003 / -0.003), so it is the choice for the finals: two
members, each with the vote of 9 outputs, then `bioparser-extract --min-votes 1` (evidence, names).

**Two 9B members with the sample vote (E0 9B s3407 and s3408, all folds; `eval_members.sh m9b`).**
s3408: greedy 0.597 / 0.413 -> vote 4 of 9 0.671 / 0.465 (+0.075 [+0.016, +0.120] / +0.052 [-0.001,
+0.091]); s3407: 0.640 / 0.464 -> 0.694 / 0.499. The vote of the two 9B members (raw names, with
evidence), against the s3407 vote:

| System | numbers | value_lenient |
|---|---|---|
| one member, vote 4 of 9 (s3407 / s3408) | 0.694 / 0.671 | 0.499 / 0.465 |
| 1 of 2, with evidence (the union) | 0.697 (+0.003 [-0.016, +0.032], 27:31) | 0.489 (-0.010 [-0.020, +0.002]) |
| 2 of 2, with evidence | 0.667 (-0.027 [-0.078, +0.008]) | 0.481 (-0.018 [-0.071, +0.019]) |
| pooled block vote, 8 of 18 outputs | 0.697 | 0.503 |

The 9B pair is below the 4B pair in the same form (union 0.697 / 0.489 against 0.711 / 0.530).

**The 9B as a third vote member (pilot, 2026-11-25; raw names, `bioparser-ensemble --evidence`).** The 4B
pair (s3407, s3408) and the 9B s3407, each with the vote of its 9 outputs, then the vote of the 3
models with evidence. Against the 4B union (1 of 2: numbers 0.711, value_lenient 0.530):

| System (89 articles) | numbers | value_lenient | silver value | silver cell |
|---|---|---|---|---|
| 4B union (1 of 2) | 0.711 | 0.530 | 0.773 | 0.717 |
| 3 models, 1 of 3 | 0.711 | 0.534 | 0.769 | 0.713 |
| **3 models, 2 of 3** | **0.734** (+0.024 [+0.010, +0.034], 41:18) | **0.550** (+0.020 [+0.009, +0.030], 37:14) | 0.787 (+0.013 [+0.002, +0.027]) | 0.732 |

The 9B is not better alone, but it makes other errors than the 4B, so a value that a 4B and the 9B
both give is more often right. The member order matters: vote_values takes each kept value from the
first run that gives it, with the other fields of that record (taxon and trait name, unit, sex, life
stage, locality). The 9B first (2 of 3): client value_lenient -0.032 [-0.084, +0.002] (articles 30:27;
three articles lose most: 168, 114, 116), silver cell +0.022 [+0.006, +0.042] (32:9), client
record_lenient 0.055 -> 0.103 (10:2). The loss is the raw trait names: the 9B writes "FA (forearm
length)", and evaluate.trait_keys reads this form as the name "fa", not as the abbreviation FA (a gap of
the diagnostic metric; the delivered output replaces the name with the label of the article, so only 7
of 7,440 delivered records of the 4B union have this form). The choices for the gold look therefore use
the delivered form (`--extract-form`, the same article_items as bioparser-extract): see "The final
vote" below.

In the delivered form (`bioparser-ensemble --extract-form`, the records of bioparser-extract), 3 models,
2 of 3, against the 4B union: client numbers 0.718 against 0.703 (+0.015 [-0.008, +0.030], articles
36:20), silver value +0.012 [+0.002, +0.024], silver numbers +0.028 [+0.003, +0.072]. 9B first against
4B first: client numbers -0.002, client value_lenient -0.030 [-0.082, +0.010] (26:23), client
record_lenient +0.048 (10:2), silver cell +0.022 [+0.006, +0.040] (32:9). The delivered form writes the
trait labels of the article and the client rows have the names of the curator, so the client
value_lenient of the delivered form is lower by design (4B union 0.471 against 0.530 with the raw
names); the silver levels measure the names of the delivered form.

**Plan v3 against plan v4 on the same articles (2026-11-25).** The vote of 6 of plan v3 (`vote6e3`: 3 of
6, evidence, raw names; the v10 CV runs, which had the gold articles of the other folds in their
training data and used the HF inference) on the 47 non-gold articles of folds 0, 2, 4: numbers 0.776,
value_lenient 0.625. The 4B union of plan v4: 0.728 / 0.558 (-0.047 [-0.086, +0.009] / -0.067
[-0.115, -0.003]); 2 x 4B + 9B, 2 of 3: 0.754 / 0.580 (-0.021 [-0.056, +0.028] / -0.045 [-0.086,
+0.011]). The vote of more and different models (plan v3) and the sample vote (plan v4) are separate
gains, so the next step is the 6 models of B1, each with the sample vote, on
CV5-nogold (`outputs/cv5/overnight_gpu.sh`, `outputs/cv5/eval_b1s.sh`; the rules are in its header).

**The untrained baseline (2026-11-25).** The block model was never scored without fine-tuning before (the
zero-shot test of plan v2 was the mapping task, and it had a prompt fault). The untrained models run on CV
with the prompts of the trained runs (`vllm_predict.py --no-adapter`, commit `baf5550`; greedy, no
decision threshold; `outputs/cv5/untrained<size>_f<k>`). The untrained 9B does not write the layout of the
prompt ("One line per record ... separate the fields with one TAB"): it writes one field on each line
(106,003 field lines, no TAB in 202 blocks; 51 blocks "no records", 34 blocks stop at the token limit).
The parser reads each line as one record, so all its scores are 0. For the record, a copy with the field
lines of each record put on one line (`outputs/cv5/untrained_repair.py`; `untrained9bfix`) measures the
content apart from the layout. Raw names, 89 articles (silver: 57):

| System | numbers | value_lenient | silver value | silver cell | silver record_lenient |
|---|---|---|---|---|---|
| untrained 9B, as delivered | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| untrained 9B, layout repaired | 0.246 | 0.184 | 0.206 | 0.248 | 0.019 |
| E0 9B s3407, greedy | 0.640 | 0.464 | 0.684 | 0.665 | 0.114 |
| E0 9B s3407, vote 4 of 9 | 0.694 | 0.499 | 0.736 | 0.714 | 0.122 |
| untrained 4B, as delivered | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| untrained 4B, layout repaired | 0.007 | 0.001 | 0.000 | 0.000 | 0.000 |
| E0 4B s3407, greedy | 0.636 | 0.481 | 0.723 | 0.687 | 0.058 |
| E0 4B s3407, vote 4 of 9 | 0.708 | 0.533 | 0.779 | 0.724 | 0.055 |

Fine-tuning against the repaired untrained 9B: numbers +0.393 [+0.297, +0.512] (articles 71:7),
value_lenient +0.280 [+0.193, +0.364] (64:6), silver cell +0.417 [+0.296, +0.537] (greedy); with the
sample vote +0.448 [+0.361, +0.549] / +0.315 [+0.222, +0.396] (`outputs/cv5/cmp_untrained/`).

The untrained 4B (2026-11-26) follows the layout less. Of its 202 blocks, 78 have TAB columns without keys
(8,257 lines), 47 have only text, 72 are "no records", and only 5 have keys (4,868 field lines, with or
without spaces at the "=", and 137 records with keys); 46 blocks stop at the token limit. The repair now
also reads "key = value" (the copy of the 9B does not change: the files are the same). It can only help
the 5 blocks with keys, so the 4B stays at about 0. The columns without keys are not repaired: their order
is not the order of the prompt, and a guess of the order is not a measurement. Fine-tuning against the
repaired untrained 4B: numbers +0.630 [+0.559, +0.683] (articles 80:0), value_lenient +0.479 [+0.381,
+0.553] (68:0) (greedy); with the sample vote +0.701 [+0.634, +0.749] / +0.531 [+0.426, +0.607].
Without fine-tuning, the 9B is better than the 4B (layout repaired: numbers 0.246 against 0.007), but
neither model gives a usable output (0.000 as delivered). After fine-tuning, the two sizes are at the same
level (the 4B against 9B comparisons below).

**The final vote in the delivered form (2026-11-25 22:47; `outputs/cv5/eval_final_x.sh`, the rules were
fixed before the run).** All the systems in `--extract-form` (the records of bioparser-extract: the vote,
the evidence, the trait and taxon names of the article); client rows on the 89 articles, silver on the 57
articles with a target table:

| System | client numbers | client value_lenient | silver value | silver cell | silver record_lenient | records |
|---|---|---|---|---|---|---|
| 4B pair, 1 of 2 (the union) | 0.703 | 0.471 | 0.781 | 0.725 | 0.052 | 12,682 |
| 4B pair, 2 of 2 | 0.683 | 0.460 | 0.780 | 0.731 | 0.057 | 9,910 |
| 9B pair, 1 of 2 (the union) | 0.683 | 0.432 | 0.753 | 0.729 | 0.119 | 12,279 |
| 9B pair, 2 of 2 | 0.663 | 0.426 | 0.689 | 0.671 | 0.094 | 8,762 |
| 4 models, 4B first, 1 of 4 | 0.691 | 0.466 | 0.776 | 0.719 | 0.055 | 14,858 |
| 4 models, 4B first, 2 of 4 | 0.721 | 0.483 | 0.791 | 0.734 | 0.055 | 12,080 |
| 4 models, 4B first, 3 of 4 | 0.704 | 0.477 | 0.759 | 0.702 | 0.057 | 9,712 |
| 4 models, 9B first, 1 of 4 | 0.686 | 0.431 | 0.777 | 0.734 | 0.108 | 15,536 |
| **4 models, 9B first, 2 of 4** | **0.716** | **0.447** | **0.789** | **0.757** | **0.109** | 12,571 |
| 4 models, 9B first, 3 of 4 | 0.704 | 0.445 | 0.759 | 0.726 | 0.118 | 9,864 |

The choices (each by its rule; the comparisons are in `outputs/cv5/cmp_x/`):
1. The 4B pair keeps the union: 2 of 2 is not better (client numbers -0.019 [-0.064, +0.008], value_lenient
   -0.011 [-0.038, +0.008]).
2. The 9B pair keeps the union: 2 of 2 is not better (-0.019 [-0.076, +0.021] / -0.005 [-0.054, +0.027];
   silver value -0.064 [-0.108, -0.030]).
3. **4B against 9B** (the two unions; 9B - 4B): client numbers -0.020 [-0.055, +0.015] (articles 9B:4B
   41:32), value_lenient -0.040 [-0.084, +0.009] (29:34); silver value -0.028 [-0.070, +0.010], cell +0.004
   [-0.038, +0.044] (34:13, p 0.003), record_lenient +0.067 [-0.043, +0.171] (12:2, p 0.013). No clear
   difference: the 4B has more of the values (pooled, where the large articles count most), the 9B has
   more articles with better cells and full records.
4. The final M: 2 of 4 (the mean of client numbers and value_lenient: 0.6020, against 0.5785 for 1 of 4 and
   0.5905 for 3 of 4). Against the 4B union: +0.018 [-0.012, +0.039] (37:23) / +0.011 [-0.019, +0.030];
   silver numbers +0.026 [+0.001, +0.069], silver value_lenient +0.025 [+0.000, +0.067].
5. The member order: 9B first (the run that gives a kept value first also gives its other fields). 9B first
   against 4B first (2 of 4): silver cell +0.024 [+0.009, +0.043] (33:10), silver record_lenient +0.054
   [-0.055, +0.159] (12:2, p 0.013); client numbers -0.005 [-0.020, +0.009], client value_lenient -0.035
   [-0.085, +0.005] (no interval below 0). The same pattern for M = 1 and 3.

The gold look (`outputs/final/v4/gold_look.sh`) therefore scores: the 4B union, the 9B union, the 4 models
(9B first, 2 of 4), and the models of B1 with the sample vote (the choice of `eval_b1s.sh`), each paired
with B1.

**The models of B1 with the sample vote (E5b, 2026-11-26; `outputs/cv5/overnight_gpu.sh`,
`outputs/cv5/eval_b1s.sh`, `outputs/cv5/eval_aug_pair.sh`; the rules of eval_b1s.sh were fixed before the
runs).** The 3 members of B1 without a CV5-nogold run were trained on the 5 folds overnight with the recipe
of B1: 4B s3409, and 4B aug s3407 and s3408. The aug folds use the simulated examples of
`data/cv5/aug_f<k>` (augment 2.0). These examples are made only from the training articles of the fold,
and their real rows are the same as in `base_f<k>`. Each member has the sample vote. All the new CV files
have the ids of their test sets (no duplicate, none missing). The data manifest is the same as before the
runs (`outputs/integrity/`). Single members (raw names, client rows, 89 articles):

| Member (CV5-nogold) | greedy numbers | greedy value_lenient | vote 4 of 9 numbers | vote 4 of 9 value_lenient |
|---|---|---|---|---|
| 4B s3407 | 0.636 | 0.481 | 0.708 | 0.533 |
| 4B s3408 | 0.626 | 0.482 | 0.680 | 0.515 |
| 4B s3409 | 0.576 | 0.430 | 0.679 | 0.508 |
| **4B aug s3407** | 0.712 | 0.536 | **0.767** | **0.567** |
| 4B aug s3408 | 0.686 | 0.527 | 0.749 | 0.543 |
| 9B s3407 | 0.640 | 0.464 | 0.694 | 0.499 |
| 9B s3408 | 0.597 | 0.413 | 0.671 | 0.465 |

The simulated examples (step E2c of the plan, here with the recipe of B1; the mean of 2 seeds against the
mean of 2 seeds; `outputs/cv5/cmp_aug/members_*.txt`): with the vote, numbers +0.064 [+0.007, +0.118]
(articles 55:25, p 0.001), value_lenient +0.031 [-0.062, +0.108], silver record_lenient +0.043 [+0.012,
+0.079] (10:1); greedy +0.068 [-0.011, +0.146] / +0.050 [-0.043, +0.141]. By the decision rule of plan v4
(an interval above 0, no clear loss on the other level), they are **accepted for the 4B**. The 9B was not
trained with them.

The votes in the delivered form (client rows on 89 articles; silver on 57 articles; the mean is the mean of
client numbers and value_lenient, the measure of rules 3 and 4):

| System | client numbers | client value_lenient | mean | silver value | silver cell | silver record_lenient | records |
|---|---|---|---|---|---|---|---|
| 6 models, 1 of 6 | 0.669 | 0.451 | 0.5600 | 0.760 | 0.687 | 0.050 | 16,830 |
| 6 models, 2 of 6 | 0.715 | 0.481 | 0.5979 | 0.787 | 0.734 | 0.049 | 13,324 |
| 6 models, 3 of 6 | 0.732 | 0.492 | 0.6117 | 0.792 | 0.743 | 0.048 | 11,881 |
| 6 models, 4 of 6 | 0.733 | 0.489 | 0.6108 | 0.796 | 0.741 | 0.046 | 10,720 |
| 7 models, 2 of 7 | 0.710 | 0.477 | 0.5938 | 0.786 | 0.734 | 0.049 | 13,943 |
| 7 models, 3 of 7 | 0.728 | 0.488 | 0.6080 | 0.791 | 0.741 | 0.048 | 12,101 |
| **7 models, 4 of 7** | **0.739** | **0.494** | **0.6167** | **0.797** | **0.742** | 0.046 | 11,258 |
| 4B pair, 1 of 2 | 0.703 | 0.471 | 0.5872 | 0.781 | 0.725 | 0.052 | 12,682 |
| 9B pair, 1 of 2 | 0.683 | 0.432 | 0.5571 | 0.753 | 0.729 | 0.119 | 12,279 |
| 4 models, 9B first, 2 of 4 | 0.716 | 0.447 | 0.5815 | 0.789 | 0.757 | 0.109 | 12,571 |
| 4B aug pair, 1 of 2 (for the record) | 0.739 | 0.464 | 0.6014 | 0.793 | 0.733 | 0.109 | 13,150 |
| 4B aug pair, 2 of 2 (for the record) | 0.742 | 0.466 | 0.6041 | 0.784 | 0.737 | 0.115 | 10,444 |

The 6 models are in the order of B1 (4B s3408, 9B s3407, 4B aug s3407, 4B s3407, 4B s3409, 4B aug
s3408); the seventh is 9B s3408. The choices (`outputs/cv5/cmp_b1s/`, `outputs/cv5/cmp_aug/`):
1. Rule 3 (the highest mean): **7 models, 4 of 7** (0.6167; next: 6 models 3 of 6, 0.6117).
2. Rule 4 (the final system, the best of the CV candidates by the same mean): **7 models, 4 of 7** (the 4B
   pair 0.5872, the 9B pair 0.5571, the 4 models 0.5815). Against the 4B pair: client numbers +0.037
   [+0.005, +0.059], value_lenient +0.023 [-0.006, +0.041]; silver value +0.016 [+0.002, +0.032], cell +0.017
   [+0.000, +0.036], numbers +0.038 [+0.011, +0.080], record_lenient -0.006 [-0.031, +0.007].
3. The 4B aug pair (added for the record before the end of eval_b1s.sh; not a candidate of rule 4): the pair
   rule keeps the union (2 of 2: +0.003 [-0.027, +0.029]). Against the 4B pair: numbers +0.036 [-0.015,
   +0.087], value_lenient -0.008 [-0.042, +0.034], silver record_lenient +0.057 [+0.016, +0.106]. Against
   the 9B pair: +0.057 [-0.012, +0.116] / +0.032 [+0.002, +0.060]. In the delivered form, the gain of the
   simulated examples is smaller than in the raw form (the names of the article replace the names of the
   model).
4. Rule 5, plan v3 against plan v4 on the 47 non-gold articles of folds 0, 2, 4 (raw names, evidence, 3 of
   6): vote6e3 (v10 CV runs: old parse, no sample vote, and the 15 gold articles were in the training
   folds) 0.776 / 0.625 against e6m3 (the same 6 recipes, CV5-nogold, sample vote) 0.761 / 0.601: -0.015
   [-0.051, +0.037] / -0.024 [-0.054, +0.017]. No clear difference; the v10 runs had more training
   articles.
5. The untrained baselines: the same numbers as `outputs/cv5/cmp_untrained/` (two separate runs agree).

**Fixed before the gold look (2026-11-26, before any gold score of these systems).** The gold look
(`outputs/final/v4/gold_look.sh 7 4`) scores 5 systems, each against B1: the 4B pair (`4b`), the 9B pair
(`9b`), the 4B aug pair (`4baug`, reported only), the 4 models (`vote4`), and the final system, the 7
models with 4 of 7 votes (`voteb1`). The 9B is also paired with the 4B and with the 4B aug pair (the size
comparisons). The final system replaces B1 as the star only if its gold F1 is higher than the gold F1 of
B1 on numbers and on value_lenient (the point estimates), and no gold level has a 95% interval below 0.
The other 4 systems are reported only. No other choice is made on the gold set.

**The gold look of plan v4 (2026-11-26 11:15; THE ONE look of plan v4, the third look at the gold set;
`outputs/final/v4/gold_look.sh 7 4`, `outputs/final/v4/gold_score_*.txt`).** Before the look: the data
manifest was the same as before the runs, all 7 gold caches had the 15 gold articles, and the 6 adapters
of B1 in `outputs/final/v4` had the weights of `outputs/final/v2`. The look gave B1 its recorded scores
again (0.668 / 0.620 / 0.531 / 0.490 / 0.025). Each system against B1 (B - B1, 95% interval, 15 articles):

| System | numbers | value_lenient | value | cell | record_lenient | records |
|---|---|---|---|---|---|---|
| B1 (6 models, greedy, 3 of 6) | 0.668 | 0.620 | 0.531 | 0.490 | 0.025 | 1,512 |
| 4B pair, 1 of 2 | 0.727 (+0.059 [-0.035, +0.193]) | 0.695 (+0.076 [-0.019, +0.205]) | 0.581 (+0.050) | 0.542 (+0.052) | 0.013 (-0.012) | 1,583 |
| 9B pair, 1 of 2 | 0.687 (+0.019 [-0.111, +0.187]) | 0.655 (+0.035 [-0.093, +0.206]) | 0.529 (-0.002) | 0.511 (+0.021) | 0.029 (+0.004) | 1,639 |
| 4B aug pair, 1 of 2 (reported only) | 0.711 (**+0.043 [+0.005, +0.085]**) | 0.610 (-0.009 [-0.124, +0.091]) | 0.559 (+0.028) | 0.551 (**+0.060 [+0.016, +0.103]**) | 0.082 (+0.057 [-0.016, +0.168]) | 1,590 |
| 4 models, 9B first, 2 of 4 | 0.712 (+0.044 [-0.055, +0.182]) | 0.684 (+0.064 [-0.029, +0.200]) | 0.548 (+0.017) | 0.529 (+0.039) | 0.025 (+0.000) | 1,482 |
| **★ B3: 7 models, 4 of 7** | **0.679** (+0.011 [-0.065, +0.082]) | **0.647** (+0.027 [-0.045, +0.097]) | 0.539 (+0.009 [-0.040, +0.061]) | 0.507 (+0.017 [-0.034, +0.074]) | 0.022 (-0.004 [-0.029, +0.022]) | 1,262 |

The size comparisons on gold (B = the 9B pair): against the 4B pair, numbers -0.041 [-0.120, +0.024],
value_lenient -0.040 [-0.123, +0.025], value -0.052 [-0.145, +0.027], cell -0.031 [-0.101, +0.033],
record_lenient +0.015 [-0.025, +0.051]; against the 4B aug pair, numbers -0.024 [-0.167, +0.157],
value_lenient +0.045 [-0.137, +0.214], record_lenient -0.054 [-0.183, +0.033]. No clear difference.

The decisions (by the rules that were fixed before the look):
1. **The star:** B3 (the final system) has a higher gold F1 than B1 on numbers (0.679 against 0.668) and
   on value_lenient (0.647 against 0.620), and no gold level has an interval below 0. B3 replaces B1.
   No difference to B1 is clear: with 15 articles, the gold intervals are wide.
2. On gold, the 4B pair has the highest numbers and value_lenient. It was not chosen, because the gold set
   does not select a method (on CV, B3 is higher than the 4B pair: +0.037 [+0.005, +0.059] numbers).
3. The B1 file was made before the label fix (`2fa2004`) and the keyed vote (`0877fac`); the 5 systems of
   this look use the current code. A part of each difference to B1 can come from these two changes.

**4B against 9B (the answer of plan v4).** The same recipe for the two sizes (the v10 recipe, the
calibrated decision, the sample vote, the pair vote, the delivered form):

| Comparison (9B - 4B) | numbers | value_lenient | value | cell | record_lenient |
|---|---|---|---|---|---|
| CV5-nogold, 89 articles (silver: 57) | -0.020 [-0.055, +0.015] | -0.040 [-0.084, +0.009] | -0.028 [-0.070, +0.010] | +0.004 [-0.038, +0.044] | +0.067 [-0.043, +0.171] |
| gold, 15 articles | -0.041 [-0.120, +0.024] | -0.040 [-0.123, +0.025] | -0.052 [-0.145, +0.027] | -0.031 [-0.101, +0.033] | +0.015 [-0.025, +0.051] |

No difference is clear on CV or on gold. The point estimates are in favour of the 4B on the values
(about 0.02 to 0.05) and in favour of the 9B on the full records. The 4B is at least as good as the 9B,
and it is faster: a CV fold of the 4B LoRA trains in 25 to 31 minutes, of the 9B QLoRA in 40 to 49
minutes (`train_runtime`), and the sample vote of the 15 gold articles takes 21 to 36 minutes for a 4B
adapter and 51 to 74 minutes for a 9B adapter (vLLM, one RTX 3090). Without fine-tuning, neither size gives a usable output (0.000 as
delivered). Each size with its best recipe (the 4B with simulated examples; the 9B was not trained with
them): CV numbers +0.057 [-0.012, +0.116] and value_lenient +0.032 [+0.002, +0.060] for the 4B aug pair;
on gold, no clear difference.

**E4b: GRPO on the best 4B (2026-11-26; `outputs/cv5/grpo_aug.sh`, commit `67b9d25`; the settings and the rule were fixed
before the run).** GRPO started from the trained SFT adapters of 4B aug s3407 (the best single model on
CV), one for each fold, and wrote new adapters (`outputs/cv5/b4auggrpo_s3407_f<k>`; the SFT adapters did not
change). The changes against E4: GRPO trains only the blocks with records, and each output starts after
"ref=" (`--records-only`), so the calibrated decision decides NO_RECORDS and GRPO does not train it; the
outputs of a group use the sampler of the sample vote (8 outputs, T 1.0, min_p 0.2); one pass, lr 1e-5.
Training: 73 to 87 blocks for each fold (the token limits), 19 to 22 steps of 4 blocks, 57 to 82 minutes
for each fold on both GPUs (6.3 hours); then the sample vote of the 5 folds (1.5 hours). The mean reward of
a step does not go up in a fold (first half of the steps against second half: 0.62 -> 0.55, 0.61 -> 0.58,
0.58 -> 0.60, 0.69 -> 0.55, 0.36 -> 0.51; each step has other blocks). Against the same SFT adapters (89
articles; silver 57; `outputs/cv5/cmp_grpoaug/`):

| GRPO - SFT | numbers | value_lenient | silver value | silver cell | silver record_lenient |
|---|---|---|---|---|---|
| vote 4 of 9 (the measure of the rule) | -0.017 [-0.041, +0.009] (26:38) | -0.028 [-0.099, +0.064] | -0.006 [-0.026, +0.015] | -0.002 [-0.022, +0.017] | **-0.078 [-0.164, -0.010]** |
| greedy | -0.007 [-0.039, +0.029] | -0.036 [-0.115, +0.060] | +0.018 [-0.006, +0.047] | +0.014 [-0.012, +0.046] | **-0.074 [-0.164, -0.005]** |

**Rejected** by the rule (no interval above 0; a clear loss of the full records). So there was no gold look
; the prepared scripts of that look
(`outputs/final/v5/grpo_final.sh`, `gold_look.sh`, `outputs/cv5/eval_b3g.sh`) did not run. What GRPO
changed (the vote outputs): the decision did not move (NO_RECORDS on 73 test blocks against 74; the
thresholds of the folds 0.5, 0.5, 0.5, 0.5, 0.595 against 0.5, 0.5, 0.5, 0.5, 0.577), so `--records-only`
did what it must do. But GRPO learned to leave out the fields that the reward does not measure: the part of
the records with a life stage 0.254 -> 0.144, a locality 0.475 -> 0.379, n 0.606 -> 0.495, sex 0.239 ->
0.209, a statistic 0.461 -> 0.406, a dispersion 0.417 -> 0.371 (12,255 -> 13,631 records). The reward (the
numbers F1 and value_lenient F1 of the rows, minus the invented numbers) does not see these fields, so the
shorter outputs cost nothing in the reward and the full records got worse. A next GRPO needs a reward
with all the fields of the record (for example record_lenient, or the agreement of each field of the aligned
rows). This is the fourth GRPO without a gain (plan v1, plan v3 round 2, E4, E4b).

**The fields of the best 4B on gold (2026-11-26; a report, not used to choose
a method).** The final 4B aug s3407 (the B3 member) alone, its sample vote from the saved gold outputs
(`outputs/final/v4/cache`; `outputs/final/demo/gold15_b4aug.jsonl`), 15 gold articles, 1,235 records of the
model, 1,423 gold records, 1,096 aligned pairs. Levels: numbers 0.688 (P 0.806, R 0.601), value_lenient
0.602, value 0.552, cell 0.555, record_lenient 0.093 (P 0.100, R 0.086). The ETS form has 20 fields for each
record and 2 for the dataset (bibliographicCitation, author). The output fills 16 of the 20; it does not
fill measurementMethod, measurementRemarks, measurementAccuracy (the curator fields; the gold has them in 1%
to 4% of the records) and measurementDeterminedBy (0% in the gold). The part of the records that have the
field (gold, model) and the part of the aligned pairs with the same value:

| Field (TSV name where it differs) | gold has | model has | same |
|---|---|---|---|
| verbatimScientificName | 1.00 | 1.00 | 0.80 |
| scientificName | 1.00 | 1.00 | 0.89 |
| taxonRank | 1.00 | 1.00 | 0.90 |
| verbatimTraitName | 1.00 | 1.00 | 0.87 |
| traitName | 0.95 | 0.85 | 0.67 |
| verbatimTraitUnit | 1.00 | 1.00 | 0.99 |
| verbatimTraitValue | 0.95 | 0.89 | 0.91 |
| measurementValue_min | 0.64 | 0.57 | 0.91 |
| measurementValue_max | 0.64 | 0.57 | 0.89 |
| dispersion | 0.35 | 0.24 | 0.91 |
| statisticalMethod | 0.35 | 0.26 | 0.91 |
| individualCount | 0.96 | 0.77 | 0.78 |
| sex | 0.47 | 0.56 | 0.77 |
| lifeStage | 0.25 | 0.10 | 0.80 |
| verbatimLocality | 0.84 | 0.97 | 0.58 |
| references of the row (associatedReferences) | 1.00 | 1.00 | 0.82 |
| bibliographicCitation (references), the exact text | 1.00 | 1.00 | 0.16 |

The full records stop on one or two context fields of an article: fields under 0.70 agreement in an article:
verbatimLocality in 9 of 15 articles (for example the model writes "Dabie Mountains, Anhui Province, eastern
China", the gold "Yaoluoping National Nature Reserve, Dabie Mountains, ..."), traitName in 8, individualCount
in 7, sex, dispersion and statisticalMethod in 4. Articles 034, 117 and 162 have all their numbers right
(numbers F1 0.995, 1.000, 0.999) and no full record: the locality (034, 162), the life stage (117: empty
against "adults") or the trait name (162). Changes for these fields must be made and measured on the CV
silver targets, not on these gold numbers.

**E6: the species mix-up and the tables of specimens (2026-11-26; after the demonstration of gold
article 014; CV only, the rules were written before each run; commit `8f58f97`).**
The cause in 014 (from the parsed article and the code, not from the gold labels): the values of Table 2 are
single specimens in columns under species headers that span the columns; the 9 outputs of the model put the
values under different species (and one that is not in the table), so the sample vote keeps few values, and
the delivered pipeline had no step for the client rule of the tables of specimens. On the CV articles, the 14
articles with 30% or more single-specimen client rows have numbers F1 0.63 on average (the others 0.72); the
weakest fail for other reasons too (066: a wrong species in a table; 163 and 081: specimens in the text; 160:
two specimen values in one cell). Tests on CV (the best 4B, 4B aug s3407 with the sample vote, alone, the
delivered form; 89 articles; against the same outputs without the change):

| Change | client numbers | client value_lenient | silver numbers | Decision |
|---|---|---|---|---|
| the greedy output when the vote keeps less than 50% of its values | -0.036 [-0.065, -0.013] | -0.026 [-0.044, -0.009] | -0.009 | rejected: the dropped values are mostly wrong |
| the same, less than 25% | -0.019 [-0.042, -0.003] | -0.013 [-0.029, -0.002] | -0.002 | rejected |
| specimen summaries (`--pool-specimens`, the client rule) | -0.001 | -0.001 | | kept as an option (off): 70 fewer records; also against client rows with summaries no better (14 specimen articles 0.618 -> 0.606) |
| the species from the cell labels, variant 1 (every taxon not in the labels) | -0.018 [-0.036, -0.001] | -0.006 [-0.016, +0.002] | +0.010 [+0.002, +0.022] | rejected: it changed right names (159: C. eileenae -> C. fulvus; the grid of the parse can be wrong) |
| variant 2 (`--table-taxa`: only a taxon that is not in the table at all) | -0.009 [-0.023, +0.003] | -0.006 [-0.015, +0.002] | +0.008 [+0.001, +0.019] | not accepted (no gain on the client rows); kept as an option (off) |

Variant 2 changed the taxon of 370 records in 10 articles: better in 114, 125, 061 and 163, worse in 053
(0.870 -> 0.815) and 002 (0.722 -> 0.634), where the model wrote a name that is not in the table and the client
rows have it (the curators often write names that the article does not use). The silver targets (the names
of the article) are better with it. The rest of the mix-up is in the outputs of the model (the votes split
over the species); a fix there needs a change of the model input or the training.

**E7: the start of the answers on the vLLM paths, and the review (2026-11-27).**  Its faults are fixed with tests (commits `b0e5825` to
`dcc0520`; the list is in the commit texts). Two of them change CV numbers:
1. `select_samples.py` wrote a vote text with `complete` false when an output of the block was cut, so
   `collect_cv.py` dropped its last record (382 of 2,108 vote blocks). With the fix, the vote of the best 4B
   alone has the same numbers at three decimals (0.767 / 0.567).
2. After the decision "records", the vLLM paths (`vllm_predict.py`, `vllm_extract.py`, and
   `bioparser-grpo-vllm --records-only`) forced the tokens "ref" and "=". The tokenizer often joins "=" with
   the next letter ("ref", "=B", ...), so for 31 of 109 record targets of fold 0 the training had no such
   start. Now only the token "ref" is forced (`decision.records_start_tokens`). On CV (the same 5 adapters of
   the best 4B, new samples, `outputs/cv5/start_test.sh`, `outputs/cv5/cmp_start/`): greedy numbers +0.022
   [+0.003, +0.046], value_lenient +0.015 [-0.002, +0.036], silver numbers +0.029 [+0.005, +0.057]; the vote
   4 of 9 -0.010 [-0.020, +0.001] (articles 23:37) / +0.003 [-0.012, +0.023]. By the rule fixed before the
   run (a fault fix stays unless the vote is clearly worse) it stays. The gold outputs of B3 were made with
   the old start; they do not change.

**E8: the form of the tables in the input (2026-11-27 `outputs/cv5/tableform_chain.sh`, the rule was in its header before the runs).** `--table-form` of
bioparser-build-dataset (`tableform.py`): "expanded" (a merged cell in each position of its span) and
"labeled" (each row on one line, each cell with the labels of its column: "ToL: N. macrotis / CML1404 / F =
128"; a labeled table over 20,000 characters gets the expanded form). The datasets `data/cv5/augl_f<k>` and
`augx_f<k>` have the ids and the targets of `aug_f<k>`; only the input of the blocks with HTML tables
changes. The best 4B recipe (4B LoRA on the simulated examples, seed 3407) was trained again with each form,
and each form was scored with its own test and calibration blocks, against the same recipe on the HTML tables
under the same evaluation (E7: `v5sqrb4aug_s3407`). 89 articles; silver 57 (`outputs/cv5/cmp_tableform/`):

| Form - HTML | numbers | value_lenient | silver value | silver record_lenient |
|---|---|---|---|---|
| labeled, vote 4 of 9 | +0.011 [-0.012, +0.033] | -0.006 [-0.037, +0.017] | -0.003 | **-0.043 [-0.108, -0.003]** |
| expanded, vote 4 of 9 | +0.003 [-0.025, +0.026] | +0.015 [-0.007, +0.040] | -0.005 | -0.037 [-0.090, +0.000] |
| labeled, greedy | -0.017 [-0.060, +0.017] | -0.018 [-0.056, +0.011] | -0.041 [-0.098, +0.005] | **-0.048 [-0.113, -0.008]** |
| expanded, greedy | -0.016 [-0.047, +0.010] | +0.001 [-0.023, +0.024] | -0.012 | **-0.049 [-0.102, -0.009]** |

**Not accepted** (no interval above 0 on the client rows). On the 14 articles with 30% or more single-specimen
client rows, the pooled numbers go up (0.634 -> 0.676 labeled, 0.648 expanded), but the mean of the articles
does not (0.623 -> 0.617 / 0.647): the articles move in both directions (082 0.57 -> 0.76, 037 0.91 -> 0.51).
Article 081 has no HTML table, so its input is the same in all forms, and it moves 0.45 -> 0.83: one training
run against another moves single articles this much, so one seed cannot show a small effect of the form. The
labeled form writes fewer sex fields (0.26 -> 0.19 of the records), a part of the loss of the full records.

**E9: value_lenient version 2 (2026-11-27, a fault of the review; commit `7e91145`).** `evaluate.trait_keys`
took a unit in brackets as the abbreviation of the trait ("Start frequency (kHz)" and "End frequency (kHz)"
shared the key "abbr:khz") and split at a dash without spaces ("Condylo-canine length" and "Condylo-incisive
length" shared "abbr:condylo"). Version 2: a unit or a capitalized word in brackets is not an abbreviation,
and only a dash with a space on each side, ":" or "," splits an abbreviation from its name. The CV client
value_lenient of the same outputs (numbers do not change): B3 (x7m4) 0.494 -> 0.523, the 4B pair 0.471 ->
0.502, the 9B pair 0.432 -> 0.461, the 4 models 0.447 -> 0.477, the 4B aug pair 0.464 -> 0.491, the best 4B
alone (raw names, E7) 0.569 -> 0.605. The ranking does not change. The scores before this entry use version
1. The gold scores were not computed again with version 2.

**E10: the extract code after the review, on B3 (2026-11-27).** The same 7 member outputs (the sample votes
of CV), the delivered form with the code before the fixes (x7m4) and after them (x7r), both scored with
metric version 2 (`outputs/cv5/cmp_context/x7m4_x7r.txt`): client numbers +0.010 [+0.001, +0.024],
value_lenient **+0.030 [+0.009, +0.062]** (articles 16:4), silver cell +0.008 [+0.002, +0.016] (12:0), value
+0.004 [+0.001, +0.008], value_lenient +0.013 [+0.002, +0.032]; record_lenient the same (0.045). The
delivered system is better with the current code. The gold outputs of B3 were made with the old code.

**E11: the context fields from the evidence (2026-11-27; `contextfields.py`, `--context-fields`, commit
`c0b776f`; `outputs/cv5/eval_context.sh`, the rule was in its header).** The client rules: sex and life stage
only when the labels of the value cells, the caption or the sentence state them (else empty), the statistic
in the words of the article. On CV silver (57 articles) the model writes lifeStage in 42% of the aligned
records, the targets have it in 10%. Results (with - without; client levels do not change): the best 4B alone
silver record_lenient -0.006 [-0.043, +0.028], cell +0.010 [-0.004, +0.025] (articles 28:4, p < 0.001); B3
record_lenient +0.026 [-0.027, +0.097] (5:1), cell +0.007 [-0.011, +0.020] (31:6, p < 0.001). Not accepted
(the rule asked for record_lenient above 0): the context fields are better, but the full records also fail on
the locality, the unit and n. The option stays.

**E12: the vote of the context fields over the members (2026-11-27; `--context-vote`, commit `babf031`;
`outputs/cv5/eval_cvote.sh`, the rule was in its header).** The member vote of B3 keeps the values that 4 of
the 7 members give, and a kept record had the other fields of the first member that gives the value. Now each
context field (unit, statistic, sex, life stage, locality, source) is the value of most member records of
the same fact (`selection.vote_context`). CV, B3 with the current code (x7r -> x7rv): silver record_lenient
0.045 -> 0.082, **+0.036 [+0.001, +0.088]** (articles 5:0), cell **+0.009 [+0.005, +0.014]** (27:4, p <
0.001); the value levels and the client levels do not change. **Accepted.** With `--context-fields` too:
record_lenient +0.046 [-0.015, +0.122] (8:1), not accepted (no interval above 0). The same vote over the 9
samples of one model was small (+0.005, not accepted, above): the 7 members differ more in their context.

**Gold look 4 (2026-11-27 `outputs/final/v6/gold_look4.sh`, the rule was in its header and in the HANDOFF before the
look).** A. The saved gold outputs of the earlier looks with metric version 2 (bookkeeping, no choice).
B. One new system: B3 now, the same 7 cached member outputs through the current extract code (E10) with
`--context-vote` (E12). Metric version 2, 15 gold articles:

| System | numbers | value_lenient (v1) | value | cell | record_lenient |
|---|---|---|---|---|---|
| B1 | 0.668 | 0.620 (0.620) | 0.531 | 0.490 | 0.025 |
| B3, the old output | 0.679 | 0.647 (0.647) | 0.539 | 0.507 | 0.022 |
| 4B pair | 0.727 | 0.696 (0.695) | 0.581 | 0.542 | 0.013 |
| 9B pair | 0.687 | 0.656 (0.655) | 0.529 | 0.511 | 0.029 |
| 4B aug pair | 0.711 | 0.669 (0.610) | 0.559 | 0.551 | 0.082 |
| 4 models | 0.712 | 0.684 (0.684) | 0.548 | 0.529 | 0.025 |
| **B3 now** | 0.679 | 0.646 | 0.538 | 0.510 | 0.031 |

B3 now against the old B3 output: record_lenient +0.009 [-0.001, +0.025], cell +0.003 [-0.002, +0.009], value
-0.001 [-0.002, +0.000], numbers +0.000, value_lenient -0.001 [-0.003, +0.000]. No interval below 0: by the
rule, B3 now is the delivered form. The effects on gold are small: the CV gains of E10 (client value_lenient
+0.030) and E12 (silver record_lenient +0.036) do not show at that size on the 15 gold articles; only the
full records go the same way. Metric version 2 changes the gold value_lenient of the 4B aug pair (0.610 ->
0.669) and almost nothing else. No other choice was made on the gold set.

## Plan v5 (protocol CV5-nogold, single deployed 4B model)

Goal: replace the 7-model 4B+9B B3 ensemble with a **single deployed 4B `r=32` LoRA model** (`Qwen3.5-4B`)
at zero extra serving VRAM, targeting both client row accuracy (`numbers`, `value_lenient`) and full PDF-grounded
ETS record fidelity (`silver record_lenient`, `cell`, `value`). All Plan v5 runs below use **CV5-nogold**
(89 client articles / 57 silver ETS articles, metric version 2) on top of commit `809bc55` (`feat/dataset-v3-blocks`),
with **zero gold looks taken**.

**E13: Phase 0 code, evidence, and post-processing fixes (2026-11-27; `taxonnames.py`, `maptask.py`, `evaluate.py`,
`ensemble.py`, `evidence.py`, `blocks.py`, `validate.py`, `infer.py`, `vllm_extract.py`, `vllm_server.sh`,
`compare_groups.py`).** Fixed MinerU OCR-glued genus tokens (`taxonnames.py`), synonym-tie disambiguation and
15x regex speedup in `maptask.py` (`16.55s -> 1.09s` on article `053`), `sp. nov.` vote-key normalization
(`evaluate.py`), dental/ordination header rejection (`evidence.py`: misclassified Row-0 headers across 961 tables
`82 -> 40`), multi-row table header repeat (`blocks.py`), Unicode superscript `individualCount` safety
(`validate.py`), atomic cache writes, and adapter SHA-256 cache keying. Re-scoring identical cached B3 member
outputs (`x7rv -> x7rv_fixed`, 89 client articles):

| Level (B3 `x7rv -> x7rv_fixed`) | Micro | Micro diff [95% CI] | Macro | Macro diff [95% CI] | Articles (W:L) |
|---|---|---|---|---|---|
| client `numbers` | 0.768 -> 0.781 | **+0.013 [+0.001, +0.035]** (`P=1.00`) | 0.656 -> 0.680 | **+0.024 [+0.003, +0.057]** (`P=1.00`) | 8:0 (`p=0.008`) |
| client `value_lenient` | 0.569 -> 0.577 | **+0.008 [+0.000, +0.028]** (`P=0.99`) | 0.456 -> 0.466 | **+0.010 [+0.000, +0.028]** (`P=0.99`) | 4:0 |

Zero regressions (`101: 0.000->1.000`, `027: 0.000->0.752`, `161: 0.833->1.000`, `084: 0.596->0.723`,
`130: 0.804->0.891`, `146#1: 0.676->0.981`). **Accepted.**

**E14: Article-level sample voting for single-model inference (2026-11-28; `scripts/vllm_extract.py`,
`bioparser-extract --expand-samples`).** Raw `1+8` block samples are stored in the cache and voted at the
article level (`with_taxon_keys + vote_values(min_votes=4) + vote_context + article_items`) instead of
block-level `select_text`. Tested on the legacy single 4B model `sqb4aug_s3407`
(`outputs/cv5/pred_phase6_sqb4aug_v2.jsonl`, 89 client / 57 silver) against block-level `x1r` and 7-model
`B3 x7rv` (`outputs/cv5/pred_x7rv.jsonl`):

| System | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val / num / vl` | Silver macro `rec_len / cell / num` |
|---|---|---|---|---|
| `B3 x7rv` (7 models, 4B+9B) | 0.768 / 0.569 | 0.656 / 0.456 | 0.093 / 0.767 / 0.818 / 0.840 / 0.819 | 0.090 / 0.682 / 0.762 |
| `sqb4aug_s3407` `x1r` (block vote) | 0.771 / 0.530 | 0.673 / 0.462 | — | — |
| **`sqb4aug_s3407_v4`** (article `1+8` vote) | **0.804 / 0.552** | **0.722 / 0.488** | **0.108 / 0.780 / 0.831 / 0.853 / 0.831** | **0.105 / 0.722 / 0.793** |

Against `x1r`: client `numbers` `+0.033` micro / `+0.048` macro (`43:18`, `p=0.0018`). Against 7-model `B3 x7rv`:
client micro `numbers +0.036 [-0.000, +0.073]` (`P=0.97`, `40:31`), `value_lenient -0.017 [-0.069, +0.046]`;
client macro **`numbers +0.066 [+0.026, +0.112]` (`P=1.00`)**, **`value_lenient +0.032 [+0.002, +0.070]` (`P=0.98`)**;
silver micro `cell +0.013` (`33:17`, `p=0.033`), silver macro **`cell +0.041 [+0.003, +0.082]` (`P=0.99`)**.
**Accepted** as the Plan v5 single-4B baseline.

**E15: Phase 2 SFT v2 recipe, pure DFT collapse, and Exact Thin QR-SVD SWA/Soup (2026-11-28; `losses.py`,
`soup.py`, `configs/rtx3090x2_4b_v2.toml`, `configs/rtx3090x2_4b_v2_clean.toml`).**
1. **Pure DFT collapse (Fold 0):** Dynamic Fine-Tuning (`-p.detach() * log p`) on `b4v2_s3407_f0` hit the
   `p -> 0` zero-gradient fixed point (training loss fell `0.0269 -> 0.0006` without crossing `1/e`,
   `P("no") = 0.00000`, generation terminated immediately after `ref=`). **Rejected and deleted.** Replaced with
   strict fused-LM-head NLL (`loss_type="nll"`), delimiter token weights (`\t`, `\n`, `=`, `"`) restored to `1.0`,
   dataset-wide `mean_seq_weight` normalization for `L^0.5` sequence balancing, and a `dft_floor=0.35` safeguard.
2. **SFT v2 recipe (`rtx3090x2_4b_v2.toml`):** Full Gated DeltaNet LoRA (`+in_proj_a`, `in_proj_b`), `r=32`,
   `alpha=16`, `use_rslora=true`, `LoRA+` (`2.0x` LR on `lora_B`), `lr=8e-5` cosine, `L^0.5` length balancing,
   mild salient/key= weighting (`0.85 / 1.25`), `decision_boost=3.0`, NEFTune `alpha=5.0`, 5 epochs, and exact
   thin QR-SVD checkpoint SWA over the last 3 epochs (`swa_last=3`, ~2s CPU, `1.0000` energy, `14.5-15.2 GiB`
   peak VRAM). Companion View 2 (`rtx3090x2_4b_v2_clean.toml`): uniform token NLL (`length_alpha=1.0`, weights
   `1.0`, seed `3408`).
3. **Fold 0 SWA + 2-view Soup proof (`etsaug` v1, 15 client / 9 silver articles; `outputs/cv5/b4v2w_s3407_swa_f0`,
   `outputs/cv5/b4v2c_s3407_swa_f0`, `outputs/cv5/b4v2wc_soup_f0`):**

| Fold 0 model (single `r=32` 4B) | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / num` |
|---|---|---|---|
| `sqb4aug_s3407_v4` (baseline) | 0.655 / 0.466 | 0.633 / 0.433 | 0.068 / 0.676 / 0.729 |
| `b4v2w_s3407_swa_f0` (View 1 SWA) | 0.666 / 0.465 | 0.686 / 0.439 | 0.147 / 0.708 / 0.764 |
| `b4v2c_s3407_swa_f0` (View 2 SWA) | 0.660 / 0.461 | 0.676 / 0.452 | 0.215 / 0.715 / 0.763 |
| **`b4v2wc_soup_f0`** (50/50 QR-SVD Soup, `0.9979` energy) | `1x1` **0.686 / 0.484**; `v4` **0.681 / 0.473** | — | **0.189 / 0.717 / 0.777** (`val 0.733`) |

The single-adapter QR-SVD soup beat both SWA parents at zero extra serving cost. **Accepted.**

**E16: PDF-only target purification iterations (`etsaug` v1 -> `etsaug2` v2 -> non-destructive `etsclean` v3)
and controlled Fold 4 ablation (2026-11-28; `ets_targets.py`, `build_dataset.py`).**
1. **`etsaug` v1 (`b4v2w_s3407_swa`, 5-fold CV5-nogold, `outputs/cv5/pred_b4v2w_swa.jsonl`, 89 client / 57 silver):**
   `--ets-targets --min-evidence-coverage 0.65 --augment-factor 3.0` (`negative_table`, `table_permute`,
   `align_traits=True`, `align_names=True`). Against `sqb4aug_s3407_v4`: silver micro `record_lenient` rose
   `0.108 -> 0.195` (`+0.088 [-0.010, +0.193]`, `P=0.96`; macro `0.105 -> 0.146`), but client micro dropped
   **`-0.035 [-0.073, -0.006]`** on `numbers` (`0.804 -> 0.769`) and **`-0.114 [-0.232, -0.009]`** on
   `value_lenient` (`0.552 -> 0.438`; article `053` collapsed to `vl=0.000` because `align_traits=True` emitted
   `"kg min"` / `"kg max"`, and `_has_individual_count` stripped 30% of `n=`). **Not accepted.**
2. **`etsaug2` v2 (`b4v3w_s3407_swa`, folds `0,1,3,4`, `outputs/cv5/pred_b4v3w_swa_f0134.jsonl`, 74 client / 46 silver):**
   Fixed `align_traits=False` and restored `individualCount` (`59.5%`) and `verbatimTraitUnit` (`99.7%`), but still
   dropped `ev.kind == "none"` rows (punching table holes in 25 articles: `121` `-69` rows / `-25%`, `053` `-50`,
   `127` `-23`, `097` `-19`), excluded `006, 011, 028, 054`, and kept `augment_factor=3.0` (`186` random `cut`s,
   `negative_table` turning `053` tables into `no records`, and `table_permute`). Client micro dropped to
   `0.657 / 0.501` (`053` fractured into `4,339` rows, `numbers 0.468`). **Rejected.**
3. **Controlled 3-way Fold 4 ablation + non-destructive `etsclean` v3 (17 client articles / 4,642 gold rows;
   11 silver ETS articles; `outputs/cv5/pred_b4aug_v2w_swa_f4.jsonl`, `outputs/cv5/pred_b4clean_v2w_swa_f4.jsonl`,
   `outputs/cv5/pred_b4clean_v2wc_soup_f4.jsonl`):** Added `--keep-unlinked-rows` (column-only purification: keeps
   all text-supported rows with zero table holes, `min_evidence_coverage=0.0`, `augment_factor=2.0`,
   `cut,value,taxon,negative` only; strips curator-only `measurementDeterminedBy=0%` and locally verifies
   `lifeStage`, `sex`, `verbatimLocality`, `statisticalMethod`; `9,634` records across 74 articles on `f0` vs
   `9,668` in `aug_f0`):

| Fold 4 system (`1+8 v4` unless noted) | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / num / vl` |
|---|---|---|---|
| `B3 x7rv` (7 models, 4B+9B) | 0.818 / 0.662 | 0.770 / 0.619 | 0.005 / 0.800 / 0.870 / 0.831 |
| `sqb4aug_s3407_v4` (`aug`, old SFT v1) | 0.849 / 0.575 | 0.754 / 0.613 | 0.053 / 0.809 / 0.837 / 0.816 |
| `b4aug_v2w_swa_v4` (`aug`, SFT v2 + SWA) | 0.843 / 0.745 | 0.759 / 0.627 | 0.156 / 0.835 / 0.857 / 0.834 |
| `b4clean_v2w_swa_v4` (`etsclean`, SFT v2 + SWA) | 0.797 / 0.712 | 0.736 / 0.634 | 0.264 / 0.810 / 0.858 / 0.838 |
| **`b4clean_v2wc_soup_v4`** (`etsclean`, 2-view QR-SVD Soup) | **0.846 / 0.738** | **0.770 / 0.643** | **0.364 / 0.855 / 0.860 / 0.845** |
| `b4clean_v2wc_soup_1x1` (`etsclean`, greedy `1x1`) | 0.827 / 0.722 | — | 0.364 / 0.851 / 0.846 / 0.833 |

On Fold 4, `b4clean_v2wc_soup_v4` gained **`+0.164 [+0.011, +0.244]`** client `value_lenient` over `sqb4aug_v4`
(`P=0.99`), **`+0.048 [+0.010, +0.067]`** client `numbers` over its View 1 parent (`P=0.99`), and **72.8x** `B3` /
**6.9x** `sqb4aug` silver `record_lenient` (`0.364`, `P=0.97-1.00`, `5:0`) plus `cell +0.055` vs `B3` (`P=0.99`)
and `+0.046` vs `sqb4aug` (`P=0.98`). **Accepted and scaled to all 5 folds.**

**E17: Full 5-fold CV5-nogold benchmark of `b4clean_v2wc_soup` (2026-11-29; `outputs/cv5/pred_b4clean_v2wc_soup.jsonl`,
89 client / 57 silver articles).** Trained View 1 (`b4clean_v2w_f{0..4}`) and View 2 (`b4clean_v2c_f{0..4}`) on
`etsclean_f{0..4}` and merged each fold via 50/50 QR-SVD soup (`out_rank=32`) into one `r=32` 4B adapter per fold:

| 5-fold CV5-nogold system | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val / num / vl` | Silver macro `rec_len / cell` |
|---|---|---|---|---|
| `B3 x7rv` (7 models, 4B+9B) | 0.768 / 0.569 | 0.656 / 0.456 | 0.093 / 0.767 / 0.818 / 0.840 / 0.819 | 0.090 / 0.682 |
| `sqb4aug_s3407_v4` (1x 4B baseline) | 0.804 / 0.552 | 0.722 / 0.488 | 0.108 / 0.780 / 0.831 / 0.853 / 0.831 | 0.105 / 0.722 |
| `b4clean_v2wc_soup_1x1` (1x 4B, greedy) | 0.723 / 0.554 | 0.655 / 0.455 | 0.201 / 0.740 / — / 0.792 / — | — |
| **`b4clean_v2wc_soup_v4`** (1x 4B, `1+8 v4`) | **0.775 / 0.590** | **0.702 / 0.480** | **0.218 / 0.782 / 0.809 / 0.833 / 0.813** | **0.181 / 0.713** |

- **vs 7-model `B3 x7rv`:** ONE `r=32` 4B adapter beats 7-model B3 on every headline metric: client micro
  `numbers +0.007 [-0.028, +0.041]` (`43:30`), `value_lenient +0.021 [-0.022, +0.063]` (`41:26`); client macro
  **`numbers +0.046 [+0.010, +0.093]` (`P=1.00`)**, `value_lenient +0.024 [-0.001, +0.050]` (`P=0.97`); silver
  micro **`record_lenient +0.125 [+0.029, +0.230]` (`P=1.00`, `15:3`, `p=0.008`)**, `cell +0.015` (`36:14`,
  `p=0.003`); silver macro **`record_lenient +0.091 [+0.039, +0.149]` (`P=1.00`)**, `cell +0.032` (`P=0.95`,
  `36:14`, `p=0.003`). Even greedy `1x1` doubles `B3` silver `record_lenient` (`0.201`, `+0.108`, `P=0.97`).
- **vs `sqb4aug_s3407_v4`:** `+0.038` micro `value_lenient` (`0.552 -> 0.590`, `37:31`), **2.02x** silver micro
  `record_lenient` (`0.108 -> 0.218`, `P=1.00`), **1.72x** silver macro `record_lenient` (`0.105 -> 0.181`,
  `P=0.99`), slightly higher recall (`0.789` vs `0.783`, `39:35` wins), lower precision (`0.761` vs `0.826`,
  client micro `numbers -0.029 [-0.061, +0.001]`).
- **Calibration diagnosis (`p_no` and `min_votes` sweep, 89 articles):** 5-epoch train-block Platt calibration
  overfit fold thresholds to `0.632-0.929` (OOF block acc `0.886`, 19 empty-block FP, 4 FN). Natural `p_no > 0.50`
  restored OOF block accuracy to **`0.941`** (5 FP, 7 FN) and lifted micro to `0.7763 / 0.5910` (macro
  `0.7044 / 0.4807`); `min_votes=5` + `p_no > 0.50` reached `0.7773 / 0.5932` (`P=0.785, R=0.770`). **Accepted**
  as the new 5-fold single-4B milestone.

**E18: Phase 6 strict 5-fold OOF post-processing benchmark (`b4clean_v2wc_soup`, 2026-11-29; `gate.py`,
`reranker.py`, `verify_loop.py`, `scripts/oof_phase6.py`, `outputs/cv5/oof_phase6_b4clean_soup.log`).**
- **Phase 6A (OOF Block Gate `gate.py`, `fn_cost=3`, 202 blocks):** Lifted OOF block accuracy **`0.8861 -> 0.9406`**
  (`FP 19 -> 7`, `FN 4 -> 5`), matching natural `p_no > 0.50`. **Accepted.**
- **Phase 6B (OOF Evidence GBDT Fact Reranker `reranker.py`, 89 articles):** `vote>=4` scored `0.7746 / 0.5905`
  micro (`0.7023 / 0.4798` macro) vs `OOF GBDT v2` `0.7616 / 0.5830` micro (`0.6897 / 0.4720` macro); also failed
  to beat `vote>=4` on `sqb4aug_s3407`. **Rejected.**
- **Phase 6C (Zero-label diagnostics `verify_loop.py`):** Flagged 50 / 202 blocks (`41 low_line_taxon_rate`,
  mean F1 `0.695`, catching `148` at `0.098` F1 / `0.003` line-taxon rate and `107` at `0.159`;
  `11 low_table_coverage`, mean `0.578`; `3 truncated_or_looped`, mean `0.555`). Kept for failure diagnostics.

**E19: Lossless `out_rank=64` vs `out_rank=32` QR-SVD Soup rank ablation (2026-11-29; Fold 1,
`outputs/cv5/b4clean_v2wc_soup64_f1`, 16 client / 11 silver articles).** Merging orthogonal seeds (`3407 + 3408`)
losslessly at `out_rank=64` (`1.0000` SVD energy) vs truncating back to `out_rank=32` (`0.8431` SVD energy):

| Fold 1 soup rank (`1+8 v4`) | Client micro `num / vl` | Silver micro `rec_len / cell / val / num / vl` |
|---|---|---|
| **`out_rank=32`** (`0.8431` SVD energy) | **0.796 / 0.635** | **0.106 / 0.757 / 0.810 / 0.832 / 0.822** |
| `out_rank=64` (`1.0000` SVD energy) | 0.785 / 0.617 | 0.097 / 0.728 / 0.781 / 0.809 / 0.794 |

Rank-32 truncation beats lossless rank-64 on every micro metric (acting as a spectral denoiser while keeping
adapter size halved). **`out_rank=64` rejected; keep `out_rank=32`.**

**E20: Phase 4A Length-Normalized SimPO / LN-DPO gate (2026-11-29; Fold 0, `rft.py`, `dpo.py`,
`data/dpo/etsclean_simpo_f0.jsonl`, `outputs/cv5/b4clean_simpo_f0`, `outputs/cv5/b4clean_3vsimpo_soup_f0`,
15 client / 9 silver articles).** Built 372 leak-free OOF error-taxonomy preference pairs from
`b4clean_v2wc_soup_f{1..4}/samples_test.jsonl` (mean rejected reward `0.236`). Trained `bioparser-dpo --length-norm
--beta 2.0 --gamma 0.2 --alpha 0.5 --learning-rate 5e-6 --epochs 1.0` (`16.5 GiB` VRAM, smooth `grad_norm 0.30-1.61`).
- **Standalone vs `b4clean_v2wc_soup_f0`:** Lifted silver `1x1` greedy (`rec_len 0.112 -> 0.242`, `cell 0.690 -> 0.727`
  `P=1.00, 5:0`, `value 0.688 -> 0.709`) and silver `v4` `cell` (`0.721 -> 0.727`, `P=0.95`), but dropped client
  micro **`0.696 / 0.485 -> 0.675 / 0.458`** (`-0.021 [-0.041, -0.003]`, `P=0.00`, `1:5` / `-0.027`, `1:6`) and
  macro `0.677 / 0.445 -> 0.651 / 0.404` via recall loss on multi-page tables (`012`, `029`, `145`).
- **75/25 Soup (`0.75 * 3view_soup + 0.25 * simpo`, SVD energy `0.9924`) vs `b4clean_3view_soup_f0`:** Regressed
  across all metrics: client micro `0.707 / 0.491 -> 0.686 / 0.477` (`2:6`), macro `0.688 / 0.449 -> 0.668 / 0.434`,
  silver micro `rec_len 0.162 -> 0.140`, `cell 0.727 -> 0.715`. **Rejected.**

**E21: Phase 3 DeepSeek-style verified RFT and 3-view / 4-view QR-SVD Soup gate (2026-11-29; Fold 0, `rft.py`,
`soup.py`, `outputs/cv5/b4clean_rft_f0`, `outputs/cv5/b4clean_ep35_f0`, `outputs/cv5/b4clean_3view_soup_f0`,
`outputs/cv5/b4clean_4view_soup_f0`, 15 client / 9 silver articles).** On-policy `1+8` rollouts on
`etsclean_f0/train.jsonl --skip-augment` (188 real blocks, 0 incomplete) + `bioparser-rft-build --min-reward 0.90
--max-per-block 2` harvested **88 verified zero-hallucination RFT trajectories** (464 total train rows; out-of-fold
`j != k` samples yielded only 4-6 per fold, confirming on-policy rollouts are required). Trained a fresh `r=32`
LoRA `b4clean_rft_f0` (`seed=3409`, `14.71 GiB` VRAM, SWA energy `1.0000`) and ablated a 4th view `b4clean_ep35_f0`
(`epochs=3.5, lr=6e-5, length_alpha=0.75, seed=3410`, `14.60 GiB`):

| Fold 0 model (single `r=32` 4B, `1+8 v4`) | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / num / vl` | Silver macro `rec_len / cell / num` |
|---|---|---|---|---|
| `sqb4aug_s3407_v4` (baseline) | 0.655 / 0.465 | 0.633 / 0.433 | 0.068 / 0.676 / 0.729 / 0.698 | 0.025 / 0.656 / 0.683 |
| `b4clean_v2wc_soup_f0` (2-view) | 0.696 / 0.485 | 0.677 / 0.445 | 0.223 / 0.721 / 0.762 / 0.722 | 0.170 / 0.699 / 0.708 |
| `b4clean_rft_swa_f0` (RFT standalone) | 0.663 / 0.459 | 0.693 / 0.462 | **0.259 / 0.744 / 0.779 / 0.746** | **0.251 / 0.749 / 0.778** |
| `b4clean_ep35_swa_f0` (3.5-ep alone) | 0.619 / 0.413 | 0.612 / 0.403 | 0.171 / 0.639 / 0.684 / 0.658 | — |
| **`b4clean_3view_soup_f0`** (`v2w+v2c+RFT`, `0.762` energy) | **0.707 / 0.491** | **0.688 / 0.449** | 0.162 / 0.727 / 0.749 / 0.712 | 0.106 / 0.697 / — |
| `b4clean_4view_soup_f0` (`+ep35`, `0.729` energy) | 0.687 / 0.476 | 0.676 / 0.437 | 0.162 / 0.731 / 0.747 / 0.718 | — |

- `b4clean_rft_swa_f0` alone set Fold 0 silver highs (`rec_len 0.259` = 3.81x baseline, `cell +0.068` `P=1.00, 8:1
  p=0.039`, macro `cell +0.094` `P=1.00`, macro `numbers +0.095` `P=0.96`).
- **`b4clean_3view_soup_f0`** (ONE `r=32` adapter) set Fold 0 client highs: `+0.011` (`P=0.92`) micro and `+0.011`
  (`P=0.93`) macro over 2-view; **`+0.051 [+0.004, +0.108]`** (`P=0.98`, `8:3`) micro `numbers`, `+0.026` micro
  `value_lenient`, **`+0.055 [+0.013, +0.111]`** (`P=0.99`) macro `numbers`, and silver `rec_len +0.094` (`P=0.98`),
  `cell +0.051` (`P=1.00`) over `sqb4aug_v4`. **Accepted (Fold 0 best).**
- `b4clean_ep35_swa_f0` (`1:7` vs 2-view, under-trained) and `b4clean_4view_soup_f0` (`-0.020` micro `numbers` vs
  3-view) **rejected**.

**E22: Phase 4B Fixed SAPO RLVR gate (2026-11-29; Fold 0, `grpo_v2.py`, `verifier_reward.py`,
`outputs/cv5/b4clean_sapo_f0`, `outputs/cv5/pred_b4clean_sapo_f0.jsonl`, 15 client / 9 silver articles).**
Starting from `b4clean_3view_soup_f0`, ran `bioparser-grpo-v2 --loss-type sapo --tau-pos 1.0 --tau-neg 1.05
--beta-kl 0.02 --samples 8 --prompts 4 --steps 25 --temperature 1.0 --min-p 0.2 --records-only
--learning-rate 3e-6` (`6094 s` total on 111 record blocks) with vLLM `logprobs=1` importance sampling
correction, zero-VRAM CPU-snapshot frozen SFT `k3` KL, detached hidden-state logp reuse, and full-field
`score_block_full` verifier reward (addressing the E4/E4b unrewarded-field omission bug). Training remained
stable across all 25 steps (`mean_is_ratio 0.9997-1.0007`, `mean_kl 2e-5..7.6e-4`, `grad_norm 0.0016-0.1961`,
LoRA relative L2 delta `0.0073`, modifying 17/28 Fold 0 greedy blocks and cutting runaway repetition on `006#1`
from `52,624 -> 3,797` chars):

| Fold 0 model (single `r=32` 4B) | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val / num / vl` | Silver macro `rec_len / cell / num` |
|---|---|---|---|---|
| `sqb4aug_s3407_v4` (baseline) | 0.655 / 0.465 | 0.633 / 0.433 | 0.068 / 0.676 / 0.698 / 0.729 / 0.698 | 0.025 / 0.656 / 0.683 |
| `B3 x7rv` (7-model 4B+9B) | 0.624 / 0.445 | 0.565 / 0.409 | 0.149 / 0.606 / 0.671 / 0.696 / 0.671 | 0.095 / 0.573 / 0.600 |
| `b4clean_3view_soup_f0` (`1x1` greedy) | 0.634 / 0.436 | 0.619 / 0.390 | 0.153 / 0.702 / 0.688 / 0.721 / 0.688 | 0.099 / 0.688 / 0.680 |
| **`b4clean_sapo_f0` step 25 (`1x1` greedy)** | **0.660 / 0.458** | **0.630 / 0.399** | 0.132 / **0.719 / 0.712 / 0.745 / 0.712** | 0.091 / **0.694 / 0.690** |
| `b4clean_3view_soup_f0` (`1+8 v4`) | 0.707 / 0.491 | 0.688 / 0.449 | **0.162 / 0.727** / 0.712 / 0.749 / 0.712 | **0.106 / 0.697** / 0.691 |
| `b4clean_sapo_s20_f0` step 20 (`1+8 v4`) | 0.705 / 0.493 | 0.690 / 0.455 | 0.110 / 0.721 / 0.709 / 0.747 / 0.709 | 0.086 / 0.698 / 0.693 |
| **`b4clean_sapo_f0` step 25 (`1+8 v4`)** | **0.709 / 0.495** | **0.693 / 0.456** | 0.143 / 0.723 / **0.712 / 0.749 / 0.712** | 0.100 / 0.696 / 0.691 |

- **First field-preserving positive RLVR result in the repo:** Step 25 improved `b4clean_3view_soup_f0` on all
  four client `1+8 v4` metrics (`+0.002 / +0.004` micro, `+0.005 / +0.007` macro, `4:2` articles) with zero
  degradation on silver `value / numbers / value_lenient` (`0.712 / 0.749 / 0.712`) and a sharp `1x1` greedy
  gain (`+0.026` client micro `numbers`, `+0.022` `vl`, `+0.017` silver `cell`, `+0.024` silver `val/num/vl`),
  while step 20 also lifted client macro `value_lenient +0.006 [+0.000, +0.014]` (`P=0.98`, `6:2`).
- **vs baselines on Fold 0 (`1+8 v4`):** Beats `sqb4aug_s3407_v4` by **`+0.053 [+0.001, +0.115]`** (`P=0.98`,
  `8:3`) micro `numbers`, **`+0.060 [+0.012, +0.121]`** (`P=0.99`) macro `numbers`, silver `record_lenient
  +0.076` (`P=0.98`, `3:0`), and `cell +0.047` (`P=1.00`, `6:1`); beats 7-model `B3 x7rv` by **`+0.085`**
  (`P=0.97`) micro `numbers`, **`+0.128 [+0.031, +0.241]`** (`P=1.00`, `8:4`) macro `numbers`, and `+0.116`
  silver `cell` (`7:2`).
- **Verdict:** **Tentatively accepted** (positive on every client metric and greedy `1x1`, zero field-omission
  regression, though the `1+8 v4` delta over 3-view soup is modest at `lr=3e-6, 25 steps`). Kept out of the
  pre-registered Gold Look 5 model until validated across all 5 CV5 folds.

**E23: Full 5-fold CV5-nogold Phase 3 Verified RFT + 3-view QR-SVD Soup (`v2w + v2c + RFT`, ONE `r=32` 4B
model) and Post-Processing / Calibration Gate (2026-11-29; `rft.py`, `soup.py`, `scripts/score_cv5_v2.py`,
`outputs/cv5/b4clean_rft_f{0..4}`, `outputs/cv5/b4clean_3view_soup_f{0..4}`,
`outputs/cv5/pred_b4clean_3view_final.jsonl`, `outputs/cv5/e23_cv5_compare.log`,
`outputs/cv5/e23_final_compare.log`, 89 client / 57 silver ETS articles).**
Scaled the Fold 0 winning Phase 3 RFT + 3-view QR-SVD Soup across all 5 CV5-nogold folds: on-policy `1+8`
training rollouts of `b4clean_v2wc_soup_f{0..4}` (`--skip-augment`, `T=1.0, min_p=0.2`) +
`bioparser-rft-build --min-reward 0.90 --max-per-block 2` harvested `88 / 87 / 67 / 76 / 39` verified
zero-hallucination RFT trajectories per fold (`464 / 439 / 421 / 392 / 361` total rows). Trained fresh `r=32`
RFT LoRAs (`configs/rtx3090x2_4b_v2.toml`, `seed=3409`, `swa_last=3`) and merged `v2w_swa + v2c_swa + rft_swa`
via Exact Thin QR-SVD (`--method svd --out-rank 32`; `mean_svd_energy_retained` `0.761-0.762` across all 5
folds). Only `3 / 202` test blocks were incomplete across all 5 folds (`f0: 2, f1: 0, f2: 1, f3: 0, f4: 0`).

| 5-fold CV5-nogold (89 client / 57 silver) | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val / num / vl` | Silver macro `rec_len / cell / val / num` |
|---|---|---|---|---|
| `B3 x7rv` (7-model 4B+9B ensemble) | 0.768 / 0.569 | 0.656 / 0.456 | 0.093 / 0.767 / 0.822 / 0.850 / 0.824 | 0.090 / 0.682 / 0.713 / 0.758 |
| `sqb4aug_s3407_v4` (single 4B baseline) | **0.804** / 0.552 | **0.722** / 0.488 | 0.108 / 0.780 / **0.831 / 0.853 / 0.831** | 0.105 / 0.722 / **0.749 / 0.793** |
| `b4clean_v2wc_soup_v4` (E17, 2-view `r=32`) | 0.775 / 0.590 | 0.702 / 0.480 | 0.218 / 0.782 / 0.809 / 0.833 / 0.813 | 0.181 / 0.713 / 0.714 / 0.752 |
| `b4clean_3view_final_1x1` (`1x1` greedy, `p_no>0.50`) | 0.743 / 0.578 | 0.686 / 0.476 | 0.215 / 0.782 / 0.795 / 0.813 / 0.795 | 0.164 / 0.712 / 0.704 / 0.737 |
| `b4clean_3view_p50_v4` (`1+8 v4`, `p_no>0.50`, `pool=T`) | 0.776 / 0.598 | 0.706 / 0.479 | 0.218 / 0.782 / 0.808 / 0.831 / 0.811 | 0.177 / 0.720 / 0.715 / 0.752 |
| `b4clean_3view_p50_v5` (`1+8 v5`, `p_no>0.50`, `pool=T`) | 0.779 / 0.603 | 0.708 / 0.484 | **0.230** / 0.788 / 0.812 / 0.834 / 0.814 | **0.185** / 0.723 / 0.719 / 0.757 |
| **`b4clean_3view_final_v5`** (`1+8 v5`, `p_no>0.50`, `no-pool`) | 0.782 / **0.605** | 0.711 / **0.488** | 0.229 / **0.791** / 0.819 / 0.841 / 0.821 | **0.185 / 0.727** / 0.728 / 0.765 |

- **Ablations on 5-fold `b4clean_3view_soup` (every flag independently validated on all 89/57 articles):**
  1. **Natural `p_no > 0.50` vs train-calibrated Platt (`0.65-0.94`):** Restored OOF block accuracy `0.8911 -> 0.9307`
     (`FP 17 -> 6`, `FN 5 -> 8`), improving client micro `numbers +0.001 [+0.000, +0.002]` (`P=0.99`, `7:1`) and
     macro `numbers +0.002 [+0.000, +0.007]` (`P=0.99`) and every silver metric (`rec_len +0.003`, `cell +0.002`).
     Also beat `p_no > 0.70` and `0.75` across every client and silver metric.
  2. **Strict majority `min_votes=5` (5/9) vs `4/9` and `6/9`:** Beat `min_votes=4` on all 14 metrics simultaneously
     (`+0.004/+0.005` client micro, `31:17` on `vl`; silver `rec_len +0.011`, `cell +0.006 [+0.000, +0.012]` `P=0.98`),
     while `min_votes=6` regressed every metric (`0.769 / 0.594` micro, `0.224` `rec_len`).
  3. **`pool=False` (default in `bioparser-extract`) vs `pool=True`:** Fixed article `180` (`0.445 -> 0.957`), lifting
     client micro `0.779/0.603 -> 0.782/0.605`, macro `0.708/0.484 -> 0.711/0.488`, silver `cell 0.788 -> 0.791`,
     `value 0.812 -> 0.819`, `numbers 0.834 -> 0.841`.
  4. **`--table-taxa` (`tt=True` vs `tt=False`) on PDF-purified `etsclean`:** Improved all 14 metrics with
     `P(B>A)=0.95-0.98`: client micro `numbers +0.004 [+0.001, +0.010]` (`P=0.98`), `vl +0.004 [+0.000, +0.009]`
     (`P=0.98`, `4:0`), silver `rec_len +0.004` (`P=0.95`), `cell +0.007` (`P=0.98`), `val/num/vl +0.008` (`P=0.98`).
  5. **`--context-fields` (`ctx=True` vs `ctx=False`):** Neutral on client, lifted silver micro `record_lenient
     0.185 -> 0.224` (`+0.039`) and macro `record_lenient 0.156 -> 0.181` (`+0.026`).
- **vs 7-model 4B+9B `B3 x7rv` (ONE `r=32` 4B model vs 7-model 4B+9B ensemble):** Beats `B3` on all four client
  metrics (`+0.014` micro `num`, `+0.036` micro `vl` `P=0.92`, **`+0.055 [+0.019, +0.100]` `P=1.00`** macro `num`,
  **`+0.033 [+0.012, +0.059]` `P=1.00`** macro `vl`), **`2.46x` silver micro `record_lenient` (`+0.136 [+0.047,
  +0.235]`, `P=1.00`, `17:5`, `p=0.017`)**, silver micro `cell +0.025` (`40:13`, `p<0.001`), and all five silver
  macro metrics (**`record_lenient +0.095 [+0.037, +0.156]` `P=1.00`**, **`cell +0.045 [+0.007, +0.086]` `P=0.99`**,
  `value +0.015` `29:13` `p=0.020`, `numbers +0.007`, `vl +0.011`). Even greedy `1x1` beats `B3` on client macro
  (`0.686 / 0.476`), silver `record_lenient` (`0.215`, `P=0.99`), and silver `cell` (`0.782`, `38:13`, `p=0.001`).
- **vs 2-view `b4clean_v2wc_soup_v4` (E17):** Improved all 14 client and silver metrics (`+0.007/+0.015` `P=0.95`
  micro, `+0.009/+0.009` macro, `+0.010` silver `rec_len`, `+0.009` micro / `+0.014` `P=0.97` macro `cell`);
  `1x1` greedy alone jumped `+0.017/+0.022` (`P=0.97`) micro, `+0.028` (`P=0.98`) macro `num`, and `+0.038`
  (`P=0.97`, `26:9`, `p=0.006`) silver `cell`.
- **vs `sqb4aug_s3407_v4`:** `+0.053` client micro `value_lenient` (`0.552 -> 0.605`), matched macro `vl` (`0.488`),
  **`2.12x` silver micro `record_lenient` (`+0.121 [+0.040, +0.214]`, `P=1.00`, `17:4`, `p=0.007`)**, `1.76x` silver
  macro `record_lenient` (`+0.080`, `P=0.99`), and higher silver `cell` (`0.791` vs `0.780`, `32:17`, `p=0.044`);
  client micro `numbers` `-0.022 [-0.055, +0.010]` (`P=0.09`).
- **Accepted as the final CV5-validated Plan v5 architecture (`b4v5`)** for Phase 7 full-nogold training and a
  single pre-registered Gold Look 5 (`bioparser-extract --expand-samples --min-votes 5 --decision-threshold 0.50
  --table-taxa --context-fields --context-vote`, `pool=False`).

**E24: Phase 7 Final Full-Nogold `b4v5` Training & Standalone `merged_16bit` Packaging (2026-11-29..30;
`data/final/etsclean_nogold`, `data/final/etsclean_rft_nogold`, `outputs/final/b4v5/lora_adapter`,
`outputs/final/b4v5/merged_16bit`, `scripts/export_merged_16bit.py`).**
Built full non-gold dataset `data/final/etsclean_nogold` (`88` non-gold articles, `430` train rows = `215` real +
`215` augmented via `cut,value,taxon,negative`; `--ets-targets --keep-unlinked-rows --min-evidence-coverage 0.0
--exclude-articles gold`; verified `0` gold leakage). Executed the exact E23-validated 3-view recipe:
1. Trained View 1 `v2w` (`rtx3090x2_4b_v2.toml`, seed 3407, `6778 s`, `14.61 GiB` VRAM, SWA energy `1.0000`) and
   View 2 `v2c` (`rtx3090x2_4b_v2_clean.toml`, seed 3408, `6763 s`, `14.84 GiB` VRAM, SWA energy `1.0000`) in
   parallel across GPU 0 and GPU 1; merged temporary 2-view QR-SVD Soup (`mean SVD energy 0.8410`).
2. Ran length-interleaved parallel on-policy `1+8` rollouts across both GPUs on all `215` real training blocks
   (`3054 s` & `3774 s`, `3 / 215` incomplete) + `bioparser-rft-build --min-reward 0.90 --max-per-block 2`,
   harvesting **`109` verified zero-hallucination RFT trajectories** (`data/final/etsclean_rft_nogold`: `539` total
   rows across `88` articles, `gold_leak=0`).
3. Trained View 3 RFT (`rtx3090x2_4b_v2.toml`, `--num-gpus 2` DDP, seed 3409, `5437 s`, `14.53 / 18.36 GiB` VRAM,
   SWA energy `1.0000`).
4. Merged `v2w_swa + v2c_swa + rft_swa` via Exact Thin QR-SVD (`bioparser-soup --method svd --out-rank 32`,
   `248` modules, `mean_svd_energy_retained 0.7594`) into **one single `r=32` 4B adapter**
   `outputs/final/b4v5/lora_adapter`, and exported standalone 16-bit checkpoint `outputs/final/b4v5/merged_16bit`
   (`8.5 GiB`, all `248` LoRA deltas folded in `fp32 -> bf16` strictly offline via `scripts/export_merged_16bit.py`).

**Gold look 5 (2026-11-30; pre-registered in `outputs/final/b4v5/gold_look5.sh` BEFORE final training finished;
`outputs/final/b4v5/gold_pred_b4v5.jsonl`, `outputs/final/b4v5/gold_score_b4v5_vs_b3now.txt`,
`outputs/final/b4v5/gold_score_b4v5_vs_b1.txt`, `outputs/final/b4v5/gold_score_v2_summary.txt`, 15 gold articles,
metric version 2).**
Evaluated ONE single pre-registered system (`b4v5`: `outputs/final/b4v5/lora_adapter`, `1+8` samples at
`T=1.0, min_p=0.2`, `--decision-threshold 0.50`, `bioparser-extract --expand-samples --min-votes 5 --table-taxa
--context-fields --context-vote`, `pool=False`) plus a bookkeeping-only `1x1` greedy readout from the same cache:

| System (15 gold articles, metric v2) | Models | Micro `num / vl / val / cell / rec_len` | Macro `num / vl / val / cell / rec_len` |
|---|---|---|---|
| `B1` (Plan v3) | 6 (`4B+9B`) | 0.668 / 0.620 / 0.531 / 0.490 / 0.025 | 0.641 / 0.557 / 0.510 / 0.508 / 0.045 |
| `B3 now` (Plan v4) | 7 (`4B+9B`) | 0.679 / 0.646 / 0.538 / 0.510 / 0.031 | 0.616 / 0.552 / 0.497 / 0.505 / 0.048 |
| `4B pair` (Plan v4) | 2 (`4B`) | 0.727 / 0.696 / 0.581 / 0.542 / 0.013 | 0.658 / 0.610 / 0.542 / 0.526 / 0.037 |
| `4B aug pair` (Plan v4, reported only) | 2 (`4B`) | 0.711 / 0.669 / 0.559 / 0.551 / 0.082 | 0.672 / 0.607 / 0.543 / 0.544 / 0.120 |
| `b4v5 1x1` greedy (bookkeeping only) | **1 (`4B`)** | 0.656 / 0.627 / 0.526 / 0.499 / **0.135** | 0.650 / 0.593 / 0.536 / 0.526 / 0.118 |
| ★ **`b4v5` (`1+8 v5`, pre-registered)** | **1 (`4B`)** | **0.716 / 0.683 / 0.569 / 0.543 / 0.123** | **0.672 / 0.608 / 0.545 / 0.538 / 0.100** |

- **Paired bootstrap `b4v5` vs 7-model 4B+9B `B3 now` (15 gold articles):** Improved on **all 5 micro and all 5
  macro gold levels** simultaneously: `numbers +0.037 [-0.059, +0.160]` (`0.679 -> 0.716`), `value_lenient +0.036
  [-0.059, +0.155]` (`0.646 -> 0.683`), `value +0.030 [-0.047, +0.127]` (`0.538 -> 0.569`), `cell +0.034
  [-0.056, +0.128]` (`0.510 -> 0.543`), and **`record_lenient +0.092 [-0.000, +0.188]`** (`0.031 -> 0.123`,
  **3.97x** `B3 now`). Macro gains: `+0.056 / +0.056 / +0.048 / +0.033 / +0.052` (setting the highest macro
  `value` of any system in the repo at `0.545`).
- **Paired bootstrap `b4v5` vs 6-model `B1`:** Improved on all 5 levels: `numbers +0.048 [-0.000, +0.106]`,
  **`value_lenient +0.062 [+0.009, +0.125]` (B better)**, `value +0.038 [-0.017, +0.106]`, `cell +0.053
  [-0.000, +0.104]`, `record_lenient +0.098 [-0.003, +0.198]` (**4.92x** `B1`).
- **Aligned gold fields (`b4v5` 793 aligned records vs `B3 now` 588 aligned records, +35%):** `statisticalMethod`
  `0.957 -> 1.000`, `verbatimLocality` `0.469 -> 0.653` (`+0.184` from PDF-only column purification), `lifeStage`
  `0.656 -> 0.687`, `traitName` `0.633 -> 0.663`, `verbatimTraitName` `0.854 -> 0.869`, `verbatimScientificName`
  `0.864 -> 0.878`, `verbatimTraitUnit` `0.986 -> 0.990`, `measurementDeterminedBy` `0.991 -> 0.994`, `sex`
  `0.844 -> 0.825`, `associatedReferences` `0.813 -> 0.796`.
- **Decision (by pre-registered rule):** **Accepted — `b4v5` replaces 7-model 4B+9B `B3 now` as the current best
  system (★)**, delivering higher scores across all 10 gold metrics and 2.46x–3.97x full-record ETS fidelity from
  a single `Qwen3.5-4B` checkpoint (`outputs/final/b4v5/lora_adapter` / `outputs/final/b4v5/merged_16bit`). No
  further choices were made on the gold set.

## Plan v6 (post-v5 hardening, context fixes, teacher distillation, SAPO RLVR, serving speed)

**E25: Codebase review hardening & deterministic `contextfields.py` fixes (2026-11-30; commits `849a8f9`+,
`contextfields.py`, `ets_targets.py`, `score_cv5_v2.py`, `outputs/cv5/pred_b4clean_3view_ctxfix.jsonl`,
89 client / 57 silver articles).**
Diagnostic error X-ray on CV5-nogold `b4clean_3view_final_v5` (`2,679` aligned silver records) isolated two
high-precision deterministic bugs in `contextfields.py`:
1. `_STATISTIC` (`S\.?D\.?`) swallowed sentence-ending periods (`"mean ± SD." -> "SD."`), causing `232 / 410`
   `statisticalMethod` misses on article `139`. Fixed to `S\.E\.M\.|S\.D\.|S\.E\.|SEM|SD|SE` (plus case-insensitive
   spelled-out phrases).
2. Continuation tables (`"Table 1. Continued"` in `070`, or `table.continues`) dropped the parent table's caption,
   causing all `71 / 71` `lifeStage` solo blockers. Added `_effective_captions(table, doc)` to inherit parent
   captions and footnotes in both `contextfields.py` and `ets_targets.py`.
3. Aligned `scripts/score_cv5_v2.py` to sort blocks by `part` and call `block_outputs_to_ets_records` (1:1 parity
   with `bioparser-extract`).

| 5-fold CV5-nogold (`b4clean_3view_soup`, `v5`, `p_no>0.50`, `no-pool`) | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val / num` | Silver macro `rec_len / cell` |
|---|---|---|---|---|
| `b4clean_3view_final_v5` (E23) | 0.782 / 0.605 | 0.711 / 0.488 | 0.229 / 0.791 / 0.819 / 0.841 | 0.185 / 0.727 |
| **`b4clean_3view_ctxfix_v5` (E25)** | 0.781 / 0.605 | 0.711 / 0.488 | **0.249 / 0.800** / 0.819 / 0.841 | **0.197 / 0.730** |

- **vs E23 (zero GPU cost):** Silver micro `record_lenient +0.021` (`0.229 -> 0.249`, `2:0`, **2.68x** `B3 x7rv`
  `P=1.00`, `19:4`, `p=0.003`), silver micro **`cell +0.009`** (`0.791 -> 0.800`, `P=0.94`, first system to reach
  `0.800` silver cell; `41:12`, `p<0.001` vs `B3`), silver macro `record_lenient +0.012` (`0.185 -> 0.197`),
  `cell +0.003` (`P=0.92`). **Accepted.**

**E26: Production serving speed, `merged_16bit`, MTP=2 speculative decoding, temperature sweep, and
single-batch / adaptive voting (2026-11-30; `scripts/export_merged_16bit.py`, `scripts/vllm_server.sh`,
`scripts/vllm_extract.py`, `outputs/final/b4v5/bench/{throughput_3way,temp_sweep_f0}.log`).**

1. **Direct `merged_16bit` (`VLLM_NO_LORA=1`) & MTP=2 throughput (8 non-looping Fold 0 record blocks,
   `outputs/final/b4v5` weights; `export_merged_16bit.py` upgraded to preserve all 15 `mtp.*` tensors):**

| Serving configuration (`b4v5` weights, 8 record blocks) | Greedy `1x1` (`10,841` tok) | Batched `8x` (`~81k` tok) | End-to-end (`--no-greedy` `8x` vs legacy `1+8`) |
|---|---|---|---|
| Legacy LoRA (`MTP=0`, `T=1.0, min_p=0.2`) | 184.4 s (`58.8 tok/s`) | 211.8 s (`378.8 tok/s`) | 396.2 s (`1.00x`, legacy `1+8`) |
| **`merged_16bit` (`NO_LORA, MTP=0, min_p=0.2`)** | **137.7 s (`78.7 tok/s`, `1.34x`)** | **185.2 s (`437.9 tok/s`, `1.16x`)** | **185.2 s (`2.14x` lossless with `--no-greedy`)** |
| `merged_16bit` (`NO_LORA, MTP=2, T=0.7, top_p=0.95`) | **79.7 s (`136.0 tok/s`, `2.31x`)** | **119.8 s (`721.0 tok/s`, `1.90x`)** | 119.8 s (`3.31x`; `MTP=2` disables `min_p` — see below) |

   - On structured `ets-v6` outputs, Qwen3.5-4B's built-in `MTP=2` head achieves **`95–99%` draft acceptance**
     (`2.90–2.98` mean acceptance length out of `3.0`).
   - Added `--no-greedy` to `scripts/vllm_extract.py`: because the `1`-token `p_no` gate already runs before
     decoding and `v5` votes strictly over the `8` batched stochastic samples (`5/8`), skipping the redundant
     single-stream greedy decode cuts wall-clock by **`2.14x`** (`396.2s -> 185.2s`) with **zero quality loss**
     (and actually avoids `5/9` greedy-diluted voting, which scored `0.232` vs `0.248` silver `record_lenient`).

2. **Fold 0 temperature & MTP=2 accuracy gate (`b4clean_3view_soup_f0`, `5/8` voting, `p_no > 0.50`, 15 client / 9 silver):**

| Sampling config (`8` stochastic, `5/8`) | Client micro `num / vl` | Silver micro `rec_len / cell / val_len / num` | Verdict |
|---|---|---|---|
| **`T=1.0, min_p=0.2` (`MTP=0`, baseline)** | **0.703 / 0.487** | **0.234 / 0.732** / 0.724 / **0.763** | **Best overall — keep as default** |
| `T=0.70, min_p=0.2` (`MTP=0`) | 0.690 / 0.476 | 0.111 / 0.711 / 0.705 / 0.742 | Rejected (`-0.013/-0.011` C, `-0.122` S `rl`) |
| `T=0.55, min_p=0.2` (`MTP=0`) | 0.699 / 0.484 | 0.130 / 0.724 / 0.715 / 0.748 | Rejected (`-0.103` S `rl`, `-0.008` `cell` `0:3`) |
| `T=1.0, top_p=0.90` (`MTP=2, min_p=0`) | 0.675 / 0.461 | 0.104 / 0.705 / 0.691 / 0.721 | Rejected (`-0.026 [-0.054,-0.001]` C, `-0.129` S `rl`) |
| `T=0.60, top_p=0.95` (`MTP=2, min_p=0`) | 0.684 / 0.471 | 0.231 / 0.732 / **0.729** / 0.757 | Silver recovers, but `-0.019/-0.016` C (`P=0.01`) |
| `T=0.50, top_p=0.95` (`MTP=2, min_p=0`) | 0.683 / 0.467 | 0.104 / 0.724 / 0.702 / 0.736 | Rejected (`-0.021/-0.020` C, `-0.129` S `rl`) |

   - `T=1.0, min_p=0.2` wins because `min_p=0.2` already enforces greedy decoding on confident tokens while
     preserving genuine near-tie diversity for consensus error correction; lowering `T` collapses ties into
     correlated errors across samples, and disabling `min_p` for `MTP=2` loses client recall/precision.
   - `MTP=2` IS lossless on **`1x1` greedy** (`0.658/0.452 -> 0.673/0.467`, `3:1`), so `MTP=2` is recommended
     for fast greedy preview mode (`136.0 tok/s`, **`2.31x`** speedup) while consensus mode stays on
     `merged_16bit (NO_LORA, MTP=0, T=1.0, min_p=0.2)`.

3. **5-fold CV5-nogold single-batch & adaptive voting ablation (`b4clean_3view_ctxfix`, 89 client / 57 silver):**

| Voting mode (`p_no > 0.50`, `no-pool`, E25 context fixes) | Passes / rec blk | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val_len / num` |
|---|---|---|---|---|
| **`stoch_8_v5` (`--no-greedy --samples 8 --min-votes 5`, `62.5%`)** | 8 (1 batch) | **0.780 / 0.604** | **0.707 / 0.486** | **0.248 / 0.800 / 0.816 / 0.836** |
| **`stoch_5_v3` (`--no-greedy --samples 5 --min-votes 3`, `60.0%`)** | **5 (1 batch)** | **0.777 / 0.598** | **0.707 / 0.484** | **0.247 / 0.798 / 0.815 / 0.835** |
| `stoch_6_v4` (`4/6 = 66.7%`) | 6 (1 batch) | 0.773 / 0.597 | 0.697 / 0.479 | 0.247 / 0.793 / 0.812 / 0.832 |
| `adapt_flag8_clean4` (`verify_loop` flagged -> `5/8`, clean -> `3/4`) | 6.33 (2-step) | 0.767 / 0.595 | 0.697 / 0.480 | 0.244 / 0.790 / 0.800 / 0.820 |
| `fast_1p4_v3` (`3/4 = 75%` stochastic only) | 5 (1+4) | 0.762 / 0.590 | 0.691 / 0.476 | 0.240 / 0.783 / 0.794 / 0.813 |
| `greedy_1x1` (`MTP=2` compatible) | 1 | 0.743 / 0.578 | 0.680 / 0.467 | 0.231 / 0.788 / 0.795 / 0.813 |

   - **Key finding:** Consensus majority sweet spot is **`60–62.5%`** (`3/5` or `5/8`); stricter fractions
     (`4/6=66.7%`, `3/4=75%`) clip recall. **`stoch_5_v3` (`--no-greedy --samples 5 --min-votes 3`)** is
     statistically indistinguishable from `stoch_8_v5` on all 14 metrics (`-0.003 [-0.017,+0.007]` C num
     `25:27 p=0.890`; `-0.002` S `rl` `5:5 p=1.000`; `-0.000` S `num` `9:10 p=1.000`) while cutting total
     wall-clock by **`~3.2x`** vs legacy `LoRA 1+8` (`merged_16bit NO_LORA` + `--no-greedy --samples 5`).
   - **Production presets accepted:**
     - **Max accuracy (zero-loss, `2.14x` faster):** `merged_16bit (VLLM_NO_LORA=1, MTP=0)` + `--no-adapter --no-greedy --samples 8 --min-votes 5 --temperature 1.0 --min-p 0.2 --decision-threshold 0.50`
     - **Fast production (`~3.2x` faster, parity on all 14 metrics):** same with `--samples 5 --min-votes 3`
     - **Interactive preview (`2.31x` greedy):** `merged_16bit (VLLM_NO_LORA=1, MTP=2)` + `--no-adapter --samples 0`

**E27: Compact cross-block `--doc-header` context gate (2026-11-30; `blocks.py`, `build_dataset.py`,
`schema.py`, `infer.py`, `vllm_extract.py`, `outputs/cv5/b4dh_{v2w,v2c,v2wc_soup}_f0`, Fold 0: 15 client /
9 silver articles, exact-matched 28 test blocks).**
To resolve cross-block context loss (parent table captions for `"Table N. Continued"`, Methods-section
study locality, unit, lifeStage, and dispersion convention sentences), added `block_doc_context` / `enrich_head`
(`<=1200` chars injected inside `<context>...</context>` in each block's `head`, persisted via `doc_header`
in `build_report.json` and `bioparser_ft.json`). Trained 2-view Fold 0 (`b4dh_v2w_f0` seed `3407` +
`b4dh_v2c_f0` seed `3408`, 5 epochs each, `r=32`, QR-SVD soup `out_rank=32`, mean SVD energy `0.8437`) and
evaluated on the exact same 28 Fold 0 test blocks as `b4clean_v2wc_soup_f0` (`base_dh_exact_f0/test.jsonl`,
`v5`, `p_no > 0.50`, `no-pool`, E25 context fixes):

| Fold 0 2-view QR-SVD Soup (`v5`, 15 client / 9 silver) | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val / num / vl` | Silver macro `rec_len / cell / num` | Incomplete |
|---|---|---|---|---|---|
| `b4clean_v2wc_soup_f0` (base) | 0.672 / 0.458 | 0.657 / 0.425 | 0.121 / 0.702 / 0.695 / 0.726 / 0.695 | 0.097 / 0.683 / 0.667 | 2 |
| **`b4dh_v2wc_soup_f0` (`--doc-header`)** | **0.681 / 0.473** | **0.676 / 0.443** | **0.205 / 0.709 / 0.711 / 0.745 / 0.711** | **0.156 / 0.693 / 0.698** | **0** |

- **14 / 14 `v5` metrics positive:** Client micro `+0.009 / +0.016 (P=0.83)`, client macro `+0.019 / +0.018
  (P=0.88/0.92)`, silver micro **`record_lenient +0.084 [+0.000, +0.231]` (`P=0.90, 2:0`, +69% relative)**,
  silver macro `record_lenient +0.059 (P=0.90)`, `numbers +0.031`. On `1x1` greedy, silver `cell` also jumped
  `+0.026 [+0.000, +0.054] (P=0.97, 3:0)` micro and `+0.012 [+0.000, +0.033] (P=0.98, 3:0)` macro. Incomplete
  blocks dropped `2 -> 0`. **Accepted (`--doc-header` promoted as the new Plan v6 base representation).**

**E28: Controlled LoRA rank `r=64` training + `out_rank=64` soup ablation (2026-11-30;
`configs/rtx3090x2_4b_v2_r64.toml`, `outputs/cv5/b4clean_{v2w_r64,3view_r64_s32,3view_r64_s64}_f0`,
Fold 0: 15 client / 9 silver articles).**
Tested doubling training LoRA rank from `r=32` (`64.9M` trainable params, `1.41%`) to `r=64` (`129.9M`,
`2.82%`, rank-invariant rsLoRA `lora_alpha=16`, peak VRAM `15.35 GiB`, identical `25s/step`, final train loss
`0.03797` vs `0.0404`) on `data/cv5/etsclean_f0`, then souped with `b4clean_v2c_f0` + `b4clean_rft_f0` at
both `out_rank=32` (`0.7399` SVD energy) and `out_rank=64` (`0.8900` SVD energy):

| Fold 0 3-view Soup (`v5`, `p_no > 0.50`, `no-pool`) | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val_len / num` | Verdict |
|---|---|---|---|---|
| **`b4clean_3view_soup_f0` (`r=32`, `out_rank=32`)** | **0.703 / 0.487** | **0.695 / 0.461** | **0.234 / 0.732 / 0.724 / 0.763** | **Best — keep `r=32`** |
| `b4clean_3view_r64_s32_f0` (`v2w=r64`, `out_rank=32`) | 0.687 / 0.475 | 0.678 / 0.441 | 0.219 / 0.709 / 0.710 / 0.747 | Rejected (`0/14`, `cell -0.023 [-0.046,-0.003]`) |
| `b4clean_3view_r64_s64_f0` (`v2w=r64`, `out_rank=64`) | 0.667 / 0.454 | 0.628 / 0.396 | 0.161 / 0.707 / 0.695 / 0.721 | Rejected (`0/14`, `vl -0.033 [-0.076,-0.001]`) |
| `b4clean_v2w_r64_f0` (standalone `r=64` SWA) | 0.651 / 0.455 | 0.622 / 0.439 | 0.072 / 0.698 / 0.700 / 0.734 | Overfit (`0.984` train acc, `rl 0.072`) |

- **Diagnosis:** At `~376` training blocks, `r=64` (`129.9M` params = ~345k params/block) overfits training-fold
  patterns (`train_loss 0.0380` vs `0.0404`), and keeping `out_rank=64` retains more seed-specific noise
  (consistent with E19). **`r=64` rejected; keep `r=32` + `out_rank=32` QR-SVD spectral-denoising soup.**

**E29: Verified Teacher Self-Distillation from disjoint excluded PDFs (`#2`, 2026-11-30;
`scripts/verify_teacher_distill.py`, `outputs/distill_teacher/verified_disjoint_dh.jsonl`,
`data/cv5/etsclean_dh_distill_f0`, `outputs/cv5/b4dh_distill_{v2w,v2c,v2wc_soup}_f0`, Fold 0:
15 client / 9 silver articles, exact 28 blocks).**
Audited all 44 unmatched TSVs (genuinely missing PDFs on disk) and all 27 excluded non-gold PDFs (100%
disjoint from all 89 CV5 articles and all 15 `GOLD_ARTICLES`). Distilled `31` high-value blocks across `19`
unseen excluded articles (`12` positive blocks yielding **`220` verified records** + `19` authentic
hard-negative table blocks: regression equations, GenBank accessions, PCA loadings, prey frequencies, voucher
localities; quarantined `147` [PUA font glyphs] and `045#1` [space-fused OCR columns]). Every distilled block
passed `scripts/verify_teacher_distill.py` (`invented_numbers == 0`, `evidence_rate >= 0.975` [`1.0` on 30/31],
`ets_targets.purify_article_records`, hard zero-overlap checks on `GOLD_ARTICLES` and CV5). Added `+43` rows
(`2x` verified positive + `1x` verified hard-negative, matching the natural `~74%` positive ratio) to
`etsclean_dh_f0` (`376 -> 419` rows), trained 2-view `r=32` (`seed 3407 + 3408`, 5 epochs) -> QR-SVD soup
(`out_rank=32`, mean SVD energy `0.8402`):

| Fold 0 2-view Soup (`v5` / `1x1`, 15 client / 9 silver) | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val_len / num` | Silver macro `rec_len / cell / num` | Incomplete |
|---|---|---|---|---|---|
| `b4clean_v2wc_soup_f0` (Plan v5 2-view base) | 0.672 / 0.458 | 0.657 / 0.425 | 0.121 / 0.702 / 0.695 / 0.726 | 0.097 / 0.683 / 0.667 | 2 |
| `b4dh_v2wc_soup_f0` (`--doc-header`, E27) | 0.681 / 0.473 | 0.676 / 0.443 | 0.205 / 0.709 / 0.711 / 0.745 | 0.156 / 0.693 / 0.698 | 0 |
| **`b4dh_distill_v2wc_soup_f0` (`#1+#2`, `v5`)** | **0.705 / 0.497** | **0.686 / 0.451** | **0.209 / 0.710 / 0.715 / 0.755** | **0.163** / 0.691 / **0.705** | **0** |
| `b4dh_distill_v2wc_soup_f0` (`#1+#2`, greedy `1x1`) | 0.699 / 0.494 | 0.678 / 0.446 | **0.231** / 0.708 / 0.712 / 0.751 | **0.176** / 0.691 / **0.706** | **0** |
| *(Ref: Plan v5 3-view `b4clean_3view_soup_f0`, `v5`)* | *0.703 / 0.487* | *0.695 / 0.461* | *0.234 / 0.732 / 0.724 / 0.763* | *0.175 / 0.703 / 0.710* | *2* |

- **Pure distillation lift (`dh_distill_2v` vs `dh_2v`, 13/14 `v5` metrics positive):** Client micro **`numbers
  +0.025 [-0.000, +0.053] (P=0.97)`**, **`value_lenient +0.023 [-0.001, +0.049] (P=0.97)`**, silver micro
  `numbers +0.010 (P=0.89)`, `value_lenient +0.004 (P=0.84)`, `record_lenient +0.004`. Greedy `1x1` jumped
  **`+0.027/+0.026 (P=0.94/0.91)`** client micro and **`+0.103`** silver `record_lenient` (`0.128 -> 0.231`).
- **Combined `#1 + #2` vs `base_2v` (14/14 metrics positive):** Client micro **`+0.033 (P=0.97) / +0.039
  (P=0.97)`**, client macro `+0.029 (P=0.93) / +0.026 (P=0.88)`, silver micro **`record_lenient +0.088` (+73%
  relative)**, `numbers +0.028`, `value_lenient +0.020`. With **only 2 views (no RFT yet)**, `dh_distill_2v`
  already exceeds Plan v5's 3-view champion on Fold 0 client micro (`0.705 / 0.497` vs `0.703 / 0.487`) with
  `0` incomplete blocks. **Accepted.**

**E30a: Plan v6 3-View Soup (`#1 --doc-header + #2 Teacher Distill + Phase 3 Multi-Policy RFT`, 2026-11-30;
`data/cv5/etsclean_dh_distill_rft_f0`, `outputs/cv5/b4dh_distill_{rft,3view_soup}_f0`, Fold 0: 15 client /
9 silver articles, exact 28 blocks).**
Rolled out `b4dh_distill_v2wc_soup_f0` across all `219` unique non-augmented Fold 0 blocks (`1+8`, `T=1.0`,
`min_p=0.2`, only `1/219` incomplete), pooled with `b4dh_v2wc_soup_f0` rollouts via `bioparser-rft-build
--min-reward 0.90 --max-per-block 1` (`+63` verified RFT trajectories -> `482` rows), trained 3rd view
`b4dh_distill_rft_f0` (`seed 3409`, 5 epochs, SWA energy `1.0000`), and merged `v2w + v2c + rft` via Exact
Thin QR-SVD (`out_rank=32`, mean SVD energy `0.7567`):

| Fold 0 3-view Soup (`v5` / `1x1`, 15 client / 9 silver) | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val_len / num` | Silver macro `rec_len / cell / val_len / num` | Incomplete |
|---|---|---|---|---|---|
| `b4clean_3view_soup_f0` (Plan v5 champion, `v5`) | 0.703 / 0.487 | 0.695 / **0.461** | **0.234 / 0.732** / 0.724 / 0.763 | **0.175 / 0.703** / 0.678 / 0.710 | 2 |
| **`b4dh_distill_3view_soup_f0` (Plan v6, `v5`)** | **0.711 / 0.498** | **0.705** / 0.450 | 0.230 / 0.719 / **0.733 / 0.777** | **0.175** / 0.698 / **0.702 / 0.739** | **0** |
| `b4clean_3view_soup_f0` (Plan v5 champion, `1x1` greedy) | 0.658 / 0.452 | 0.662 / 0.431 | 0.153 / 0.702 / 0.688 / 0.721 | 0.099 / 0.688 / 0.653 / 0.680 | 2 |
| **`b4dh_distill_3view_soup_f0` (Plan v6, `1x1` greedy)** | **0.694 / 0.491** | **0.671 / 0.441** | **0.269 / 0.713 / 0.715 / 0.756** | **0.188 / 0.692 / 0.673 / 0.705** | **0** |

- **Pure RFT lift on top of `#1+#2` (13/14 `v5` metrics positive):** Client micro `+0.006/+0.001` (`6:2`),
  client macro `numbers +0.019 (P=0.84)`, silver micro **`record_lenient +0.020 [+0.000, +0.037] (P=0.96, 2:0)`**,
  `numbers +0.023 (P=0.91)`, `value_lenient +0.017 (P=0.83)`, `cell +0.009 (P=0.86)`.
- **vs Plan v5 3-view champion:** Sets new Fold 0 highs on `v5` client micro (**`0.711 / 0.498`**, `+0.008/+0.011`,
  `P=0.81`), client macro `numbers` (**`0.705`**, `+0.010`), silver micro `numbers` (**`0.777`**, `+0.014`) &
  `value_lenient` (**`0.733`**, `+0.008`), silver macro `numbers` (**`0.739`**, `+0.029`) & `value_lenient`
  (**`0.702`**, `+0.024`), with **`0` incomplete blocks** (vs `2`). On **`1x1` greedy**, beats Plan v5 on
  **14 / 14 metrics**: client micro **`+0.036 (P=0.94) / +0.039 (P=0.96)`**, silver **`record_lenient +0.115`
  (`0.153 -> 0.269`, +75% relative, `P=0.90`)**, `numbers +0.035 (P=0.90)`, `cell +0.011 (P=0.86)`. **Accepted.**

**E30b: Strengthened Phase 4B SAPO RLVR (`#3`, 2026-12-01; `grpo_v2.py` with fixed zero-mean non-cut
advantages + live `dup_pen`, `outputs/cv5/b4dh_distill_3view_sapo_f0`, Fold 0: 15 client / 9 silver
articles, exact 28 blocks).**
Round-2 RFT rollouts on the `80` hard unsolved Fold 0 positive blocks yielded only `+4` new blocks
(`63 -> 67`), showing pure rejection sampling (`R >= 0.90`) saturates after Round 1. Ran strengthened
SAPO RLVR directly on `b4dh_distill_3view_soup_f0/lora_adapter` (`--dataset-dir data/cv5/etsclean_dh_distill_f0
--records-only --loss-type sapo --tau-pos 1.0 --tau-neg 1.05 --beta-kl 0.015 --learning-rate 5e-6
--lr-schedule cosine --steps 45 --save-every 15 --samples 8 --prompts 4 --temperature 1.0 --min-p 0.2`;
`135` eligible positive blocks, `mean_is_ratio 0.9998–1.0002`, `mean_kl 0.0001–0.0028`, `9,579s`):

| Fold 0 Checkpoint (`v5` / `1x1`, `p_no > 0.50`, `0` incomplete) | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val_len / num` | Silver macro `rec_len / cell / val_len / num` |
|---|---|---|---|---|
| `b4clean_3view_soup_f0` (Plan v5 champion, `v5`) | 0.703 / 0.487 | 0.695 / **0.461** | 0.234 / **0.732** / 0.724 / 0.763 | 0.175 / 0.703 / 0.678 / 0.710 |
| `b4dh_distill_3view_soup_f0` (E30a step 0, `v5`) | 0.711 / **0.498** | 0.705 / 0.450 | 0.230 / 0.719 / **0.733** / 0.777 | 0.175 / 0.698 / 0.702 / 0.739 |
| `b4dh_distill_3view_sapo_s30_f0` (SAPO step 30, `v5`) | **0.714** / 0.492 | **0.708** / 0.448 | 0.299 / 0.721 / **0.733 / 0.778** | 0.225 / 0.702 / **0.707 / 0.745** |
| **`b4dh_distill_3view_sapo_s45_f0` (SAPO step 45, `v5`)** | 0.708 / 0.497 | 0.699 / 0.443 | **0.370 / 0.729 / 0.733** / 0.774 | **0.277 / 0.709** / 0.706 / 0.742 |
| `b4dh_distill_3view_sapo_s45_f0` (SAPO step 45, `1x1`) | 0.686 / 0.477 | 0.686 / 0.433 | **0.368** / 0.697 / 0.705 / 0.748 | **0.276** / 0.696 / 0.693 / 0.730 |

- **Monotonic RLVR improvement on full-record ETS accuracy (`step 0 -> 30 -> 45`):**
  - `step 30` vs `step 0`: silver micro `record_lenient` **`+0.069 [+0.000, +0.190] (P=0.97, 3:0)`** (`0.230 -> 0.299`),
    silver macro `record_lenient +0.051 (P=0.97, 3:0)`, plus new Fold 0 highs on client `numbers` (`0.714` micro /
    `0.708` macro) and silver `numbers` (`0.778` micro / `0.745` macro).
  - `step 45` vs `step 0`: silver micro **`record_lenient +0.140 [+0.000, +0.404] (P=0.97, 2:0)`** (`0.230 -> 0.370`,
    **1.61x** step 0, **1.58x** Plan v5!), silver micro **`cell +0.009 [+0.000, +0.028] (P=0.97, 3:0)`** (`0.719 -> 0.729`),
    silver macro **`record_lenient +0.103`** (`0.175 -> 0.277`) and **`cell +0.011 [+0.000, +0.031] (P=0.97, 3:0)`**
    (`0.698 -> 0.709`, exceeding Plan v5's `0.703`!). On `1x1` greedy, `record_lenient` reached **`0.368`** (`2.41x`
    Plan v5's `0.153`) with `0` incomplete blocks. Passed Fold 0 gate; proceeded to Fold 1 & post-RLVR souping
    verification (`E30c`).

**E30c: Multi-fold SAPO RLVR & post-RLVR QR-SVD souping gate (2026-12-01; Fold 0 + Fold 1: 31 client / 20
silver articles, `b4dh_distill_3view_{soup,sapo25,sapo50,sapo_s45}_f{0,1}`).**
Ran identical 45-step SAPO on Fold 1 (`123` eligible positive blocks) and tested lossless post-RLVR weight
souping (`75/25` `sapo25`, `50/50` `sapo50`, `mean_svd_energy_retained = 1.0000`) to check whether SAPO's
full-record gain generalizes cleanly across folds without hurting dense-table recall:

| Fold 0 + Fold 1 (`31` client / `20` silver, `v5` calibrated) | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val_len / num` | Silver macro `rec_len / cell / val_len / num` |
|---|---|---|---|---|
| **`b4dh_distill_3view_soup` (`0%` SAPO)** | **0.742 / 0.556** | 0.709 / **0.446** | 0.192 / **0.770 / 0.782 / 0.801** | 0.175 / 0.720 / 0.703 / 0.722 |
| `b4dh_distill_3view_sapo25` (`75/25` soup) | 0.731 / 0.546 | **0.712** / 0.445 | 0.198 / 0.760 / 0.759 / 0.779 | 0.178 / 0.720 / **0.718 / 0.736** |
| `b4dh_distill_3view_sapo50` (`50/50` soup) | 0.724 / 0.541 | 0.701 / 0.438 | 0.189 / 0.760 / 0.756 / 0.777 | 0.149 / 0.715 / 0.711 / 0.729 |
| `b4dh_distill_3view_sapo_s45` (`100%` SAPO) | 0.724 / 0.543 | 0.700 / 0.440 | **0.248** / 0.754 / 0.750 / 0.772 | **0.222 / 0.721** / 0.716 / 0.735 |

- **Clear long-table tradeoff & rejection for `b4v6`:** Standalone SAPO (`100%`) delivers a real full-record gain
  across both folds (`record_lenient +0.055 [+0.001, +0.178] P=1.00, 3:1` micro; `+0.047 P=0.96` macro; silver
  macro `numbers +0.013`), and `sapo25` also lifts Fold 0 (`12/14` positive, `3:0` silver `P=0.97`, `rl +0.012`)
  and 2-fold `record_lenient` (`+0.006 P=0.96, 2:0`) + silver macro `numbers` (`+0.015`). **However**, because
  `grpo_v2.py` excludes training blocks whose gold target exceeds `max_tokens=6144` (multi-hundred-row tables) and
  masks truncated rollouts, even `25%` SAPO pulls down micro recall on Fold 1's giant dense tables (`067`, `156`,
  `139#2`: `-0.021/-0.018` C micro, `-0.034` S micro numbers on Fold 1; net 2-fold `-0.011/-0.010` C micro,
  `-0.022` S micro numbers), while `50%` SAPO degrades both folds (`P=0.05/0.04` C micro). **Rejected for `b4v6`:**
  keep the pure SFT + RFT + QR-SVD Soup pipeline until future RLVR supports full-length (`>=16,384`-token) rollouts.

**E31a: Full 5-fold CV5-nogold Plan v6 2-view checkpoint (`#1+#2`, before Phase 3 RFT) & text-duplicate audit
(2026-12-01; `b4dh_distill_v2wc_soup_f0..f4`, 89 client / 57 silver articles, exact 202 blocks).**
- **Corpus text-duplicate audit:** SHA256 audit over all `131` parsed PDFs caught the only duplicate pair in the
  corpus (`077.zip == 054.zip`; `0` gold overlap; `054` is Fold 3 test). Quarantined `077_p1.json` ->
  `outputs/distill_teacher/quarantined/077_p1.json`, yielding `30` unique verified distilled blocks across `18`
  unseen non-gold articles (`12` positive blocks with `220` verified records + `18` authentic hard-negative blocks;
  `0` gold/CV5/duplicate overlap). Fold 3 was cleanly re-trained from scratch without `077`.
- **Full 5-fold CV5-nogold (`89` client / `57` silver, `v5` calibrated):** Even **before** adding Phase 3 RFT,
  Plan v6 2-view (`b4dh_distill_v2wc_soup`) already outperforms Plan v5 3-view (`E25`) on client micro
  (**`0.790 / 0.614`** vs `0.781 / 0.605`, **`+0.009 / +0.009`**, `P=0.73 / 0.78`, `35:33`) and ties/edges silver
  micro (**`0.248 rl / 0.800 cell / 0.842 num`** vs `0.249 / 0.800 / 0.841`) and silver macro `numbers`
  (**`0.771`** vs `0.765`, `+0.006`). Fold 4 alone jumped `+0.021/+0.018` client micro (`0.845/0.754 -> 0.866/0.772`,
  `11:5`) and **`+0.058`** silver `record_lenient` (`0.337 -> 0.395`, `4:1`; macro `0.199 -> 0.256`, `P=0.93`).
- Completed full 5-fold Phase 3 RFT (`b4dh_distill_rft_f0..f4`) and evaluated `b4dh_distill_3view_soup_f0..f4`
  in `E31b`.

**E31b: Full 5-fold CV5-nogold Plan v6 3-view vs 2-view vs Plan v5 (`E25`) & `defined_trait_name` bugfix
(2026-12-01; 89 client / 57 silver articles, exact 202 blocks; `src/bioparser_ft/maptask.py`).**

| Full 5-fold CV5-nogold (`89` client / `57` silver, `202` blocks) | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val / num` | Silver macro `rec_len / cell / val / num` | Incomplete (`greedy / samples`) |
|---|---|---|---|---|---|
| `b4clean_3view_soup` (Plan v5 `E25`, `v5`) | 0.781 / 0.605 | **0.711 / 0.488** | **0.249 / 0.800 / 0.819** / 0.841 | 0.197 / 0.730 / 0.728 / 0.765 | 3 / 21 (`1.59%`) |
| `b4dh_distill_v2wc_soup` (Plan v6 2-view, `v5`) | **0.790 / 0.614** | 0.707 / 0.485 | 0.248 / **0.800** / 0.814 / **0.842** | 0.185 / 0.723 / 0.730 / 0.771 | 2 / 10 (`0.77%`) |
| `b4dh_distill_3view_soup` (Plan v6 3-view, `v5`) | 0.779 / 0.594 | 0.705 / 0.484 | 0.243 / 0.798 / 0.810 / 0.838 | **0.202 / 0.737 / 0.732 / 0.773** | **0 / 2 (`0.15%`)** |
| `b4clean_3view_soup` (Plan v5 `E25`, `1x1` greedy) | 0.743 / **0.578** | **0.686 / 0.476** | 0.231 / **0.788** / **0.795 / 0.813** | 0.170 / 0.715 / 0.704 / 0.737 | 3 |
| `b4dh_distill_3view_soup` (Plan v6 3-view, `1x1` greedy) | **0.744** / 0.566 | 0.668 / 0.464 | **0.248** / 0.773 / 0.786 / 0.812 | **0.199 / 0.723 / 0.731 / 0.771** | **0** |

- **Key diagnostic findings across all 5 folds:**
  1. **10.5x reduction in looping/truncation:** Plan v6 3-view hit **`0 / 202`** incomplete greedy blocks and only
     **`2 / 1,314` (`0.15%`)** incomplete stochastic rollouts (vs `3 / 202` and `21 / 1,322 = 1.59%` for Plan v5).
     On `1x1` greedy, it beat Plan v5 on all 5 silver macro metrics (`record_lenient +0.029`, `value +0.027 P=0.93`,
     `numbers +0.034 P=0.97`, `value_lenient +0.026 P=0.92`).
  2. **Complementary strengths of Plan v5 vs Plan v6 (`2-view` & `3-view`):** Plan v6 2-view beat Plan v5 on client
     micro (`0.790/0.614`, `+0.009/+0.009`) and `v4 (4/8)` voting (`+0.011/+0.009` C micro, `+0.019` S `rl`,
     `+0.024` S macro `numbers P=0.92`), and Plan v6 3-view beat Plan v5 on all 5 silver macro metrics (`0.202 / 0.737
     / 0.732 / 0.773`), **but** Plan v5 retained an edge on silver micro `value` (`0.819` vs `0.810`, `25:10`,
     `p=0.017`) and client macro (`0.711/0.488`) because the teacher-distilled data over-emits `associatedReferences`
     (`98.2%` vs `71.4%` in real ETS) and equal `1/3` RFT weight diluted `v2w` (`L^0.5`) down to `33%`.
  3. **Deterministic `defined_trait_name` bugfix (`src/bioparser_ft/maptask.py`):** Per-article X-ray on `053` caught
     `defined_trait_name("body mass", text)` rewriting `"body mass"` to `"three-dimensional"` (`404` rows in Plan v6,
     `225` rows in Plan v5) from the prose phrase `"three-dimensional (body mass)"`, plus similar corruptions on
     `006`, `011`, `027`, `122`. Added a multi-word measurement guard (`len(words) >= 2 and not is_abbreviation(words[0])
     and _MEASUREMENT_WORD.search(label)` -> return `label` directly; unit-tested in `tests/test_maptask.py`, `565
     passed`), fixing `3:0 (P=0.97)` articles (`+0.011` micro / `+0.022–0.031` macro `record_lenient` vs corrupted
     `traitName`, `0` regressions).
  4. **Next (`E31c`):** Evaluated zero-training-cost **6-view cross-regime QR-SVD soup (`b4v6_hybrid6`)** below.

**E31c: Cross-regime 6-view QR-SVD soup ablation (`b4v6_hybrid6`, 2026-12-01; 89 client / 57 silver articles,
exact 202 blocks).**
Tested merging all 6 adapters across both prompt regimes (`0.20/0.20/0.10` × `b4dh_distill_{v2w,v2c,rft}` +
`b4clean_{v2w,v2c,rft}` -> single `r=32` adapter, `mean_svd_energy_retained = 0.798–0.803`) evaluated with
`--doc-header`:
- **Full 5-fold CV5-nogold (`v5` calibrated):** Client micro `0.769 / 0.593` (`-0.013/-0.012` vs Plan v5,
  `-0.021/-0.021` vs Plan v6 2-view), Client macro `0.704 / 0.481`, Silver micro `0.229 rl / 0.799 cell / 0.807
  val / 0.831 num`, Silver macro `0.184 rl / 0.734 cell / 0.733 val / 0.771 num` (`1/202` greedy incomplete,
  `6/1,298` sample incomplete).
- **Verdict — Rejected:** Souping adapters trained on mismatched prompt formats (`doc_header=False` vs
  `doc_header=True`) degrades both micro precision and `record_lenient` (`-0.020`) relative to homogeneous
  `doc_header=True` soups. Keeping strictly homogeneous `doc_header=True` Plan v6 views (`v2w`, `v2c`, `rft`)
  and testing balanced homogeneous `0.40 / 0.40 / 0.20` (`w442`) weighting in `E31d`.

**E31d: Homogeneous 3-view soup weighting ablation (`0.40 / 0.40 / 0.20` vs equal `1/3, 1/3, 1/3`, 2026-12-02;
`b4dh_distill_w442_f0..f4`, 89 client / 57 silver articles, exact 202 blocks).**
Tested down-weighting the RFT view from `33.4%` to `20%` (`0.40 v2w + 0.40 v2c + 0.20 rft` -> `r=32` QR-SVD):
- **Full 5-fold CV5-nogold (`v5` calibrated):** Client micro `0.776 / 0.597`, Client macro `0.706 / 0.480`,
  Silver micro `0.229 rl / 0.789 cell / 0.793 val / 0.820 num`, Silver macro `0.165 rl / 0.724 cell / 0.716
  val / 0.756 num` (`2/202` greedy incomplete vs `0/202` for equal 3-view).
- **Verdict — Rejected (`equal 1/3, 1/3, 1/3` wins decisively):** Equal `1/3, 1/3, 1/3` beat `0.40/0.40/0.20` on
  **all 10 / 10 silver ETS metrics**, including statistically significant gains across all 5 silver macro metrics
  (`record_lenient +0.037 [+0.001, +0.085] P=0.98`, `cell +0.013 [+0.002, +0.028] P=0.99`, `value +0.016
  [+0.002, +0.033] P=0.99`, `numbers +0.017 [+0.002, +0.034] P=0.99`, `value_lenient +0.016 [+0.002, +0.033]
  P=0.99`). Locked **homogeneous `doc_header=True` equal `1/3, 1/3, 1/3` QR-SVD 3-view soup** for `outputs/final/b4v6` (`E32`).

**E32: Final Single-Model Plan v6 Build & Standalone Packaging (`outputs/final/b4v6`, 2026-12-02; `106` non-gold
articles, `0` gold overlap, `doc_header=True`).**
Built the final single deployed `Qwen/Qwen3.5-4B` Plan v6 model (`outputs/final/b4v6/{lora_adapter,merged_16bit}`)
using the CV5-validated homogeneous `doc_header=True` 3-view QR-SVD Soup recipe (`E25`–`E31d`):
- **Training corpus (`data/final/etsclean_dh_distill_nogold`):** `472` base rows (`215` real ETS + `215` simulated
  augmentations + `30` verified teacher-distilled blocks across `18` unseen non-gold articles, `077` quarantined,
  `gold_overlap=[]`, `doc_header=True` on all rows).
- **View 1 (`outputs/final/b4v6/v2w`, seed `3407`, `rtx3090x2_4b_v2.toml`):** `train_loss 0.03932`, `7,372s` on
  GPU 0, peak VRAM `14.67 GiB`, SWA (`3` checkpoints, mean SVD energy `1.0000`).
- **View 2 (`outputs/final/b4v6/v2c`, seed `3408`, `rtx3090x2_4b_v2_clean.toml`):** `train_loss 0.03126`, `7,368s`
  on GPU 1, peak VRAM `14.56 GiB`, SWA (`3` checkpoints, mean SVD energy `1.0000`).
- **2-view soup + parallel RFT rollouts (`outputs/final/b4v6/soup_v2wc`, `mean_svd_energy_retained: 0.8383`):**
  2-GPU sharded rollouts over all `245` unique non-augmented blocks (`123 + 122` balanced shards, `8x` at `T=1.0,
  min_p=0.2`) yielded `+62` verified RFT rows (`R >= 0.90`) -> `data/final/etsclean_dh_distill_rft_nogold` (`534`
  rows across `106` non-gold articles, `gold_overlap=[]`).
- **View 3 (`outputs/final/b4v6/rft`, seed `3409`, 2-GPU DDP `rtx3090x2_4b_v2_clean.toml`):** `train_loss 0.02484`,
  `5,228s` on 2× RTX 3090, SWA (`3` checkpoints, mean SVD energy `1.0000`).
- **Final 3-view QR-SVD Soup (`outputs/final/b4v6/lora_adapter`):** Equal `0.3333 / 0.3333 / 0.3334` Thin QR-SVD
  (`r=32`, `248` LoRA modules, `mean_svd_energy_retained: 0.7534`, `min: 0.5298`).
- **Platt decision calibration (`bioparser-calibrate` on `data/final/etsclean_dh_nogold`, `215` real blocks):**
  `threshold = 0.6556`, accuracy `0.912` (`0.916` at `0.50` — no upward `P("no")` drift).
- **Standalone 16-bit export (`outputs/final/b4v6/merged_16bit`, `8.7 GiB`):** `248` LoRA modules merged in
  `fp32 -> bf16`, all `15` base `mtp.*` speculative-decoding tensors preserved, `doc_header: true` and calibrated
  `decision` baked into `bioparser_ft.json`. Smoke-tested end-to-end in vLLM (`VLLM_NO_LORA=1 VLLM_MTP_TOKENS=2`,
  `/project/outputs/final/b4v6/merged_16bit`).
- **Recommended production serving commands:**
  - *Best-quality consensus (`2.14x` lossless speedup, or `~3.2x` with `--samples 5 --min-votes 3`):*
    `VLLM_NO_LORA=1 scripts/vllm_server.sh 0 8000 /project/outputs/final/b4v6/merged_16bit "" --language-model-only`
    followed by `scripts/vllm_extract.py --no-adapter --no-greedy --samples 8 --min-votes 5 --temperature 1.0 --min-p 0.2`.
  - *Fast interactive greedy preview (`136 tok/s`, `2.31x` speedup, lossless on `1x1` greedy):*
    `VLLM_NO_LORA=1 VLLM_MTP_TOKENS=2 scripts/vllm_server.sh 0 8000 /project/outputs/final/b4v6/merged_16bit "" --language-model-only`
    followed by `scripts/vllm_extract.py --no-adapter --samples 0`.
- **Gold Look 6:** Held unspent pending user go-ahead (`outputs/final/b4v5` remains preserved intact alongside `b4v6`).











