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

★ **B3** (2026-11-26, plan v4): the vote of 7 block-model adapters (`outputs/final/v4`: 4B seeds 3407,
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
look 4 (2026-11-27, approved by the user): the same member outputs give gold numbers 0.679, value_lenient
0.646, value 0.538, cell 0.510, record_lenient 0.031 (metric version 2; the old B3 output: 0.679 / 0.647 /
0.539 / 0.507 / 0.022). No level is clearly worse, so this is the delivered form of B3 now.

Gold: numbers 0.679, value_lenient 0.647, value 0.539, cell 0.507, record_lenient 0.022 (against B1: +0.011
[-0.065, +0.082] / +0.027 [-0.045, +0.097]; no level is clearly different). CV5-nogold, delivered form:
numbers 0.739, value_lenient 0.494.

The previous best, **B1** (2026-11-24): the vote of 6 block-model adapters (`outputs/final/v2`: the 7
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
| ★ B3: 7 models, sample vote, 4 of 7 (the final system of plan v4) | 0.679 | 0.647 | 0.539 | 0.507 | 0.022 |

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
gains, so the next step (approved by the user) is the 6 models of B1, each with the sample vote, on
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

**E4b: GRPO on the best 4B (2026-11-26; the user: "can you try GRPO on top of the best model to see if it
can further improve"; `outputs/cv5/grpo_aug.sh`, commit `67b9d25`; the settings and the rule were fixed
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
(the user: "if GRPO helps, go ahead with the gold look"); the prepared scripts of that look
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

**The fields of the best 4B on gold (2026-11-26, for the questions of the user; a report, not used to choose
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

**E6: the species mix-up and the tables of specimens (2026-11-26; the user, after the demonstration of gold
article 014: "fix the species mix-up"; CV only, the rules were written before each run; commit `8f58f97`).**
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

**E7: the start of the answers on the vLLM paths, and the review (2026-11-27).** The user asked for a
code-review before the next training. Its faults are fixed with tests (commits `b0e5825` to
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

**E8: the form of the tables in the input (2026-11-27; the user: "change the table input and retrain the best
4B"; `outputs/cv5/tableform_chain.sh`, the rule was in its header before the runs).** `--table-form` of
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
1. The gold scores were not computed again with version 2 (a gold score needs the user).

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

**Gold look 4 (2026-11-27, approved by the user: "do it if u think its a good idea as an expert in
fine-tuning"; `outputs/final/v6/gold_look4.sh`, the rule was in its header and in the HANDOFF before the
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
