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
| E0-4B | 4B LoRA, v10 recipe, seeds 3407 / 3408 (89 articles) | 0.436 / 0.592 | 0.294 / 0.455 | | NO_RECORDS collapse in folds 3 and 4 (see below) |
| E0-9B | 9B QLoRA, v10 recipe, seeds 3407 / 3408 (89 articles) | 0.427 / 0.512 | 0.304 / 0.314 | | NO_RECORDS collapse in folds 3 and 4 |
| E0-4B-cal | E0-4B with the calibrated decision (vLLM), seeds 3407 / 3408 | 0.611 / 0.624 | 0.448 / 0.481 | 0.720 | **accepted**: +0.123 [+0.047, +0.196] numbers against greedy on vLLM (0.430 / 0.560); see "The calibrated decision" |
| E0, folds 0-2 only | 4B (mean of 2 seeds) against 9B (mean of 2 seeds), 46 articles | 0.702 / 0.691 | 0.474 / 0.443 | 0.793 / 0.734 | 9B not better: numbers -0.011 [-0.062, +0.045], value_lenient -0.031 [-0.082, +0.012]; silver value -0.060 [-0.119, -0.016] (31 articles, sign test 12:12) |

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
