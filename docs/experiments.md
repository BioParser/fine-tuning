# Experiments

This log tracks the methods we tested, their scores, and which ones we kept. The current
gold-verified best system is marked with **★**. Adapters, datasets, and prediction files live in
`outputs/` and `data/` (outside git); each kept change notes its commit or config so runs can be
reproduced.

## Metrics and protocols

We evaluate at three levels. Every reported difference uses a paired bootstrap over articles (95%
confidence interval).

- **Client rows (CV):** compares predicted values against the delivered client TSV rows. Only
  `numbers` (value + taxon) and `value_lenient` (value + taxon + lenient trait match) are meaningful
  here, because client TSVs use curator-standardized trait names and vocabularies rather than the
  article's verbatim wording.
- **Silver ETS (CV):** compares against `bioparser-induce` table targets (57 non-gold articles with
  induced tables) after running the full `bioparser-extract` post-processing. All levels apply:
  `numbers`, `value_lenient`, `value`, `cell`, and `record_lenient` (full record match).
- **Gold (15 held-out articles, `outputs/gold/`):** manually verified against the original PDFs. All
  five ETS levels apply. Under protocol `CV5-nogold`, gold articles never appear in any training or
  CV split and are only evaluated on rare, pre-registered looks — never to tune hyperparameters.

| Protocol | Articles | Notes |
|---|---|---|
| `v10 CV` (Plans v1–v3) | 104 articles, 5 folds (`configs/cv_folds.json`) | Older MinerU parse; gold articles were still inside the folds because the gold set was built later. |
| `CV5-nogold` (Plans v4–v6) | 89 articles (same 5 folds minus the 15 gold articles) | Repaired parse (`d8c6f0e`). Built with `--exclude-articles gold`. |

**Metric v2 (`2026-11-27`, `7e91145`, E9):** Early runs used metric v1 for `value_lenient`, which mistook
bracketed units like `(kHz)` for trait abbreviations and split hyphenated words like
`Condylo-canine`. Metric v2 fixed both. All systems rose by roughly `+0.03` to `+0.04` on client
`value_lenient` without changing rankings. Tables from E9 onward use metric v2.

## Current best model

### ★ b4v6 (2026-12-02, gold-verified best, Plan v6)

- **Artifacts:** `outputs/final/b4v6/lora_adapter` (`r=32`) and standalone 16-bit checkpoint
  `outputs/final/b4v6/merged_16bit` (8.7 GiB, preserves all 15 `mtp.*` tensors for speculative
  decoding, Platt threshold `0.6556` baked into `bioparser_ft.json`).
- **Hugging Face (private):** `bioparser/bioparser-qwen3.5-4b-b4v6` (`merged_16bit`).
- **Recipe:** Single `Qwen/Qwen3.5-4B` model trained on 106 non-gold articles (88 client ETS
  articles with `--ets-targets --keep-unlinked-rows`, 2x augmentation, plus 30 verified blocks from
  18 unseen excluded PDFs, 0 gold overlap) with compact cross-block headers (`--doc-header`). Three
  5-epoch SWA views — weighted NLL (`configs/rtx3090x2_4b_v2.toml`, seed 3407), uniform NLL
  (`configs/rtx3090x2_4b_v2_clean.toml`, seed 3408), and verified on-policy RFT (+62 trajectories,
  seed 3409) — merged into one `r=32` adapter via equal `1/3` thin QR-SVD (`bioparser-soup --method
  svd --out-rank 32`, mean SVD energy 0.7534) and folded into `bf16` weights.
- **Scores:** Gold Look 6 (15 held-out articles, metric v2) micro `0.718 / 0.691 / 0.571 / 0.549 /
  0.132` (cell precision `0.597`; macro `0.641 / 0.588 / 0.516 / 0.533 / 0.103`). Beat `b4v5` on
  all five micro gold ETS levels under identical post-processing (`+0.002 / +0.009 / +0.003 / +0.005
  / +0.009`), lifted single-pass greedy `1x1` by `+0.037 / +0.039` (`0.656/0.627 -> 0.693/0.666`),
  and cut incomplete/looping blocks 10.5x on 5-fold CV5 (`0/202` greedy incomplete, `0.15%` sample
  incomplete).
- **Serving presets** (tested on one RTX 3090 via `scripts/vllm_server.sh` and `scripts/vllm_extract.py`):

```bash
# 1. Max accuracy (2.14x faster than legacy LoRA 1+8; MTP off so min_p=0.2 stays active)
VLLM_NO_LORA=1 scripts/vllm_server.sh 0 8000 /project/outputs/final/b4v6/merged_16bit "" --language-model-only
uv run --offline python scripts/vllm_extract.py --server http://127.0.0.1:8000 \
    --adapter outputs/final/b4v6/merged_16bit --no-adapter \
    --articles A.zip ... --cache-dir CACHE \
    --no-greedy --samples 8 --min-votes 5 --temperature 1.0 --min-p 0.2 --decision-threshold 0.50

# Fast preset (~3.2x faster, matches 8-sample quality on CV5): change to --samples 5 --min-votes 3

# 2. Article-level voting and ETS JSON post-processing (from cache)
uv run --offline bioparser-extract --articles A.zip ... \
    --models outputs/final/b4v6/merged_16bit --expand-samples --min-votes 5 \
    --decision-threshold 0.50 --table-taxa --context-fields --context-vote \
    --cache-dir CACHE --cache-only --out-dir OUT

# 3. Fast greedy preview (136 tok/s, 2.31x faster greedy, lossless on 1x1)
VLLM_NO_LORA=1 VLLM_MTP_TOKENS=2 scripts/vllm_server.sh 0 8000 /project/outputs/final/b4v6/merged_16bit "" --language-model-only
uv run --offline python scripts/vllm_extract.py --server http://127.0.0.1:8000 \
    --adapter outputs/final/b4v6/merged_16bit --no-adapter --articles A.zip ... \
    --cache-dir CACHE --samples 0 --decision-threshold 0.50
```

Previous stars for reference:

- **b4v5** (2026-11-30, Plan v5, single `Qwen3.5-4B` `r=32` 3-view soup on 88 non-gold articles
  without `--doc-header` or distillation; `outputs/final/b4v5/{lora_adapter,merged_16bit}`): Gold
  Look 5 micro `0.716 / 0.683 / 0.569 / 0.543 / 0.123` (macro `0.672 / 0.608 / 0.545 / 0.538 / 0.100`).
- **B3** (2026-11-26, updated 2026-11-27, Plan v4, 7-model 4B+9B ensemble, `4/7` votes): gold micro
  `0.679 / 0.646 / 0.538 / 0.510 / 0.031`.
- **B1** (2026-11-24, Plan v3, 6-model greedy ensemble, `3/6` votes): gold micro
  `0.668 / 0.620 / 0.531 / 0.490 / 0.025`.

## Gold set history (15 held-out articles)

All six gold looks scored under metric v2 (except the early `v10` and `B0` reference rows). With
15 articles, paired bootstrap intervals are wide, so model selection always happens on CV first.

| Date | System | Plan | Models | Micro `num / vl / val / cell / rec_len` | Macro `num / vl / val / cell / rec_len` |
|---|---|---|---|---|---|
| 2026-11-20 | `v10` single 4B (CV predictions on gold) | v1 | 1 (4B) | 0.508 / 0.449 / 0.095 / 0.088 / 0.000 | — |
| 2026-11-23 | `B0` (6-model vote, evidence only) | v3 | 6 (4B+9B) | 0.668 / 0.598 / 0.111 / 0.106 / 0.000 | — |
| 2026-11-24 | `B1` (`B0` + article trait/taxon names) | v3 | 6 (4B+9B) | 0.668 / 0.620 / 0.531 / 0.490 / 0.025 | 0.641 / 0.557 / 0.510 / 0.508 / 0.045 |
| 2026-11-26 | `4B pair` (sample vote, 1/2, reported only) | v4 | 2 (4B) | 0.727 / 0.696 / 0.581 / 0.542 / 0.013 | 0.658 / 0.610 / 0.542 / 0.526 / 0.037 |
| 2026-11-26 | `9B pair` (sample vote, 1/2, reported only) | v4 | 2 (9B) | 0.687 / 0.656 / 0.529 / 0.511 / 0.029 | — |
| 2026-11-26 | `4B aug pair` (sample vote, 1/2, reported only) | v4 | 2 (4B) | 0.711 / 0.669 / 0.559 / 0.551 / 0.082 | 0.672 / 0.607 / 0.543 / 0.544 / 0.120 |
| 2026-11-26 | `4 models` (9B first, 2/4, reported only) | v4 | 4 (4B+9B) | 0.712 / 0.684 / 0.548 / 0.529 / 0.025 | — |
| 2026-11-26 | `B3` old (7 models, sample vote, 4/7) | v4 | 7 (4B+9B) | 0.679 / 0.647 / 0.539 / 0.507 / 0.022 | — |
| 2026-11-27 | `B3 now` (`B3` + E10 fixes + `--context-vote`) | v4 | 7 (4B+9B) | 0.679 / 0.646 / 0.538 / 0.510 / 0.031 | 0.616 / 0.552 / 0.497 / 0.505 / 0.048 |
| 2026-11-30 | `b4v5` greedy `1x1` (bookkeeping only) | v5 | 1 (4B) | 0.656 / 0.627 / 0.526 / 0.499 / 0.135 | 0.650 / 0.593 / 0.536 / 0.526 / 0.118 |
| 2026-11-30 | `b4v5` (`1+8 v5`, Gold Look 5) | v5 | 1 (4B) | 0.716 / 0.683 / 0.569 / 0.543 / 0.123 | 0.672 / 0.608 / 0.545 / 0.538 / 0.100 |
| 2026-12-02 | `b4v5 now` (cached Look 5 + E25/E31b code) | v5 | 1 (4B) | 0.716 / 0.683 / 0.569 / 0.544 / 0.123 | 0.672 / 0.608 / 0.545 / 0.538 / 0.101 |
| 2026-12-02 | `b4v6` greedy `1x1` (bookkeeping only) | v6 | 1 (4B) | 0.693 / 0.666 / 0.551 / 0.523 / 0.138 | 0.642 / 0.587 / 0.514 / 0.525 / 0.108 |
| 2026-12-02 | **★ b4v6** (single 4B, `merged_16bit`, `1+8 v5`) | v6 | **1 (4B)** | **0.718 / 0.691 / 0.571 / 0.549 / 0.132** | 0.641 / 0.588 / 0.516 / 0.533 / 0.103 |

Notes on the six looks:

- **Looks 1–2 (2026-11-23..24, Plan v3, `9750810`, `f8eef18`):** Adding article trait and taxon name
  restoration (`B0 -> B1`) jumped gold `value` F1 from `0.111` to `0.531` and `cell` F1 from `0.106`
  to `0.490` (aligned `verbatimTraitName` agreement rose from `0.17` to `0.81`).
- **Look 3 (2026-11-26, Plan v4, `736c583`):** `B3` beat `B1` on `numbers` (`+0.011 [-0.065,
  +0.082]`) and `value_lenient` (`+0.027 [-0.045, +0.097]`) with no metric clearly below zero, so it
  replaced `B1`. On gold, `4B pair` scored higher than `B3`, but we did not switch to it because
  `B3` won on CV (`+0.037 [+0.005, +0.059]`).
- **Look 4 (2026-11-27, Plan v4, `809bc55`):** Re-running `B3`'s cached outputs through the reviewed
  extract pipeline (E10) with `--context-vote` (E12) lifted `record_lenient` from `0.022` to `0.031`
  (`+0.009`) with no regressions (`B3 now`).
- **Look 5 (2026-11-30, Plan v5, pre-registered in `outputs/final/b4v5/gold_look5.sh`):** Single-model
  `b4v5` beat 7-model `B3 now` across all 10 micro and macro gold levels (`+0.037` micro `numbers`,
  `+0.036` `value_lenient`, `+0.030` `value`, `+0.034` `cell`, `+0.092` `record_lenient` = 3.97x).
  Against `B1`, `value_lenient` was statistically significant (`+0.062 [+0.009, +0.125]`). On aligned
  gold records (`793` for `b4v5` vs `588` for `B3 now`), `verbatimLocality` rose `0.469 -> 0.653`,
  `statisticalMethod` `0.957 -> 1.000`, `lifeStage` `0.656 -> 0.687`, `traitName` `0.633 -> 0.663`,
  and `verbatimTraitName` `0.854 -> 0.869`.
- **Look 6 (2026-12-02, Plan v6, pre-registered in `outputs/final/b4v6/gold_look6.sh`):** Evaluated
  standalone `outputs/final/b4v6/merged_16bit` (`1+8 v5`, `p_no > 0.50`, identical protocol to Look 5)
  against cached `b4v5` re-extracted with the same current post-processing (`b4v5 now`). `b4v6`
  improved on all five micro gold ETS levels (`numbers +0.002 [-0.028, +0.022]`, `value_lenient
  +0.009 [-0.021, +0.030]`, `value +0.003 [-0.027, +0.025]`, `cell +0.005 [-0.013, +0.026]`,
  `record_lenient +0.009 [-0.009, +0.027]`, 5-metric mean `0.5269 -> 0.5323`; cell precision
  `0.577 -> 0.597`) and lifted greedy `1x1` sharply (`0.656/0.627 -> 0.693/0.666`, `record_lenient
  0.135 -> 0.138`), beating 7-model `B3 now` across all five micro levels (`+0.039 / +0.045 / +0.033
  / +0.039 / +0.102`, 4.26x `record_lenient`). Macro `record_lenient` rose (`0.101 -> 0.103`), while
  a drop on one small article (`040`: `0.836 -> 0.465`) dipped macro `numbers/vl/val/cell` slightly
  (`0.672 -> 0.641`). By the pre-registered rule (zero CIs below 0, higher 5-metric micro mean),
  `b4v6` replaced `b4v5` as **★**.

## Early work: Plans v1 to v3 (`v10 CV`, 104 articles, 2026-11-19 to 2026-11-24)

### Plan v1 — initial block model (2026-11-19 to 2026-11-21)

| Date | Method (4B LoRA `r=16`, lr `1e-4`, 3 epochs) | numbers | value_lenient | value | Notes |
|---|---|---|---|---|---|
| 2026-11-20 | `v10` base, seed 3407 | 0.630 | 0.497 | 0.314 | Baseline; single-fold variance is ~`±0.15` value F1 |
| 2026-11-20 | `v10` base, seed 3408 | 0.673 | 0.537 | 0.346 | Seed choice alone shifts F1 by ~`0.04` |
| 2026-11-21 | Cross-block glossary | — | — | — | No clear gain; kept off |
| 2026-11-21 | Simulated augmentation (2.0x, 2 seeds) | +0.055 | +0.015 | +0.036 | Not clearly significant here, but cut invented numbers `4.7% -> 3.3%` |
| 2026-11-20 | Sparse-reward GRPO | — | — | — | Failed go/no-go check |

### Plan v2 — JSON table-mapping pipeline (2026-11-21 to 2026-11-22, abandoned)

We tried having the model output a compact JSON schema per HTML table (`tables.py`, `maptask.py`)
and expanding cells deterministically in code. Even after three iterations, recall stayed too low
and the block model beat it by a wide margin, so we dropped mapping training (keeping `tables.py`,
`maptask.py`, and `induce.py` for silver evaluation and post-processing).

| Date | Method | numbers (client) | Notes |
|---|---|---|---|
| 2026-11-21 | Mapping SFT v1 | 0.223 (block 0.646) | Too many tables marked `"records": false` |
| 2026-11-21 | Mapping SFT v2 | 0.401 (block 0.646) | Still well below block model |
| 2026-11-22 | Mapping v3 (4B / 9B) | 0.502 / 0.404 (block 0.777) | Recall 0.39 vs 0.82; stopped and returned to block model |

### Plan v3 — multi-model voting and article names (2026-11-22 to 2026-11-24)

| Date | Method (`v10 CV`, client rows) | numbers | value_lenient | Notes |
|---|---|---|---|---|
| 2026-11-22 | Single 4B seed (104 articles) | 0.628 | 0.492 | — |
| 2026-11-22 | 2-seed vote (2/2) | 0.678 | 0.530 | Improved all levels |
| 2026-11-22 | 9B QLoRA, single seed (4 folds) | 0.662 | — | Comparable to 4B seeds (`0.618 / 0.676`) |
| 2026-11-23 | 4-model vote (3x 4B + 1x 9B) | 0.705 | — | + evidence filter -> `0.714` |
| 2026-11-23 | 5-model vote (+ 4B aug, 2/5, folds 0,2,4) | 0.760 | 0.611 | Beat 4-model (`0.747 / 0.597`) |
| 2026-11-23 | Round 2 GRPO (fold 0, 54 short blocks) | 0.529 | 0.401 | Worse than SFT (`0.595 / 0.466`); rejected |
| 2026-11-23 | 6-model vote (3/6, + 2nd 4B aug seed) | 0.780 | 0.638 | `+0.020 / +0.027` (`31:9` articles); became `B1` |

On 2026-11-24 (57 non-gold silver articles), restoring article trait and taxon names
(`traitnames.py`, `taxonnames.py`, `maptask.derive_fields`) lifted a single `v10` run's `value` F1
from `0.07` to `0.72` (and `0.743` after the range-label fix in `2fa2004`, `B2`). Switching voting
keys to accepted scientific names (`0877fac`, 2026-11-24) was neutral (`0.763 -> 0.764`) and kept so
adapters with different name styles can vote together.

## Plan v4 — CV5-nogold, calibration, sample voting, and B3 (E0–E12, 2026-11-24 to 2026-11-27)

All runs below use `CV5-nogold` (89 client / 57 silver articles). Early rows (E0–E8) used metric v1;
E9–E12 used metric v2.

| Date | ID | Change | Client `num / vl` | Silver `val` | Decision |
|---|---|---|---|---|---|
| 2026-11-24 | E0 | 4B & 9B `v10` baseline (2 seeds each) | 4B `0.436/0.294`, `0.592/0.455`; 9B `0.427/0.304`, `0.512/0.314` | — | `NO_RECORDS` collapse on folds 3–4 |
| 2026-11-25 | E0-cal | Platt calibration on `P("no")` (`a2eb65c`, `4e31c15`) | 4B `0.611/0.448`, `0.624/0.481` | 0.720 | **Accepted** (`+0.123 [+0.047, +0.196]` vs greedy) |
| 2026-11-25 | E0-vote | Greedy + 8 samples (`T=1.0, min_p=0.2`), `4/9` vote (`3f0c0e2`) | 4B s3407 `0.708/0.533` (greedy `0.636/0.481`) | 0.779 | **Accepted** (`+0.071 [+0.043, +0.106]`, `50:17`) |
| 2026-11-25 | E2d | `keyed_taxon` (no taxon ditto `"`, `c8f3246`) | `0.702/0.494` (base `0.708/0.533`) | — | Rejected (`vl -0.039 [-0.067, -0.003]`) |
| 2026-11-24 / 26 | E4 / E4b | vLLM GRPO (8 samples, `a6b1d76` / `67b9d25`, `--records-only`) | E4b `0.750/0.539` (SFT `0.767/0.567`) | 0.794 | Rejected (dropped unrewarded fields; silver `rec_len -0.078`) |
| 2026-11-26 | E5b-aug | 4B with 2x augmentation, 2 seeds, `4/9` vote | `0.767/0.567`, `0.749/0.543` | — | **Accepted** (`+0.064 [+0.007, +0.118]` vs unaugmented 4B) |
| 2026-11-26 | E5b-vote7 | 7-model ensemble (`B1` + 9B s3408), `4/7` vote, extract form | `0.739/0.494` (v1) | 0.797 | **Accepted** (became `B3`, beat 4B pair `+0.037`) |
| 2026-11-26 | E6 | Specimen pooling & `--table-taxa` on raw `v10` 4B (`8f58f97`) | `--table-taxa` `0.739/0.462` (off `0.748/0.468`) | 0.811 | Kept as options (silver `+0.008`, hurt client curator names) |
| 2026-11-27 | E7 | Force `"ref"` only, not `"ref="` (`b0e5825`) | vote `0.757/0.569`, greedy `0.735/0.551` | 0.814 | **Kept** (bugfix; greedy `+0.022 [+0.003, +0.046]`) |
| 2026-11-27 | E8 | `--table-form` `labeled` / `expanded` (`880a14a`) | `0.768/0.563`, `0.760/0.584` (HTML `0.757/0.569`) | 0.812 / 0.810 | Rejected (silver `rec_len -0.043` / `-0.037`) |
| 2026-11-27 | E9 | Metric v2 for `value_lenient` (`7e91145`) | B3 `0.494 -> 0.523` | — | Scorer bugfix; same ranking |
| 2026-11-27 | E10 | Extract code fixes on cached `B3` outputs | `0.749/0.554` (`+0.010/+0.030`) | 0.822 | **Accepted** (`+0.030 [+0.009, +0.062]` client `vl`) |
| 2026-11-27 | E11 | `--context-fields` (`c0b776f`) on `B3` | unchanged | unchanged | Kept as option (silver `cell +0.007`, `p<0.001`) |
| 2026-11-27 | E12 | `--context-vote` over 7 `B3` members (`babf031`) | unchanged | unchanged | **Accepted** (silver `rec_len 0.045 -> 0.082`, `cell +0.009`) |

Key findings from Plan v4:

- **Untrained models produce unusable output (2026-11-25..26, `baf5550`):** Without fine-tuning, both Qwen3.5-4B and
  Qwen3.5-9B score `0.000` as delivered because they ignore the tab-separated `key=value` format.
  Even after repairing the layout in a script, untrained 9B reaches only `0.246` numbers F1 and
  untrained 4B `0.007`. Fine-tuning lifts both by `+0.40` to `+0.70` F1.
- **`NO_RECORDS` collapse and Platt calibration:** Under standard token-averaged SFT, the first
  answer token (`ref` vs `no`) is 1 out of ~16,000 tokens per step and can drift upward on folds
  3–4 (`P("no")` reached `0.93` even on training blocks with records, turning all test blocks empty).
  Adding an explicit first-token cross-entropy loss (`--decision-weight` `0.01` or `0.003`) rescued
  fold 3 but hurt recall on healthy folds (`0.83x` target lines vs `1.18x`). Because collapsed
  adapters still ranked empty blocks above record blocks (`0.99` vs `0.94`), fitting a Platt
  threshold on training blocks (`bioparser-calibrate`, floored at `0.5`) rescued folds 3–4 at zero
  content cost (`+0.123 [+0.047, +0.196]` numbers F1).
- **Sample voting beats greedy and MBR:** Drawing 8 stochastic samples at `T=1.0, min_p=0.2` plus
  greedy and taking a `4/9` vote gave `+0.071 [+0.043, +0.106]` numbers F1 and `+0.052`
  `value_lenient` on a single 4B adapter (and `+0.054` to `+0.075` on 9B). Without `min_p`, samples
  terminated early on long tables; `min_p=0.2` pruned tail noise while keeping real near-ties.
- **4B vs 9B:** With the same recipe (pair union, extract form), 9B minus 4B was `-0.020 [-0.055,
  +0.015]` numbers / `-0.040 [-0.084, +0.009]` `value_lenient` on CV, and `-0.041 / -0.040` on gold.
  9B had slightly better full-record context (`+0.067` silver `rec_len`, not significant) while
  costing ~2x the GPU time to train and serve. 4B with 2x augmentation beat 9B cleanly on CV.
- **Why early GRPO failed (E4, E4b):** Rewarding only `numbers` + `value_lenient` caused the model
  to drop unrewarded context columns (`lifeStage` `25.4% -> 14.4%`, `locality` `47.5% -> 37.9%`,
  `n` `60.6% -> 49.5%`), cutting silver `record_lenient` by `-0.078 [-0.164, -0.010]`.
- **vLLM vs HF parity:** Same weights can diverge on greedy near-ties across engines (`7:20`
  articles on folds 0–2), so every comparison uses a single engine.

## Plan v5 — One deployed 4B model (E13–E24, 2026-11-27 to 2026-11-30)

Goal: replace the 7-model 4B+9B `B3` ensemble with a single `Qwen3.5-4B` `r=32` model while
improving full-record ETS fidelity (`silver record_lenient` and `cell`). All CV runs use
`CV5-nogold` (89 client / 57 silver, metric v2).

### 5-fold progression on CV5-nogold

| Date | System | Models | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val / num` | Silver macro `rec_len / cell` |
|---|---|---|---|---|---|---|
| 2026-11-27 | `B3 x7rv` (Plan v4) | 7 (4B+9B) | 0.768 / 0.569 | 0.656 / 0.456 | 0.093 / 0.767 / 0.822 / 0.850 | 0.090 / 0.682 |
| 2026-11-27 | `B3 x7rv_fixed` (E13 code fixes) | 7 (4B+9B) | 0.781 / 0.577 | 0.680 / 0.466 | — | — |
| 2026-11-28 | `sqb4aug_s3407_v4` (E14 article vote) | 1 (4B) | 0.804 / 0.552 | 0.722 / 0.488 | 0.108 / 0.780 / 0.831 / 0.853 | 0.105 / 0.722 |
| 2026-11-28 | `b4v2w_s3407_swa` (`etsaug` v1, E16) | 1 (4B) | 0.769 / 0.438 | — | 0.195 / — / — / — | 0.146 / — |
| 2026-11-29 | `b4clean_v2wc_soup_v4` (E17, 2-view) | 1 (4B) | 0.775 / 0.590 | 0.702 / 0.480 | 0.218 / 0.782 / 0.809 / 0.833 | 0.181 / 0.713 |
| 2026-11-29 | `b4clean_3view_final_1x1` (E23, greedy) | 1 (4B) | 0.743 / 0.578 | 0.686 / 0.476 | 0.215 / 0.782 / 0.795 / 0.813 | 0.164 / 0.712 |
| 2026-11-29 | **b4clean_3view_final_v5** (E23, `b4v5` recipe) | **1 (4B)** | **0.782 / 0.605** | **0.711 / 0.488** | **0.229 / 0.791 / 0.819 / 0.841** | **0.185 / 0.727** |

### Step-by-step decisions (E13–E24)

- **E13 (2026-11-27, code and evidence fixes, accepted):** Fixed OCR-glued genus names (`taxonnames.py`),
  synonym tie-breaking and 15x regex speedup in `maptask.py`, `sp. nov.` vote keys, header-row
  misclassification in `evidence.py` (`82 -> 40` across 961 tables), multi-row table header repeat,
  and SHA-256 adapter cache keys. On identical cached `B3` outputs: client micro `+0.013 [+0.001,
  +0.035]`, macro `+0.024 [+0.003, +0.057]` (`8:0` articles, `p=0.008`), zero regressions.
- **E14 (2026-11-28, article-level sample voting, accepted):** Saving all `1+8` raw block outputs in cache and
  voting at the article level (`bioparser-extract --expand-samples`) beat block-level `select_text`
  by `+0.033` micro / `+0.048` macro `numbers` (`43:18`, `p=0.002`) on `sqb4aug_s3407`. A single 4B
  adapter beat 7-model `B3` on client macro (`+0.066 [+0.026, +0.112]`) and silver macro `cell`
  (`+0.041 [+0.003, +0.082]`).
- **E15 (2026-11-28, SFT v2 recipe and QR-SVD SWA/soup, accepted):**
  - Pure Dynamic Fine-Tuning (`-p.detach() * log p`) collapsed to a `p -> 0` fixed point on Fold 0
    (outputs stopped right after `ref=`). Replaced with fused-LM-head NLL (`losses.py`), keeping
    delimiter weights at `1.0`.
  - Winning SFT v2 profile (`configs/rtx3090x2_4b_v2.toml`): full Gated DeltaNet LoRA (adding
    `in_proj_a`, `in_proj_b`), `r=32`, `alpha=16`, `rsLoRA`, `LoRA+` (2x LR on `lora_B`), `lr=8e-5`
    cosine, `L^0.5` sequence balancing, mild salient/key weighting (`0.85 / 1.25`), `decision_boost=3`,
    NEFTune `alpha=5`, 5 epochs, and exact thin QR-SVD SWA over the last 3 checkpoints (`swa_last=3`).
    Companion View 2 (`rtx3090x2_4b_v2_clean.toml`) uses uniform NLL and seed 3408.
  - On Fold 0, a 50/50 QR-SVD soup (`0.9979` energy) beat both SWA parents at zero extra serving
    cost (`0.681 / 0.473` client micro vs `0.666 / 0.465` and `0.660 / 0.461`).
- **E16–E17 (2026-11-28..29, PDF-only target purification `etsclean`, accepted):**
  - Two early versions hurt recall: `etsaug` v1 (`align_traits=True`) emitted `"kg min"` on article
    `053` and dropped client `value_lenient` `-0.114`; `etsaug2` v2 dropped unlinked rows (leaving
    gaps inside tables) and over-augmented (`3x`), dropping client micro to `0.657`.
  - Non-destructive `etsclean` (`--ets-targets --keep-unlinked-rows`, `2x` augmentation with
    `cut,value,taxon,negative`) strips curator-only columns (`measurementDeterminedBy` and ungrounded
    context fields) while keeping every text-supported row intact. On Fold 4 (2026-11-28), 2-view
    `etsclean` soup hit `0.846 / 0.738` client micro and `0.364` silver `record_lenient` (6.9x
    `sqb4aug`). Across all 5 folds (E17, 2026-11-29), it doubled silver `record_lenient`
    (`0.108 -> 0.218`) and beat 7-model `B3` on every headline metric.
- **E18–E20 (2026-11-29, rejected experiments):**
  - **E18 (2026-11-29, OOF post-processing):** Logistic block gate matched simple `p_no > 0.50`
    (`0.941` OOF block accuracy vs `0.886` from overfit 5-epoch train Platt thresholds). GBDT fact
    reranker lost to simple majority voting (`0.762` vs `0.775` micro) and was rejected.
  - **E19 (2026-11-29, `out_rank=64` soup):** Lossless rank-64 merging on Fold 1 scored worse than
    rank-32 truncation on every metric (`0.785/0.617` vs `0.796/0.635` client; `0.728` vs `0.757`
    silver `cell`). Rank-32 truncation acts as a spectral denoiser.
  - **E20 (2026-11-29, SimPO / LN-DPO on Fold 0):** 372 OOF error-taxonomy pairs lifted greedy silver
    `cell` (`0.690 -> 0.727`), but hurt client micro (`0.696 -> 0.675`, `P=0.00`) via recall loss on
    multi-page tables, both standalone and when souped (`75/25`). Rejected.
- **E21 & E23 (2026-11-29, on-policy verified RFT + 3-view soup, accepted):**
  - Running `1+8` rollouts on non-augmented training blocks and filtering with `verifier_reward.py`
    (`--min-reward 0.90`, zero hallucinated numbers/taxa, complete outputs) yielded `39–88` verified
    trajectories per fold (`bioparser-rft-build`). Training a fresh `r=32` adapter on `etsclean + RFT`
    (seed 3409) and merging `v2w + v2c + rft` via thin QR-SVD (`out_rank=32`, mean energy `0.761`)
    improved all 14 metrics over the 2-view soup on 5-fold CV. A 3.5-epoch 4th view (`b4clean_ep35`)
    underfit and degraded the soup (`-0.020`), so we stayed at 3 views.
  - Five inference/post-processing flags were independently ablated on all 89/57 CV articles:
    `p_no > 0.50` (`+0.001` micro, OOF block acc `0.891 -> 0.931`), strict majority `min_votes=5`
    (beat `4/9` on 14/14 metrics and `6/9` on all metrics), `pool=False` (fixed article `180`
    `0.445 -> 0.957`), `--table-taxa` (all 14 metrics up, `P=0.95–0.98` now that targets are
    PDF-purified), and `--context-fields` (`+0.039` silver `record_lenient`).
- **E22 (2026-11-29, Fold 0 SAPO RLVR pilot):** Using `score_block_full` (all columns + grounding + truncation),
  IS-corrected SAPO with frozen-SFT `k3` KL (`beta=0.02`, `lr=3e-6`, 25 steps) was the first RL run
  without field-omission collapse: `+0.026/+0.022` on Fold 0 greedy and `+0.002/+0.004` on `1+8 v4`.
  Held out of `b4v5` pending multi-fold validation (tested in E30b–E30c).
- **E24 & Gold Look 5 (2026-11-29..30, accepted as ★ `b4v5`):** Trained the exact E23 3-view recipe on all 88
  non-gold articles (`+109` verified RFT trajectories), merged to `outputs/final/b4v5/lora_adapter`
  and `merged_16bit`, and ran the single pre-registered Gold Look 5 on 2026-11-30 (results in the
  gold table above).

## Plan v6 — Context fixes, serving speed, doc headers, distillation, and `b4v6` (E25–E32, 2026-11-30 to 2026-12-02)

### E25 — `contextfields.py` fixes (2026-11-30, accepted, zero GPU cost)

Error inspection on E23's `2,679` aligned silver records isolated two bugs: `_STATISTIC` swallowed
trailing sentence periods (`"mean ± SD." -> "SD."`, breaking 232 records on article `139`), and
continuation tables (`"Table 1. Continued"`) dropped parent captions (breaking 71 `lifeStage`
records on `070`). Fixing both (`_effective_captions`, tighter regex) and aligning `score_cv5_v2.py`
block ordering lifted E23 on 5-fold CV with identical predictions:

- Silver micro `record_lenient`: `0.229 -> 0.249` (`+0.021`, 2.68x `B3`, `p=0.003`).
- Silver micro `cell`: `0.791 -> 0.800` (`+0.009`, first run to reach `0.800`).
- Silver macro `record_lenient`: `0.185 -> 0.197`.

### E26 — Serving throughput, MTP=2, temperature, and voting count (2026-11-30)

We updated `scripts/export_merged_16bit.py` to keep Qwen3.5's 15 `mtp.*` speculative-decoding
tensors and benchmarked 8 non-looping Fold 0 record blocks (`b4v5` weights, 1x RTX 3090):

| Serving setup | Greedy `1x1` (`10.8k` tok) | Batched `8x` (`~81k` tok) | End-to-end (`--no-greedy` vs `1+8`) |
|---|---|---|---|
| Legacy LoRA (`MTP=0`, `T=1.0, min_p=0.2`) | 184.4 s (`58.8 tok/s`) | 211.8 s (`378.8 tok/s`) | 396.2 s (1.00x, `1+8`) |
| `merged_16bit` (`NO_LORA, MTP=0, min_p=0.2`) | 137.7 s (`78.7 tok/s`) | 185.2 s (`437.9 tok/s`) | **185.2 s (2.14x, lossless)** |
| `merged_16bit` (`NO_LORA, MTP=2, T=0.7, top_p=0.95`) | **79.7 s (`136.0 tok/s`)** | 119.8 s (`721.0 tok/s`) | 119.8 s (3.31x; disables `min_p`) |

Fold 0 temperature and MTP accuracy check (`b4clean_3view_soup_f0`, `5/8` vote):

| Sampling config (`8` samples, `5/8`) | Client micro `num / vl` | Silver micro `rec_len / cell / vl / num` | Verdict |
|---|---|---|---|
| **`T=1.0, min_p=0.2` (`MTP=0`)** | **0.703 / 0.487** | **0.234 / 0.732** / 0.724 / **0.763** | **Best — keep default** |
| `T=0.70, min_p=0.2` (`MTP=0`) | 0.690 / 0.476 | 0.111 / 0.711 / 0.705 / 0.742 | Rejected |
| `T=0.55, min_p=0.2` (`MTP=0`) | 0.699 / 0.484 | 0.130 / 0.724 / 0.715 / 0.748 | Rejected |
| `T=1.0, top_p=0.90` (`MTP=2`) | 0.675 / 0.461 | 0.104 / 0.705 / 0.691 / 0.721 | Rejected (`-0.026` client) |
| `T=0.60, top_p=0.95` (`MTP=2`) | 0.684 / 0.471 | 0.231 / 0.732 / 0.729 / 0.757 | Rejected (`-0.019` client, `P=0.01`) |
| `T=0.50, top_p=0.95` (`MTP=2`) | 0.683 / 0.467 | 0.104 / 0.724 / 0.702 / 0.736 | Rejected |

Why `T=1.0, min_p=0.2` wins: `min_p=0.2` already forces greedy choices on confident tokens and only
samples genuine near-ties, giving uncorrelated samples for consensus. Lowering `T` collapses ties
into correlated errors, and vLLM disables `min_p` when `MTP=2` is active. On `1x1` greedy, `MTP=2`
achieved 95–99% draft acceptance with zero accuracy loss (`0.658 -> 0.673`), so we use `MTP=2` for
greedy previews and `MTP=0` for consensus voting.

5-fold voting count ablation (89 client / 57 silver, E25 context fixes):

| Voting mode (`p_no > 0.50`, `no-pool`) | Passes / block | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / vl / num` |
|---|---|---|---|---|
| **`stoch_8_v5` (`--no-greedy`, `5/8`)** | 8 (1 batch) | **0.780 / 0.604** | **0.707 / 0.486** | **0.248 / 0.800 / 0.816 / 0.836** |
| **`stoch_5_v3` (`--no-greedy`, `3/5`)** | **5 (1 batch)** | **0.777 / 0.598** | **0.707 / 0.484** | **0.247 / 0.798 / 0.815 / 0.835** |
| `stoch_6_v4` (`4/6`) | 6 (1 batch) | 0.773 / 0.597 | 0.697 / 0.479 | 0.247 / 0.793 / 0.812 / 0.832 |
| `adapt_flag8_clean4` (2-step) | 6.33 | 0.767 / 0.595 | 0.697 / 0.480 | 0.244 / 0.790 / 0.800 / 0.820 |
| `greedy_1x1` (`MTP=2` safe) | 1 | 0.743 / 0.578 | 0.680 / 0.467 | 0.231 / 0.788 / 0.795 / 0.813 |

The consensus sweet spot is `60–62.5%` (`3/5` or `5/8`). Skipping the separate greedy pass
(`--no-greedy`) gives a lossless 2.14x speedup with 8 samples, and `3/5` is statistically
indistinguishable from `5/8` on all 14 metrics (`p=0.89–1.00`) at ~3.2x speedup.

### E27–E30 — Fold 0 and 2-fold gates: doc header, `r=64`, distillation, SAPO (2026-11-30 to 2026-12-01)

| Date | Experiment | Scope | Client micro `num / vl` | Silver micro `rec_len / cell / num` | Decision |
|---|---|---|---|---|---|
| 2026-11-29 | Plan v5 2-view base (`b4clean_v2wc_soup_f0`) | Fold 0 | 0.672 / 0.458 | 0.121 / 0.702 / 0.726 | Reference (2 incomplete) |
| 2026-11-30 | **E27:** `--doc-header` 2-view (`b4dh_v2wc_soup_f0`) | Fold 0 | 0.681 / 0.473 | 0.205 / 0.709 / 0.745 | **Accepted** (14/14 up; `0` incomplete) |
| 2026-11-30 | **E28:** LoRA `r=64` (3-view `s32` / `s64` vs `r=32`) | Fold 0 | 0.687/0.475, 0.667/0.454 (`r=32`: 0.703/0.487) | 0.219/0.709, 0.161/0.707 (`r=32`: 0.234/0.732) | Rejected (overfit at ~376 blocks, 0/14) |
| 2026-11-30 | **E29:** `--doc-header` + verified distillation (2-view) | Fold 0 | 0.705 / 0.497 | 0.209 / 0.710 / 0.755 | **Accepted** (`+0.025/+0.023` over E27, `P=0.97`) |
| 2026-11-30 | **E30a:** E29 + verified RFT (3-view) | Fold 0 | **0.711 / 0.498** | 0.230 / 0.719 / **0.777** | **Accepted** (greedy `rec_len` `0.153 -> 0.269`, `0` incomplete) |
| 2026-12-01 | **E30b–c:** 45-step SAPO RLVR (`0% / 25% / 50% / 100%`) | Folds 0+1 (31 art.) | `0%`: **0.742/0.556**; `25%`: 0.731/0.546; `100%`: 0.724/0.543 | `0%`: 0.192/**0.770/0.801**; `100%`: **0.248**/0.754/0.772 | Rejected for `b4v6` (see below) |

Notes on E27–E30:

- **E27 (2026-11-30, `--doc-header`):** Injecting up to 1,200 chars of parent table captions and Methods
  locality/unit/stage/dispersion sentences into `<context>...</context>` on non-first blocks
  improved all 14 metrics on Fold 0 and lifted silver `record_lenient` by `+0.084` (`0.121 -> 0.205`).
- **E28 (2026-11-30, `r=64`):** Doubling LoRA rank from `r=32` (64.9M params) to `r=64` (129.9M params)
  lowered training loss (`0.0404 -> 0.0380`) but lost on all 14 validation metrics, confirming
  `r=32` + rank-32 QR-SVD soup is the right capacity for this corpus size.
- **E29 (2026-11-30, verified distillation from unseen PDFs):** From the 27 excluded non-gold PDFs (disjoint
  from all 89 CV5 and 15 gold articles), we annotated and verified blocks using
  `scripts/verify_teacher_distill.py` (`invented_numbers == 0`, `evidence_rate >= 0.975`, PDF-only
  column purification). A corpus-wide SHA-256 audit on 2026-12-01 caught one duplicate PDF pair
  (`077.zip == 054.zip`, where `054` is in Fold 3 test); we quarantined `077_p1.json` and retrained
  Fold 3 cleanly, leaving 30 verified blocks across 18 unseen articles (12 positive blocks / 220
  records + 18 authentic hard-negative table blocks such as regressions, GenBank tables, and PCA
  loadings).
- **E30b–E30c (2026-12-01, SAPO RLVR rejected for `b4v6`):** Although 45-step SAPO lifted `record_lenient`
  across both Fold 0 and Fold 1 (`0.192 -> 0.248`, `+0.055 [+0.001, +0.178]`), `grpo_v2.py` excluded
  training blocks exceeding `6,144` target tokens and masked truncated rollouts. That pulled down
  recall on Fold 1's giant dense tables (`067`, `156`, `139#2`: `-0.021/-0.018` client micro,
  `-0.034` silver numbers), even when souped at 25%. We dropped SAPO/RLVR from the codebase and kept
  pure SFT + RFT + QR-SVD soup.

### E31 — Full 5-fold CV5-nogold comparison and `defined_trait_name` bugfix (2026-12-01 to 2026-12-02)

All runs evaluated on the exact 89 client / 57 silver articles (`202` blocks) with `v5` voting,
`p_no > 0.50`, `no-pool`, and E25 context fixes:

| Date | 5-fold CV5-nogold system | Client micro `num / vl` | Client macro `num / vl` | Silver micro `rec_len / cell / val / num` | Silver macro `rec_len / cell / val / num` | Incomplete (`greedy / samples`) |
|---|---|---|---|---|---|---|
| 2026-11-30 | Plan v5 3-view (`b4clean_3view`, E25) | 0.781 / 0.605 | **0.711 / 0.488** | **0.249 / 0.800 / 0.819** / 0.841 | 0.197 / 0.730 / 0.728 / 0.765 | 3 / 21 (`1.59%`) |
| 2026-12-01 | Plan v6 2-view (`b4dh_distill_v2wc`, E31a) | **0.790 / 0.614** | 0.707 / 0.485 | 0.248 / **0.800** / 0.814 / **0.842** | 0.185 / 0.723 / 0.730 / 0.771 | 2 / 10 (`0.77%`) |
| 2026-12-01 | **Plan v6 3-view (`b4dh_distill_3view`, E31b)** | 0.779 / 0.594 | 0.705 / 0.484 | 0.243 / 0.798 / 0.810 / 0.838 | **0.202 / 0.737 / 0.732 / 0.773** | **0 / 2 (`0.15%`)** |
| 2026-12-01 | Plan v6 6-view cross-regime (`hybrid6`, E31c) | 0.769 / 0.593 | 0.704 / 0.481 | 0.229 / 0.799 / 0.807 / 0.831 | 0.184 / 0.734 / 0.733 / 0.771 | 1 / 6 (`0.46%`) |
| 2026-12-02 | Plan v6 3-view `0.40/0.40/0.20` (`w442`, E31d) | 0.776 / 0.597 | 0.706 / 0.480 | 0.229 / 0.789 / 0.793 / 0.820 | 0.165 / 0.724 / 0.716 / 0.756 | 2 / — |
| 2026-11-30 | Plan v5 3-view greedy `1x1` | 0.743 / 0.578 | 0.686 / 0.476 | 0.231 / 0.788 / 0.795 / 0.813 | 0.170 / 0.715 / 0.704 / 0.737 | 3 |
| 2026-12-01 | Plan v6 3-view greedy `1x1` | 0.744 / 0.566 | 0.668 / 0.464 | **0.248** / 0.773 / 0.786 / 0.812 | **0.199 / 0.723 / 0.731 / 0.771** | **0** |

What E31 showed:

- **10.5x fewer loops/truncations (2026-12-01, E31b):** Plan v6 3-view dropped incomplete greedy blocks from `3/202` to
  `0/202` and incomplete stochastic samples from `21/1,322` (`1.59%`) to `2/1,314` (`0.15%`), while
  setting new highs on all five silver macro metrics (both `v5` and `1x1` greedy).
- **Prompt homogeneity and equal soup weights matter (2026-12-01..02, E31c–d):** Mixing `doc_header=False` and
  `doc_header=True` adapters in `hybrid6` (E31c) regressed both client micro and `record_lenient`
  (`-0.020`). Down-weighting RFT to `20%` (`w442`, E31d) lost to equal `1/3, 1/3, 1/3` on all 10/10
  silver metrics, including statistically significant losses on all five silver macro metrics
  (`record_lenient -0.037 [-0.085, -0.001]`, `cell -0.013`, `numbers -0.017`).
- **`defined_trait_name` bugfix (2026-12-01, `src/bioparser_ft/maptask.py`):** Per-article inspection found
  `defined_trait_name("body mass", text)` rewriting `"body mass"` to `"three-dimensional"` from the
  prose phrase `"three-dimensional (body mass)"` (404 rows on article `053`, plus four other
  articles). Guarding multi-word measurement names fixed `3:0` articles (`+0.011` micro /
  `+0.022–0.031` macro `record_lenient`, zero regressions).

### E32 — Final `b4v6` build (2026-12-02, `outputs/final/b4v6`, tag `plan-v6-b4v6`)

Trained the locked homogeneous `doc_header=True` 3-view recipe on all 106 non-gold articles
(`data/final/etsclean_dh_distill_nogold`: 472 base rows = 215 real + 215 simulated + 30 verified
distilled blocks across 18 unseen articles, 0 gold overlap):

1. View 1 (`v2w`, seed 3407, `7,372s`, `14.67 GiB` VRAM, SWA-3 energy `1.0000`) and View 2 (`v2c`,
   seed 3408, `7,368s`, `14.56 GiB` VRAM, SWA-3 energy `1.0000`) -> temporary 2-view soup (`0.8383`
   energy).
2. 2-GPU sharded rollouts over all 245 unique non-augmented blocks (`8x` at `T=1.0, min_p=0.2`)
   harvested `+62` verified RFT trajectories -> `534` rows (`data/final/etsclean_dh_distill_rft_nogold`).
3. View 3 (`rft`, seed 3409, 2-GPU DDP, `5,228s`, SWA-3 energy `1.0000`).
4. Equal `1/3` QR-SVD merge (`248` LoRA modules, `r=32`, mean SVD energy `0.7534`) ->
   `outputs/final/b4v6/lora_adapter`; Platt calibration on the 215 real blocks gave `threshold=0.6556`
   (`0.912` accuracy, `0.916` at `0.50`, no upward drift).
5. Exported `outputs/final/b4v6/merged_16bit` (`8.7 GiB`, `fp32 -> bf16`, all 15 `mtp.*` tensors
   preserved) and smoke-tested in vLLM (`VLLM_NO_LORA=1 VLLM_MTP_TOKENS=2`).
6. **Gold Look 6** (`outputs/final/b4v6/gold_look6.sh`): beat `b4v5 now` across all five micro gold
   ETS levels (`0.718 / 0.691 / 0.571 / 0.549 / 0.132`), promoted to **★**, and uploaded to private
   Hugging Face repo `bioparser/bioparser-qwen3.5-4b-b4v6`.

## Summary: what worked and what didn't

**Kept:**

- Block-model extraction (`ets-v6`) with MinerU font repair, compact cross-block `--doc-header`,
  non-destructive PDF-only target purification (`--ets-targets --keep-unlinked-rows`), 2x rule-based
  augmentation, and verified distillation from unseen non-gold PDFs.
- Single `Qwen3.5-4B` SFT v2 (`r=32` rsLoRA on full Gated DeltaNet + attention + MLP, LoRA+,
  `L^0.5` weighted NLL + uniform NLL + verified on-policy RFT, 3-epoch SWA per view, equal `1/3`
  rank-32 QR-SVD soup).
- Standalone `merged_16bit` serving on vLLM (`VLLM_NO_LORA=1`), single-batch stochastic voting
  (`--no-greedy`, `T=1.0, min_p=0.2`, `5/8` or `3/5` article-level voting), and deterministic PDF
  post-processing (evidence linking, verbatim article names, `--table-taxa`, `--context-fields`,
  `--context-vote`, `pool=False`).

**Dropped:**

- JSON table-mapping training (Plan v2), `keyed_taxon` (E2d), HTML table reformats (`labeled` /
  `expanded`, E8), cross-block glossary (Plan v1).
- Pure DFT loss (collapsed to `p -> 0`), decision cross-entropy loss (hurt recall), `r=64` LoRA and
  `out_rank=64` soups (overfit), cross-regime prompt souping (`hybrid6`), and uneven `40/40/20` soup
  weights (`w442`).
- All RL and preference-optimization methods tested so far: sparse GRPO, vLLM GRPO (E4/E4b),
  SimPO/LN-DPO (E20), and SAPO RLVR (E30c, hurt recall on >6k-token tables).
- 9B QLoRA ensembles (slower, no clear gain over a single well-trained 4B model) and GBDT fact
  reranking (E18, lost to simple majority voting).
