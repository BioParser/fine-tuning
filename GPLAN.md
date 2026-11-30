# GPLAN: Codebase Review & Next-Generation 4B Post-Training Roadmap (`bioparser_ft`)

> **Scope & Discipline**
> - **Target model:** `Qwen/Qwen3.5-4B` (32 layers: 24 Gated DeltaNet `linear_attention` + 8 `full_attention`, `hidden_size=2560`, `vocab_size=248,320`, native MTP heads).
> - **Compute baseline:** Local `2× RTX 3090 (24 GiB each, Ampere sm_86)`, `24 CPU cores`, `247 GiB RAM`, `torch 2.14.1+cu130`, `transformers 5.17.0`, `trl 1.15.0`, `peft 0.21.2`, `unsloth 2026.11.6`, `vllm/vllm-openai:v0.33.0`. Optional acceleration path noted for `8× H100/A100`.
> - **Holdout integrity:** All diagnostics below use **CV5-nogold** (89 non-gold articles; 57 silver-table articles) and already-committed aggregate numbers from `docs/experiments.md`. The 15 gold articles (`maprun.GOLD_ARTICLES`) remain strictly locked behind a single pre-registered final evaluation.
> - **Repository guardrails:** Preserve `notebooks/`, `configs/`, and GRPO CLIs; keep client data, parsed zips, datasets, and weights out of git; zero external data transmission (`HF_HUB_OFFLINE=1`, local MinerU only).

---

## 0. Executive Summary & Measured Bottleneck Map

The repository is unusually disciplined: strict `mypy` (`0 issues` across 94 files), `ruff` clean, `527 passed / 6 skipped` unit tests, pinned model commits, paired-bootstrap CV5-nogold gating, and strict gold-set isolation. However, a forensic audit of the code, training logs, token distributions, and CV5-nogold outputs reveals that the current star system (**B3**: 7-model ensemble of 5× 4B + 2× 9B QLoRA, each running 4-of-9 sample voting) is bottlenecked by **fixable pipeline bugs, severe SFT gradient pathology, missing Gated DeltaNet gate adapters, noisy curator targets, mathematically broken RL/DPO loops, and blind majority voting**.

### Measured Current State vs. Latent 4B Headroom (CV5-nogold, Metric v2)

| System / Measurement | Client `numbers` F1 (P / R) | Client `value_lenient` F1 | Silver `value` / `cell` / `record_lenient` | Gold (15 arts, metric v2) `num / vl / val / cell / rec_len` | Source / Measurement |
|---|---:|---:|---:|---|---|
| **Untrained 4B** (as delivered) | `0.000` | `0.000` | `0.000 / 0.000 / 0.000` | — | `docs/experiments.md:482` |
| **Single 4B aug s3407 — Greedy** | `0.716` (`0.674 / 0.763`) | `0.554` | — | — | Measured on `sqb4aug_s3407_f0..4` (202 blocks) |
| **Single 4B aug s3407 — Vote 4/9** | `0.772` (`0.757 / 0.787`) | `0.592` | `0.814 / — / —` (E7) | `0.688 / 0.602 / 0.552 / 0.555 / 0.093` (v1) | Measured on `sqb4aug_s3407_f0..4`; `docs/experiments.md:694` |
| **Single 4B aug s3407 — Union 1/9** | `0.524` (`0.376 / 0.865`) | `0.405` | — | — | Measured: **0.865 recall** already inside 9 samples! |
| **Single 4B aug s3407 — Oracle Best-of-9** | **`0.793`** (`0.762 / 0.828`) | **`0.666`** | — | — | Measured on `sqb4aug_s3407_f0..4` (raw block targets) |
| **Current ★ B3 (7 models × 9 samples, delivered)** | `0.750` (`0.780 / 0.721`) *(macro `0.645`)* | `0.554` (`0.577 / 0.533`) | `0.822 / 0.765 / 0.082` | `0.679 / 0.646 / 0.538 / 0.510 / 0.031` | Measured on `pred_x7rv.jsonl`; `docs/experiments.md:842` |

> **Headline Diagnosis:** A **single 4B adapter** already contains `0.793` numbers F1, `0.666` value_lenient F1, and `0.865` union recall inside its 9 samples — yet the 7-model B3 ensemble delivers `0.750` micro (`0.645` macro!) on CV5-nogold and collapses to `0.000` F1 on **7 of 89 articles** (`959` client rows wiped to zero + `95` extracted rows destroyed by taxon post-processing), while `record_lenient` sits at `0.082` silver / `0.031` gold because of 4 curator-contaminated context columns.

```mermaid
flowchart LR
    PDF["Parsed PDF (MinerU zip)"] --> P0["Phase 0: Bug Fixes & Native MTP vLLM"]
    P0 --> P1["Phase 1: Clean ETS Targets + Table Aug v2 + Compact &lt;think&gt; Plan"]
    P1 --> P2["Phase 2: 4B SFT v2 (Full DeltaNet LoRA + DFT + Length-Balanced Loss + LoRA+ + SWA)"]
    P2 --> P3["Phase 3: DeepSeek-Style Iterative RFT (Best-of-16 Filtered Self-Training)"]
    P3 --> P4A["Phase 4A: Length-Normalized SimPO (OOF Hard-Failure Contrastive Pairs)"]
    P3 --> P4B["Phase 4B: Fixed RLVR (SAPO/GSPO + vLLM IS Correction + Full-Record Reward)"]
    P2 --> P5["Phase 5: On-Policy Distillation (9B-ETS -> 4B GKD & Privileged 4B SDFT)"]
    P4A --> P7["Phase 7: LoRA Soups (TIES/DARE) + 5-View 4B-Only Multi-LoRA Server"]
    P4B --> P7
    P5 --> P7
    P7 --> P6["Phase 6: OOF Block Gate + Evidence-Grounded GBDT Reranker + Pass-2 Self-Verification"]
    P6 --> OUT["Verified ETS JSON (Higher Recall, Precision, Full-Record F1, 2-3x Faster than B3)"]
```

---

## 1. Repository & Fine-Tuning Review (Measured Findings)

### 1.1 Critical Code, Post-Processing & Evaluation Bugs

| # | Location | Defect | Measured Impact on CV5-nogold | Required Fix |
|---|---|---|---|---|
| **B1** | `src/bioparser_ft/taxonnames.py:101` | `name_pattern` joins epithets with `\s*` (zero or more spaces). MinerU OCR occasionally drops a space between genus and epithet. `article_taxon_names` matches the fused token and overwrites the model's clean two-word name. | **Article `101`: 24/24 rows extracted, `0.000` F1** (all 24 overwritten to fused single-word genus). Previously measured on 36 CV records (`outputs/review/candidates.md:91`). | Require `\s+` after full genus names (allow `\s*` only after a dot in abbreviated genera like `M.ater`, and normalize output to insert a space after `.`). |
| **B2** | `src/bioparser_ft/maptask.py:446-459` | `accepted_name("T. cirrhosus cirrhosus", text)` returns `""` whenever `len(found) != 1`. A single mention of a historical synonym in synonymy creates `len(found) == 2`, wiping out `scientificName` after `article_taxon_names` already shortened the model's full name to `T. ...`. | **Article `027`: 71/72 rows extracted, `0.000` F1** (53 rows lost `scientificName` due to a 2-way synonym match). | Pass the model's pre-replacement full genus as a disambiguation hint when `len(found) > 1` (if the model's genus is in `found`, pick it; else prefer the highest-frequency form in the body text). |
| **B3** | `src/bioparser_ft/blocks.py:340-353`, `build_dataset.py:279,534` | `build_dataset.exclusion_reason` skips `name_coverage` whenever `values_total >= 5` and never checks `evidence` coverage, letting 4 supplement-heavy/ungrounded articles (`006`, `028`, `054`, `011`) leak into training (`006` has `194/207` taxa absent from the PDF -> `578/636` rows dropped by `in_block`!). Separately, `blocks.in_block` drops legitimate cross-block rows (`054`, `011`) when the taxon appears in block 1 and values sit in block 2, and `build_dataset` drops `267` `table_blocks_without_rows` (`40/89` articles; `206` in `053`, `61` in 39 others). | **Article `006` (`636` rows = 5.4% of CV5-nogold), `028` (`38`), `054` (`149`) all score `0.000` F1 in B3**, and `643` rows are dropped by `in_block` across the 89 articles. | Enforce joint `min_value_coverage >= 0.50`, `min_name_coverage >= 0.50`, AND `min_evidence_coverage >= 0.65` in `exclusion_reason` (Section 1.2B), link rows using `evidence.py` block spans + article-level taxon context, and **never drop test blocks from CV evaluation** (`test.jsonl` must match production `bioparser-extract` block partitioning 1:1). |
| **B4** | `src/bioparser_ft/dpo.py:212-216` | `dpo_weights` computes `z = (policy[0] - ref[0]) - (policy[1] - ref[1])` on **unnormalized sums** of log-probs over 1,000–14,000 tokens (only the NLL anchor divides by `n_chosen`). | Measured in `outputs/dpo/smoke/run.log:18-19,36`: `grad_norm` explodes to **`45.91`** at step 2 (**765×** SFT's `0.06`), and after 2 steps the model collapses to outputting `no records` (3 tokens, `0.000` F1) because shorter sequences trivially maximize unnormalized sum log-probs. | Normalize policy and reference log-probs by completion length (`logp / len(tokens)` as in SimPO, Meng et al., NeurIPS 2024) and guard `shutil.rmtree(out)` against `out.resolve() == args.adapter.resolve()` (`dpo.py:354`, `grpo_server.py:262`). |
| **B5** | `src/bioparser_ft/grpo_server.py:14, 369-391` | Pure REINFORCE (`-a * logp / total_tokens`) claims *"the importance ratio is 1"*. False for two independent reasons: (1) rollouts use `min_p=0.2` (truncated support) while `_sequence_logps` computes full-vocab `T=1.0` log-probs; (2) vLLM v0.33.0 fused Gated DeltaNet kernels diverge numerically from PyTorch training kernels (7/28 greedy blocks diverge in `vllm_check.py`). No KL anchor to SFT. | All 4 GRPO runs failed (`docs/experiments.md:675, 689`). E4b took 6.3 hrs (22 steps/fold), wasted 94–97 cut rollouts/fold, achieved tiny `grad_norm` (`0.0025–0.0134`), and regressed `numbers` `-0.017` and `silver record_lenient` **`-0.078`**. | Request token-level rollout log-probs from vLLM (`logprobs=1`), apply sequence-level / soft-gated importance correction (GSPO / SAPO + `vllm_importance_sampling_correction`), anchor KL to a frozen SFT reference adapter, and fix the reward (Section 1.4). |
| **B6** | `src/bioparser_ft/ensemble.py:50-80`, `evaluate.py:89` | `vote_values` requires exact normalized taxon strings before `accepted_name` strips trailing punctuation inconsistencies (`sp. nov` vs `sp. nov.`). | Measured on CV block **`146#1`**: 3/9 samples wrote `sp. nov.` (`0.981–0.997` F1) while 5/9 wrote `sp. nov` (`0.580–0.654` F1); vote split degraded `vote4` from `0.997` to `0.676`. | Normalize open-nomenclature suffixes (`sp. nov.`/`sp. nov`/`n. sp.`) and whitespace in `_taxon` / vote keys before counting votes. |
| **B7** | `scripts/vllm_extract.py:75, 143, 191`, `infer.py:516` | (1) Every adapter uses the identical sampling `seed=1`, correlating sample trajectories across ensemble members; (2) `.tmp` lacks PID and `bioparser_ft.json` write is non-atomic; (3) `extract_cache_key` omits adapter safetensors SHA-256, engine, and sampling params (`samples`, `min_votes`, `temperature`, `min_p`). | Correlated sampling shrinks effective ensemble size; retraining in-place or switching sampling settings silently serves stale cache files. | Salt sampling seed with adapter hash; use PID-unique atomic replace (`infer._write_atomic`); include adapter weight hash + decoding config in `extract_cache_key`. |
| **B8** | Latent bugs across utilities | (1) `blocks.py:82`: `_split_html_table` repeats only `rows[0]`, losing multi-row `colspan`/`rowspan` headers; (2) `evidence.py:117`: `is_number_cell` classifies tooth-code headers (`M2-M2`, `CM3`) as numbers, breaking `header_rows()`; (3) `validate.py:69`: `'12¹'.isdigit()` is `True` -> `int()` raises `ValueError`; (4) `infer.py:456`: `predict --dataset` passes `decision_threshold` to step-1 `traits` rows; (5) `scripts/vllm_server.sh:16`: default `revision` pins the 4B SHA even when `$3` is 9B; (6) `README.md:33`: example block CV command omits `--exclude-articles gold` (though `README.md:33` actually has it, verify all docs/scripts keep it). | Latent crashes, broken split-table headers, mis-linked tooth-code tables (56/1,029 tables per `candidates.md:68`), and offline launch failure on non-4B models. | Fix all 5 in Phase 0 with targeted regression unit tests. |

---

### 1.2 Complete Data Forensic Audit (Real Targets, Simulated Data, 44 Unmatched TSVs & 26 Excluded Articles)

> **Core Training Principle:** The training target must match the ETS files as closely as possible **for every column that is actually stated in the PDF**, and **must strictly strip any column value that does not exist in the PDF** (client-added external metadata/guesses cannot be learned from PDF text and actively teach hallucination).

#### A. Column-by-Column PDF Grounding Audit (`final_nogold/train.jsonl`: 89 Non-Gold Articles, `11,112` Training Records)

Measured by verifying every non-empty field in the current training targets (even *after* `blocks.prune_cells` ran!) against both the 36k-char block and the record's local evidence (`outputs/evidence/links.jsonl` table row/column/caption or sentence):

| Column | Filled Rows | Present in 36k Block | Present in Local Evidence | **Missing Locally (Client-Added / Unextractable)** | Exact Bug in Current `blocks.prune_cells` / `schema.py` | Action in Phase 1 |
|---|---:|---:|---:|---:|---|---|
| **`measurementDeterminedBy`** | `521` | `368` (`70.6%`) | **`0` (`0.0%`)** | **`521` (`100.0%`)** | Author names/ORCIDs added externally by curator (`0%` in gold); `prune_cells` kept them because author surname appeared in the paper header! | **Move to `CURATOR_COLUMNS`** (drop from training targets). |
| **`references`** | `11,112` | `26` (`0.2%`) | **`26` (`0.2%`)** | **`11,086` (`99.8%`)** | Google Scholar Harvard format is synthesized externally (gold exact `0.16`), wasting `10,126` target tokens (`2%`). | **Keep decoupled or replace with deterministic metadata citation** (ablate removing `ref=` citation string from target while keeping `<RECORDS>` start token!). |
| **`lifeStage`** | `2,648` | `2,648` (`100%`) | **`606` (`22.9%`)** | **`2,042` (`77.1%`)** | **`98.7%` (`2,613/2,648`) are `"Adult"`!** `prune_cells` keeps `"Adult"` on every row whenever `"adult"` appears *anywhere* in the 36k block (e.g. Methods/Discussion). | **Local-evidence pruning:** keep `lifeStage` ONLY when stated in the value's table row/col/caption/footnote or sentence (or explicit Methods statement applying to all specimens if verbatim in block). |
| **`verbatimLocality`** | `4,719` | `3,465` (`73.4%`) | **`1,331` (`28.2%`)** | **`3,388` (`71.8%`)** | `prune_cells` checks `MIN_TEXT_SHARE=0.5` across all 36k chars, keeping curator-synthesized/shortened localities not tied to the table or sentence. | **Local-evidence + verbatim span pruning:** keep ONLY when stated in local evidence (or unambiguously single-locality study stated in block); rewrite to exact PDF wording. |
| **`verbatimTraitName`** | `11,112` | `6,721` (`60.5%`) | **`5,217` (`46.9%`)** | **`5,895` (`53.1%`)** | Listed in `KEEP_COLUMNS` (**never pruned!**). Curators added database names or definitions absent from the block (`39.5%` not verbatim even in 36k chars). | **Rewrite to exact article label** (`traitnames.article_trait_names` + silver induced mappings), matching PDF verbatim. |
| **`verbatimTraitUnit`** | `11,031` | `10,141` (`91.9%`) | **`5,883` (`53.3%`)** | **`5,148` (`46.7%`)** | Listed in `KEEP_COLUMNS` (**never pruned!**). `890` rows (`8.1%`) don't even contain their unit anywhere in the 36k block! Another `38.6%` state the unit only in Methods of another block. | **Prune any unit absent from the PDF**; inject compact `<methods_units>` context when Methods states the global unit in another block. |
| **`sex`** | `1,539` | `1,539` (`100%`) | **`968` (`62.9%`)** | **`571` (`37.1%`)** | `prune_cells` matches anywhere in 36k chars AND **never prunes `"Mixed"` (`65`) or `"Unknown"` (`43`)** (`_VOCABULARY_EVIDENCE` omits them!). | **Local-evidence pruning + add `"mixed"`/`"unknown"` evidence patterns** (strip unstated `"Unknown"`/`"Mixed"`). |
| **`individualCount`** | `6,884` | `6,881` (`100%`) | **`4,962` (`72.1%`)** | **`1,922` (`27.9%`)** | `prune_cells` checks `numbers_in(block_text, min_value=0)` — small integers (`1`, `2`, `3`, `4`, `5`) appear in *every* 36k block (page/table numbers!), so `967` curator-added `n=1` rows and ~`1,000` unstated counts leak through! | **Local-evidence `n` pruning:** keep `individualCount` ONLY if `n` appears in the evidence cell, an `n` column/row/header (`n=...`), caption, or specimen-count sentence. |
| **`statisticalMethod`** | `4,602` | `4,093` (`88.9%`) | **`3,444` (`74.8%`)** | **`1,158` (`25.2%`)** | In `KEEP_COLUMNS` (only dropped if `dispersion` is empty). `509` rows (`11.1%`) train `SD`/`SE` when the 36k block never mentions `SD`/`SE`! | **Prune whenever `SD`/`SE` does not appear in local evidence or block Methods.** |
| **`verbatimScientificName`** | `11,112` | `5,768` (`51.9%`) | **`9,172` (`82.5%`)** | **`1,940` (`17.5%`)** | Curators updated taxonomy/synonyms not written in the PDF (`17.5%` epithet missing locally). | Align to PDF form via `taxonnames.article_taxon_names`; drop rows whose taxon is absent from the PDF. |
| **Numeric values (`value`/`min`/`max`/`disp`)** | `7,461–7,692` | `100.0%` | `89.6–92.4%` | **`7.6–10.4%`** | `351` training rows have `evidence.kind == "none"` + `484` unmatched; coincidental number hits elsewhere in 36k chars keep curator-calculated/pooled numbers! | **Require cell/sentence-level evidence (`evidence.kind != "none"`)** for every training row; drop ungrounded rows! |

#### B. Leaky Supplement Articles Currently Inside the 89-Article Training/CV Set

Auditing all 89 non-gold articles in `data/block/final_nogold/` exposed **4 broken/supplement-heavy articles** that bypassed `build_dataset.exclusion_reason` (`build_dataset.py:279-286` skips `name_coverage` whenever `values_total >= 5` and never checks `evidence` coverage!):

| Article | Orig Rows | Kept Rows | `ev_found` | `name_cov` | `val_cov` | Root Cause & Impact |
|---|---:|---:|---:|---:|---:|---|
| **`006`** | `636` | `9` | **`0.24`** | **`0.04`** | `0.68` | **`194/207` taxa (`93.7%`) are NOT in the PDF!** External supplement dataset passed `val_cov` via coincidental `UNITLESS` integers. Dropped `578` rows in `in_block` and wiped out **5.4% of CV5-nogold** (`0.000` F1 in B3!). |
| **`028`** | `38` | `24` | **`0.00`** | `0.66` | `None` | **Zero of 38 rows have PDF evidence** (all non-numeric categories); `0.000` F1 in B3. |
| **`054`** | `149` *(2,507 raw)* | `72` | **`0.31`** | `1.00` | `0.61` | `103/149` rows lack PDF evidence; `126` rows have taxon in block 1 while values sit in block 2; `0.000` F1 in B3. |
| **`011`** | `44` | `15` | **`0.23`** | `1.00` | `0.52` | `34/44` rows lack PDF evidence; `15` cross-block taxon drops. |

**Fix:** Enforce **joint** `min_value_coverage >= 0.50`, `min_name_coverage >= 0.50`, AND `min_evidence_coverage >= 0.65` in `exclusion_reason` for training splits (removing `006`, `028`, `054`, `011` from training while keeping CV evaluation backwards-comparable by reporting both legacy 89-article CV and cleaned 85-article CV!), AND propagate **article-level species list / `<taxa_context>`** into blocks 2..N so cross-block rows in valid papers (like `054`/`011` or valid multi-block papers) are never orphaned.

#### C. Audit of Simulated / Augmented Data (`final_nogold_aug` & `data/cv5/aug_f0`)

| Method | Share (`aug_f0`: 174 sim) | Measured Defects in Current Simulated Data | Phase 1 Fix |
|---|---:|---|---|
| **`negative`** | `48` (`27.6%`) | **(1) Stale pre-`78b07de` build on disk** (`final_nogold_aug`: Nov 23; `aug_f0`: Nov 24); **(2) Even WITH `78b07de`**, re-running `negative_variant` on `final_nogold` shows **`38.3%` (`18/47`) of `no records` simulated blocks STILL contain decimal measurements with `±` or units (`mm`/`cm`/`g`/`kg`/`kHz`)** in kept prose/footnotes! Why: `_stated_in_a_sentence` fails whenever the prose repeats a measurement without repeating the species name in the exact same sentence! Teaches false-negative `no records`! | **Reject any empty `negative_variant` whose remaining text still contains measurement regexes (`\d+\.\d+\s*±`, `\d+\.\d+\s*(mm|cm|g|kg|kHz)`),** AND add **true hard-negative tables** (verified PCA/ANOVA/voucher/locality tables from `table_blocks_without_rows`). |
| **`cut`** | `49` (`28.2%`) | **Amplifies article `053` monopoly:** `053` gets `9` extra `cut` blocks + `4` `value` blocks + `18` real blocks = **`31` blocks of `053` in `aug_f0` alone!** | Cap total blocks per article across real + simulated (`<= 5%` of epoch tokens). |
| **`taxon`** | `29` (`16.7%`) | **High attrition (only `26/74` articles succeed; `80` candidates dropped/fold):** rejects every subspecies (`Genus species subspecies`), `sp. nov.`, `sp. 1`, and any block where an epithet is a common word (`minor`, `major`, `alpinus`). | Support trinomials & open nomenclature; use case-sensitive/italic-aware biological token replacement; target `~80+` clean taxon variants/fold. |
| **`value`** | `48` (`27.6%`) | Drops `22` candidates/fold on `min <= value <= max` rounding ties; scales all decimals identically without preserving percentage/ratio bounds (`<= 100%`). | Use order-preserving scaling (enforce `min' <= val' <= max'`) and skip `%`/ratio rows from unbounded scaling. |
| **Missing structural augs** | `0` | **Zero** HTML row permutations, **zero** species-column permutations, **zero** multi-species sub-table slicing, **zero** hard-negative `<table>` blocks. | Add `table_permute`, `subtable_slice`, `negative_table`, and `table_zoom` in `augment.py` v2. |

#### D. Audit of the 267 Dropped `table_blocks_without_rows`
- `206/267` belong to article `053` (unlabeled appendix tables of a mega-compilation).
- Classifying the remaining **`61` non-`053` dropped table blocks** (`39` articles):
  - **`51/61`** contain measurement/unit words (either unlabeled measurement tables skipped by curators OR tables whose rows failed `in_block` like `006#2`, `006#3`!) — **must NOT be labeled `no records`!**
  - **`9/61`** (`7` metadata/voucher/locality/abbreviation tables like `012#3,#4`, `097#5`, `168#4..7` + `2` pure ANOVA/PCA stats tables `067#7`, `175#1`) are **verified true non-measurement tables** — immediately usable (alongside synthetic metadata/stats tables) as **hard-negative `<table>` training examples**!

#### E. Audit of the 26 Excluded Non-Gold Articles (`14,173` Raw Rows)
- **All 26 PDFs are the right papers** (`title_overlap = 1.00` on 25/26, `0.95` on `057`).
- **24 of 26 cite external supplementary files / online appendices** (`supp=True`; `19.0%` = `2,698/14,173` rows link to the main PDF, while `81%` live in unattached Excel/Dryad supplements). Whole-article inclusion would create massive false negatives.
- **Concrete Recoverable Value from the 26 Excluded Articles:**
  1. **Article `057` (`42` rows):** Currently only a **1-page abstract/preview PDF** (`3,982` chars, `0` tables). Re-fetching the full PDF recovers 1 clean article.
  2. **Article `045` (`52` rows):** Full 15-page PDF with `Table 1` (`7×7`, `7/7` taxa in PDF) is on disk, excluded solely because **MinerU fused multi-line table cells without spaces** (e.g., `20.53-6.585.35145.2816.25`). Re-extracting `045`'s table with `pypdf`/`pdfplumber` (or a MinerU upgrade / table-cell line-break repair) recovers 1 clean article and exposes a generalizable MinerU OCR fix!
  3. **Article `064` (`48` rows):** `46/48` (`95.8%`) rows actually link via `evidence.py` (`45 text, 1 table`), while `val_cov=0.40` excluded it (`56/139` numbers found) — inspect whether its remaining numbers are in an unparsed table or rounded.
  4. **Isolated `Table-Zoom` recovery from `048` (`60` table-linked rows) and `106` (`76` table-linked rows):** Without adding the unlinked supplement blocks, individual main-PDF tables whose rows are 100% grounded in that table can safely augment Phase 1's `Table-Zoom` pool (strictly training-only, never leaking into CV test folds).

#### F. Audit of the 44 Unmatched TSVs (`13,894` Raw Rows — Largest Untapped Data Lever!)
- The `44` unmatched TSVs contain **`13,894` rows** (**more rows than the entire current 89-article training set of `11,112` rows!** Median `72` rows/file; top 10 files alone = `11,770` rows: `102.tsv` `3,190`, `115.tsv` `2,733`, `103.tsv` `1,668`, `059.tsv` `1,652`, `042.tsv` `1,000`, `052.tsv` `662`, `131.tsv` `356`, `126.tsv` `169`, `030.tsv` `168`, `083.tsv` `166`).
- Checked `fine_tuning_data/pdfs/_unverified/training_data/`: holds `124` PDFs, of which `121` are byte-identical to `fine_tuning_data/pdfs/` and `3` (`011`, `037`, `134`) are scanned/image-only duplicates of already-present text-layer PDFs (`0` new unmatched PDFs on disk).
- Checked `fine_tuning_data/pdf_sources.tsv` for all `44` unmatched TSVs:
  - **`41/44` already have verified DOIs** (`status='not_found'`); **`3/44` are `unresolved`** (need manual DOI in `doi_overrides.tsv`).
  - **`16/44` are OPEN ACCESS** (`green=9`, `bronze=6`, `gold=1`), blocked only by publisher HTTP 403 / Springer / DeGruyter landing pages.
  - **`24/44` are closed-access** (downloadable manually via University of Helsinki EZproxy with `bioparser-fetch-pdfs --manual`, or requested directly from the client who already holds the source PDFs per `fine_tuning_data/README.md:174`).
- **Expected Yield:** Even assuming ~55–65% pass strict PDF-evidence coverage after MinerU parsing (matching the existing `104/130 = 80%` pass rate, slightly lower if top mega-TSVs use supplements), recovering `25–35` of the `44` PDFs (+ `057` full PDF + `045` OCR repair) expands the real training corpus by **`+28% to +40%` more unique scientific papers** — directly reducing overfitting and seed variance across all downstream phases!

### 1.3 Deep Fine-Tuning, Data & Architecture Pathology (Measured on `final_nogold` & `CV5-nogold`)

1. **4,829× SFT Example Weight Disparity & Single-Article Gradient Monopoly**
   Measured directly with the Qwen3.5 tokenizer on `data/block/final_nogold/train.jsonl` (`n=202` blocks, `515,773` trained target tokens):
   - **Empty blocks (`NO_RECORDS`)** are **36.6% of examples** (`74/202`), yet contribute only **222 trained tokens = `0.0430%` of the SFT loss** (`0.0376%` in `final_nogold_aug`).
   - **Top 10% longest blocks** (`20/202`) absorb **`37.3%` of ALL SFT gradients** (`39.0%` in `aug`).
   - **One single compilation article (`053`)** accounts for **`26.8%` of all rows (`2,980/11,112`)** and **`18.7%` of all trained target tokens (`96,496/515,773`)** — nearly one-fifth of the entire model update from 1 of 89 papers!
   - **Direct consequence:** Because `SFTTrainer` averages token NLL across the accumulated batch (~16,000 target tokens), the binary decision token (`ref` vs `no`) is `~0.006%` of the gradient, causing the notorious fold-3/fold-4 `NO_RECORDS` collapse (`P("no")=0.93` on training record blocks!). And when `decision_weight` added unweighted CE to the shared LoRA layers, its huge early gradient spikes distorted AdamW's second moments and induced early EOS (`0.83×` vs `1.18×` target lines, `docs/experiments.md:195-202`).

2. **43.2% Boilerplate Token Dilution in SFT**
   Tokenizing all `11,112` target lines of `final_nogold/train.jsonl`:
   - `key=` syntax tokens (`taxon=`, `trait=`, `unit=`, `value=`, ...): **`217,427` tokens (`43.2%`)**
   - Numeric values (`value`, `min`, `max`, `disp`, `n`): **`117,201` tokens (`23.3%`)**
   - Taxon & trait names: **`93,365` tokens (`18.6%`)**
   - Context values (`unit`, `stat`, `sex`, `stage`, `locality`, `source`): **`41,327` tokens (`8.2%`)**
   - Ditto `"` values: **`23,235` tokens (`4.6%`)** (ditto rates: `locality 93.7%`, `by 91.7%`, `source 89.7%`, `taxon 57.2%`, `trait 43.7%`)
   - `ref` citation values: **`10,126` tokens (`2.0%`)**
   - `no records`: **`148` tokens (`0.03%`)**
   Nearly half of the unweighted cross-entropy loss is spent on trivially predictable syntax (`taxon=\t`, `="`), explaining why `train_loss` starts at `0.065` at step 1 and drops to `0.005–0.05` while the model still makes catastrophic errors on rare taxon switches, column alignments, and EOS boundaries.

3. **Missing Qwen3.5 Gated DeltaNet Gate Adapters (`train.py:59-63`)**
   Inspecting the Qwen3.5-4B safetensors weight index (`851bf6e8...`): **24 of 32 layers (75%) are `linear_attn` (Gated DeltaNet)**, each containing `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`, `conv1d`, `A_log`, `dt_bias`, `norm`. Currently `LORA_TARGET_MODULES` adapts `in_proj_qkv`, `in_proj_z`, `out_proj` **but freezes `in_proj_a` and `in_proj_b`**.
   - In Gated DeltaNet (Yang, Kautz & Hatamizadeh, ICLR 2025), **`in_proj_a`** drives the **decay/forget gate $\alpha_t$** and **`in_proj_b`** drives the **delta update/write gate $\beta_t$** of the recurrent state matrix $S_t = \alpha_t S_{t-1} + \beta_t k_t(v_t - S_{t-1}^\top \hat{k}_t)^\top$.
   - Freezing the forget and write gates prevents LoRA from adapting *when the model flushes a previous species/row from recurrent memory and writes a new taxon/column header* — directly matching the observed failure modes: **ditto collapse** (refusing to flush the first taxon across 60+ rows, e.g. `122#2`, `012`) and **column-header species mixup** (e.g. `014`, `067#4`).

4. **Under-Stepped, High-Variance, Under-Regularized LoRA Training (`configs/rtx3090x2.toml`, `train.py:340-368`)**
   - Base CV runs take only **57–66 optimizer steps** (`132` on aug) at `r=16, alpha=16, lr=1e-4`, linear decay, `grad_accum=8`, `lora_dropout=0.0`, no NEFTune, no DFT, no SWA/EMA.
   - *LoRA Without Regret* (Schulman et al., Thinking Machines Lab, Sept 2025) demonstrates that short-run LoRA (~100 steps) achieves optimal convergence at **10–15× FullFT LR** (typically `2e-4` to `3e-4`) and benefits from applying LoRA to **all** linear projections. Meanwhile `LoRA+` (Hayou et al., ICML 2024) shows equal LR on $A$ and $B$ is theoretically suboptimal (`lr_B = 4–16× lr_A` accelerates feature learning ~2×).
   - **Unused hardware headroom:** `b4_s3407_f0.log` peaks at **`14.04 GiB` / 24 GiB** on RTX 3090 (~10 GiB idle VRAM!), `FA2 = False`, `packing = False`, `padding_free = False`, and `tiled_mlp = True` slows every forward/backward pass unnecessarily for 4B.

5. **Training-Target vs. Delivered-ETS Mismatch (`record_lenient` = `0.082` Silver / `0.031` Gold)**
   Measured per-column agreement on `pred_x7rv.jsonl` across 57 CV silver articles (`3,776` aligned pairs):

   | Column | Exact Match | Non-Empty Agree | Gold Non-Empty | Pred Non-Empty | Diagnosis |
   |---|---:|---:|---:|---:|---|
   | `verbatimScientificName` / `scientificName` | `0.959` / `0.968` | `0.959` / `0.967` | `3,776` / `3,677` | `3,776` / `3,669` | Strong (except bugs B1, B2, B6) |
   | `verbatimTraitName` / `traitName` | `0.956` / `0.959` | `0.956` / `0.948` | `3,776` / `2,937` | `3,776` / `2,946` | Strong after `traitnames.py` |
   | `verbatimTraitValue` / `min` / `max` / `disp` | `0.944`–`0.989` | `0.904`–`0.983` | `2,546`–`3,530` | `2,514`–`3,507` | Strong once aligned |
   | **`verbatimLocality`** | **`0.423`** | **`0.112`** | `1,147` | **`2,017` (1.76×)** | **Severe curator over-fill & span mismatch** |
   | **`verbatimTraitUnit`** | **`0.635`** | **`0.634`** | `2,427` | **`3,766` (1.55×)** | **Model writes units where silver/article omits them** |
   | **`lifeStage`** | **`0.762`** | **`0.278`** | `411` | **`1,183` (2.88×)** | **Model hallucinates `"Adult"` 2.9× too often from curator labels** |
   | **`individualCount`** | **`0.797`** | **`0.771`** | `2,975` | `3,146` | Missing/mismatched `n` across group headers |
   | `sex` / `statisticalMethod` / `associatedReferences` | `0.949` / `0.914` / `0.847` | `0.817` / `0.880` / `0.847` | `894` / `2,399` / `3,602` | `1,017` / `2,704` / `3,582` | Moderate drift from curator conventions |

   **Root cause:** The block model is still trained on old curator TSV labels (`data/cv5/base_f*`, `aug_f*`), which frequently invent `"Adult"`, infer localities not stated at the table, and rewrite trait/taxon names — then post-processing tries to patch only trait/taxon names (`traitnames.py`, `taxonnames.py`) after generation.

6. **Out-of-Distribution Non-Measurement Tables at Inference**
   `build_dataset.py:534` drops all `267` blocks that contain an HTML table with zero label rows (`40/89` articles), while `augment.py`'s `negative_variant` *removes* tables to construct negatives. Consequently, the model sees virtually **no negative examples containing `<table>`** during training, yet receives every ANOVA, PCA, locality, and voucher table at inference!

7. **Blind Majority Voting Fails on Systematic Model Errors (Measured on Best-of-9)**
   Per-block forensics on `sqb4aug_s3407` prove *why* blind `vote4` (`0.772 / 0.592`) leaves `+0.021` numbers F1 and **`+0.074` value_lenient F1** on the table compared to Oracle Best-of-9 (`0.793 / 0.666`), and why B3 gets `0.000` F1 on 5 zero-row articles (`006`, `028`, `054`, `066`, `171` = `959` rows!):
   - **Ditto collapse beats majority vote:** On `122#2` (84 rows), 6/9 samples repeat 1 taxon (`0.415` F1) while 3/9 switch taxa cleanly (`0.843–0.924` F1); `vote4` picks the collapsed majority (`0.415`).
   - **Premature EOS beats majority vote:** On `081` (59 rows), 8/9 samples stop at row 20 (`P=1.00, R=0.29, F1=0.449`) while 1/9 reaches 41 rows (`P=0.99, R=0.74, F1=0.846`).
   - **`NO_RECORDS` kill-switch in 4-of-7 voting:** On `171#2` (101 rows) and `006#4`, `4B aug` predicts records (`p_no=0.436, 0.376 < 0.5`), yet 4 of the 7 B3 members call `NO_RECORDS`, wiping out the entire article to `0` rows!
   - **Yet `evidence.py` already gives a zero-label, deterministic test-time signal**: `evidence.taxon == "line"` immediately separates clean taxon switching (`122#2` cand[8]) from ditto collapse (`122#2` cand[0]), and table numeric-cell coverage immediately separates complete extraction (`081` cand[1]) from premature EOS (`081` cand[0])!

### 1.4 Autopsy of the 4 Failed GRPO Attempts (`grpo.py` & `grpo_server.py`)

| Failure Cause | Evidence in Repo | Why Modern RLVR (DeepSeek / Qwen / TRL 1.15) Fixes It |
|---|---|---|
| **1. Reward Hacking on Unmeasured Fields** | `grpo.py:118` & `dpo.py:66` optimize *only* `(numbers_f1 + value_lenient_f1)/2 - invented`. In E4b (`docs/experiments.md:683`), GRPO dropped `lifeStage` (`0.254→0.144`), `locality` (`0.475→0.379`), `n` (`0.606→0.495`), `disp` (`0.417→0.371`), crashing `record_lenient` by **`-0.078`**. | Composite verifiable reward over **all ETS columns** (`numbers`, `value_lenient`, `cell`, `record_lenient`, `evidence line-taxon rate`) minus explicit invented-number, truncation/loop, and context-omission penalties. |
| **2. Uncorrected Off-Policy / Engine Mismatch** | `grpo_server.py:369,391` samples with `min_p=0.2` on vLLM kernels, then applies unclipped REINFORCE on PyTorch full-vocab `T=1.0` log-probs. | Use **GSPO** (`importance_sampling_level="sequence"`, arXiv:2507.18071) or **SAPO** (`loss_type="sapo"`, arXiv:2511.20347) with **vLLM rollout log-probs + `vllm_importance_sampling_correction=True`** (`sequence_mask`, `clip_max=3.0`), already built into installed **TRL 1.15.0**! |
| **3. Broken / Missing KL Reference** | `grpo.py` with `beta=0.04` pulled toward the *untrained base model* (Unsloth strips TRL's `ref` adapter copy; logged `kl=0.0569` at `lr=0`, `candidates.md:55`); `grpo_server.py` set `beta=0` completely. | Explicitly anchor KL ($\beta \in [0.01, 0.04]$) to a **frozen SFT adapter** (precomputed per-token SFT log-probs or dual PEFT adapter `"sft_ref"`). |
| **4. Tiny Horizon & Wasted Compute** | E4b ran only **22 steps/fold** (`~87` non-aug blocks, 1 epoch), lost `94–97` cut rollouts/fold, skipped 6–8 groups, and took 6.3 hrs without MTP speculative decoding. | Expand RL prompt pool with clean augmented + hard OOF blocks (300–500 prompts, 150–250 steps), enable Qwen3.5 native **MTP speculative decoding** in vLLM (1.5–2× faster rollouts), and combine **Iterative RFT (DeepSeek-R1 Stage 3)** before RLVR! |

---

## 2. The Upgrade Plan: Modern Post-Training Stack for `Qwen3.5-4B`

Every phase below is **independently testable on CV5-nogold** (89 client articles + 57 silver articles) with pre-registered paired-bootstrap acceptance criteria before moving to the next stage. **No phase touches the 15 gold articles** until the final single-look gate (Phase 8).

---

### Phase 0: Pipeline Bug Fixes, Metric Hardening & Free Inference Speedup (0 GPU Training Hours)

**Goal:** Eliminate confirmed bugs that destroy `0.000`-F1 articles (`006`, `027`, `101`), fix cache/seed hygiene, add macro-article scoring so `053` cannot mask regressions, and enable lossless Qwen3.5 MTP speculative decoding in vLLM.

1. **Fix Taxon Post-Processing Destruction (`taxonnames.py`, `maptask.py`, `ensemble.py`)**
   - `src/bioparser_ft/taxonnames.py:101`: Change `tail = "".join(rf"\s*{re.escape(word)}" ...)` so a full genus name requires `\s+` before the epithet (only abbreviated `G.` allows `\s*`, and normalize `"V.foramena"` $\to$ `"V. foramena"`). Fixes article `101` (`0.000` $\to$ `~1.000` F1) and 36 CV records.
   - `src/bioparser_ft/maptask.py:432-460`: Extend `accepted_name(verbatim, text, hint="")` to accept the model's pre-replacement full name as a tie-breaker when `len(found) > 1` (e.g., historical synonyms in article `027`: `{'Trachops', 'Trachyops'}`), falling back to highest body-text frequency when unambiguous ($\ge 3\times$ more frequent). Fixes article `027` (`0.000` $\to$ `~0.75+` F1).
   - `src/bioparser_ft/ensemble.py` & `evaluate.py`: Normalize trailing open-nomenclature punctuation (`sp. nov` $\equiv$ `sp. nov.`) in vote keys (`_taxon`). Fixes split votes on `146#1`.
2. **Fix Block-Builder Data Loss & CV/Production Parity (`blocks.py`, `build_dataset.py`, `evidence.py`, `validate.py`)**
   - Fix `build_dataset.exclusion_reason` (enforce joint `min_value_coverage`, `min_name_coverage`, and `min_evidence_coverage` so supplement-heavy papers like `006`, `028`, `054`, `011` never poison training), replace naive bag-of-words block assignment with `evidence.py` page/table-offset block matching + article-level taxon context, and **emit all test-article blocks into `test.jsonl`** (matching `bioparser-extract` 1:1 so CV never silently skips measurement tables).
   - `blocks.py:82`: Preserve all contiguous header rows (`0..header_rows(table)`) when `_split_html_table` splits a tall table across blocks.
   - `evidence.py:117`: Exclude dental/morphometric codes (`M1-M3`, `CM3`, `P4`, `I1`) from `is_number_cell` so `header_rows()` works on cranial-measurement tables.
   - `validate.py:69`: Replace `n.isdigit()` with `n.isascii() and n.isdigit()`.
   - `infer.py:456, 516`, `scripts/vllm_extract.py:75, 143, 191`, `scripts/vllm_server.sh:16`: Fix step-1 `decision_threshold`, PID-atomic writes, weight-fingerprinted cache keys, per-adapter salted RNG seeds, and model-aware `MODEL_REVISIONS` lookup in `vllm_server.sh`.
3. **Enable Native Qwen3.5 MTP Speculative Decoding in vLLM (`scripts/vllm_server.sh`)**
   - Verified on disk: `Qwen/Qwen3.5-4B` checkpoint `851bf6e8...` ships with native Multi-Token Prediction weights (`mtp.fc.weight`, `mtp.norm.weight`, `mtp.pre_fc_norm_*`).
   - Add `--speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'` (benchmark `2` vs `3` tokens with `vllm_check.py` for exact greedy equivalence + tokens/sec speedup on structured `key=value` extraction!). Expected: **1.4×–2.0× faster decoding**, unlocking $K=16$ sampling and faster RLVR rollouts at zero quality cost.
4. **Upgrade CV Evaluation Reporting (`scripts/compare_groups.py`)**
   - Report **both** micro-pooled F1 and **macro-article mean F1** (with paired bootstrap 95% CIs on both!), plus per-column silver agreement (`verbatimLocality`, `lifeStage`, `verbatimTraitUnit`, `individualCount`, `sex`, `statisticalMethod`), so article `053` (26.8% of rows) cannot dominate model selection.

**Gate 0:** All unit tests + new regression tests pass; `vllm_check.py` verifies MTP speed/exactness; re-scoring existing B3 & `4B aug` member outputs on CV5-nogold confirms positive delta on `027`, `101`, `146#1` with zero regressions.

---

### Phase 1: Data-First Purification, Corpus Expansion, Table Augmentation v2 & Compact `<think>` Planning

**Goal:** Enforce the golden data rule (**every trained column must exist in the PDF; zero client-added hallucinations**), expand the real training corpus via the 44 unmatched TSVs + recoverable excluded PDFs (`057`, `045`, `064`), fix all simulated-data bugs (`negative_variant` `38.3%` false-empty contamination, `053` amplification, `taxon_variant` attrition), and scale clean 4B training data to `~1,000+` diverse blocks.

1. **Strict PDF-Grounded Target Purification (`src/bioparser_ft/ets_targets.py` [NEW], `blocks.py`, `schema.py`)**
   Enforce local-evidence presence on **every single column** (eliminating the `0%–77%` unextractable client-added fields measured in Section 1.2A):
   - **Move `measurementDeterminedBy` to `CURATOR_COLUMNS`** (`100.0%` absent from local evidence; `0%` in gold).
   - **Drop ungrounded training rows:** Require `evidence.kind != "none"` (dropping the `351` ungrounded rows and coincidental 36k-block hits) and enforce **joint** `min_value_coverage >= 0.50`, `min_name_coverage >= 0.50`, and `min_evidence_coverage >= 0.65` in `build_dataset.exclusion_reason` (removing leaky supplement papers `006`, `028`, `054`, `011` from training splits; report both legacy 89-art and clean 85-art CV!).
   - **Evidence-level column pruning (`blocks.prune_cells` v2 — local evidence, NOT 36k bag-of-words!):**
     - `lifeStage`: keep ONLY when stated in the value's table cell/row/col/caption/footnote or sentence (eliminates `2,042` curator-guessed `"Adult"` values!).
     - `sex`: keep ONLY when stated in local evidence; add explicit evidence regexes for `"Mixed"` (`both sexes`, `combined`) and strip unstated `"Unknown"`.
     - `verbatimLocality`: keep ONLY when stated in local evidence (or unambiguous single-locality header) in the PDF's exact wording (eliminates `3,388` curator-added/rewritten localities!).
     - `individualCount`: keep ONLY when `n` appears in the evidence cell, an explicit `n` row/col/header, caption, or sentence (eliminates `~1,922` coincidental small-integer leaks including curator-added `n=1`!).
     - `statisticalMethod`: keep ONLY when `SD`/`SE` (or full phrase) exists in local evidence or block Methods (eliminates `509–1,158` unstated methods!).
     - `verbatimTraitUnit`: keep ONLY when the unit is stated in the PDF (local table/caption or block/article Methods); when stated in Methods of another block, prepend a compact `<methods_units>` line (1–2 lines, deterministic) so the model never has to guess units!
     - `verbatimTraitName` & `verbatimScientificName`: align to exact PDF labels using `induce.article_form` (for the 57 silver tables with reproduction $\ge 0.85$) and `traitnames.article_trait_names` / `taxonnames.article_taxon_names` for all other rows.
     - `references` ablation: test decoupling Google Scholar Harvard `references` (99.8% absent verbatim from PDF, `10,126` wasted tokens) from the model target — replacing `ref=<Harvard>` with a clean 1-token `<RECORDS>` start or deterministic metadata citation — and measure on CV5-nogold!
2. **Real Corpus Expansion (User/Client PDF Acquisition Track — Parallel, High ROI)**
   - **Recover the 44 unmatched TSVs (`13,894` raw rows):**
     1. Run `bioparser-fetch-pdfs --manual` (or request the source PDFs directly from the client per `fine_tuning_data/README.md:174`) prioritizing the **16 open-access papers** (`green/bronze/gold`) and the **top-10 largest TSVs** (`102`, `115`, `103`, `059`, `042`, `052`, `131`, `126`, `030`, `083` = `11,770` rows), plus add manual DOIs for the `3` `unresolved` entries in `doi_overrides.tsv`.
     2. Re-fetch the full PDF for excluded article **`057`** (currently a 1-page abstract).
     3. Fix MinerU cell concatenation on **`045`** (re-parse with `pdfplumber`/updated MinerU fallback when a cell fuses multiple decimal numbers without whitespace) and audit **`064`** (`46/48` linked rows).
     4. Harvest verified 100%-grounded single tables from supplement-heavy excluded articles (`048`: `60` table rows; `106`: `76` table rows) exclusively as `Table-Zoom` training examples.
   - **CV Integrity:** Keep the original 5 folds of `configs/cv_folds.json` (89/85 articles) as the **fixed evaluation benchmark**, and assign any newly acquired non-gold PDFs strictly into `train` folds (or a separate stratified CV-v5 comparison) so every ablation stays 100% apples-to-apples!
3. **Simulated Data Repair & Table-Structure Augmentation v2 (`src/bioparser_ft/augment.py` upgrade)**
   Rebuild ALL simulated datasets from scratch after fixing every defect found in Section 1.2C, scaling cleanly to **`factor=4.0–5.0` (`~800–1,000` blocks)**:
   - **Fix `negative_variant` (`38.3%` false-empty contamination):** Hard-reject any empty `negative` candidate whose remaining text still matches measurement patterns (`\d+\.\d+\s*(?:±|\\pm)`, `\d+\.\d+\s*(?:mm|cm|g|kg|kHz)`), guaranteeing 100% clean negative blocks.
   - **Add Verified Hard-Negative `<table>` Blocks (`negative_table`):** Use the `9` verified non-measurement table blocks from `table_blocks_without_rows` (`7` voucher/locality/abbreviation + `2` ANOVA/PCA) plus synthetic non-measurement HTML tables (permuted metadata/stats tables from train articles) labeled `no records` — curing OOD-table hallucinations without poisoning unlabeled measurement tables (`51/61` skipped!).
   - **Add HTML Row & Column Permutation (`table_permute`) & Multi-Species Sub-Table Slicing (`subtable_slice`):** Permute data rows and species columns inside real HTML tables (updating targets in lockstep) and slice multi-species tables into 2–3 species subsets — directly destroying ditto memorization (`122#2`) and `colspan` species mixups (`014`, `067#4`).
   - **Fix `taxon_variant` & `value_variant` Attrition:** Support trinomials (`Genus species subspecies`) and open nomenclature (`sp. 1`, `sp. nov.`) in `taxon_variant` (growing valid candidates from `29` $\to$ `80+`/fold); enforce exact `min' <= val' <= max'` order preservation and skip `%`/ratio scaling in `value_variant`.
   - **Article-Balanced Resampling (`<= 5%` Token Cap):** Eliminate article `053`'s `18.7%` real + `31`-block augmented monopoly via inverse-square-root sampling weights $w_a \propto 1/\sqrt{\text{tokens}_a}$.
   - **Cross-Block Taxon Context + `Table-Zoom` Multi-Granularity View:** Prepend a compact `<article_taxa>` list (extracted deterministically from the PDF) to blocks `2..N` so cross-block tables (like `054`/`011`) retain taxon visibility, and add isolated `<table_zoom>` training examples for dense tables ($\ge 15$ rows).
4. **Compact Structured `<think>` Table-Plan Supervision (DeepSeek-R1 Stage-1 Cold Start)**
   - Deterministically generate a concise 80–200 token `<think>...</think>` plan before records for table blocks (`src/bioparser_ft/thinkplan.py` [NEW]) using `evidence.py` + `document.py`:
     ```text
     <think>
     tables: T2 (traits=rows, 23 traits, cols=4 taxa: Taxon A | Taxon B | Taxon C | Taxon D)
     text_measurements: none
     units: mm (from caption)
     specimen_table: no (mean ± SD stated)
     plan: emit 4 taxa x 23 traits (~92 rows), switch taxon every 23 rows, omit unstated lifeStage/locality
     </think>
     ref=...
     ```
   - Train a dedicated **`4B-ThinkPlan`** variant alongside direct-emission `4B-HTML-DFT` for clean ablation and reasoning-mode diversity.

**Gate 1:** Rebuild `data/cv5/clean_ets_aug4_f0..4` and `data/cv5/clean_ets_plan_f0..4`; verify `0` leaked gold articles, `0%` ungrounded `measurementDeterminedBy` / unstated `lifeStage` / false-empty `negative` blocks, `100%` value grounding (`finish()`), `0` dropped `>32k` examples, and article `053` token share $\le 6\%$.

---

### Phase 2: Modern 4B SFT Engine (Full Gated DeltaNet LoRA + DFT + Length-Balanced Loss + LoRA+ + SWA)

**Goal:** Replace the 66-step high-variance `r=16` NLL recipe with a state-of-the-art 2025/2026 small-model SFT stack tailored specifically to Qwen3.5-4B's hybrid architecture and small-sample regime.

1. **Full Gated DeltaNet LoRA (`src/bioparser_ft/train.py`)**
   - Add **`"in_proj_a"`** (decay/forget gate $\alpha_t$) and **`"in_proj_b"`** (update/write gate $\beta_t$) to `LORA_TARGET_MODULES` across all 24 `linear_attn` layers.
   - **vLLM Compatibility Check:** First run a 60-second smoke test loading an `in_proj_a`/`in_proj_b` adapter onto `vllm/vllm-openai:v0.33.0` (which maps packed `in_proj_ba` $\to$ `["in_proj_b", "in_proj_a"]`). If vLLM v0.33.0 rejects partial/packed LoRA on `in_proj_ba`, automatically export `--merge-16bit` for final serving or keep `in_proj_a`/`in_proj_b` in merged-base + task-LoRA mode.
2. **LoRA Without Regret + rsLoRA + LoRA+ + Regularization (`train.py`, `configs/rtx3090x2_4b_v2.toml` [NEW])**
   - **Rank & Scaling:** Ablate `r=32` and `r=64` with **`use_rslora=True`** ($\alpha/\sqrt{r}$ stabilization, Kalajdzievski 2023) vs `r=16`.
   - **LoRA+ Differential LR** (Hayou et al., ICML 2024): Implement clean param-group split in `build_trainer` setting $\eta_B = \lambda \eta_A$ ($\lambda \in \{4, 8\}$, e.g., $\eta_A = 1\times10^{-4}, \eta_B = 8\times10^{-4}$ or baseline uniform `2e-4` per *LoRA Without Regret*, Thinking Machines Lab, Sept 2025).
   - **Schedule & Horizon:** Switch from 66 steps linear decay to **WSD (Warmup-Stable-Decay)** or **cosine** over **4–5 epochs** on the `4×` augmented dataset (~350–500 optimizer steps on `grad_accum=8`, or `grad_accum=4` for ~700 steps — keeping batch size $< 32$ per *LoRA Without Regret*).
   - **Small-Data Regularization:** Enable `neftune_noise_alpha=5.0` (Jain et al., ICLR 2024; natively supported in TRL 1.15.0 `SFTConfig`), `weight_decay=0.05`, and test `lora_dropout=0.05` (benchmarking Unsloth speed tradeoff vs `0.0`).
3. **Loss Overhaul: DFT + Length-Balanced Per-Example Weighting + Salient Token Weighting (`src/bioparser_ft/losses.py` [NEW])**
   - **Ablation 2A — Dynamic Fine-Tuning (`loss_type="dft"`):** Natively supported in installed **TRL 1.15.0** and **Unsloth 2026.11.6** (`UnslothSFTTrainer.py` verified!), implementing $\mathcal{L}_{\text{DFT}} = -\text{sg}(p_\theta(y_t|x))\log p_\theta(y_t|x)$ (Wu et al., arXiv:2508.05629). Directly suppresses overfitting to noisy/ambiguous curator tokens while preserving sharp generalization on verifiable extraction patterns!
   - **Ablation 2B — Sublinear Length-Normalized + Salient-Token Weighted SFT:**
     - Normalize each example's loss by $1 / L_i^{\gamma}$ ($\gamma = 0.7$), reducing the `NO_RECORDS` vs. mega-block weight ratio from **4,829×** down to **~50×** without triggering `decision_weight`'s early-EOS gradient explosion!
     - Apply deterministic token-class weights inside `compute_loss` (using pre-computed per-token masks from the target text): `1.0×` on `key=` boilerplate (`43.2%` of tokens), `2.5×` on **numeric value tokens**, `2.5×` on **non-ditto taxon/trait switch tokens**, `2.0×` on **context values** (`sex`, `stage`, `unit`, `stat`, `locality`, `source`), and `2.0×` on **first-token decision + EOS**.
4. **Throughput & Memory Optimization on 2× RTX 3090**
   - Enable **`packing=True, packing_strategy="bfd", padding_free=True`** in `SFTConfig` (natively supported in TRL 1.15.0 + Unsloth 2026.11.6).
   - Benchmark `--no-tiled-mlp` on 4B (currently `14.04 GiB / 24 GiB` peak VRAM $\to$ removing unnecessary MLP tiling accelerates 4B training ~20–35% while staying under 21 GiB!).
   - Verify FlashAttention-2 wheel compatibility for `torch 2.14.1+cu130` sm_86 (or PyTorch native Flash SDPA backend) to eliminate the `FA2 = False` fallback seen in `outputs/dpo/smoke/run.log:8`.
5. **Intra-Run Checkpoint SWA / EMA (`src/bioparser_ft/soup.py` [NEW])**
   - Save checkpoints every 0.5 epochs in the final 40% of training (decay phase of WSD/cosine) and compute a **Stochastic Weight Average (SWA)** over the last 3 checkpoints in LoRA weight space ($A, B$ averaged or merged delta averaged via SVD re-factorization — note: averaging $\Delta W = \sum_k w_k B_k A_k$ and re-factoring via truncated SVD is exact, whereas naively averaging $A_k$ and $B_k$ separately introduces cross-terms $B_i A_j$!).
   - **Zero extra inference latency**, cuts seed-to-seed variance dramatically (Wortsman et al., ICML 2022; Kaggle standard).

**Gate 2:** Run 5-fold CV5-nogold ablation ladder (`r16` baseline $\to$ `+in_proj_a/b` $\to$ `+DFT` $\to$ `+length/salient weights` $\to$ `+rsLoRA/LoRA+/SWA`) using identical MTP-vLLM evaluation. Promote every component whose paired bootstrap 95% CI improves client `numbers`/`value_lenient` (micro or macro) or silver `cell`/`record_lenient` without regressing the others.

---

### Phase 3: DeepSeek-R1 Stage-3 Iterative Rejection Sampling Fine-Tuning (RFT / ReST-EM)

**Goal:** Capture the massive already-measured **Best-of-9 (`0.793 / 0.666`) and Union-of-9 (`0.865` recall)** headroom *inside the 4B model weights* without RL instability.

1. **Multi-Candidate Rollout Generation (`src/bioparser_ft/rft.py` [NEW])**
   - Using the Phase 2 SFT 4B models across folds (strictly OOF for CV fold $k$: rollouts for fold-$k$'s training blocks are generated by fold-$k$'s *own* SFT model AND by other-fold models that never saw fold-$k$'s test articles — **zero test leakage**!), generate **$K=16$ diverse trajectories per record block** (varying temperature `0.8–1.0`, `min_p=0.15–0.25`, and view: HTML vs Expanded vs ThinkPlan) accelerated by MTP speculative decoding.
2. **Full-Record Composite Verifier Scoring (`src/bioparser_ft/verifier_reward.py` [NEW])**
   Score every trajectory $y$ against the block's clean ETS target $y^*$ and parsed `Document` $D$:
   $$R_{\text{full}}(y, y^*, D) = 0.25\,F_{1,\text{num}} + 0.25\,F_{1,\text{val\_len}} + 0.25\,F_{1,\text{cell}} + 0.15\,F_{1,\text{rec\_len}} + 0.10\,\text{LineTaxonRate}(y, D) - 0.50\,\text{InventedShare}(y, D) - 0.30\,\mathbb{I}[\text{cut or loop}]$$
3. **Rejection Filtering & Fresh-Init SFT (DeepSeek-R1 Stage 3 Protocol)**
   - Retain trajectories with $R_{\text{full}} \ge 0.88$ (or top-2 per block when $R_{\text{full}} \ge 0.75$ and superior to greedy by $\ge +0.05$), deduplicated by parsed record multiset.
   - Mix verified on-policy RFT trajectories (`40%`) + clean ETS real/augmented targets (`60%`) — **re-initializing LoRA from the base model** (not continuing an already-overfit SFT checkpoint, matching DeepSeek-R1 Stage 3) and training with **DFT loss + SWA**.
   - Optionally run **2 iterations** (ReST-EM: Round 1 RFT $\to$ resample $K=16$ on hard blocks $\to$ Round 2 RFT).

**Why this wins on small data:** On 89 articles, pure on-policy RL struggles with high gradient variance across only ~100 unique record blocks, whereas RFT converts `16×` test-time exploration into thousands of clean, high-reward, on-policy supervision tokens that align the model's exact autoregressive trajectory distribution (including clean taxon switches and full-table completion) with zero policy-gradient instability!

**Gate 3:** Single RFT 4B model (greedy & vote 4/9) must beat Phase 2 SFT 4B on CV5-nogold paired bootstrap before proceeding to Phase 4.

---

### Phase 4: Preference Optimization & Fixed RLVR (SimPO + Off-Policy-Safe GSPO / SAPO)

Now that Phase 2–3 produce a high-recall, ETS-aligned 4B policy, we fix BOTH preference optimization (`dpo.py`) and verifiable RL (`grpo_server.py` / `grpo.py`) so post-training directly suppresses the remaining structured failure modes.

#### Stage 4A: Length-Normalized SimPO / Calibrated-DPO with Error-Targeted OOF Hard Negatives (`src/bioparser_ft/dpo.py` v2)
1. **Mathematical Fix (Eliminates `grad_norm=45.9` Explosion & Length Collapse):**
   Replace unnormalized sum log-probs in `dpo_weights` with **length-normalized SimPO / Length-Norm DPO + RPO anchor** (Meng et al., NeurIPS 2024):
   $$\bar{\ell}_\theta(y|x) = \frac{1}{|y|}\sum_{t=1}^{|y|}\log \pi_\theta(y_t \mid x, y_{<t})$$
   $$\mathcal{L}_{\text{LN-DPO}} = -\log \sigma\!\Big(\beta\big[(\bar{\ell}_\theta(y_w) - \bar{\ell}_{\text{ref}}(y_w)) - (\bar{\ell}_\theta(y_l) - \bar{\ell}_{\text{ref}}(y_l)) - \gamma\big]\Big) - \alpha\,\bar{\ell}_\theta(y_w)$$
   with $\beta \in [2.0, 4.0]$ (SimPO scale for length-normalized log-probs), target margin $\gamma = 0.2$, NLL anchor $\alpha = 0.5$, `lr = 5e-6`, cosine schedule.
2. **Targeted Failure-Mode Mining (Not Random Worst Rollouts!):**
   From the Phase 3 OOF rollouts, explicitly mine **contrastive pairs by error taxonomy** (strictly within each CV fold's training blocks, zero fold leakage):
   - **Ditto-collapse pairs:** Chosen = clean multi-taxon trajectory (or target); Rejected = OOF trajectory where `unique_taxa_pred < unique_taxa_gold` and `taxon="` repeats $>80\%$ (like `122#2`).
   - **Premature-EOS pairs:** Chosen = complete extraction; Rejected = OOF trajectory with precision $> 0.90$ but recall $< 0.60$ (like `081`).
   - **Species-column mixup pairs:** Chosen = `LineTaxonRate == 1.0`; Rejected = OOF trajectory with `LineTaxonRate < 0.7` (like `014`, `067#4`).
   - **Context-hallucination pairs:** Chosen = clean ETS target; Rejected = OOF trajectory inventing unstated `lifeStage`/`verbatimLocality`/`unit`.
   - **Table-negative pairs:** Chosen = `no records` on verified non-measurement tables; Rejected = hallucinated records on those tables.

#### Stage 4B: Fixed RLVR — Off-Policy-Safe SAPO / GSPO (`src/bioparser_ft/grpo_v2.py` [NEW])
Use **TRL 1.15.0's native `GRPOTrainer`** (or upgrade `grpo_server.py` to exact TRL 1.15.0 math) with **all four prior GRPO flaws fixed**:
1. **Algorithm:** Compare **`loss_type="sapo"`** (Soft Adaptive Policy Optimization, Qwen, arXiv:2511.20347; `sapo_temperature_pos=1.0, sapo_temperature_neg=1.05`) and **GSPO** (`importance_sampling_level="sequence"`, Qwen, arXiv:2507.18071; `epsilon=0.2, epsilon_high=0.28` per DAPO arXiv:2503.14476; `scale_rewards="none"` per Dr. GRPO arXiv:2503.20783 so small continuous F1 gaps `0.70 vs 0.69` are not amplified to $\pm 1.0$!).
2. **Exact vLLM Off-Policy Importance Sampling Correction:**
   - Return per-token rollout log-probs from vLLM (`logprobs=1`) and enable **`vllm_importance_sampling_correction=True`** (`vllm_importance_sampling_mode="sequence_mask"`, `vllm_importance_sampling_clip_max=3.0`) — directly correcting both `min_p` sampling truncation AND vLLM-vs-PyTorch Gated DeltaNet kernel drift!
   - Also test **`top_entropy_quantile=0.25`** (TRL 1.15.0 native!): restricts RL policy-gradient updates to the top-25% highest-entropy "fork tokens" (taxon switches, trait headers, numeric boundaries, EOS decisions) instead of diluting gradients across 75% deterministic syntax tokens!
3. **True Frozen SFT KL Reference:**
   - Load the SFT/RFT adapter twice under PEFT (`"policy"` trainable, `"sft_ref"` frozen) — bypassing Unsloth's `disable_adapter()` bug that previously pulled toward the untrained base model — with gentle KL anchor $\beta = 0.02$.
4. **Full-Record Anti-Hacking Reward (`R_full` from Phase 3) + Expanded Prompt Pool:**
   - Use **all non-empty real + clean augmented + table-zoom blocks** (`~450` prompts/fold), `--records-only` prefix `"ref"` (or `<think>` for the ThinkPlan model), `prompts=4`, `num_generations=8`, dynamic sampling (skip zero-variance groups), **150–250 steps** (~3–4 hrs/fold on 2× RTX 3090 with MTP-accelerated vLLM on GPU 1 and trainer on GPU 0).

**Gate 4:** Accept 4A (SimPO) and/or 4B (SAPO/GSPO) strictly if CV5-nogold paired bootstrap improves over Phase 3 RFT with **non-negative delta on `silver record_lenient` and `silver cell`** (explicitly preventing any repeat of E4b's `-0.078` context regression!).

---

### Phase 5: On-Policy Knowledge Distillation (9B-ETS $\to$ 4B GKD & Privileged 4B SDFT)

**Goal:** Transfer `Qwen3.5-9B`'s superior full-record context comprehension (`0.119` vs `0.052` silver `record_lenient` in `docs/experiments.md:510-512`!) — and privileged table-structure grounding — directly into `Qwen3.5-4B` using **same-tokenizer (`248,320` vocab) on-policy logit distillation**.

1. **Track 5A — Cross-Size On-Policy Distillation (`Qwen3.5-9B` Teacher $\to$ `Qwen3.5-4B` Student via TRL 1.15.0 `DistillationTrainer` / Unsloth `UnslothGKDTrainer`)**
   - Step 1: Train one strong `Qwen3.5-9B` teacher per fold (4-bit QLoRA with Phase 1–2 clean ETS targets + `in_proj_a/b` + DFT + SWA; ~50 min/fold on 1× RTX 3090).
   - Step 2: Run **On-Policy Distillation (GKD / OPD)** (Agarwal et al., ICLR 2024; Thinking Machines Lab, 2025): the 4B student generates on-policy rollouts on GPU 0 (or via vLLM), and the 9B teacher scores those exact student-visited states with **token-level reverse KL / generalized JSD ($\beta=0.5\text{--}1.0$)** — giving dense, 248K-vocab feedback at *every single token* (unlike sparse end-of-sequence RLVR rewards!).
   - *Cloud optionality (8× H100):* The exact same code supports a `Qwen3.5-27B` or `Qwen3.5-35B-A3B` teacher (identical tokenizer) if cloud GPUs are spun up later.
2. **Track 5B — Privileged Self-Distillation Fine-Tuning (`SDFT`, Shenfeld et al., 2026; `UnslothSDFTTrainer`)**
   - Requires **zero 9B weights**: Teacher = the 4B model itself conditioned on **privileged context** (the gold/silver table grid with expanded `colspan` headers, column taxon annotations, and evidence cell hints); Student = the 4B model seeing only the raw block!
   - Student generates on-policy rollouts $\to$ reverse KL pushes the unconditioned 4B student to match the privileged 4B teacher's token distribution on hard `colspan` / multi-species tables!

**Gate 5:** Evaluate distilled 4B students on CV5-nogold both solo and as a member of the Phase 7 4B-only ensemble; accept if solo `silver record_lenient` & `cell` jump significantly or ensemble diversity increases CV score.

---

### Phase 6: Kaggle Grandmaster Test-Time Compute — OOF Block Gate, Evidence-Grounded Verifier / Reranker & Two-Pass Self-Verification

**Goal:** Close the measured gap between blind majority vote (`0.772 / 0.592`, macro `0.645`) and the **Oracle Best-of-9 (`0.793 / 0.666`) / Union-of-9 (`0.865` recall)** using deterministic document verification + OOF-trained stacking — **the single highest-leverage Kaggle post-processing upgrade in the entire plan**.

1. **6A — Decoupled OOF Block-Presence Gate (`src/bioparser_ft/gate.py` [NEW])**
   - Eliminates the 5 zero-row catastrophic articles (`006`, `028`, `054`, `066`, `171` = `959` lost rows) without causing false positives on empty blocks.
   - Train a lightweight **OOF calibrated logistic / LightGBM binary gate** per fold on `202+` real blocks + hard-negative table blocks using zero-leak features:
     - Mean, min, max, and std of `logit P("no")` across the ensemble's 4B adapters (so one calibrated `4B aug` adapter with `p_no=0.37` isn't vetoed by drifted non-aug adapters!)
     - Deterministic block features: `has_table`, count of numeric cells (`evidence.is_number_cell`), fraction of cells containing `±` / ranges / units (`mm`, `g`, `kHz`), count of scientific-name patterns, section heading class (`Results`/`Tables`/`Appendix` vs `Introduction`/`Discussion`), and `P("no")` margin relative to each adapter's Platt threshold.
   - Optimize threshold on OOF CV for **asymmetric F1 cost** (a false negative on a 100-row table costs ~50× more than a false positive filtered later by evidence + reranker!).

2. **6B — Evidence-Grounded Candidate Quality Scorer & Fact-Level GBDT Reranker (`src/bioparser_ft/reranker.py` [NEW])**
   Instead of unweighted `vote4` (`ensemble.py:50`), build a **two-level verifier + Kaggle stacking meta-model**:
   - **Level 1 — Zero-Label Candidate Quality Score $q(c)$** (computed purely from the candidate text + MinerU `Document` via `evidence.py` and `validate.py`):
     - `grounded_rate`: fraction of records with `evidence.kind != "none"`
     - **`line_taxon_rate`**: fraction of table records with `evidence.taxon == "line"` *(instantly separates `122#2` cand[8] at `0.924` from collapsed cand[0] at `0.415`!)*
     - **`table_cell_coverage`**: fraction of numeric cells in the block's measurement tables covered by linked records *(instantly separates `081` cand[1] at `0.846` from premature-EOS cand[0] at `0.449`!)*
     - `warning_free_rate`, `non_loop_complete`, and `mean_candidate_agreement` (weighted MBR).
   - **Level 2 — Fact-Level OOF Stacking Meta-Classifier (`LightGBM` / `CalibratedLogistic`):**
     For every candidate fact `(taxon, trait, column, value)` proposed by the union of all samples across all 4B models (`Recall ~0.87–0.92`!):
     - Compute 18 strictly zero-leak features: quality-weighted vote share, unweighted vote count, distinct-model-family count (`HTML` + `Expanded` + `ThinkPlan` + `Distill` + `SimPO`), max & mean candidate quality $q(c)$ of proposing candidates, `evidence.kind` (`table`/`text`/`none`), `evidence.taxon` (`line`/`table`/`article`/none), `evidence.trait` (boolean header match), `evidence.values` (`all`/`some`), cell-claim conflict count, record-completeness ratio, validator warning count, table numeric-cell count, and sequence log-prob of the proposing candidate.
     - Train **strictly out-of-fold** (5-fold CV, grouped by article ID so no article ever straddles train/eval) to predict $P(\text{fact is TP})$.
     - Tune a single global probability cutoff $\tau^*$ on OOF CV to directly maximize `numbers + value_lenient` F1, and run **quality-weighted `vote_context`** over all agreeing candidates to select the best context fields (`unit`, `n`, `disp`, `stat`, `sex`, `stage`, `locality`, `source`)!

3. **6C — Deterministic Two-Pass Self-Verification & Continuation (`src/bioparser_ft/verify_loop.py` [NEW])**
   Trigger a fast targeted **Pass-2** ONLY on the ~10–15% of blocks where Pass-1 deterministic verification detects an anomaly (keeping average latency low!):
   - **Trigger 1 — Premature EOS / Low Table Coverage:** If a measurement table has $>5$ extracted records AND $>35\%$ of its numeric cells remain uncovered by any linked record (e.g., `081`), call the 4B model in **Table-Zoom continuation mode** showing the table with `[EXTRACTED]` markers on covered rows and asking ONLY for the missing rows.
   - **Trigger 2 — Suspected Ditto Collapse / Species Mixup:** If $>25\%$ of a table's linked records have `evidence.taxon != "line"` while the table header contains $\ge 2$ species names (e.g., `122#2`, `014`, `067#4`), re-extract that single table in **expanded-grid Table-Zoom mode** (`tableform.expanded_table`) with the `4B-ThinkPlan` / `4B-SimPO-Zoom` adapter and merge via the Level-2 reranker!
   - **Trigger 3 — Specimen-Table Detection:** When a table has $\ge 3$ single-specimen rows per taxon/trait group and no stated summary row in the table grid, automatically apply the client's `pool_records` rule (with explicit warning and all specimen cells as evidence).

**Gate 6:** Must beat fixed-threshold `vote4` / `4-of-7` on **both** CV5-nogold micro & macro F1 and silver `cell`/`record_lenient` with 95% paired-bootstrap CI strictly $> 0$.

---

### Phase 7: Deployment Architecture — Single Ultra-Strong 4B Model vs. Same-GPU Multi-LoRA Ensemble

**Goal:** Deliver maximum accuracy under a **single-GPU `Qwen3.5-4B` deployment constraint**, with an explicit choice between deploying **literally one single 4B model** (distilled + souped from all views) vs. serving **5 lightweight LoRA adapters on the exact same 4B vLLM instance**.

#### 7.1 Measured Resource & Compute Footprint (`Qwen/Qwen3.5-4B`, Single RTX 3090 24 GiB)

Measured directly from the local checkpoint (`851bf6e8...`, `text` weights `7.834 GiB`, `mtp` head `0.225 GiB`, `visual` `0.621 GiB` skipped via `--language-model-only`), actual adapter safetensors (`30.47M` params = `58.1 MiB` bf16 at `r=16`; `32.46M` = `61.9 MiB` at `r=16` with `in_proj_a`/`in_proj_b`; `64.93M` = `123.8 MiB` at `r=32`), and real RTX 3090 vLLM logs (`outputs/final/v4/b4aug_s3407.log`: `1,103 s` for 15 articles = `~73 s/article` for 1×9; `outputs/cv5/vcb4_s3407_f0`: greedy `4.9 s` median/block, `~15–20 s/article`):

- **Base 4B VRAM (fixed, shared across all modes):** `7.83 GiB` text weights (`8.06 GiB` with native MTP) + `~1.0 GiB` KV cache per 32k context (only 8/32 layers are full attention: `32 KiB/token`) + `~30–48 MiB/seq` Gated DeltaNet recurrent state + `~1.2 GiB` CUDA workspace $\approx$ **`10.5–12.0 GiB` minimum VRAM** (leaves `~12 GiB` free on a 24 GiB GPU).
- **Extra VRAM for 5 LoRA adapters on the SAME 4B server:**
  - `r=16` (+ `in_proj_a/b`): `5 × 61.9 MiB` = **`+0.30 GiB` VRAM** (`~+0.45 GiB` with vLLM scratch buffers).
  - `r=32` (+ `in_proj_a/b`): `5 × 123.8 MiB` = **`+0.60 GiB` VRAM** (`~+0.85 GiB` with vLLM scratch buffers).
  - With `--max-loras 1 --max-cpu-loras 5` (hot-swap from host RAM): **`+0.00 GiB` extra GPU VRAM**!
- **Extra Host CPU RAM:** `+0.30–0.60 GiB` for 5 LoRAs in CPU cache + **`< 50 MiB`** for the OOF Block Gate + GBDT Reranker (`< 1.5 MiB` model file on disk; **`~5–20 ms` CPU time/article**).

| Production Deployment Mode | Deployed Artifacts | Extra GPU VRAM vs 1×4B | Extra CPU RAM | Trajectories / Block | Est. Latency / Article (1× 3090, w/o MTP) | Est. Latency / Article (with MTP ~1.6×) | Relative Compute vs 1×4B Greedy | Relative Compute vs 1×4B (1×9) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **D1: Single 4B — Greedy only** (merged 16-bit) | 1 model | `0.00 GiB` | `0 MiB` | `1` | `~15–20 s` | `~10–13 s` | **`1.0×`** | `0.25×` |
| **D2: Single 4B + OOF Gate + Pass-2 Selective (~15% blocks)** | 1 model + `< 1 MB` gate | `0.00 GiB` | `< 50 MiB` | `~1.15` avg | `~18–24 s` | `~12–15 s` | **`~1.15×`** | `0.3×` |
| **D3: Single 4B — Self-Consistency (`1×9`) + GBDT Reranker** | 1 model + `< 2 MB` GBDT | `0.00 GiB` | `< 50 MiB` | `9` | `~73 s` *(measured)* | `~45 s` | `~4.0×` | **`1.0×`** |
| **D4: 5-View 4B Multi-LoRA (`5×1` greedy) + GBDT Reranker** | 1 base + 5 LoRAs + GBDT | **`+0.3–0.6 GiB`** (`0` w/ swap) | `+0.35–0.65 GiB` | **`5`** | **`~50–65 s`** | **`~32–42 s`** | `~3.0–3.5×` | **`~0.75×` (FASTER than 1×9)** |
| **D5: 5-View 4B Multi-LoRA (`5×2`) + GBDT Reranker** | 1 base + 5 LoRAs + GBDT | **`+0.3–0.6 GiB`** (`0` w/ swap) | `+0.35–0.65 GiB` | **`10`** | **`~80–95 s`** | **`~50–60 s`** | `~4.5–5.0×` | **`~1.15×` (near-equal to 1×9)** |
| *(Ref: Current ★ B3 — 5×4B + 2×9B, each `1×9`)* | *2 base servers + 7 LoRAs* | *Needs 9B server (`19.3 GiB`)* | *High* | *`63`* | *`~800+ s`* *(measured)* | — | *`~45×`* | *`~11×`* |

> **Key Architectural Insight:** Memory (RAM/VRAM) is **not** a barrier (`< 0.65 GiB` total for 5 LoRAs + GBDT). The real operational constraint is **latency/compute budget and serving simplicity** (whether the BioParser serving layer accepts one fixed model ID or per-request LoRA adapter IDs).

#### 7.2 Primary Track (Single Deployed 4B Model — Modes D1 / D2 / D3)
When production strictly deploys **one single 4B model checkpoint**:
1. **Use Diversity Offline, Deploy One Model Online:** Still train diverse views offline during Phases 2–5 (`HTML-DFT`, `Expanded-RFT`, `ThinkPlan-SAPO`, `Distill-9B`, `SimPO`), then **compress their combined strength into ONE single 4B checkpoint** via:
   - **Weight-Space LoRA Soup (`src/bioparser_ft/soup.py`):** Merge compatible adapters trained on the same input format (`HTML-DFT` + `RFT` + `SimPO` + `SAPO` + `Distill-9B`) via Exact Delta-SVD Linear Soup, **TIES-Merging** (Yadav et al., NeurIPS 2023), or **DARE-TIES** (Yu et al., ICML 2024) — zero inference overhead!
   - **Multi-View Ensemble-to-Single-4B Distillation (Bonus Stage):** Generate verified consensus targets from the offline 5-view ensemble on all training + augmented blocks and distill into **one single `Qwen3.5-4B` student** (`merged_16bit`) — capturing ensemble accuracy inside 1 model!
2. **Pair with Zero-VRAM CPU Post-Processing:** Attach the **OOF Block Gate (`< 50 MiB`)**, **Evidence-Grounded GBDT Reranker (`< 50 MiB`)** (if running Mode D3 `1×5`–`1×9` self-consistency), and **Pass-2 Selective Self-Verification** (Mode D2: adds only `~15%` compute on flagged hard blocks!).

#### 7.3 Optional High-Ceiling Track (Same-GPU 5-View 4B Multi-LoRA — Modes D4 / D5)
If the BioParser vLLM server allows `--enable-lora --max-loras 5 --max-lora-rank 32 --enable-prefix-caching --speculative-config '{"method":"mtp","num_speculative_tokens":2}'`:

| Member | Input Representation | Training Recipe | Core Strength |
|---|---|---|---|
| **M1: `4B-HTML-DFT-Soup`** | Raw HTML tables | Phase 1–2 Clean ETS + Aug v2 + Full DeltaNet LoRA + DFT + Length/Salient Loss + SWA Soup | Highest raw precision & table fidelity |
| **M2: `4B-Expanded-RFT`** | Expanded-cell HTML tables (`colspan`/`rowspan` flattened) | Phase 3 Iterative RFT (Best-of-16 verified) + SWA | Immune to merged-header column misalignment (`014`) |
| **M3: `4B-ThinkPlan-SAPO`** | Raw HTML + compact `<think>` table-plan | Phase 1 Cold-Start Plan + Phase 4B Fixed SAPO/GSPO RLVR | Eliminates ditto collapse & premature EOS on long tables |
| **M4: `4B-Distill-9B`** | Raw HTML tables | Phase 5 On-Policy GKD from `Qwen3.5-9B` ETS teacher (+ SDFT ablation) | Transfers 9B's 2× higher full-record context accuracy into 4B speed |
| **M5: `4B-SimPO-Zoom`** | Raw HTML + Table-Zoom multi-granularity | Phase 4A Length-Normalized SimPO on OOF failure pairs | Hard-negative resilience & Pass-2 specialist |

- **4 of 5 adapters (`M1, M3, M4, M5`) share the exact same HTML prompt prefix**, so vLLM prefix caching reuses the base KV cache across them, making **Mode D4 (`5×1` greedy)** *faster* than a single 4B doing 9-sample voting (`~32–42 s/art` vs `~45 s/art` with MTP)!

---

### Phase 8: Pre-Registered Verification Protocol, Compute Budget & Target Milestones

#### 8.1 Strict Statistical Gating (CV5-nogold Only; Single Gold Look)
- **Every phase** runs all 5 folds on **CV5-nogold** (`89` client articles + `57` silver articles) using the **same vLLM engine**.
- **Promotion Rule (fixed before any run):** A change is promoted if and only if:
  1. At least one primary metric (`client numbers micro F1`, `client numbers macro F1`, `client value_lenient F1`, `silver value F1`, `silver cell F1`, or `silver record_lenient F1`) has a **paired-bootstrap 95% CI strictly above `0`**, AND
  2. **No** primary metric has a 95% CI strictly below `0`, AND
  3. Zero regression in data-integrity / unit tests (`pytest`, `ruff`, `mypy`, `outputs/integrity/integrity_check.py`).
- **Gold Look Protocol (15 articles, ONE look at the end of Phase 7):**
  - Pre-register the exact final 4B-only candidate system (`B4-4B-Super`) and one single-model 4B candidate (`B4-4B-Single`) on CV5-nogold before running `bioparser-extract` on the 15 gold articles.
  - Compare both against **B3 now** (`0.679 / 0.646 / 0.538 / 0.510 / 0.031`) using metric v2 paired bootstrap. No hyperparameter tuning on gold.

#### 8.2 Compute Budget on Local `2× RTX 3090` (vs. Optional `8× H100`)

| Phase | Workload (5-fold CV) | Est. Wall Time on `2× RTX 3090` | Est. Wall Time on `8× H100` |
|---|---|---:|---:|
| **Phase 0** | Bug fixes, tests, MTP benchmark, CV re-score | ~15 min | ~10 min |
| **Phase 1** | Clean ETS targets, Aug v2 (`4×`), ThinkPlan dataset build (CPU) | ~20 min (CPU) | ~10 min (CPU) |
| **Phase 2** | 4B SFT v2 ablations (~35 min/fold with packing + no tiled-mlp; 2 folds parallel on 2 GPUs) | ~1.5 hrs per 5-fold ablation | ~15 min |
| **Phase 3** | RFT: $K=16$ MTP rollouts + filtering + 5-fold fresh RFT SFT | ~4.5 hrs | ~40 min |
| **Phase 4A** | Length-Normalized SimPO (5 folds, 2 GPUs parallel) | ~2.5 hrs | ~25 min |
| **Phase 4B** | Fixed SAPO/GSPO RLVR (150–200 steps/fold, GPU 1 vLLM+MTP, GPU 0 trainer) | ~12–15 hrs (overnight) | ~1.5 hrs |
| **Phase 5** | 9B-ETS teacher (5 folds) + On-Policy GKD $\to$ 4B (5 folds) | ~10–12 hrs (overnight) | ~1.5 hrs |
| **Phase 6** | OOF Block Gate + GBDT Reranker (CPU) + Pass-2 selective verification (~15% blocks) | ~45 min | ~15 min |
| **Phase 7** | LoRA Soups (CPU) + 5-view 4B CV eval + Final nogold training (5 models) | ~8 hrs | ~1 hr |

#### 8.3 Engineering Target Milestones (Projections Based on Measured Headroom — Not Claims)

| Milestone | CV5-nogold Client `numbers` (micro / macro) | CV5-nogold Client `value_lenient` (v2) | CV5-nogold Silver `cell` / `record_lenient` | Gold (15 arts) Target `num / vl / cell / rec_len` |
|---|---:|---:|---:|---|
| **Baseline: Single 4B aug (vote 4/9)** | `0.772` / ~`0.65` | `0.592` | `~0.74 / ~0.08` | `0.688 / 0.602 / 0.555 / 0.093` (v1) |
| **Baseline: ★ B3 (7 models: 5×4B + 2×9B)** | `0.750` / `0.645` | `0.554` | `0.765 / 0.082` | `0.679 / 0.646 / 0.510 / 0.031` (v2) |
| **Target: Single Upgraded 4B (Phases 0–5)** | `0.81–0.84` / `0.76–0.80` | `0.64–0.68` | `0.84–0.88 / 0.35–0.50` | `0.75–0.79 / 0.71–0.75 / 0.65–0.72 / 0.25–0.40` |
| **Target: 5-View 4B-Only Super-Ensemble + Verifier (Phases 0–7)** | **`0.85–0.88`** / **`0.80–0.84`** | **`0.68–0.73`** | **`0.88–0.92 / 0.45–0.65`** | **`0.78–0.83 / 0.74–0.80 / 0.70–0.78 / 0.35–0.55`** |

---

## 3. Open Design Decisions for Approval Before Execution

*(Already aligned from discussion: **single ultra-strong deployed 4B model**, **strict PDF-grounded ETS training targets** with client-added non-PDF columns stripped, and **data-first cleanup** covering simulated data, 26 excluded articles, and 44 unmatched TSVs.)*

1. **Single-4B Production Inference Profile (Section 7.1):** Under the single deployed 4B model constraint, which serving mode should be our primary target?
   - **D1 (`1×1` Greedy, merged 16-bit):** `0.00 GiB` extra VRAM, `~10–13 s/art` w/ MTP (`1.0×` compute).
   - **D2 (`1×1` Greedy + OOF Gate + Selective Pass-2 on ~15% flagged blocks — Recommended fast mode):** `0.00 GiB` extra VRAM, `< 50 MiB` RAM, `~12–15 s/art` (`~1.15×` compute).
   - **D3 (`1×9` Self-Consistency + OOF GBDT Reranker — Recommended peak-accuracy single-model mode):** `0.00 GiB` extra VRAM, `< 50 MiB` RAM, `~45 s/art` w/ MTP (`~4×` greedy, same compute as current single-4B `vote4`).
   - *(Note: We can still use offline 5-view training + LoRA Soup / Ensemble-to-Single-4B Distillation to pack multi-view strength into the ONE deployed 4B checkpoint!)*
2. **Compute Target:** Should execution target local **`2× RTX 3090`** exclusively, or do you also plan to run heavier stages (Phase 4B SAPO/GSPO, Phase 5 `9B`/`27B` $\to$ `4B` GKD distillation) on **`8× H100/A100`**?
3. **44 Unmatched TSVs & `057` PDF Acquisition Track:** Would you like to run `bioparser-fetch-pdfs --manual` (or request the missing PDFs from the client, prioritizing the 16 OA papers + top-10 TSVs = `11,770` rows + full `057.pdf`) **in parallel** while we implement Phase 0 and Phase 1 code fixes, OR run Phase 0–2 on the purified existing 85-article CV first and merge newly fetched PDFs into training afterward? *(Either way, the existing CV folds remain fixed for clean apples-to-apples scoring.)*
4. **`references` Column Handling (Section 1.2A):** Since Google Scholar Harvard `references` are absent verbatim from `99.8%` (`11,086/11,112`) of PDFs (`10,126` wasted target tokens, gold exact `0.16`), confirm we should run a CV ablation decoupling `references` from the generative target (replacing `ref=<Harvard>` with a 1-token `<RECORDS>` start token + deterministic metadata/DOI citation in post-processing).

---

## 4. Key Verified References

- **DFT (Dynamic Fine-Tuning):** Wu et al., *"On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification"*, `arXiv:2508.05629` (2025); integrated in `trl==1.15.0` (`SFTConfig(loss_type="dft")`).
- **DAPO:** Yu et al., *"DAPO: An Open-Source LLM Reinforcement Learning System at Scale"*, `arXiv:2503.14476` (2025).
- **Dr. GRPO:** Liu et al., *"Understanding R1-Zero-Like Training: A Critical Perspective"*, `arXiv:2503.20783` (2025).
- **GSPO:** Zheng et al. (Qwen Team), *"Group Sequence Policy Optimization"*, `arXiv:2507.18071` (2025).
- **CISPO:** MiniMax, *"MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention"*, `arXiv:2506.13585` (2025).
- **SAPO:** Qwen Team, *"Soft Adaptive Policy Optimization"*, `arXiv:2511.20347` (2025); integrated in `trl==1.15.0` (`GRPOConfig(loss_type="sapo")`).
- **DeepSeek-R1 Multi-Stage RFT + RLVR:** DeepSeek-AI, *"DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"* (2025) & DeepSeek-V3.2 (2025–2026).
- **LoRA Without Regret:** Schulman et al. (Thinking Machines Lab), *"LoRA Without Regret"*, Connectionism (Sept 2025).
- **Gated DeltaNet:** Yang, Kautz & Hatamizadeh, *"Gated Delta Networks: Improving Mamba2 with Delta Rule"*, ICLR 2025.
- **rsLoRA / LoRA+ / NEFTune:** Kalajdzievski (2023); Hayou et al., ICML 2024; Jain et al., ICLR 2024.
- **SimPO:** Meng, Xia & Chen, *"SimPO: Simple Preference Optimization with a Reference-Free Reward"*, NeurIPS 2024.
- **On-Policy Distillation (GKD / OPD / SDFT):** Agarwal et al., *"On-Policy Distillation of Language Models"*, ICLR 2024; Thinking Machines Lab, *"On-Policy Distillation"* (2025); Shenfeld et al., *"Self-Distillation Fine-Tuning (SDFT)"* (2026); integrated in `trl==1.15.0` (`DistillationTrainer`) & `unsloth==2026.11.6`.
- **Model Soups / TIES / DARE:** Wortsman et al., ICML 2022; Yadav et al., NeurIPS 2023; Yu et al., ICML 2024.
