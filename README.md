# fine-tuning

This repository trains and serves the trait-extraction model for
[BioParser](https://github.com/BioParser/BioParser). It reads a MinerU-parsed scientific article
about mammals and outputs Ecological Trait-data Standard (ETS) records linked to their PDF
evidence.

The current best model (`b4v6`, private Hugging Face repo `bioparser/bioparser-qwen3.5-4b-b4v6`)
is a single `Qwen/Qwen3.5-4B` block model fine-tuned with Unsloth LoRA, merged into standalone
16-bit weights, and served on vLLM with multi-sample voting and deterministic PDF post-processing.

```
PDF --MinerU--> markdown --blocks (+ doc header)--> Qwen3.5-4B (vLLM) --> block records
    --> sample voting --> evidence linking, article names & context fields --> ETS JSON
```

Experiment history, cross-validation tables, and gold evaluations are in
[docs/experiments.md](docs/experiments.md). Output rules are in
[docs/annotation.md](docs/annotation.md).

**NOTE:** Run all commands from the repository root.

## Requirements

- An NVIDIA GPU for PDF parsing, training, and inference. `Qwen/Qwen3.5-4B` is trained and served
  on RTX 3090 (24 GB). On a smaller GPU (< 16 GB), use `Qwen/Qwen3.5-0.8B` (`configs/rtx2060.toml`).
  `Qwen/Qwen3.5-9B` can be trained in 4-bit QLoRA (`--load-in-4bit`) on a 24 GB GPU. Unit tests,
  dataset building, evidence linking, and scoring run on CPU.
- NVIDIA driver supporting CUDA 13.0 (driver 580+). `uv.lock` pins PyTorch 2.14 for CUDA 13.0.
- [uv](https://docs.astral.sh/uv/) (manages Python 3.13 and all dependencies).
- Docker with NVIDIA Container Toolkit for serving with `scripts/vllm_server.sh`.

## Installation

Run once:

```bash
# Install packages from uv.lock
uv sync

# Install causal_conv1d CUDA kernels for Qwen3.5 Gated DeltaNet layers
uv run unsloth install-kernels causal_conv1d

# Optional: browser for bioparser-fetch-pdfs
uv run playwright install chromium

# Download MinerU models for scripts/parse_pdfs.sh
uvx --from "mineru==4.2.3" mineru-models-download --tier standard
```

**NOTE:** `uv sync` removes `causal_conv1d` because it is not in `uv.lock`. Use `uv sync --inexact`
for routine syncs, or re-run `uv run unsloth install-kernels causal_conv1d` afterward. When working
offline, pass `uv run --offline`.

## Option A: Use the Pre-Trained Model (Inference Only)

If you only want to extract ETS records from PDFs without training, pull the private `b4v6`
merged 16-bit checkpoint from Hugging Face (requires a read token for the `bioparser` account):

```bash
# 1. Download the merged 16-bit model once (8.7 GiB)
HF_TOKEN=<your_hf_read_token> uv run hf download bioparser/bioparser-qwen3.5-4b-b4v6 \
    --local-dir outputs/final/b4v6/merged_16bit

# 2. Parse your PDFs with MinerU (reads fine_tuning_data/pdfs/, writes fine_tuning_data/parsed/*.zip)
scripts/parse_pdfs.sh

# 3. Start vLLM on GPU 0 (MTP=0 keeps min_p=0.2 active for consensus voting;
#    for fast single-pass greedy previews, set VLLM_MTP_TOKENS=2 and --samples 0)
VLLM_NO_LORA=1 scripts/vllm_server.sh 0 8001 /project/outputs/final/b4v6/merged_16bit "" --language-model-only

# 4. Run multi-sample extraction (use --samples 5 --min-votes 3 for ~1.5x faster consensus)
uv run python scripts/vllm_extract.py \
    --server http://127.0.0.1:8001 \
    --adapter outputs/final/b4v6/merged_16bit --no-adapter \
    --articles fine_tuning_data/parsed/my_paper.zip \
    --cache-dir outputs/final/b4v6/cache \
    --no-greedy --samples 8 --min-votes 5 --temperature 1.0 --min-p 0.2 --decision-threshold 0.50

# 5. Vote across samples, link PDF evidence, restore article names/context, and write ETS JSON
uv run bioparser-extract \
    --articles fine_tuning_data/parsed/my_paper.zip \
    --models outputs/final/b4v6/merged_16bit \
    --cache-dir outputs/final/b4v6/cache --cache-only \
    --expand-samples --min-votes 5 --decision-threshold 0.50 \
    --table-taxa --context-fields --context-vote \
    --out-dir outputs/final/b4v6/ets_json
```

You can also serve the repo directly with `vllm serve`:

```bash
HF_TOKEN=<your_hf_read_token> vllm serve bioparser/bioparser-qwen3.5-4b-b4v6 \
    --dtype bfloat16 --max-model-len 32768 --language-model-only \
    --enable-prefix-caching --limit-mm-per-prompt '{"image": 0, "video": 0}'
```

When calling vLLM directly, disable thinking (`chat_template_kwargs={"enable_thinking": False}`)
and use `ets-v6` prompts with `doc_header=True` (`bioparser_ft.schema.article_blocks`).

## Option B: Train From Scratch (Quickstart)

The repository includes two empty drop folders (tracked via `.gitkeep`; everything else inside
`fine_tuning_data/`, `data/`, and `outputs/` is gitignored):

- **`fine_tuning_data/ets_tsv/`** — drop the client ETS `.tsv` files here.
- **`fine_tuning_data/pdfs/_unverified/`** — drop manually downloaded `.pdf` files here.

You do **not** need any pre-existing `data/` or `outputs/` directories: every command below creates
its own output folder automatically (you can pick any `--out-dir` / `--output-dir` name you like).

**CAUTION:** Run `bioparser-fetch-pdfs` outside the university network so automated open-access
downloads do not fetch paywalled publisher PDFs. See
[Library access with EZproxy](fine_tuning_data/README.md#library-access-with-ezproxy).

```bash
# 1a. Fetch PDFs automatically (open-access APIs, headless browser, then manual library proxy).
#     Replace you@helsinki.fi with your email (sent only to scholarly metadata APIs).
uv run bioparser-fetch-pdfs --email you@helsinki.fi --browser --manual \
    --proxy-prefix "https://login.libproxy.helsinki.fi/login?url="

# 1b. And/or link PDFs you dropped into fine_tuning_data/pdfs/_unverified/
#     (moves verified matches into fine_tuning_data/pdfs/<paper>.pdf).
uv run bioparser-link-pdfs --apply

# 2. Repair Advent 3B2 symbol fonts and parse fine_tuning_data/pdfs/ with MinerU.
#    Creates fine_tuning_data/parsed/*.zip. Use GPUS="0 1" for two GPUs.
GPUS="0 1" scripts/parse_pdfs.sh

# 3. Build a training dataset from fine_tuning_data/ets_tsv/ + fine_tuning_data/parsed/.
#    Creates data/cv5/ets6_f0/{train.jsonl,test.jsonl,build_report.json} automatically
#    (fold 0 of 5-fold CV, holding out the 15 gold articles).
uv run bioparser-build-dataset --folds 5 --fold 0 --val-fraction 0 --exclude-articles gold \
    --ets-targets --keep-unlinked-rows --doc-header --augment-factor 2.0 \
    --out-dir data/cv5/ets6_f0

# 4. Train a Qwen3.5-4B LoRA adapter (SFT v2 with SWA over the last 3 epochs).
#    Creates outputs/cv5/b4v6_f0/{lora_adapter,lora_adapter_swa}/.
uv run bioparser-train --config configs/rtx3090x2_4b_v2.toml --num-gpus 1 --no-eval \
    --dataset-dir data/cv5/ets6_f0 --output-dir outputs/cv5/b4v6_f0

# 5. Calibrate the NO_RECORDS decision threshold on the training blocks
#    (writes "decision" into lora_adapter_swa/bioparser_ft.json).
uv run bioparser-calibrate --adapter outputs/cv5/b4v6_f0/lora_adapter_swa \
    --dataset-dir data/cv5/ets6_f0

# 6. Predict held-out test blocks and evaluate against block targets.
uv run bioparser-predict --model outputs/cv5/b4v6_f0/lora_adapter_swa \
    --dataset data/cv5/ets6_f0/test.jsonl --max-new-tokens 20000 \
    --out outputs/cv5/b4v6_f0/preds_test.jsonl
uv run bioparser-evaluate --dataset data/cv5/ets6_f0/test.jsonl \
    --predictions outputs/cv5/b4v6_f0/preds_test.jsonl

# 7. Optional: export a standalone 16-bit checkpoint for vLLM serving
#    (merges LoRA in fp32 -> bf16, copies bioparser_ft.json, preserves Qwen3.5 mtp.* weights).
uv run python scripts/export_merged_16bit.py \
    --adapter outputs/cv5/b4v6_f0/lora_adapter_swa \
    --out outputs/cv5/b4v6_f0/merged_16bit
```

| Step | Reads | Creates |
|---|---|---|
| 1a / 1b | `fine_tuning_data/ets_tsv/`, `fine_tuning_data/pdfs/_unverified/` | `fine_tuning_data/pdfs/*.pdf`, `manifest.tsv` |
| 2 | `fine_tuning_data/pdfs/*.pdf` | `fine_tuning_data/parsed/*.zip` |
| 3 | `fine_tuning_data/ets_tsv/`, `fine_tuning_data/parsed/` | `data/cv5/ets6_f0/{train.jsonl,test.jsonl,build_report.json}` |
| 4 | `data/cv5/ets6_f0/` | `outputs/cv5/b4v6_f0/{lora_adapter,lora_adapter_swa}/` |
| 5 | `lora_adapter_swa/`, `data/cv5/ets6_f0/train.jsonl` | `decision` field in `bioparser_ft.json` |
| 6 | `lora_adapter_swa/`, `data/cv5/ets6_f0/test.jsonl` | `outputs/cv5/b4v6_f0/preds_test.jsonl` |
| 7 | `lora_adapter_swa/` | `outputs/cv5/b4v6_f0/merged_16bit/` |

For a small interactive walkthrough with `Qwen/Qwen3.5-0.8B` on one GPU, open
`notebooks/Qwen3_5_0_8B.ipynb` in JupyterLab (`uv run jupyter lab`).

## Evaluation and the Gold Set

To score against induced silver table targets (`--silver`) or run CV comparisons across folds,
generate the evidence links and silver table mappings once from your parsed PDFs:

```bash
uv run bioparser-evidence --out-dir outputs/evidence
uv run bioparser-induce --out-dir outputs/mappings
```

The held-out gold set (`maprun.GOLD_ARTICLES`) contains 15 articles manually verified against the
original PDFs (`outputs/gold/<article>/gold.json`, confidential and not in git). Gold articles are
never included in training or cross-validation folds (`--exclude-articles gold`).

```bash
# Build gold_records.jsonl from gold.json
uv run bioparser-gold records

# Score a predictions JSONL against client rows (CV) or the gold set
uv run bioparser-map-score --predictions outputs/cv5/predictions.jsonl --name my_run
uv run bioparser-map-score --predictions outputs/final/b4v6/gold_pred_b4v6.jsonl --name extract \
    --gold-dir outputs/gold
```

For multi-fold CV comparisons with paired article bootstrap intervals and silver ETS metrics, use
`scripts/score_cv5_v2.py` and `scripts/compare_groups.py`.

### Metrics

`bioparser-evaluate` and `bioparser-map-score` normalize values (case, whitespace, decimal
trailing zeros, and controlled-vocabulary labels) and score predictions against reference records
at six levels:

- `row`: full records across all scored columns.
- `record_lenient`: full records with lenient trait-name matching (abbreviations and full names
  normalized via `trait_keys`).
- `cell`: non-empty `(taxon, trait, column, value)` facts.
- `value`: `cell` facts restricted to numeric measurement columns.
- `numbers`: `(taxon, column, value)` facts for numeric columns, ignoring trait names.
- `value_lenient`: `value` facts with lenient trait-name matching.

For each level, let **TP** be extracted items matching a reference item, **FP** be extra extracted
items not in the reference, and **FN** be reference items missed by the model:

| Metric | Formula | Description |
|---|---|---|
| `precision` | `TP / (TP + FP)` | Share of extracted items that are correct |
| `recall` | `TP / (TP + FN)` | Share of reference (gold) items found by the model |
| `f1` | `2 * precision * recall / (precision + recall)` | Harmonic mean of precision and recall |
| `accuracy` | `TP / (TP + FP + FN)` | Jaccard index of extracted and reference multisets (extraction has no true negatives) |

Counts are summed across documents before computing scores (micro average). `exact_match` and
`references_exact` are document-level macro averages, `grounded_share` is the share of generated
numbers present in the input block, and `empty_blocks_with_records` is the false-trigger rate on
blocks with no gold records.

## Training Profiles

Profiles live in `configs/` and map directly to fields of `TrainConfig` in
`src/bioparser_ft/train.py`. CLI arguments override profile settings.

| Profile | GPUs | Model | Notes |
|---|---|---|---|
| `configs/rtx2060.toml` | 1 x RTX 2060 (6 GB) | Qwen3.5-0.8B | Small-GPU sanity profile (`max_seq_length=20480`) |
| `configs/rtx3090x2.toml` | 2 x RTX 3090 (24 GB) | Qwen3.5-4B | Legacy SFT v1 baseline (`r=16`, 3 epochs) |
| `configs/rtx3090x2_4b_v2.toml` | 2 x RTX 3090 (24 GB) | Qwen3.5-4B | Production View 1 (`r=32` rsLoRA, full DeltaNet, `L^0.5` weighted NLL, LoRA+, NEFTune, SWA-3) |
| `configs/rtx3090x2_4b_v2_clean.toml` | 2 x RTX 3090 (24 GB) | Qwen3.5-4B | Production View 2 (uniform NLL companion for QR-SVD soup) |
| `configs/a100x8.toml` | 8 x A100 (80 GB) | Qwen3.5-4B | Multi-GPU template (untested) |
| `configs/h100x8.toml` | 8 x H100 (80 GB) | Qwen3.5-4B | Multi-GPU template (untested) |

Multi-GPU data-parallel training uses `bioparser-train --num-gpus N` (which launches `torchrun` and
divides `--grad-accum` evenly across GPUs so the effective batch size stays constant).

## Data Protection

**CAUTION:** Never commit client TSV files, PDFs, parsed MinerU zips, built datasets, gold files,
or model weights to git. `.gitignore` and `.pre-commit-config.yaml` enforce this.

**CAUTION:** Never upload trained weights to a public Hugging Face repository. `--push-to-hub` and
`train.push_private` refuse public repositories. Keep tokens in `$HF_TOKEN` or `hf auth login`.

**CAUTION:** Never pass `--remote` to MinerU; `scripts/parse_pdfs.sh` runs strictly locally.

## Tests and Checks

```bash
# Unit tests (no GPU required)
uv run pytest

# Include optional client-data integration tests
BIOPARSER_ETS_DIR=fine_tuning_data/ets_tsv BIOPARSER_PARSED_DIR=fine_tuning_data/parsed uv run pytest

# Install pre-commit hooks (ruff check/format, mypy, clean notebooks, no client data/secrets)
uv run pre-commit install
```

## Releases

The releases are on the [Releases page](https://github.com/BioParser/fine-tuning/releases). The
title of each pull request follows [Conventional Commits](https://www.conventionalcommits.org/),
for example `feat(extract): Add the vote of the context fields`. The release notes put the pull
requests in sections by this type: features, bug fixes, dependencies and more. A version tag such
as `v1.2.0` starts the Release workflow, which publishes the release. See
[docs/releasing.md](docs/releasing.md) for the version rules and the steps.
