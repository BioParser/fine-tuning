# fine-tuning

This repository trains and serves the trait-extraction model for
[BioParser](https://github.com/BioParser/BioParser). It reads a MinerU-parsed scientific article
about mammals and outputs Ecological Trait-data Standard (ETS) records linked to their PDF
evidence.

The production system is a single `Qwen/Qwen3.5-4B` block model fine-tuned with Unsloth LoRA,
merged into standalone 16-bit weights (`scripts/export_merged_16bit.py`), and served on vLLM with
multi-sample voting and deterministic PDF post-processing.

```
PDF --MinerU--> markdown --blocks (+ doc header)--> Qwen3.5-4B (vLLM) --> block records
    --> sample voting --> evidence linking, article names & context fields --> ETS JSON
```

Experiment history, cross-validation tables, and gold evaluations are documented in
[docs/experiments.md](docs/experiments.md). Output rules and client annotation decisions are in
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

## Quickstart

Before starting:

1. Place client ETS TSV files in `fine_tuning_data/ets_tsv/`.
2. Replace `you@helsinki.fi` in step 1 with your email address (sent only to scholarly metadata
   APIs).

**CAUTION:** Run step 1 outside the university network so automated open-access downloads do not
fetch paywalled publisher PDFs. See
[Library access with EZproxy](fine_tuning_data/README.md#library-access-with-ezproxy).

```bash
# 1. Fetch article PDFs (open-access APIs, headless browser, then manual library proxy)
uv run bioparser-fetch-pdfs --email you@helsinki.fi --browser --manual \
    --proxy-prefix "https://login.libproxy.helsinki.fi/login?url="

# 1b. Optional: verify and link manually downloaded PDFs from fine_tuning_data/pdfs/_unverified/
uv run bioparser-link-pdfs --apply

# 2. Repair Advent 3B2 symbol fonts and parse PDFs with MinerU
GPUS="0 1" scripts/parse_pdfs.sh

# 3. Link label rows to PDF evidence and induce silver table mappings (for CV silver scoring)
uv run bioparser-evidence --out-dir outputs/evidence
uv run bioparser-induce --out-dir outputs/mappings

# 4. Build a 5-fold CV block dataset (excluding the 15 gold articles)
uv run bioparser-build-dataset --folds 5 --fold 0 --val-fraction 0 --exclude-articles gold \
    --ets-targets --keep-unlinked-rows --doc-header --augment-factor 2.0 \
    --out-dir data/cv5/ets6_f0

# 5. Train a Qwen3.5-4B LoRA adapter (SFT v2 recipe with SWA over the last 3 epochs)
uv run bioparser-train --config configs/rtx3090x2_4b_v2.toml --num-gpus 1 --no-eval \
    --dataset-dir data/cv5/ets6_f0 --output-dir outputs/cv5/b4v6_f0

# 6. Calibrate the NO_RECORDS decision threshold on the training blocks
uv run bioparser-calibrate --adapter outputs/cv5/b4v6_f0/lora_adapter_swa \
    --dataset-dir data/cv5/ets6_f0

# 7. Predict held-out test blocks and score
uv run bioparser-predict --model outputs/cv5/b4v6_f0/lora_adapter_swa \
    --dataset data/cv5/ets6_f0/test.jsonl --max-new-tokens 20000 \
    --out outputs/cv5/b4v6_f0/preds_test.jsonl
uv run bioparser-evaluate --dataset data/cv5/ets6_f0/test.jsonl \
    --predictions outputs/cv5/b4v6_f0/preds_test.jsonl
```

For a small interactive walkthrough with `Qwen/Qwen3.5-0.8B` on one GPU, open
`notebooks/Qwen3_5_0_8B.ipynb` in JupyterLab (`uv run jupyter lab`).

## Production Serving (Single Merged 4B Model on vLLM)

After training final adapters (and optionally merging complementary views with `bioparser-soup`),
export a standalone 16-bit checkpoint that keeps `bioparser_ft.json` and Qwen3.5's `mtp.*`
speculative-decoding weights:

```bash
uv run --offline python scripts/export_merged_16bit.py \
    --adapter outputs/final/b4v6/lora_adapter \
    --out outputs/final/b4v6/merged_16bit
```

Start vLLM on one GPU and run article extraction (consensus mode uses `MTP=0` so `min_p=0.2` stays
active; for fast single-pass greedy previews, set `VLLM_MTP_TOKENS=2` and `--samples 0`):

```bash
VLLM_NO_LORA=1 scripts/vllm_server.sh 0 8001 /project/outputs/final/b4v6/merged_16bit "" --language-model-only

uv run --offline python scripts/vllm_extract.py \
    --server http://127.0.0.1:8001 \
    --adapter outputs/final/b4v6/merged_16bit --no-adapter \
    --articles fine_tuning_data/parsed/001.zip \
    --cache-dir outputs/final/b4v6/cache \
    --no-greedy --samples 8 --min-votes 5 --temperature 1.0 --min-p 0.2 --decision-threshold 0.50

uv run --offline bioparser-extract \
    --articles fine_tuning_data/parsed/001.zip \
    --models outputs/final/b4v6/merged_16bit \
    --cache-dir outputs/final/b4v6/cache --cache-only \
    --expand-samples --min-votes 5 --decision-threshold 0.50 \
    --table-taxa --context-fields --context-vote \
    --out-dir outputs/final/b4v6/ets_json
```

`bioparser-extract` votes across the sampled passes at the article level, links every surviving
record to its table cells or source sentence in the MinerU document, restores verbatim article
trait and taxon names, derives `scientificName` and `traitName`, applies deterministic context
fields and specimen pooling, adds validation warnings, and writes one ETS JSON file per article.

## Evaluation and the Gold Set

The held-out gold set (`maprun.GOLD_ARTICLES`) contains 15 articles manually verified against the
original PDFs (`outputs/gold/<article>/gold.json`). Gold articles are never included in training
or cross-validation folds (`--exclude-articles gold`).

```bash
# Build gold_records.jsonl from gold.json
uv run bioparser-gold records

# Score a predictions JSONL against client rows (CV) or the gold set
uv run bioparser-map-score --predictions outputs/cv5/predictions.jsonl --name my_run
uv run bioparser-map-score --predictions outputs/final/b4v6/preds_gold.jsonl --name extract \
    --gold-dir outputs/gold
```

For multi-fold CV comparisons with paired article bootstrap intervals and silver ETS metrics, use
`scripts/score_cv5_v2.py` and `scripts/compare_groups.py`.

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
