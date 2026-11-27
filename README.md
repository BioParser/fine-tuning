# fine-tuning

This repository makes the trait extraction of [BioParser](https://github.com/BioParser/BioParser).
It reads a scientific article about mammals and gives trait records in the ETS format of the client.
The model is `Qwen/Qwen3.5-4B` (or `Qwen/Qwen3.5-9B` in 4 bits), fine-tuned with Unsloth and LoRA.

There are two pipelines:

- **The block model** (the main pipeline, the higher scores). The model reads a block of the
  article (up to 36,000 characters) and writes its records. More runs (seeds, models) give a
  better result together: `bioparser-ensemble` keeps the values that more runs give.
- **The table pipeline.** For each table, the model writes a short JSON mapping: the lines with
  traits, the lines with groups (taxon, sex, locality) and the form of the value cells. Then code
  copies each value from its cell, so each record has its evidence (the page, the table and the
  cells).

```
block model:     PDF --MinerU--> markdown --blocks--> Qwen3.5 + LoRA --> records of each block
                     --postprocess.block_outputs_to_ets_records--> ETS JSON
table pipeline:  PDF --MinerU--> structured_content.json --document.py--> tables (grids of cells)
                     --Qwen3.5 + LoRA--> one JSON mapping for each table --tables.expand--> records
```

Scores on the client rows of the 104 articles of the 5-fold cross-validation (numbers F1, the numbers
with their taxon): one run of the block model 0.63 to 0.67, the vote of four runs 0.705. The table
pipeline: 0.40 on the same articles without article 053.

### The block model

```bash
# The dataset of one fold of the 5-fold cross-validation (the test articles of configs/cv_folds.json).
# --exclude-articles gold: the gold articles are in no split (they measure the final system one time).
uv run bioparser-build-dataset --folds 5 --fold 0 --val-fraction 0 --exclude-articles gold \
    --out-dir data/cv/v10_base_f0

# Train on the fold (3 epochs, one GPU). Qwen3.5-9B: add --model-name Qwen/Qwen3.5-9B --load-in-4bit.
uv run bioparser-train --config configs/rtx3090x2.toml --num-gpus 1 --epochs 3 --no-eval \
    --dataset-dir data/cv/v10_base_f0 --output-dir outputs/cv/v10_base_f0

# The records of the test blocks, and the scores against the dataset targets.
uv run bioparser-predict --model outputs/cv/v10_base_f0/lora_adapter \
    --dataset data/cv/v10_base_f0/test.jsonl --max-new-tokens 20000 --out outputs/cv/v10_base_f0/preds_test.jsonl
uv run bioparser-evaluate --dataset data/cv/v10_base_f0/test.jsonl \
    --predictions outputs/cv/v10_base_f0/preds_test.jsonl

# The vote of more runs (predictions files: one line for each run, fold and article), and the
# scores against the client rows with a paired bootstrap against one run.
uv run bioparser-ensemble --predictions runs.jsonl --runs s1 s2 s3 --min-votes 2 --name vote3 --out vote3.jsonl
uv run bioparser-map-score --predictions vote3.jsonl --name vote3 --baseline-file runs.jsonl --baseline s1
```

The production path for parsed articles: `bioparser-extract --articles A.zip B.zip --models M1 M2 M3
--min-votes 2 --out-dir OUT` (an ETS JSON file for each article; `--predictions FILE` also writes the
records for `bioparser-map-score --predictions`). Each adapter writes the records of each block (with the prompt,
the block size and the format of its training, `bioparser_ft.json`). Then `ensemble.extract_article`
keeps the values that two adapters give, keeps only the records with evidence in the article (the
page, and the table cells or the sentence), gives `verbatimTraitName` and `verbatimScientificName`
the forms of the article at that place (`traitnames.py`, `taxonnames.py`), adds `scientificName`,
`traitName` and the warnings, and writes the ETS form. The block model learned the names of the
delivered labels ("HB - head and body length", "Sylvaemus uralensis"), but the ETS form needs the
names as the article writes them ("HB", "S. uralensis"), and the full names that the article gives
for them ("head and body length", "Sylvaemus uralensis"). The name of the model only selects the
label of the article; a definition that the model adds is not used. `bioparser-predict --markdown ARTICLE.md` gives the records of one adapter.
`--augment-factor 2.0` of `bioparser-build-dataset` adds simulated training examples (`augment.py`).

The rules of the output are in `docs/annotation.md`. Section 6 has the decisions of the client.

**NOTE:** Run all the commands in the root folder of the repository.

## Requirements

- An NVIDIA GPU for the training and the mapping (Unsloth). Qwen3.5-4B is tested on 2 x RTX 3090
  with 24 GB. On a GPU with less than 16 GB, use `Qwen/Qwen3.5-0.8B` (`configs/rtx2060.toml`).
  `Qwen/Qwen3.5-9B` trains with its weights in 4 bits (QLoRA) on one RTX 3090:
  `bioparser-train --model-name Qwen/Qwen3.5-9B --load-in-4bit`. The mapping and GRPO then load it
  in 4 bits too. The tests and the steps without a model (3, 4 and 5, the gold set and the scores)
  also run on a CPU.
- An NVIDIA driver for CUDA 13.0, that is, the driver version 580 or newer. `uv.lock` contains
  torch 2.14 for CUDA 13.0.
- [uv](https://docs.astral.sh/uv/). uv installs Python 3.13 and all the packages.

## Installation

Do these steps one time:

```bash
# Install the packages of uv.lock.
uv sync

# Install the CUDA kernels of causal_conv1d for the Qwen3.5 layers.
uv run unsloth install-kernels causal_conv1d

# Install the browser for bioparser-fetch-pdfs.
uv run playwright install chromium

# Download the MinerU models for scripts/parse_pdfs.sh.
uvx --from "mineru==4.2.3" mineru-models-download --tier standard
```

**NOTE:** `uv sync` removes `causal_conv1d`, because `uv.lock` does not contain it. After each
`uv sync`, install the kernels again. Or use `uv sync --inexact`, which does not remove packages.

If `causal_conv1d` is installed, Unsloth uses it. If it is not installed, the training is slower.
If no prebuilt wheel agrees with your system, `install-kernels` compiles the kernels. This can take
a long time.

## Quickstart

Before you start:

1. Put the client ETS files in `fine_tuning_data/ets_tsv/`.
2. In step 1, write your email address in place of `you@helsinki.fi`. The scholarly APIs ask for
   an email address. The command sends it only to these APIs, not to the publishers.

**CAUTION:** Do step 1 outside the network of the university. On the university network, the
automatic parts of step 1 also download articles that are not open access. The terms of the
library do not let programs do this. Refer to
[Library access with EZproxy](fine_tuning_data/README.md#library-access-with-ezproxy).

```bash
# 1. Get the PDF files. The command uses open-access sources first, then a headless browser.
#    At the end, it opens a visible browser with the library proxy, and you get the other files.
uv run bioparser-fetch-pdfs --email you@helsinki.fi --browser --manual \
    --proxy-prefix "https://login.libproxy.helsinki.fi/login?url="

# 1b. Optional: link the PDF files that you downloaded yourself. Put them in
#     fine_tuning_data/pdfs/_unverified/ first. Without --apply, the command only shows the result.
uv run bioparser-link-pdfs --apply

# 2. Parse the PDF files with MinerU. GPUS="0 1" uses two GPUs. The script first repairs the
#    symbol fonts of the Advent 3B2 typesetter (bioparser-repair-fonts: "a ¼ 0.05" -> "a = 0.05")
#    and writes the changes to fine_tuning_data/parsed/font_repair.json.
GPUS="0 1" scripts/parse_pdfs.sh

# 3. Link each label row to its place in the parsed PDF (table cells or a sentence).
uv run bioparser-evidence --out-dir outputs/evidence

# 4. Find the mapping of each table with labels: the targets of the training.
uv run bioparser-induce --out-dir outputs/mappings

# 5. Make the dataset of the mapping task: 5 folds, without the gold articles. --variants adds
#    tables with their lines in another sequence to the train split.
uv run bioparser-build-mapping --out-dir data/map/v3 --min-reproduced 0.5 --negatives clear \
    --max-negative-ratio 1.0 --variants 2

# 6. Fine-tune the model on the train split of fold 0, on one GPU.
uv run bioparser-train --config configs/rtx3090x2.toml --num-gpus 1 --no-eval \
    --dataset-dir data/map/v3_f0 --output-dir outputs/map/sft_v3_f0

# 7. Map the test articles of fold 0 (data/map/v3_f0/articles.json), and score the records.
uv run bioparser-map --model outputs/map/sft_v3_f0/lora_adapter --no-examples \
    --articles 006 011 --out-dir outputs/map/sft_v3
uv run bioparser-map-score --run outputs/map/sft_v3
```

| Step | Result | Examine |
|---|---|---|
| 1 | `fine_tuning_data/pdfs/`, `pdf_sources.tsv` and `manifest.tsv` | The papers without a PDF file |
| 2 | `fine_tuning_data/parsed/*.zip` | The `Batch finished` line and the error messages of MinerU |
| 3 | `outputs/evidence/links.jsonl` and `report.json` | The excluded articles and the rows without evidence |
| 4 | `outputs/mappings/mappings.jsonl` and `summary.json` | The part of the label rows that each mapping gives again |
| 5 | `data/map/v3_f<k>/train.jsonl`, `test.jsonl` and `articles.json` | The number of examples in each fold |
| 6 | `outputs/map/sft_v3_f0/lora_adapter/` | The training loss |
| 7 | `outputs/map/sft_v3/<article>.json` and the scores | The tables with a bad mapping |

- The last part of step 1 waits for you. For each article, get the PDF file in the browser
  window, or push Enter to go to the next article.
- The first run of step 6 downloads the model `Qwen/Qwen3.5-4B` from Hugging Face.
- When you do a step again, also do all the steps after it.
- The steps that need a GPU are 2, 6 and 7.
- You can use the notebook `notebooks/Qwen3_5_0_8B.ipynb` in place of the steps 3 to 7, for a small
  test with Qwen3.5-0.8B. Start JupyterLab with `uv run jupyter lab`. The notebook uses the same
  functions as the commands (`notebooks/README.md`).

**CAUTION:** The mappings of step 4 still have the forms of the delivered labels: the prompt
`map-v1`. The prompt of the code is `map-v2`, which needs the forms of the article (section 6 of
`docs/annotation.md`). Change the targets to the new form before a training with `map-v2`.

## The gold set

The gold set has 15 articles. Each gold record was examined against the PDF pages. The files are
`outputs/gold/<article>/gold.json` (the mappings and the records of the text) and
`gold_records.jsonl` (the records with their evidence):

```bash
# Make gold_records.jsonl from gold.json
uv run bioparser-gold records
# Score a run against the gold set
uv run bioparser-map-score --run outputs/map/<run> --gold-dir outputs/gold
```

The gold articles never go into a training set or a model run. `maprun.GOLD_ARTICLES` has their
numbers, and `bioparser-map` refuses them. Use them only for the final test of a model.

## How it works

### The document model

`document.py` reads `structured_content.json` of the MinerU zip files. It gives the blocks of the
article with their page, type, position and section. It gives the tables as grids of cells, with
the merged cells expanded. A table that continues on the next page knows its first table.

### Evidence links

`bioparser-evidence` links each label row of the client to its evidence in the parsed PDF: the
cells of a table or a sentence, with the page and the section. The values of a row are its decimals
and its integers of 10 or more. If more places have the values, the taxon on the same line (row,
column header or sentence) decides, then all the values, then the trait name. One value cell belongs
to one label row.

The links find 98.2% of the label rows with a value, and 91.7% with all their values. Of the rows of
the 104 used articles, 85% are in tables and 8% are in the text. `links.jsonl` and `report.json`
contain client data: keep them in `outputs/`.

### Table mappings

A table mapping (`tables.py`) gives the structure of one table:

- `traits_in`: `rows` (each trait is a row and each group is a column) or `columns`.
- `template`: the form of the value cells, with slots for the values, for example
  `{mean} ± {sd} ({min}-{max}) {n}`.
- `groups`: the lines with values, with their fields (taxon, sex, life stage, locality, n, source)
  as text or from a cell of the line (`from`).
- `traits`: the trait lines. Code reads the trait name from the label of the line.
- `fields`: the fields of all the records of the table.
- `pool`: for a table of single specimens, code calculates one summary of the specimens of each
  group: the mean, the sample SD, the minimum, the maximum and n, with a warning.

`tables.expand` makes the records, and copies each value from its cell. With `verbatim=True`, the
fields stay as the article writes them. Only a code of a sex or a life stage becomes its ETS word
(`F` becomes `female`).

`bioparser-induce` finds the mapping of each linked table from its label rows (`induce.py`). The
mappings give 77% of the 11,048 linked table rows again with all their fields.

The label rows find the rows and columns, but their texts are often not the texts of the article (an
accepted name, a curated trait name, "Male", "SD"). So `induce.article_form` makes the target of
each mapping with the texts of the article: the trait name from the label of its line, the taxon as
the table or the article writes it ("M. ater"), and the sex, life stage, method, locality and source
as the article writes them, else no value. A table without such a target is not in the dataset.

### The mapping task

The model reads one table, with the index of each row and column, its caption and the definitions
of its abbreviations. It writes the mapping as JSON (`maptask.py`).

- A continued table (one table over pages) gets the mapping of its first table if it has the same
  columns.
- If a mapping does not agree with its table, the model gets one more call with the error. The
  option `--no-retry` of `bioparser-map` stops this.
- `maptask.derive_fields` adds `scientificName` (the full name that the article writes for an
  abbreviated name) and `traitName` (the name that the article defines for a label). If the
  article does not give the name, the field stays empty.

### Scores

`bioparser-map-score` compares the records of a run with all the client rows of each article, or
with the gold set (`--gold-dir`). The levels are in `evaluate.py`: whole records (`row`,
`record_lenient`), cells, values and numbers. It also scores the v10 block model of plan v1 on the
same articles: `outputs/baseline/v10_predictions.jsonl` keeps its predictions. A paired bootstrap
over the articles tells if the difference is larger than the noise.

- A value of a vocabulary is compared in the form of the labels: "males" is "Male", and "standard
  deviation" is "SD". The client rows use these forms, and the output uses the words of the article.
- The levels `numbers` and `value_lenient` compare the taxon by its accepted name (`scientificName`)
  if the record has one. The client rows write the accepted name in `verbatimScientificName`.
- Against the gold set (the ETS form), all the levels count, also for `scientificName` and
  `traitName`.
- Against the client rows, only `numbers` and `value_lenient` count. The names, sex, life stages,
  ranks and sources of the client rows do not have the form of the output (`docs/annotation.md`
  section 6), but their numbers, taxa and traits are correct.
- `--silver outputs/mappings/mappings.jsonl` scores against the targets of `bioparser-induce` (the
  words of the article), only on the tables with a target, with all the levels. With `--predictions`
  of the block model, the records first get the ETS form of `bioparser-extract` (the evidence, the
  names and the derived fields), the gold articles are not used, and the output also gives the part
  of the aligned records with the same names as the target (`verbatimScientificName`,
  `scientificName`, `verbatimTraitName` and `traitName`).

### The output

`postprocess.ets_dataset` gives the ETS form: one `bibliographicCitation` and one `author` for the
dataset, and the records, each with its evidence. `postprocess.delivered_tsv_records` and
`tsv.to_ets_tsv` give the 20 columns of the delivered TSV files.

## Training

`bioparser-train` trains a LoRA adapter on a dataset folder with `train.jsonl` and, if you want a
validation, `val.jsonl`. The loss is only on the target (the JSON mapping). With a validation
split, the command calculates the validation loss after each epoch and keeps the best checkpoint.
`--early-stopping-patience N` stops the training after N epochs without a smaller loss.

`bioparser_ft.json` in the adapter folder records the prompt version, the settings and the hashes
of the dataset. `bioparser-map` refuses an adapter with another prompt version.

### Profiles

A profile keeps the training settings of one computer. The folder `configs/` has these profiles:

| Profile | GPUs | Model | `--max-seq-length` |
|---|---|---|---|
| `configs/rtx2060.toml` | 1 x RTX 2060, 6 GB | Qwen3.5-0.8B | 20480 (tested with the block model) |
| `configs/rtx3090x2.toml` | 2 x RTX 3090, 24 GB | Qwen3.5-4B | 32768 (tested) |
| `configs/a100x8.toml` | 8 x A100, 80 GB | Qwen3.5-4B | 32768 (not tested) |
| `configs/h100x8.toml` | 8 x H100, 80 GB | Qwen3.5-4B | 32768 (not tested) |

```bash
uv run bioparser-train --config configs/h100x8.toml --dataset-dir data/map/v3_f0
```

- The keys of a profile are the fields of `TrainConfig` in `src/bioparser_ft/train.py`. A key with
  an unknown name or a value of the wrong type stops the command.
- The command-line options override the profile.
- On a new computer, examine the peak GPU memory in the log of the first run, and change the profile
  if necessary.

### More than one GPU

`uv run bioparser-train --num-gpus N` trains on N GPUs of one computer. The command starts
`torchrun`, and `torchrun` starts one training process for each GPU (data parallel). Each GPU has a
full copy of the model and trains on a different part of the examples.

- The effective batch does not change. Each GPU accumulates `--grad-accum / N` steps, so
  `--grad-accum` must be a multiple of N.
- Each process moves its activations to the CPU memory. Make sure that the computer has
  sufficient memory for N processes.
- Only the first process writes the adapter, the metadata and the progress messages.
- To select the GPUs, set `CUDA_VISIBLE_DEVICES`, for example `CUDA_VISIBLE_DEVICES=0,1`.

### Reinforcement learning (GRPO)

`bioparser-grpo` (plan v2, Phase 5, optional) continues an SFT adapter with GRPO. The model writes
several mappings for one table, and each mapping gets a reward from code:

- `reward_records`: code expands the mapping and the target mapping on the same table, and compares
  the records (the mean of the cell F1 and the value F1, from 0 to 1);
- `reward_format`: minus 1 for an output that is not a valid mapping of its table.

```bash
uv run bioparser-grpo --adapter outputs/map/sft_v3_f0/lora_adapter --dataset-dir data/map/v3_f0 \
    --output-dir outputs/map/grpo_v3_f0
```

Use it only if the SFT model has a clear error that the rewards measure.

## Data protection

**CAUTION:** Do not commit client data to git. The client TSV files, the PDF files, the parsed
text, the datasets and the model weights are confidential. The file `.gitignore` and the Git hooks
stop these files.

**CAUTION:** Do not upload the model weights to a public repository. Model weights can show the
client data again. The option `--push-to-hub` stops with an error if the repository is public.

**CAUTION:** Do not use the MinerU option `--remote`. This option sends the PDF files to
mineru.net. The script `scripts/parse_pdfs.sh` parses the files on your computer.

Keep the Hugging Face token in `$HF_TOKEN`, or use `hf auth login`. Do not write the token in the
code.

## Tests and checks

Run the tests:

```bash
uv run pytest
```

Run the tests with the client files:

```bash
BIOPARSER_ETS_DIR=fine_tuning_data/ets_tsv BIOPARSER_PARSED_DIR=fine_tuning_data/parsed uv run pytest
```

Install the Git hooks one time:

```bash
uv run pre-commit install
```

Before each commit, the hooks run ruff and mypy. They also stop client data, model weights, tokens
and notebooks with outputs. CI runs the same checks and the tests. CI has no GPU. For this reason, test changes to the
training code on a computer with a GPU.
