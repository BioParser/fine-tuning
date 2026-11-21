# fine-tuning

This repository fine-tunes the model `Qwen/Qwen3.5-4B` for
[BioParser](https://github.com/BioParser/BioParser) with Unsloth and LoRA. On a GPU with less than
16 GB, use `Qwen/Qwen3.5-0.8B` (`configs/rtx2060.toml`).

The model reads a scientific article that MinerU parsed from a PDF file. Then the model writes
the trait data of the article as a TSV table in the client ETS format.

```
PDF --MinerU--> markdown --clean_markdown--> blocks --> chat prompt --Qwen3.5+LoRA--> TSV --to_ets_records--> JSON --> FastAPI
             one training example = (one block of a parsed PDF, the client ETS rows of that block)
```

**NOTE:** Run all commands in the root folder of the repository, not in a subfolder. The
commands use paths that start in the root folder.

## Requirements

- An NVIDIA GPU. The smallest GPU that we tested is an RTX 2060 Max-Q with 6 GB of VRAM (Qwen3.5-0.8B).
  Qwen3.5-4B is tested on 2 x RTX 3090 with 24 GB.
- An NVIDIA driver for CUDA 13.0, that is, the driver version 580 or newer. `uv.lock` contains
  torch 2.14 for CUDA 13.0.
- [uv](https://docs.astral.sh/uv/). uv installs Python 3.13 and all packages.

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

If you install `causal_conv1d`, Unsloth uses it. Without it, Unsloth uses its own Triton
kernels. If no prebuilt wheel agrees with your system, `install-kernels` compiles the kernels.
This can take a long time.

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

# 2. Parse the PDF files with MinerU. GPUS="0 1" uses two GPUs.
GPUS="0 1" scripts/parse_pdfs.sh

# 3. Merge the parsed PDF files with the ETS files, and make the dataset.
uv run bioparser-build-dataset

# 4. Fine-tune the model on the GPU.
uv run bioparser-train

# 5. Optional: use the model on the test articles, and calculate the scores.
#    bioparser-predict shows the metrics after each article. bioparser-evaluate gives the full report.
uv run bioparser-predict --model outputs/qwen3.5-4b-ets/lora_adapter \
    --dataset data/processed/test.jsonl --out outputs/preds_test.jsonl
uv run bioparser-evaluate --dataset data/processed/test.jsonl --predictions outputs/preds_test.jsonl
```

| Step | Result | Examine | More information |
|---|---|---|---|
| 1 | `fine_tuning_data/pdfs/`, `pdf_sources.tsv` and `manifest.tsv` | The papers without a PDF file | [Step 1](fine_tuning_data/README.md#step-1-get-the-pdf-files) |
| 2 | `fine_tuning_data/parsed/*.zip` | The `Batch finished` line and the error messages of MinerU | [Step 2](fine_tuning_data/README.md#step-2-parse-the-pdf-files) |
| 3 | `data/processed/train.jsonl`, `val.jsonl`, `test.jsonl` and `build_report.json` | The pairs that the command did not use | [Step 3](fine_tuning_data/README.md#step-3-make-the-dataset) |
| 4 | `outputs/qwen3.5-4b-ets/lora_adapter/` | The training loss and the eval loss | [Training](#training) |
| 5 | `outputs/preds_test.jsonl` and the scores | The precision, the F1 score and the accuracy for rows, cells and values, and the exact match | [Metrics](#metrics) |

- The last part of step 1 waits for you. For each article, get the PDF file in the browser
  window, or push Enter to go to the next article.
- The first run of step 4 downloads the model `Qwen/Qwen3.5-4B` from Hugging Face.
- You can use the notebook `notebooks/Qwen3_5_0_8B.ipynb` in place of step 4. Start JupyterLab
  with `uv run jupyter lab`. The notebook uses the same functions as the commands.
- When you do a step again, also do all the steps after it.

## Training

The command `uv run bioparser-train` trains a LoRA adapter with Unsloth. It saves the adapter in
`outputs/qwen3.5-4b-ets/lora_adapter/`.

| Option | Default | Description |
|---|---|---|
| `--config FILE` | None | The profile of a computer, for example `configs/h100x8.toml`. Refer to [Profiles](#profiles). |
| `--max-seq-length N` | 32768 | The maximum number of tokens for the prompt, one block of the article and its TSV table |
| `--tiled-mlp`, `--no-tiled-mlp` | On | Tiled MLP uses less GPU memory for long sequences. On a GPU with much memory, use `--no-tiled-mlp`. |
| `--model-name NAME` | `Qwen/Qwen3.5-4B` | The base model |
| `--model-revision HASH` | The pin in `train.MODEL_REVISIONS` | The commit of the base model on Hugging Face. With it, each run trains on the same weights. For a model without a pin, the newest commit. |
| `--num-gpus N` | 1 | The number of GPUs on this computer, for example 1 or 2. Refer to [Two GPUs](#two-gpus). |
| `--grad-accum N` | 8 | The gradient accumulation steps for 1 GPU. The effective batch is N examples. |
| `--eval-docs N` | All | The number of validation articles that the model writes a table for after each epoch. 0 turns the generation off: then the command calculates only `eval_loss`. |
| `--eval-max-new-tokens N` | 8192 | The maximum number of tokens for each table after each epoch |
| `--best-metric NAME` | `cell_f1` | The validation metric that selects the best checkpoint at the end. `loss` selects with `eval_loss`. |
| `--early-stopping-patience N` | 0 (off) | Stop when `--best-metric` did not improve in N epochs. The command then loads the best checkpoint. |
| `--early-stopping-threshold X` | 0.0 | The smallest change of `--best-metric` that is an improvement |
| `--resume` | Off | Continue an interrupted training from the last checkpoint in `outputs/qwen3.5-4b-ets/checkpoints/`. Use the same dataset and options. |
| `--merge-16bit` | Off | Also save a merged 16-bit model for vLLM |
| `--push-to-hub REPO` | Off | Upload the adapter to a private Hugging Face repository |

For all options, run `uv run bioparser-train --help`.

GPU memory:

- GPUs without bf16, for example the RTX 20xx and the T4, train Qwen3.5 in float32.
- GPUs without FlashAttention (compute capability below 8.0, for example the RTX 20xx and the T4)
  use the memory-efficient attention kernel of PyTorch. Without this change, the attention of one
  example with 8,192 tokens did not fit in the 6 GB of an RTX 2060. Training and inference make
  the change automatically (`infer.use_memory_efficient_attention`).
- When the VRAM is too small, Unsloth moves data to the CPU RAM. The training command sets these
  options.
- The command removes the examples that are longer than `--max-seq-length`. It does not cut an
  example, because a cut removes the answer. With the blocks of the dataset, all the examples fit in
  32,768 tokens. Refer to [Long articles](#long-articles).

### Metrics after each epoch

After each epoch, the command calculates `eval_loss` on the validation articles. Then the model
writes the TSV table of each validation article with greedy decoding, as `bioparser-predict` does,
and the command calculates the [metrics](#metrics). The log shows them with the prefix `eval_`, for
example `eval_cell_f1`, `eval_row_accuracy` and `eval_exact_match`.

- At the end, the command loads the checkpoint with the best `--best-metric` and saves it as the
  adapter. The file `bioparser_ft.json` of the adapter contains the metrics of each epoch
  (`eval_history`).
- The generation takes time: on a small GPU, minutes for each article. With `--eval-docs N`, the
  command uses only the first N validation articles. With `--eval-docs 0`, it uses only `eval_loss`.
- With 2 GPUs, each GPU writes the tables of approximately half of the articles.
- The token accuracy of teacher forcing is not available. It needs the full logits, and Unsloth does
  not keep them, to save memory.

### Profiles

A profile keeps the training settings of one computer. The folder `configs/` has these profiles:

| Profile | GPUs | Model | `--max-seq-length` |
|---|---|---|---|
| `configs/rtx2060.toml` | 1 x RTX 2060, 6 GB | Qwen3.5-0.8B | 20480 (tested: peak 3.89 GiB) |
| `configs/rtx3090x2.toml` | 2 x RTX 3090, 24 GB | Qwen3.5-4B | 32768 (tested: 2 GPUs train) |
| `configs/a100x8.toml` | 8 x A100, 80 GB | Qwen3.5-4B | 131072 |
| `configs/h100x8.toml` | 8 x H100, 80 GB | Qwen3.5-4B | 131072 |

```bash
uv run bioparser-train --config configs/h100x8.toml
```

- The keys of a profile are the fields of `TrainConfig` in `src/bioparser_ft/train.py`. A key
  with an unknown name or a value of the wrong type stops the command with an error.
- The command-line options override the profile, for example
  `uv run bioparser-train --config configs/h100x8.toml --epochs 2`.
- `bioparser_ft.json` of the adapter records the profile and all the settings of the run.
- Only the RTX 2060 and the RTX 3090 profiles are tested. On a new computer, examine the peak GPU
  memory in the log of the first run, and change the profile if necessary.

### Two GPUs

`uv run bioparser-train --num-gpus 2` trains on 2 GPUs of one computer. The command starts
`torchrun`, and `torchrun` starts one training process for each GPU (data parallel). Each GPU has a
full copy of the model and trains on a different half of the examples.

- The effective batch does not change. Each GPU accumulates `--grad-accum / 2` steps, so
  `--grad-accum` must be a multiple of 2. The number of optimizer steps is the same as on 1 GPU,
  and each GPU does half of the work of each step.
- Each process moves its own activations to the CPU RAM. Make sure that the computer has
  sufficient RAM for 2 processes.
- Only the first process writes the adapter, the metadata, the merged model and the progress
  messages.
- To select the GPUs, set `CUDA_VISIBLE_DEVICES`, for example `CUDA_VISIBLE_DEVICES=0,1`.
- You can also start `torchrun` yourself:
  `uv run torchrun --standalone --nproc-per-node 2 -m bioparser_ft.train`.
- The notebook trains on 1 GPU only. A Jupyter kernel is one process.

### Reinforcement learning (GRPO)

`uv run bioparser-grpo` continues the training of an adapter of `bioparser-train` with GRPO. For each
block, the model writes 4 outputs. Each output gets a reward, and the training makes the outputs
with a higher reward more probable. The rewards are:

- `reward_extraction`: the mean of the value F1 and the cell F1 against the gold records (0 to 1).
- `reward_invented`: minus 0.5 times the part of the generated numbers that are not in the block.
- `reward_format`: minus 1 for a loop, and minus the part of the lines that are not records.

```bash
uv run bioparser-grpo --adapter outputs/qwen3.5-4b-ets/lora_adapter --dataset-dir data/processed \
    --output-dir outputs/qwen3.5-4b-ets-grpo --steps 60
```

- The command uses only the blocks with a prompt of 8,192 tokens or less and gold records of
  1,536 tokens or less (`--max-prompt-tokens`, `--max-gold-tokens`). The generation of long outputs
  on an RTX 3090 is slow.
- It loads the adapter on the base model commit of its training. The new adapter keeps the
  settings of the dataset (prompt, blocks, format) in `bioparser_ft.json`, so
  `bioparser-predict` uses it as an adapter of `bioparser-train`.
- It is a prototype. Compare its validation metrics with the adapter that it started from.

## Metrics

`bioparser-evaluate` compares the generated TSV table of each article with the gold table. It
normalizes the values first, for example `5.20` is equal to `5.2`. It gives the metrics on 5 levels:

- `row`: a full row, with all the generated columns except `references`.
- `cell`: one fact, that is the taxon, the trait, the column and the value of one cell that is not empty.
- `value`: the cell facts of the numeric columns only.
- `numbers`: the taxon, the column and the value of the numeric columns. The trait name is not
  compared, so this level shows if the model copies the correct numbers for the correct taxon.
- `value_lenient`: the `value` level with a lenient trait name. `ZYW`, `zygomatic width (ZYW)`,
  `ZYW - zygomatic width` and `ZYW: zygomatic width` are the same trait. The difference between
  `value` and `value_lenient` is the error that comes from the form of the trait name. This level
  is a diagnostic only: `TL: total length` and `TL: tail length` also agree.

TP is the number of generated items that are also gold items. FP is the number of the other
generated items, and FN is the number of the other gold items. For each level:

| Metric | Formula | Description |
|---|---|---|
| `precision` | TP / (TP + FP) | The part of the generated items that are correct |
| `f1` | 2 * precision * R / (precision + R), with R = TP / (TP + FN) | The harmonic mean of precision and R |
| `accuracy` | TP / (TP + FP + FN) | An extraction has no true negatives, so this is the Jaccard index |

The code adds the counts of all the articles before it calculates these values (micro average).
`exact_match` is the part of the articles where the generated rows are exactly the gold rows, in
any sequence. `references_exact` is the part of the articles with the correct citation.
The false-positive rate of a level is 1 - precision, and the false-negative rate is 1 - recall.

The command also uses the input text of each block:

- `grounded_share`: the part of the generated numbers that are in the input of their block. A
  number that is not in the input is a value that the model invented.
- `empty_blocks` and `empty_blocks_with_records`: the blocks without gold records, and the part of
  them for which the model wrote records (it did not abstain).

### Error analysis and comparisons

```bash
# Where are the errors? Column agreement, trait names, slices and bootstrap intervals
uv run bioparser-evaluate --dataset data/processed/val.jsonl --predictions preds_a.jsonl --analysis
# Is B better than A, or is the difference noise? (a paired bootstrap on the same blocks)
uv run bioparser-evaluate --dataset data/processed/val.jsonl --predictions preds_a.jsonl \
    --compare preds_b.jsonl
```

`--analysis` (`analysis.py`) shows:

- **Column agreement:** each generated row is paired with the gold row that has the most shared
  values. For these pairs, the part of the rows in which each column agrees. A column with low
  agreement is the reason why the full rows do not match.
- **Trait names:** the most frequent generated and gold trait names that do not agree.
- **Slices:** the scores for table blocks and text blocks, for the parse coverage of the article,
  and for each article.
- **Intervals:** 95% bootstrap intervals (1000 resamples, a fixed seed). Each resample takes whole
  articles with all their blocks, because the blocks of one article are not independent: they have
  the same trait names and tables, and the model often makes the same error in all of them. A
  difference smaller than the interval is noise.

`--compare` gives the difference B - A of each F1 score, and its 95% interval. Each resample takes
the same articles from A and from B. If the interval does not contain 0, the difference is larger
than the noise of the test articles. `--out` writes all of the report as JSON.

The interval does not include the noise between two training runs. Two trainings with the same
recipe can give different trait-name forms on the same block, and value F1 is sensitive to the
form (a block with 200 rows can go from 0.7 to 0). To compare two training recipes, use the folds
(`--folds 5 --fold i`) and look at each fold, or train each recipe with more than one seed.

### Evidence links

`bioparser-evidence` links each label row to its evidence in the parsed PDF: the cells of a table
or a sentence, with the page and the section. It reads `structured_content.json` of the MinerU zip
files (`document.py`: the blocks, and the tables as grids of cells with the merged cells expanded).

```bash
uv run bioparser-evidence --out-dir outputs/evidence
```

The command writes `links.jsonl` (one line for each label row) and `report.json`. Both files
contain client data: keep them in `outputs/`. The rules are the rules of the builder: the values of
a row are its decimals and its integers of 10 or more. If more places have the values, the taxon on
the same line (row, column header or sentence) decides, then all the values, then the trait name.

On the v10 data, the links find 98.2% of the 12,292 rows that the builder keeps (with a value), and
91.7% with all their values. Of the rows of the 104 used articles, 85% are in tables and 8% in text.
One value cell belongs to one label row: if two rows have the same value (for example GNB 10 and
ZB 10), the row with the better match of the taxon and the trait name keeps the cell.

### Table mappings

A table mapping (`tables.py`) tells the structure of one table: traits in rows or in columns, the
trait lines (name, unit and cell template), the group lines (taxon, sex, n and the other fields, as
text or from a cell) and the fields of all its records. Code expands the mapping into records, and
copies each value from its cell, so each record has its cells as evidence. A cell template has slots
for the values, for example `{mean} ± {sd} ({min}-{max}) {n}`.

```bash
uv run bioparser-induce --out-dir outputs/mappings
```

`bioparser-induce` finds the mapping of each linked table from its label rows (`induce.py`): the
silver targets of the mapping task. On the v10 data, the mappings give 75% of the 11,057 linked
table rows again with all their fields, and 110 tables reach 90% or more. The other rows are values
that the curator calculated (a summary of specimen columns), conventions that differ from row to
row (for example `min` = `max` = the value for one specimen), and wrong links.

### The mapping task

The model reads one table (with the index of each row and column, its caption and the definitions of
its abbreviations) and writes its mapping as JSON (`maptask.py`). A continued table (one table over
pages) gets the mapping of its first table when it has the same columns. If a mapping does not agree
with its table, the model gets one more call with the error (`--no-retry` turns it off).

Prompt `map-v2` gives the ETS form of `docs/annotation.md` section 6: the model copies each text as
the article writes it (`M. ater`, `males`), and code reads the trait name from the label of its line.
`maptask.derive_fields` then adds `scientificName` (the full name that the article writes for an
abbreviation) and `traitName` (the name that the article defines for a label). For a table of single
specimens, `"pool": true` makes code calculate one summary of the specimens of each group. The
silver mappings of `bioparser-induce` are still in the form of the delivered labels (`map-v1`).

```bash
# The dataset: the silver mappings (80% or more of their rows) and "records": false for the tables
# without labels, in the folds of the v10 datasets, without the gold articles
uv run bioparser-build-mapping --out-dir data/map/v1
# Map the tables of articles with a model (zero-shot with examples, or a trained adapter)
uv run bioparser-map --model outputs/map/sft_v1_f0/lora_adapter --no-examples --out-dir outputs/map/sft_v1
# Compare the records with the v10 block model on the same articles
uv run bioparser-map-score --run outputs/map/sft_v1
```

Zero-shot, Qwen3.5-4B does not write the mapping format: in 3 test articles, most tables gave an
error (indexes out of the table, unknown keys, JSON errors).

## Output format

The files `src/bioparser_ft/schema.py` and `src/bioparser_ft/rowformat.py` set the output format.
The training, the inference and the API use these files.
The rules of the labels (what each column must contain) are in `docs/annotation.md`.

The model writes one record on each line. It writes only the fields that have a value, as
`key=value`, with one TAB between the fields:

```
ref=Doe, J., 2020. Bats of ...	taxon=Myotis ater	rank=Species	trait=Forearm length (FA)	unit=mm	n=12	value=37.42
taxon="	rank=Species	trait=Body mass	unit=g	n=12	value=5.8
```

- Before v4, the model wrote a TSV table with the 19 columns in fixed positions. Most cells are
  empty, so the model had to count runs of TABs: 55% of the rows that the fine-tuned 4B model wrote
  had a wrong number of cells, and each value after the error went into the wrong column. With
  keys, a field cannot move to another column. The output is about 13% longer.
- `schema.OUTPUT_KEYS` gives the keys, for example `taxon` for `verbatimScientificName`.
- A block without measurements gives the line `no records`.
- The model writes 19 of the 20 ETS columns. The function `to_ets_records` adds the column
  `author` with the value `BioParser`.
- The model writes the citation (`ref`) only on the first line. `to_ets_records` copies it to
  the other rows. If the API has a correct citation, give it with `references=`.
- In the long text fields (`taxon`, `trait`, `by`, `locality` and `source`), the model writes `"`
  when the value is the same as in the line above. `parse_model_text` writes the value again. The
  numbers and the short controlled values (`rank`, `unit`, `stat`, `sex` and `stage`) are always
  in full. Until v5, the model also wrote `"` for these values: it wrote `unit="` in 891 of 926
  unit fields, and one wrong unit went on to the end of the table (284 rows with `g` for lengths in
  one validation block). The targets are now 6% longer. The parser still reads `"` in all the text
  fields, so the outputs of the old models stay comparable.
- With `bioparser-build-dataset --two-step`, the model first lists the taxa and their traits for
  each block (`taxon=Myotis ater<TAB>traits=Forearm length (FA); Body mass`). Then it writes the
  records with that list after the article. The training uses the gold list for step 2; the
  inference uses the list that the model wrote.
- `clean_markdown` removes the reference list and the back matter (acknowledgements, funding,
  author contributions and similar sections) and joins the digits in formulas
  (`$3 7 . 4$` → `$37.4$`). It also removes a reference list without a heading: a run of 5 or more
  paragraphs that each start with a surname and initials and contain a year. The input has about 21%
  fewer characters. Appendices and supplementary sections stay, because they often have measurement tables.
  The labels do not need the reference list: of 1,226 sources in `associatedReferences`, 5 are only
  in the removed text. The text of the article gives the names and the years.
- `to_ets_records` also uses fixed rules. It finds an empty `taxonRank` from the name. It changes
  forms such as `males` to `Male`. It writes the full genus name for an abbreviation such as
  `H. sapiens`, if only one genus in the output starts with this letter.

### Long articles

A long article does not fit in the context of the model. Before dataset v3, the training dropped
it: with 32,768 tokens, 21 of 100 articles were too long, and they had 56% of the label rows. Now
`blocks.split_blocks` splits the cleaned text into blocks of `--block-chars` characters (default
36,000, approximately 13,000 tokens), and the model writes the rows of one block at a time.

- A block ends between paragraphs, before a heading if possible. A table caption stays with its
  table. A long table is split between its rows, and each part repeats the column names.
- A character of a table counts 2 times, because each value of a table gives one row of output.
- The blocks after the first block start with the head of the article (the title, the authors and
  the journal), then `[...]`. The model can then write the citation in each block.
- With `bioparser-build-dataset --glossary`, each block also gets a glossary in
  `<definitions>`: the sentences of the other blocks that define the abbreviations of the block
  (`blocks.block_glossary`, 3,000 characters or less). In the labels, 17% of the trait names (41%
  in the validation split) are a definition that the article writes in another block, for example
  `condylobasal length (CBL)` in the methods and only `CBL` in the table. Without the glossary, the
  model cannot write these names. With the glossary, 78% instead of 63% of the label trait names
  are in the input of the model, and the input is 3% longer. The glossary has only text of the
  article, so the inference makes the same glossary. The training records the setting.
  In a 5-fold test, the glossary gave no clear difference (value F1 +0.007), thus it is off by
  default.
- The labels of a block are the ETS rows whose values are in that block (`blocks.assign_rows`). No
  row is in two blocks. On dataset v3, 36 of 18,351 rows have values in two blocks.
- The builder removes a row if its block (with the head of the article) does not contain a value
  of the row and the name of its taxon (`blocks.in_block`). Small decimals such as `0.6` are in
  almost every large table: without the name, 578 rows of 006 with values from other studies
  matched a table of phylogeny nodes by chance. The target of a block then contains no row that
  the model cannot see. `--keep-unsupported-rows` keeps all rows.
- The builder empties the cells of a row that are not in its block (`blocks.prune_cells`), for
  example a method or an SD that the curator calculated. From v6, it also empties
  `statisticalMethod` (SD or SE) when the row has no dispersion value (473 rows of dataset v9), and
  a `sex` or `lifeStage` value without a letter (a label error). `unitless` becomes `UNITLESS`.
  `--keep-all-cells` keeps all the cells.
- A block of text without label rows, for example the introduction, has a target with only the
  header. The model learns to write no rows for it.
- A block with a table but without label rows is not used. Possibly the curator did not label that
  table, for example the appendices of a compilation of which only some taxa have labels.
- An article that fits in one block is one example, with the same text as before.

All 211 examples of dataset v3 (11,875 rows) fit in 32,768 tokens (before: 79 of 100 articles,
with 44% of the rows). `bioparser-predict --markdown` and the API split the article in the same way, with the block
size of the training (`bioparser_ft.json`), and `block_outputs_to_ets_records` joins the rows.

### Simulated training examples

`--augment-factor F` adds simulated examples to the train split, until it has F times the real
examples (for example 2.0). The val and test splits do not change. Each simulated example is a real
block of a train article, changed by one rule (`augment.py`), with its label rows changed in the
same way. No text comes from a language model.

- `cut`: the article split into blocks of 24,000 characters. Real text with other block boundaries.
- `value`: the decimal values of the rows multiplied by one factor (0.85 to 1.15, with the same
  number of decimals) in the block and in the rows. Integers do not change. A value with a decimal
  comma changes only if the block does not write it with a point (`<sup>2,3</sup>` are affiliations).
- `taxon`: each genus and species of the rows replaced by a real species of another train article,
  in the block, the head, the rows and the citation. The new genus comes from the articles with the
  most trait words of the block (the labels have no family or order: bats have "forearm").
- `negative`: the tables with the values of the rows removed. A row goes if one of its values was in
  a removed table. The target is the rows that stay, or "no records".

Each simulated example must pass the checks of a real example: each row in its block, no cell that
`prune_cells` removes, and each number of the target in the input. The build report counts the
examples that fail for each reason (`augment.dropped`). At most 30% of the simulated examples have
no rows. `--augment-methods` selects the methods. The same `--salt` gives the same examples.

Result with `--augment-factor 2.0` (5 folds, 2 seeds, 222 test blocks): numbers F1 +0.055 and value
F1 +0.036 (higher in 5 and in 4 of the 5 folds), value_lenient +0.015. The corrected t-test shows no
clear difference, and a seed change alone gives a gain of the same size. These changes occurred with
both seeds: fewer generated numbers that are not in the text (4.7% to 3.3%, and 4.5% to 2.8%),
fewer rows on the blocks without records (720 to 357, and 400 to 138), and value F1 on the text
blocks 0.25 to 0.41 and 0.49. The training takes 2 times longer.

### System prompts

`bioparser-build-dataset --prompt NAME` selects the system prompt. The training records it, and
the inference uses the prompt of the training.

| Name | Content |
|---|---|
| `full` (default) | The task, the output rules and a definition of each column |
| `compact` | The task and the output rules, without the definitions (approximately 500 tokens shorter) |
| `guided` | `full`, and the extraction rules of the labels: copy the numbers, do not calculate them |

To compare the prompts on a model, use `scripts/compare_prompts.py`. On the validation split
(4B, keyed format, 4 epochs), `full` found more of the numbers than `compact`: F1 0.43 and 0.33.

**CAUTION:** If you change the columns, the prompt or the rules that clean the text, increase
`PROMPT_VERSION` in `src/bioparser_ft/schema.py`. Then make the dataset again and train the model again. The tools
stop with an error when the dataset or the model has a different `PROMPT_VERSION`.

## Use the model in an API

The modules `schema`, `markdown`, `tsv` and `postprocess` use only the Python standard library. The
FastAPI service can import these modules or keep a copy of them. If the service keeps a copy, copy
the files again after each change in this repository.

```python
import threading

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from bioparser_ft.infer import generate_article, load_for_inference, prompt_settings
from bioparser_ft.postprocess import block_outputs_to_ets_records

app = FastAPI()
ADAPTER = "outputs/qwen3.5-4b-ets/lora_adapter"
# Each worker process loads its own copy of the model. Use one worker for each GPU.
model, processor = load_for_inference(ADAPTER)
SETTINGS = prompt_settings(ADAPTER)  # The system prompt, the block size and the steps of the training
gpu = threading.Lock()  # One generation at a time on one GPU. For more throughput, use vLLM.
MAX_MARKDOWN_CHARS = 400_000  # Approximately 100,000 tokens: more than the context of the model


class ParseRequest(BaseModel):
    # MinerU output for one PDF file. Use the MinerU version and tier of the training data.
    markdown: str = Field(max_length=MAX_MARKDOWN_CHARS)
    references: str | None = Field(default=None, max_length=2_000)  # A correct Harvard citation


@app.post("/parse")
def parse(req: ParseRequest) -> dict:  # A sync function: FastAPI runs it in a worker thread.
    # Do not wait for the GPU without a limit. Each request that waits keeps one of the 40 threads.
    if not gpu.acquire(timeout=1.0):
        raise HTTPException(503, "The GPU is busy. Try again later.", headers={"Retry-After": "60"})
    try:
        # One generation for each block of the article
        gens = generate_article(
            model,
            processor,
            req.markdown,
            **SETTINGS,
            max_new_tokens=16384,
            max_seq_length=32768,
        )
    finally:
        gpu.release()
    result = block_outputs_to_ets_records(
        [g.text for g in gens], [g.complete for g in gens], references=req.references
    )
    # {"records": [...20 ETS columns...], "warnings": [...], "complete": bool}
    return {"records": result.records, "warnings": result.warnings, "complete": result.complete}
```

The example uses 32,768 tokens, as the training. A long article is split into blocks, so its length
does not change the memory. The time is approximately proportional to the number of rows.

**CAUTION:** Set the read timeout of the client and of the reverse proxy to more than the longest
generation. One generation can take minutes on a small GPU. If the client sends the request again,
the GPU does the same work two times.

For vLLM, save a merged model with `bioparser-train --merge-16bit`. Then send a prompt from
`bioparser_ft.chat.render_prompt` to a raw completion endpoint. This prompt is the same as the
prompt of the training.

**CAUTION:** Do not use the vLLM chat endpoint before you compare its prompt tokens with the tokens
of `render_prompt`. Some chat templates ignore `enable_thinking: false`.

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

Before each commit, the hooks run ruff and mypy. They also stop client data, model weights,
tokens and notebooks with outputs. CI runs the same checks and the tests. CI has no GPU. For this
reason, test changes to the training code on a computer with a GPU.
