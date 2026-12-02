# Notebooks

- `Qwen3_5_0_8B.ipynb`: end-to-end walkthrough of the block-model pipeline (`ets-v6`) with
  Qwen3.5-0.8B. It builds a fold dataset, trains a LoRA adapter, calibrates the `no records`
  threshold, scores held-out test blocks, and produces ETS JSON with PDF evidence. It calls the
  same `bioparser_ft` functions as the CLI (`README.md`). Use it for small interactive tests on a
  single GPU.
- `Qwen3_5_0_8B_original_tutorial.ipynb`: the original test notebook. We keep it as a reference.
  Its install cell is a Markdown cell, so that nobody runs it: the commands install packages that
  are not in `uv.lock`, and one of them has security advisories. Also, the notebook does not follow
  the development of the repository.

The test data of the tutorial is client data: 3 parsed articles and their TSV labels. For this
reason, it is not in git. The notebook loads it from `fine_tuning_data/tutorial_test_data.json`.
Get this file from the team.

The notebooks have no saved outputs, because the outputs contain client data and local paths.
`tests/test_notebook_clean.py` checks this before each commit.

## Quick start

```bash
uv sync --inexact
uv run jupyter lab
```

The command shows a link, for example `http://localhost:8888/lab?token=...`. Open it in your
browser.
