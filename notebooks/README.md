# Notebooks

- `Qwen3_5_0_8B.ipynb`: the steps of the table pipeline with Qwen3.5-0.8B. The notebook makes the
  dataset of the mapping task, trains a LoRA adapter, maps the tables of the test articles and
  scores the records. It uses the functions of the `bioparser_ft` package, as the commands do
  (`README.md` of the repository). Use it for a small test on a computer with one GPU.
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
