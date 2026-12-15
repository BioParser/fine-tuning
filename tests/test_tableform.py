"""The forms of the tables in the text of a block for the model (tableform.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bioparser_ft.tableform import LABELED_MAX_CHARS, expanded_table, labeled_table, table_form_text

# A table of specimens: the species over the specimen columns (as gold article 014)
SPECIMENS = (
    "<table><tr><td rowspan='2'>Sex</td><td colspan='2'>N. macrotis</td><td>N. laticaudatus</td></tr>"
    "<tr><td>CML1404</td><td>CML1802</td><td>CML1913</td></tr>"
    "<tr><td>ToL</td><td>128</td><td>137.8</td><td>107</td></tr>"
    "<tr><td colspan='4'>Males</td></tr>"  # A group row over the whole table, as MinerU writes it
    "<tr><td>FA<sup>a</sup></td><td>46.1</td><td>45.2 ± 0.3 (44 to 46)</td><td>Doline 2</td></tr></table>"
)


def test_the_expanded_form_repeats_a_merged_cell_in_each_position() -> None:
    out = expanded_table(SPECIMENS)
    assert out.startswith(
        "<table><tr><td>Sex</td><td>N. macrotis</td><td>N. macrotis</td><td>N. laticaudatus</td></tr>"
    )
    assert "<tr><td>Sex</td><td>CML1404</td>" in out  # The rowspan too
    assert "colspan" not in out and "rowspan" not in out
    assert "<td>FA^a</td>" in out  # The text of the parser


def test_the_labeled_form_gives_each_value_the_labels_of_its_column() -> None:
    lines = labeled_table(SPECIMENS).split("\n")
    assert lines[0] == "<table>" and lines[-1] == "</table>"
    assert "Sex | N. macrotis | N. laticaudatus" in lines  # A header row: each merged cell one time
    assert (
        "ToL: N. macrotis / CML1404 = 128 | N. macrotis / CML1802 = 137.8 | N. laticaudatus / CML1913 = 107"
        in lines
    )
    assert "Males" in lines  # A row of labels stays (each merged cell one time)
    # The label row "Males" is between the header and the values of FA; a text cell keeps its labels too
    fa = next(line for line in lines if line.startswith("FA^a: "))
    assert "N. macrotis / CML1404 / Males = 46.1" in fa
    assert "N. macrotis / CML1802 / Males = 45.2 ± 0.3 (44 to 46)" in fa  # A value with "to"
    assert "N. laticaudatus / CML1913 / Males = Doline 2" in fa


def test_a_table_without_values_and_a_very_long_labeled_table() -> None:
    text_only = (
        "<table><tr><td>Site</td><td>Habitat</td></tr><tr><td>Doline 1</td><td>forest</td></tr></table>"
    )
    assert labeled_table(text_only) == "<table>\nSite | Habitat\nDoline 1 | forest\n</table>"
    header = "".join(f"<td>{'specimen catalogue number ' * 3}{i}</td>" for i in range(60))
    wide = (
        f"<table><tr><td></td>{header}</tr>"
        + "".join(
            f"<tr><td>T{r}</td>" + "".join(f"<td>{r}.{i}</td>" for i in range(60)) + "</tr>" for r in range(8)
        )
        + "</table>"
    )
    assert len(labeled_table(wide)) <= max(LABELED_MAX_CHARS, len(expanded_table(wide)))
    assert labeled_table(wide) == expanded_table(wide)  # Too long: the expanded form


def test_table_form_text_changes_only_the_html_tables() -> None:
    text = "Some text 12.5 mm.\n\n" + SPECIMENS + "\n\n| a | b |\n| --- | --- |\n| 1.2 | 3.4 |"
    assert table_form_text(text, "html") == text
    labeled = table_form_text(text, "labeled")
    assert labeled.startswith("Some text 12.5 mm.\n\n<table>\nSex |")
    assert labeled.endswith("| a | b |\n| --- | --- |\n| 1.2 | 3.4 |")  # A pipe table stays
    cut = (
        "Text\n\n<table><tr><td>A</td><td colspan='2'>X</td></tr><tr><td>FA</td><td>1.5</td><td>2.5</td></tr>"
    )
    assert table_form_text(cut, "expanded").endswith(
        "<td>X</td><td>X</td></tr><tr><td>FA</td><td>1.5</td><td>2.5</td></tr></table>"
    )
    with pytest.raises(ValueError):
        table_form_text(text, "pipes")


def test_build_and_inference_make_the_same_table_form(tmp_path: Path) -> None:
    from conftest import CITATION_A, ets_row, write_ets

    from bioparser_ft.build_dataset import build
    from bioparser_ft.infer import prompt_settings as model_settings
    from bioparser_ft.schema import article_blocks, block_messages
    from bioparser_ft.train import prompt_settings as dataset_settings

    table = (
        "<table><tr><td></td><td colspan='2'>Myotis ater</td></tr><tr><td>FA</td><td>37.42</td><td>38.10</td></tr>"
        "</table>"
    )
    article = "\n\n".join(["# Bats of Somewhere", "Doe, J. and Roe, R. Journal of Mammalogy 101.", table])
    ets_dir, parsed = tmp_path / "ets", tmp_path / "parsed"
    ets_dir.mkdir()
    parsed.mkdir()
    (parsed / "Doe and Roe, 2020.md").write_text(article, encoding="utf-8")
    row = ets_row(references=CITATION_A, verbatimScientificName="Myotis ater", verbatimTraitName="FA",
                  verbatimTraitValue="37.42")  # fmt: skip
    write_ets(ets_dir / "ETS_Doe and Roe, 2020.tsv", [row])
    out = tmp_path / "out"
    report = build(ets_dir, parsed, out, val_fraction=0, test_fraction=0, table_form="labeled")
    examples = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert report["table_form"] == "labeled" and all(e["table_form"] == "labeled" for e in examples)
    user = examples[0]["messages"][1]["content"]
    assert "FA: Myotis ater = 37.42 | Myotis ater = 38.10" in user and "colspan" not in user
    # Inference makes the same messages from the setting of the training
    settings = dataset_settings(examples)
    assert settings["table_form"] == "labeled"
    messages = [block_messages(**b) for b in article_blocks(article, table_form=settings["table_form"])]
    assert examples[0]["messages"][:2] == messages[0]
    # The setting in bioparser_ft.json, and the default for the older adapters
    (tmp_path / "bioparser_ft.json").write_text(json.dumps({"table_form": "labeled"}), encoding="utf-8")
    assert model_settings(tmp_path)["table_form"] == "labeled"
    (tmp_path / "bioparser_ft.json").write_text(json.dumps({"prompt": "full"}), encoding="utf-8")
    assert "table_form" not in model_settings(tmp_path)  # The cache keys of older adapters do not change
    assert "table_form" not in dataset_settings([{}])  # The rows of older datasets: no key
