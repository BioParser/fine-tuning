"""Blocks of long articles (blocks.py), their labels, their prompts and the join of their outputs."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from conftest import CITATION_A, ets_row, write_ets

from bioparser_ft.blocks import (
    TABLE_WEIGHT,
    article_head,
    assign_rows,
    has_table,
    in_block,
    prune_cells,
    split_blocks,
)
from bioparser_ft.build_dataset import build
from bioparser_ft.evaluate import gold_tsv
from bioparser_ft.infer import with_traits
from bioparser_ft.markdown import clean_markdown, remove_reference_runs
from bioparser_ft.postprocess import block_outputs_to_ets_records
from bioparser_ft.rowformat import parse_model_text, to_model_text, traits_text
from bioparser_ft.schema import (
    CURATOR_COLUMNS,
    MODEL_COLUMNS,
    NO_RECORDS,
    OUTPUT_KEYS,
    SYSTEM_PROMPTS,
    article_blocks,
    block_messages,
    system_prompt,
    user_message,
)
from bioparser_ft.train import prompt_settings

PARAGRAPH = (
    "The bats were caught with mist nets in the dry season of the year. " * 15
).strip()  # 1,004 chars


def _article(n_paragraphs: int, *, title: str = "# Bats of Somewhere") -> str:
    return "\n\n".join([title, "Doe, J. and Roe, R.", *[PARAGRAPH] * n_paragraphs])


def test_a_short_article_is_one_block() -> None:
    text = _article(3)
    assert split_blocks(text, 10_000) == [text]
    assert split_blocks("", 10_000) == []


def test_blocks_are_not_longer_than_the_limit_and_keep_the_text() -> None:
    text = _article(40)
    blocks = split_blocks(text, 5_000)
    assert len(blocks) > 1
    assert all(len(b) <= 5_000 for b in blocks)
    assert "\n\n".join(blocks) == text  # No table is split: the text is the same


def test_a_block_ends_before_a_heading() -> None:
    text = "\n\n".join(["# A", *[PARAGRAPH] * 4, "# Results", *[PARAGRAPH] * 2])
    blocks = split_blocks(text, 5_000)  # The heading comes after 4,031 characters (more than 60%)
    assert len(blocks) == 2 and blocks[1].startswith("# Results")


def test_a_caption_stays_with_its_table() -> None:
    table = "<table><tr><td>Taxon</td><td>FA</td></tr><tr><td>Myotis ater</td><td>37.4</td></tr></table>"
    text = "\n\n".join(["# A", *[PARAGRAPH] * 4, "Table 1. Forearm length (mm).", table])
    blocks = split_blocks(text, 4_100)  # The caption fits after the text, but its table does not
    assert len(blocks) == 2 and blocks[1] == f"Table 1. Forearm length (mm).\n\n{table}"


def test_a_long_table_is_split_between_rows_and_repeats_the_header() -> None:
    header = "<tr><td>Taxon</td><td>FA (mm)</td></tr>"
    rows = "".join(f"<tr><td>Myotis sp{i}</td><td>{30 + i}.5</td></tr>" for i in range(400))
    table = f"<table>{header}{rows}</table>"
    blocks = split_blocks(f"# Appendix\n\n{table}", 4_000)
    assert len(blocks) > 2
    for block in blocks[1:]:
        assert block.startswith("<table><tr><td>Taxon</td>") and block.endswith("</table>")
        assert TABLE_WEIGHT * len(block) <= 4_000  # A table counts TABLE_WEIGHT times
    assert sum(b.count("Myotis sp") for b in blocks) == 400  # Each row is in one block
    # Multi-row header (colspan/sub-header): both header rows repeat in every split chunk
    multi_head = (
        "<tr><td rowspan='2'>Taxon</td><td colspan='2'>Forearm (mm)</td></tr>"
        "<tr><td>Mean</td><td>SD</td></tr>"
    )
    multi_rows = "".join(f"<tr><td>Myotis sp{i}</td><td>{30 + i}.5</td><td>1.2</td></tr>" for i in range(300))
    multi_blocks = split_blocks(f"<table>{multi_head}{multi_rows}</table>", 4_000)
    assert len(multi_blocks) > 2
    assert all(b.startswith(f"<table>{multi_head}") for b in multi_blocks)


def test_a_long_markdown_table_repeats_the_header() -> None:
    lines = ["| Taxon | FA |", "|---|---|", *(f"| Myotis sp{i} | {30 + i}.5 |" for i in range(300))]
    blocks = split_blocks("\n".join(lines), 2_000)
    assert len(blocks) > 2
    assert all(b.startswith("| Taxon | FA |\n|---|---|\n") for b in blocks)


def test_a_long_line_without_breaks_is_split() -> None:
    blocks = split_blocks("x" * 25_000, 10_000)
    assert [len(b) for b in blocks] == [10_000, 10_000, 5_000]


def test_split_blocks_is_fast_for_hostile_input() -> None:
    start = time.perf_counter()
    split_blocks("<table>" + "<tr>" * 50_000, 2_000)
    split_blocks("\n\n" * 100_000 + "a. " * 100_000, 2_000)
    assert time.perf_counter() - start < 5


def test_article_head_is_the_title_block() -> None:
    text = "Original Article\n\n# Bats of Somewhere\n\nDoe, J.\n\n## Abstract\n\nWe measured bats."
    assert article_head(text) == "Original Article\n\n# Bats of Somewhere\n\nDoe, J."
    assert len(article_head("y" * 5_000, 1_500)) == 1_500


def test_has_table() -> None:
    assert has_table("text <TABLE><tr></tr></TABLE>")
    assert has_table("| a | b |\n|---|---|")
    assert not has_table("a | b")


def test_assign_rows_follows_the_values() -> None:
    blocks = ["Myotis ater forearm 37.42 mm, n = 12", "Mus spretus 66.2 mm and 70.1 mm", "Discussion only"]
    records = [
        {"verbatimScientificName": "Myotis ater", "verbatimTraitValue": "37.42", "individualCount": "12"},
        {"verbatimScientificName": "Mus spretus", "verbatimTraitValue": "66.2"},
        {"verbatimScientificName": "Mus spretus", "verbatimTraitValue": "", "verbatimLocality": "text only"},
        {"verbatimScientificName": "Mus spretus", "measurementValue_max": "70.1"},
        {"verbatimScientificName": "Lost", "verbatimTraitValue": "99.9"},  # In no block: as the row before
    ]
    assert assign_rows(blocks, records) == [0, 1, 1, 1, 1]
    assert assign_rows(["one"], records) == [0] * 5
    with pytest.raises(ValueError):
        assign_rows([], records)


def test_assign_rows_prefers_the_block_with_the_name_and_then_the_row_before() -> None:
    blocks = ["Myotis ater 37.42", "Mus spretus 37.42", "Mus spretus 37.42"]
    records = [
        {"verbatimScientificName": "Mus spretus", "verbatimTraitValue": "37.42"},  # Name in 1 and 2
        {"verbatimScientificName": "Myotis ater", "verbatimTraitValue": "37.42"},  # Name in 0
    ]
    assert assign_rows(blocks, records) == [1, 0]
    first_rows_without_values = [{"verbatimTraitValue": ""}, {"verbatimTraitValue": "37.42"}]
    assert assign_rows(blocks[1:], first_rows_without_values) == [0, 0]


def test_user_message_of_the_parts() -> None:
    assert user_message("text") == "<article>\ntext\n</article>"
    assert user_message("text", part=1, parts=3, head="# T") == '<article part="1/3">\ntext\n</article>'
    assert (
        user_message("text", part=2, parts=3, head="# T")
        == '<article part="2/3">\n# T\n\n[...]\n\ntext\n</article>'
    )
    with pytest.raises(ValueError):
        user_message("text", part=4, parts=3)


def test_system_prompts() -> None:
    assert set(SYSTEM_PROMPTS) == {"full", "compact", "guided"}
    for prompt in SYSTEM_PROMPTS.values():
        assert " ".join(OUTPUT_KEYS.values()) in prompt and "part" in prompt and NO_RECORDS in prompt
    assert len(SYSTEM_PROMPTS["compact"]) < len(SYSTEM_PROMPTS["full"]) < len(SYSTEM_PROMPTS["guided"])
    assert "locality (verbatimLocality): sampling locality" in SYSTEM_PROMPTS["full"]
    assert "sampling locality" not in SYSTEM_PROMPTS["compact"]
    assert (
        "<traits>" in system_prompt("compact", two_step=True) and "<traits>" not in SYSTEM_PROMPTS["compact"]
    )
    assert block_messages("x", prompt="compact")[0]["content"] == SYSTEM_PROMPTS["compact"]
    with pytest.raises(ValueError, match="unknown system prompt"):
        system_prompt("nope")


def test_article_blocks_split_the_cleaned_text() -> None:
    raw = _article(12) + "\n\n# References\n\nSmith, J. 2020. Gone."
    messages = [block_messages(**b, prompt="compact") for b in article_blocks(raw, block_chars=5_000)]
    assert len(messages) == 3
    assert all(m[0]["content"] == SYSTEM_PROMPTS["compact"] and len(m) == 2 for m in messages)
    assert messages[1][1]["content"].startswith(
        '<article part="2/3">\n# Bats of Somewhere\n\nDoe, J. and Roe, R.'
    )
    assert "Smith, J. 2020" not in json.dumps(messages)  # clean_markdown ran
    short = [block_messages(**b) for b in article_blocks("# T\n\nMus 66.2")]
    assert short == [block_messages("# T\n\nMus 66.2")]  # One block: the same messages as before


def test_block_outputs_are_parsed_separately() -> None:
    first = "ref=Doe 2020\ttaxon=Myotis ater\tvalue=37.4"
    second = 'taxon="\tvalue=66.2'  # A DITTO in the first line of a block has no line above
    result = block_outputs_to_ets_records([first, second], [True, True])
    assert [r["verbatimScientificName"] for r in result.records] == ["Myotis ater", ""]  # No DITTO across
    assert {r["references"] for r in result.records} == {"Doe 2020"}
    assert any(w.startswith("part 2: ") for w in result.warnings)
    assert block_outputs_to_ets_records([first, second], [True, False]).complete is False
    with pytest.raises(ValueError):
        block_outputs_to_ets_records([first], [True, True])


def test_prompt_settings_of_the_dataset() -> None:
    rows = [{"prompt": "full", "block_chars": 9000, "two_step": True}] * 2
    rows = [dict(r, output_format="json", glossary=True) for r in rows]
    assert prompt_settings(rows) == {
        "prompt": "full",
        "block_chars": 9000,
        "two_step": True,
        "output_format": "json",
        "glossary": True,
    }
    default = {
        "prompt": "full",
        "block_chars": 36_000,
        "two_step": False,
        "output_format": "keyed",
        "glossary": False,
    }
    assert prompt_settings([{}]) == default  # A row without the keys: the defaults
    with pytest.raises(ValueError, match="different settings"):
        prompt_settings([{"prompt": "compact"}, {"prompt": "full"}])


def test_reference_lists_without_a_heading_are_removed() -> None:
    refs = [
        f"{i}. Fryxell, J. M., Greever, J. & Sinclair, A. R. E. Why? Am. Nat. 131, 781 (19{50 + i})."
        for i in range(6)
    ]
    text = "\n\n".join(
        ["# Results", "Forearm 37.4 mm.", *refs, "Table S2. Masses", "<table><tr><td>5.8</td></tr></table>"]
    )
    assert (
        clean_markdown(text)
        == "# Results\n\nForearm 37.4 mm.\n\nTable S2. Masses\n\n<table><tr><td>5.8</td></tr></table>"
    )
    assert remove_reference_runs("\n\n".join(refs[:4])) == "\n\n".join(refs[:4])  # 4 entries: not a list
    bracket = [f"[{i}] Barr, W. A. Functional morphology. J. Mamm. Evol. 21 (2014), 1-10." for i in range(5)]
    assert remove_reference_runs("\n\n".join(["Keep", *bracket])) == "Keep"
    species = ["Myotis ater (Peters, 1866): FA 37.4 mm, n = 12, Cave X, 2019."] * 6
    assert remove_reference_runs("\n\n".join(species)) == "\n\n".join(species)  # Text about taxa stays


def test_reference_heading_with_a_note() -> None:
    text = "# Results\n\nKept 37.4\n\n## References (Supplementary Table S1)\n\nAnderson, S. (1997). Gone."
    assert clean_markdown(text) == "# Results\n\nKept 37.4"


def _long_markdown() -> str:
    intro = ["# Bats of Somewhere", "Doe, J. and Roe, R. Journal of Mammalogy 101.", "## Introduction"]
    intro += [PARAGRAPH] * 6
    results = ["## Results", "Myotis ater had a forearm of 37.42 mm (n = 12).", *[PARAGRAPH] * 2]
    appendix = ["## Appendix", "<table><tr><td>Mus spretus</td><td>88.8</td></tr></table>", *[PARAGRAPH] * 2]
    return "\n\n".join(intro + results + appendix)


def test_build_writes_one_example_for_each_block(tmp_path: Path) -> None:
    ets_dir, parsed = tmp_path / "ets", tmp_path / "parsed"
    ets_dir.mkdir()
    parsed.mkdir()
    (parsed / "Doe and Roe, 2020.md").write_text(_long_markdown(), encoding="utf-8")
    rows = [
        ets_row(references=CITATION_A, verbatimScientificName="Myotis ater", verbatimTraitName="FA",
                verbatimTraitValue="37.42", individualCount="12"),
    ]  # fmt: skip
    write_ets(ets_dir / "ETS_Doe and Roe, 2020.tsv", rows)
    out = tmp_path / "out"
    report = build(ets_dir, parsed, out, val_fraction=0, test_fraction=0, block_chars=5_000, prompt="compact")
    examples = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    info = report["examples"][0]
    assert (
        info["n_blocks"] == 3 and info["blocks_without_rows"] == 1 and info["table_blocks_without_rows"] == 1
    )
    # The appendix block has a table but no label rows: possibly not labelled, so it is not used
    assert [(e["id"], e["part"], e["parts"], e["n_rows"]) for e in examples] == [
        ("doe and roe, 2020#1", 1, 3, 0),
        ("doe and roe, 2020#2", 2, 3, 1),
    ]
    assert report["counts"]["train"] == 2 and report["counts"]["train_articles"] == 1
    assert all(e["prompt"] == "compact" and e["block_chars"] == 5_000 for e in examples)
    first, second = (e["messages"] for e in examples)
    assert first[2]["content"] == NO_RECORDS  # No measurement in the introduction
    assert second[1]["content"].startswith('<article part="2/3">\n# Bats of Somewhere')
    (record,) = parse_model_text(second[2]["content"]).records
    assert record["verbatimTraitValue"] == "37.42" and record["references"] == CITATION_A
    # The examples are the messages that inference makes for the same article
    assert [e["messages"][:2] for e in examples] == [
        block_messages(**b, prompt="compact") for b in article_blocks(_long_markdown(), block_chars=5_000)
    ][:2]
    with pytest.raises(ValueError, match="unknown prompt"):
        build(ets_dir, parsed, out, prompt="nope")


def test_in_block_needs_a_value_and_the_taxon() -> None:
    row = {"verbatimScientificName": "Alces alces", "verbatimTraitValue": "0.02"}
    assert in_block(row, "| Alces alces | 0.02 |")
    assert not in_block(row, "| node 12 | 0.02 |")  # A small decimal of another table: not this row
    assert in_block(row, "| 0.02 |", head="# The moose Alces alces")  # The name in the title counts
    assert not in_block(row, "Alces alces 0.5")  # The name without the value
    assert in_block({"verbatimTraitValue": "0.02"}, "0.02")  # No name: the value decides
    assert in_block({"verbatimScientificName": "Alces alces", "sex": "Male"}, "Alces alces")


def test_assign_rows_prefers_a_block_with_the_name_over_more_values() -> None:
    blocks = ["node 0.02 0.6", "Alces alces 0.02"]
    row = {"verbatimScientificName": "Alces alces", "verbatimTraitValue": "0.02", "dispersion": "0.6"}
    assert assign_rows(blocks, [row]) == [1]


def test_build_removes_rows_whose_taxon_is_not_in_their_block(tmp_path: Path) -> None:
    ets_dir, parsed = tmp_path / "ets", tmp_path / "parsed"
    ets_dir.mkdir()
    parsed.mkdir()
    (parsed / "Doe and Roe, 2020.md").write_text(_long_markdown(), encoding="utf-8")
    rows = [
        ets_row(references=CITATION_A, verbatimScientificName="Myotis ater", verbatimTraitValue="37.42"),
        ets_row(references=CITATION_A, verbatimScientificName="Alces alces", verbatimTraitValue="37.42"),
    ]
    write_ets(ets_dir / "ETS_Doe and Roe, 2020.tsv", rows)
    report = build(ets_dir, parsed, tmp_path / "out", val_fraction=0, test_fraction=0, block_chars=5_000)
    assert report["counts"]["rows_not_in_block"] == 1 and report["examples"][0]["n_rows"] == 1
    kept = build(ets_dir, parsed, tmp_path / "out2", val_fraction=0, test_fraction=0, block_chars=5_000,
                 keep_unsupported_rows=True)  # fmt: skip
    assert kept["examples"][0]["n_rows"] == 2


def test_the_records_format_has_no_positions() -> None:
    records = [
        {"references": "Doe 2020", "verbatimScientificName": "Myotis ater", "verbatimTraitName": "FA",
         "verbatimTraitValue": "37.4", "verbatimLocality": "Cave X"},
        {"references": "Doe 2020", "verbatimScientificName": "Myotis ater", "verbatimTraitName": "Mass",
         "verbatimTraitValue": "5.8", "verbatimLocality": "Cave X"},
    ]  # fmt: skip
    text = to_model_text(records)
    assert text == (
        "ref=Doe 2020\ttaxon=Myotis ater\ttrait=FA\tvalue=37.4\tlocality=Cave X\n"
        'taxon="\ttrait=Mass\tvalue=5.8\tlocality="'
    )
    parsed = parse_model_text(text).records
    assert [{k: v for k, v in r.items() if v} for r in parsed] == records
    assert to_model_text([]) == NO_RECORDS and parse_model_text(NO_RECORDS).records == []
    # A missing field or a field in another order does not move the other values
    odd = parse_model_text("value=1.5\ttaxon=Mus spretus\tbogus\tcolour=red")
    (rec,) = odd.records
    assert rec["verbatimTraitValue"] == "1.5" and rec["verbatimScientificName"] == "Mus spretus"
    assert len(odd.warnings) == 2 and odd.malformed_rows == 2
    cut = parse_model_text("taxon=A\tvalue=1.5\ntaxon=B\tval", complete=False)
    assert [r["verbatimScientificName"] for r in cut.records] == ["A"]


def test_traits_text_lists_each_taxon_with_its_traits() -> None:
    records = [
        {"verbatimScientificName": "Myotis ater", "verbatimTraitName": "FA"},
        {"verbatimScientificName": "Mus spretus", "verbatimTraitName": "HB; T"},
        {"verbatimScientificName": "Myotis ater", "verbatimTraitName": "Mass"},
        {"verbatimScientificName": "Myotis ater", "verbatimTraitName": "FA"},
    ]
    assert traits_text(records) == "taxon=Myotis ater\ttraits=FA; Mass\ntaxon=Mus spretus\ttraits=HB, T"
    assert traits_text([]) == NO_RECORDS


def test_build_two_steps(tmp_path: Path) -> None:
    ets_dir, parsed = tmp_path / "ets", tmp_path / "parsed"
    ets_dir.mkdir()
    parsed.mkdir()
    (parsed / "Doe and Roe, 2020.md").write_text(_long_markdown(), encoding="utf-8")
    row = ets_row(references=CITATION_A, verbatimScientificName="Myotis ater", verbatimTraitName="FA",
                  verbatimTraitValue="37.42")  # fmt: skip
    write_ets(ets_dir / "ETS_Doe and Roe, 2020.tsv", [row])
    out = tmp_path / "out"
    build(ets_dir, parsed, out, val_fraction=0, test_fraction=0, block_chars=5_000, two_step=True)
    examples = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(e["id"], e["task"]) for e in examples] == [
        ("doe and roe, 2020#1:traits", "traits"),
        ("doe and roe, 2020#1", "records"),
        ("doe and roe, 2020#2:traits", "traits"),
        ("doe and roe, 2020#2", "records"),
    ]
    step1, step2 = examples[2]["messages"], examples[3]["messages"]
    assert step1[2]["content"] == "taxon=Myotis ater\ttraits=FA"
    assert step2[1]["content"].endswith("</article>\n<traits>\ntaxon=Myotis ater\ttraits=FA\n</traits>")
    assert "<traits>" in step2[0]["content"] and step1[0]["content"] != step2[0]["content"]
    assert gold_tsv(examples[2]) is None and gold_tsv(examples[3]) == step2[2]["content"]
    assert with_traits(step2, "taxon=B\ttraits=X")[1]["content"].endswith(
        "<traits>\ntaxon=B\ttraits=X\n</traits>"
    )


def test_prune_cells_empties_what_the_block_does_not_contain() -> None:
    block = "Myotis ater (males, adults): forearm 37.42 mm, SD 0.83, measured with a ruler at Cave X."
    row = {
        "references": "Doe 2020",  # Kept: the citation of Google Scholar
        "verbatimScientificName": "Myotis ater",
        "verbatimTraitName": "Forearm length (FA)",  # Kept: the key of the row
        "verbatimTraitValue": "37.42",
        "dispersion": "0.84",  # Calculated by the curator: not in the text
        "statisticalMethod": "SD",
        "sex": "Male",
        "lifeStage": "Juvenile",  # Not in the text
        "measurementMethod": "digital calipers",  # The text says "a ruler"
        "measurementRemarks": "http://example.org/x",
        "verbatimLocality": "Cave X",
        "associatedReferences": "Original study",
        "author": "0000-0001-9627-8821",  # Not a model column: not changed
    }
    pruned, removed = prune_cells(row, block)
    # measurementMethod and measurementRemarks are CURATOR_COLUMNS: the model does not write them.
    # The method SD goes with the calculated dispersion: else the target has SD without a value.
    assert sorted(removed) == ["dispersion", "lifeStage", "statisticalMethod"]
    assert pruned["statisticalMethod"] == ""
    assert pruned["verbatimTraitValue"] == "37.42" and pruned["sex"] == "Male"
    assert pruned["verbatimLocality"] == "Cave X" and pruned["associatedReferences"] == "Original study"
    assert pruned["references"] == "Doe 2020" and pruned["author"] == row["author"]
    assert prune_cells({"sex": "Female"}, "1 ♀ caught")[1] == []
    assert prune_cells({"sex": "Mixed"}, "Myotis ater measured 37.4 mm")[1] == ["sex"]
    assert prune_cells({"sex": "Mixed"}, "Myotis ater (both sexes): 37.4 mm")[1] == []
    assert prune_cells({"sex": "Unknown"}, "Myotis ater measured 37.4 mm")[1] == ["sex"]
    assert prune_cells({"associatedReferences": "Smith 1999"}, "text", head="as in Smith (1999)")[1] == []


def test_build_empties_the_cells_that_are_not_in_the_block(tmp_path: Path) -> None:
    ets_dir, parsed = tmp_path / "ets", tmp_path / "parsed"
    ets_dir.mkdir()
    parsed.mkdir()
    (parsed / "Doe and Roe, 2020.md").write_text(_long_markdown(), encoding="utf-8")
    row = ets_row(references=CITATION_A, verbatimScientificName="Myotis ater", verbatimTraitName="FA",
                  verbatimTraitValue="37.42", lifeStage="Juvenile")  # fmt: skip
    write_ets(ets_dir / "ETS_Doe and Roe, 2020.tsv", [row])
    report = build(ets_dir, parsed, tmp_path / "out", val_fraction=0, test_fraction=0, block_chars=5_000)
    assert report["cells_not_in_block"] == {"lifeStage": 1}
    kept = build(ets_dir, parsed, tmp_path / "o2", val_fraction=0, test_fraction=0, block_chars=5_000,
                 keep_all_cells=True)  # fmt: skip
    assert kept["counts"]["cells_not_in_block"] == 0


def test_the_curator_columns_are_not_generated() -> None:
    assert set(CURATOR_COLUMNS) == {"measurementMethod", "measurementRemarks", "measurementAccuracy"}
    assert not set(CURATOR_COLUMNS) & set(MODEL_COLUMNS) and not set(CURATOR_COLUMNS) & set(OUTPUT_KEYS)
    text = to_model_text([{"verbatimScientificName": "Mus", "measurementMethod": "digital calipers"}])
    assert "calipers" not in text
    (rec,) = block_outputs_to_ets_records(["taxon=Mus\tvalue=1.5"], [True]).records
    assert rec["measurementMethod"] == "" and rec["author"] == "BioParser"  # The ETS output has 20 columns


def test_the_json_format() -> None:
    records = [
        {"references": "Doe 2020", "verbatimScientificName": "Myotis ater", "verbatimTraitName": "FA",
         "verbatimTraitValue": "37.40", "verbatimLocality": 'Cave "X"'},
        {"references": "Doe 2020", "verbatimScientificName": "Myotis ater", "verbatimTraitName": "Mass",
         "verbatimTraitValue": "5.8", "verbatimLocality": 'Cave "X"'},
    ]  # fmt: skip
    text = to_model_text(records, "json")
    lines = text.split("\n")
    assert json.loads(lines[0]) == {"ref": "Doe 2020", "taxon": "Myotis ater", "trait": "FA", "value": "37.40",
                                    "locality": 'Cave "X"'}  # fmt: skip
    assert json.loads(lines[1]) == {
        "taxon": "Myotis ater",
        "trait": "Mass",
        "value": "5.8",
        "locality": 'Cave "X"',
    }
    parsed = parse_model_text(text).records
    assert [{k: v for k, v in r.items() if v} for r in parsed] == records  # ref is copied to each record
    assert to_model_text([], "json") == NO_RECORDS
    # A JSON array around the objects, a comma at the end, a broken line and a number value
    odd = parse_model_text('[\n{"taxon": "Mus", "value": 1.5},\n{"taxon": "Mus", "val\n]')
    assert [r["verbatimTraitValue"] for r in odd.records] == ["1.5"] and odd.malformed_rows == 1
    with pytest.raises(ValueError, match="unknown output format"):
        to_model_text(records, "xml")
    assert "JSON object" in system_prompt("compact", output_format="json")
    assert "JSON" not in system_prompt("compact", output_format="keyed")
