"""Tests for the problems that the code review found (parser, blocks, builder, two steps, label check)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from conftest import CITATION_A, ets_row, write_ets

from bioparser_ft import infer
from bioparser_ft.blocks import article_head, prune_cells, split_blocks
from bioparser_ft.build_dataset import build
from bioparser_ft.chat import check_label_masking
from bioparser_ft.infer import Generation, generate_two_steps, is_looping
from bioparser_ft.rowformat import parse_model_text, to_model_text
from bioparser_ft.schema import SYSTEM_PROMPT, TRAITS_PROMPT, block_messages


class CharTokenizer:
    """One token for each character: decode joins them again."""

    def decode(self, ids: list[str]) -> str:
        return "".join(ids)


def _masked(target: str, prompt: str = "<|im_start|>user\n<article>x</article>") -> dict[str, list[Any]]:
    return {"labels": [-100] * len(prompt) + list(target)}


def test_label_check_accepts_json_and_keyed_targets() -> None:
    record = [{"verbatimScientificName": "Myotis ater", "verbatimTraitValue": "37.4"}]
    for output_format in ("keyed", "json"):
        assert check_label_masking([_masked(to_model_text(record, output_format))], CharTokenizer()) == []
    assert check_label_masking([_masked("no records")], CharTokenizer()) == []
    assert "no records are in the trained span" in check_label_masking([_masked("hello")], CharTokenizer())[0]


def test_label_check_finds_both_system_prompts_in_the_trained_span() -> None:
    for prompt in (SYSTEM_PROMPT, TRAITS_PROMPT):
        problems = check_label_masking([_masked(prompt + "taxon=Mus")], CharTokenizer())
        assert problems == ["example 0: prompt tokens are being trained"]


def test_label_check_accepts_table_mappings() -> None:
    from bioparser_ft.maptask import SYSTEM_PROMPT as MAPPING_PROMPT

    assert check_label_masking([_masked('{"table":"T5","records":false}')], CharTokenizer()) == []
    mapping = '{"table":"T1","traits_in":"rows","groups":[{"index":1}],"traits":[{"index":1,"trait":"FA"}]}'
    assert check_label_masking([_masked(mapping)], CharTokenizer()) == []
    for leak in (MAPPING_PROMPT, "Table T1\nr0 | Species | FA\n"):
        problems = check_label_masking([_masked(leak + '{"table":"T1","records":false}')], CharTokenizer())
        assert problems == ["example 0: prompt tokens are being trained"]


def test_lines_without_a_known_key_are_not_records() -> None:
    text = "Here are the records:\ntaxon=Myotis ater\tvalue=37.4\ncolour=red\ntaxon=\n<think>\nvalue=12"
    parsed = parse_model_text(text)
    assert [r["verbatimScientificName"] for r in parsed.records] == ["Myotis ater"]
    assert any("unterminated <think>" in w for w in parsed.warnings)
    assert any("3 lines without a known key" in w for w in parsed.warnings)


def test_a_json_array_on_one_line_gives_one_record_for_each_object() -> None:
    parsed = parse_model_text('[{"taxon": "A", "value": "1"}, {"taxon": "B"}, 7]')
    assert [r["verbatimScientificName"] for r in parsed.records] == ["A", "B"]


def test_a_very_long_table_row_is_split_and_not_cut() -> None:
    long_cell = "Myotis " * 5_000  # 35,000 characters in one cell
    table = f"<table><tr><td>Taxon</td></tr><tr><td>{long_cell}</td></tr></table>"
    blocks = split_blocks(f"# A\n\n{table}", 10_000)
    assert all(len(b) <= 10_000 for b in blocks)
    assert sum(b.count("Myotis") for b in blocks) == 5_000  # No text is lost, and no word is cut


def test_male_needs_its_own_word() -> None:
    row = {"verbatimScientificName": "Mus spretus", "sex": "Male"}
    assert prune_cells(row, "only females here")[1] == ["sex"]
    assert prune_cells(row, "two males and one female")[1] == []
    assert prune_cells({"lifeStage": "Adult"}, "subadults only")[1] == ["lifeStage"]


def test_article_head_keeps_the_title_after_a_heading_before_it() -> None:
    text = "# Original Article\n\n# Bats of Peru\n\nA. Smith, Mastozoologia 39\n\n## Abstract\n\nWe measured."
    assert article_head(text) == "# Original Article\n\n# Bats of Peru\n\nA. Smith, Mastozoologia 39"
    assert article_head("# Bats\n\nA. Smith\n\n**Abstract:** We measured.") == "# Bats\n\nA. Smith"


def test_build_removes_rows_that_lose_all_their_values(tmp_path: Path) -> None:
    ets_dir, parsed = tmp_path / "ets", tmp_path / "parsed"
    ets_dir.mkdir()
    parsed.mkdir()
    (parsed / "Doe and Roe, 2020.md").write_text(
        "# Bats\n\nMyotis ater forearm 37.42 mm and 38.10 mm.", encoding="utf-8"
    )
    rows = [
        ets_row(references=CITATION_A, verbatimScientificName="Myotis ater", verbatimTraitName="FA",
                verbatimTraitValue="37.42"),
        # 38.10 is in the text, so the row is in the block; the curator wrote 38.15 ± 1.2 as the value
        ets_row(references=CITATION_A, verbatimScientificName="Myotis ater", verbatimTraitName="FA",
                verbatimTraitValue="38.15", measurementValue_max="38.10 ± 1.2"),
    ]  # fmt: skip
    write_ets(ets_dir / "ETS_Doe and Roe, 2020.tsv", rows)
    report = build(ets_dir, parsed, tmp_path / "out", val_fraction=0, test_fraction=0, min_coverage=0)
    assert report["counts"]["rows_without_values_after_pruning"] == 1
    assert report["examples"][0]["n_rows"] == 1


def test_two_steps_join_the_completeness_and_the_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[dict[str, str]]] = []
    outputs = iter(
        [Generation("taxon=Mus\ttraits=FA", False, 10, 7, 1.0), Generation("taxon=Mus", True, 20, 3, 2.0)]
    )

    def fake_generate(
        model: Any, processor: Any, messages: list[dict[str, str]], **kwargs: Any
    ) -> Generation:
        seen.append(messages)
        return next(outputs)

    monkeypatch.setattr(infer, "generate_from_messages", fake_generate)
    messages = block_messages("Mus 66.2", "taxon=Mus", traits="gold list")
    gen = generate_two_steps(None, None, messages)
    assert seen[0][0]["content"] == TRAITS_PROMPT and "<traits>" not in seen[0][1]["content"]
    assert seen[1][1]["content"].endswith("<traits>\ntaxon=Mus\ttraits=FA\n</traits>")  # Not the gold list
    assert len(seen[1]) == 2  # No assistant turn
    assert (gen.text, gen.complete, gen.new_tokens, gen.seconds) == ("taxon=Mus", False, 10, 3.0)


def test_a_loop_of_a_few_lines_is_found() -> None:
    table = "\n".join(f'taxon="\ttrait=T{i}\tvalue={i}.5' for i in range(60)) + "\n"
    assert not is_looping(table)  # A new value on each line: not a loop
    cycle = "\n".join(f"taxon=Mus\ttrait=FA\tvalue={i % 3}.5" for i in range(60)) + "\n"
    assert is_looping(cycle)
    assert not is_looping("taxon=Mus\tvalue=1\n" * 30)  # Fewer lines than the window


def test_the_loop_stop_stops_the_generation() -> None:
    torch = pytest.importorskip("torch")

    class Tok:
        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "taxon=Mus\tvalue=1\n" * (len(ids) // 2)

    stop = infer._LoopStop(Tok(), n_prompt=0)
    ids = torch.zeros((1, 100), dtype=torch.long)
    results = [bool(stop(ids, None)[0]) for _ in range(infer._LOOP_CHECK_EVERY)]
    assert results[-1] and not any(results[:-1])  # The check runs every _LOOP_CHECK_EVERY tokens


def test_repeated_records_are_removed() -> None:
    parsed = parse_model_text("taxon=Mus\tvalue=1\ntaxon=Mus\tvalue=2\ntaxon=Mus\tvalue=1")
    assert [r["verbatimTraitValue"] for r in parsed.records] == ["1", "2"]
    assert "1 repeated records removed" in parsed.warnings
