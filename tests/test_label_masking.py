"""The check of the label masking: the trained part of an example is its table mapping only."""

from __future__ import annotations

from typing import Any

from bioparser_ft.chat import check_label_masking


class CharTokenizer:
    """One token for each character: decode joins them again."""

    def decode(self, ids: list[str]) -> str:
        return "".join(ids)


def _masked(target: str, prompt: str = "<|im_start|>user\n<article>x</article>") -> dict[str, list[Any]]:
    return {"labels": [-100] * len(prompt) + list(target)}


def test_label_check_accepts_table_mappings() -> None:
    from bioparser_ft.maptask import SYSTEM_PROMPT as MAPPING_PROMPT

    assert check_label_masking([_masked('{"table":"T5","records":false}')], CharTokenizer()) == []
    mapping = '{"table":"T1","traits_in":"rows","groups":[{"index":1}],"traits":[{"index":1,"trait":"FA"}]}'
    assert check_label_masking([_masked(mapping)], CharTokenizer()) == []
    for leak in (MAPPING_PROMPT, "Table T1\nr0 | Species | FA\n"):
        problems = check_label_masking([_masked(leak + '{"table":"T1","records":false}')], CharTokenizer())
        assert problems == ["example 0: the prompt tokens are trained"]
    assert check_label_masking([_masked("taxon=Mus\tvalue=1")], CharTokenizer()) == [
        "example 0: the trained part has no table mapping"
    ]
