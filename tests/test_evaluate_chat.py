from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from bioparser_ft.chat import (
    NO_THINK_PREFIX,
    prepare_training_texts,
    render_prompt,
)
from bioparser_ft.evaluate import aggregate, score_document
from bioparser_ft.schema import MODEL_COLUMNS


def _rec(**kw: str) -> dict[str, str]:
    return {c: kw.get(c, "") for c in MODEL_COLUMNS}


GOLD = [
    _rec(
        references="C.",
        verbatimScientificName="Mus spretus",
        verbatimTraitName="T",
        verbatimTraitValue="66.2",
    ),
    _rec(
        references="C.",
        verbatimScientificName="Mus spretus",
        verbatimTraitName="HB",
        verbatimTraitValue="81.70",
    ),
]


def test_scores() -> None:
    perfect = aggregate([score_document(list(reversed(GOLD)), GOLD)])  # order does not matter
    assert perfect["row"]["f1"] == perfect["cell"]["f1"] == perfect["value"]["f1"] == 1.0
    assert perfect["references_exact"] == 1.0
    wrong = [dict(GOLD[0]), dict(GOLD[1], verbatimTraitValue="81.8")]
    s = aggregate([score_document(wrong, GOLD)])
    assert s["value"]["f1"] == 0.5 and s["row"]["f1"] == 0.5
    assert aggregate([score_document([], GOLD)])["cell"]["recall"] == 0.0
    numeric = aggregate([score_document([dict(GOLD[0]), dict(GOLD[1], verbatimTraitValue="81.7")], GOLD)])
    assert numeric["value"]["f1"] == 1.0  # "81.70" == "81.7"


def test_accuracy_and_exact_match() -> None:
    perfect = aggregate([score_document(list(reversed(GOLD)), GOLD)])
    assert perfect["row"]["accuracy"] == perfect["cell"]["accuracy"] == 1.0
    assert perfect["exact_match"] == 1.0  # The sequence of the rows does not matter

    wrong = [dict(GOLD[0]), dict(GOLD[1], verbatimTraitValue="81.8")]
    s = aggregate([score_document(wrong, GOLD), score_document(GOLD, GOLD)])
    # Row level: TP = 1 + 2, FP = 1, FN = 1 -> accuracy = 3 / (3 + 1 + 1)
    assert s["row"]["accuracy"] == pytest.approx(3 / 5)
    assert s["exact_match"] == 0.5  # 1 of 2 documents

    extra = aggregate([score_document([*GOLD, dict(GOLD[0], verbatimTraitName="X")], GOLD)])
    assert extra["row"]["recall"] == 1.0 and extra["exact_match"] == 0.0  # One row too many
    assert aggregate([score_document([], [])])["row"]["accuracy"] == 1.0  # Nothing to find, nothing found


def test_scores_survive_extreme_numbers() -> None:
    pred = [dict(GOLD[0], verbatimTraitValue="1e1000000"), dict(GOLD[1], verbatimTraitValue="9" * 5000)]
    assert aggregate([score_document(pred, GOLD)])["value"]["f1"] == 0.0  # No crash


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


class StubTokenizer:
    """Minimal ChatML tokenizer; `honours_flag=False` mimics a template that ignores
    enable_thinking=False and opens a thinking block."""

    eos_token = "<|im_end|>"

    def __init__(self, honours_flag: bool = True):
        self.chat_template = "stub"
        self.honours_flag = honours_flag

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
            if enable_thinking or not self.honours_flag:
                text += "<think>\n"
            else:
                text += NO_THINK_PREFIX
        return text

    def __call__(self, texts: Sequence[str], add_special_tokens: bool = False) -> dict[str, list[list[str]]]:
        return {"input_ids": [t.split() for t in texts]}


class StubProcessor:  # what FastLanguageModel returns for Qwen3.5
    def __init__(self, tok: StubTokenizer):
        self.tokenizer = tok
        self.chat_template = None


def test_prepare_training_texts_with_an_empty_split() -> None:
    """A real tokenizer raises IndexError for an empty batch, for example an empty val split."""

    class NoEmptyBatch(StubTokenizer):
        def __call__(
            self, texts: Sequence[str], add_special_tokens: bool = False
        ) -> dict[str, list[list[str]]]:
            if not texts:
                raise IndexError("list index out of range")
            return super().__call__(texts, add_special_tokens)

    assert prepare_training_texts(StubProcessor(NoEmptyBatch()), [], max_seq_length=2000) == ([], [])


def test_render_prompt_keeps_the_earlier_answers() -> None:
    proc = StubProcessor(StubTokenizer())
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "example table"},
        {"role": "assistant", "content": "example mapping"},
        {"role": "user", "content": "table"},
        {"role": "assistant", "content": "target mapping"},
    ]
    text = render_prompt(proc, messages)
    assert "example mapping" in text  # The answer of the example stays
    assert "target mapping" not in text  # The target of a training example does not
    assert text == render_prompt(proc, messages[:-1])
