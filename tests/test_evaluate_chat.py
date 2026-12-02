from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from bioparser_ft.chat import (
    NO_THINK_PREFIX,
    check_prompt,
    prepare_training_texts,
    render_prompt,
    render_training_text,
)
from bioparser_ft.evaluate import (
    METRICS,
    SCALAR_METRICS,
    SCORES,
    aggregate,
    evaluate_files,
    format_summary,
    scalar_metrics,
    score_document,
)
from bioparser_ft.rowformat import to_model_text
from bioparser_ft.schema import MODEL_COLUMNS, build_messages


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


def test_recall_is_half_when_one_of_two_gold_items_is_found() -> None:
    s = aggregate([score_document(GOLD[:1], GOLD)])
    for level in METRICS:
        assert s[level]["precision"] == 1.0, level
        assert s[level]["recall"] == 0.5, level
        assert s[level]["f1"] == pytest.approx(2 / 3), level
        assert s[level]["accuracy"] == 0.5, level
    flat = scalar_metrics(s)
    assert flat["row_recall"] == flat["cell_recall"] == flat["value_recall"] == 0.5
    assert "cell P 1.000 R 0.500 F1 0.667 acc 0.500" in format_summary(s)


def test_scores_survive_extreme_numbers() -> None:
    pred = [dict(GOLD[0], verbatimTraitValue="1e1000000"), dict(GOLD[1], verbatimTraitValue="9" * 5000)]
    assert aggregate([score_document(pred, GOLD)])["value"]["f1"] == 0.0  # No crash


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


def test_scalar_metrics() -> None:
    flat = scalar_metrics(aggregate([score_document(GOLD, GOLD)]))
    assert flat["cell_f1"] == flat["value_accuracy"] == flat["exact_match"] == 1.0
    assert flat["row_recall"] == flat["cell_recall"] == flat["value_recall"] == 1.0
    assert set(flat) == set(SCALAR_METRICS)
    assert len(flat) == len(METRICS) * len(SCORES) + 2 and all(isinstance(v, float) for v in flat.values())
    assert "exact_match" not in scalar_metrics(aggregate([]))


def test_evaluate_files(tmp_path: Path) -> None:
    tsv = to_model_text(GOLD)
    ds = tmp_path / "test.jsonl"
    ds.write_text(json.dumps({"id": "p1", "messages": build_messages("x", tsv)}) + "\n", encoding="utf-8")
    preds = tmp_path / "preds.jsonl"
    preds.write_text(json.dumps({"id": "p1", "output": tsv, "complete": True}) + "\n", encoding="utf-8")
    report = evaluate_files(ds, preds)
    assert report["summary"]["row"]["f1"] == 1.0 and not report["summary"]["missing_predictions"]


def _gold_tsv() -> str:
    return to_model_text(GOLD)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_evaluate_files_counts_a_missing_prediction_as_an_empty_table(tmp_path: Path) -> None:
    tsv = _gold_tsv()
    ds = _write_jsonl(
        tmp_path / "test.jsonl",
        [{"id": i, "messages": build_messages("x", tsv)} for i in ("p1", "p2")],
    )
    preds = _write_jsonl(tmp_path / "preds.jsonl", [{"id": "p1", "output": tsv, "complete": True}])
    summary = evaluate_files(ds, preds)["summary"]
    assert summary["missing_predictions"] == ["p2"]
    assert summary["documents"] == 2
    assert summary["row"]["recall"] == 0.5 and summary["row"]["precision"] == 1.0


def test_evaluate_files_refuses_predictions_of_another_split(tmp_path: Path) -> None:
    ds = _write_jsonl(tmp_path / "test.jsonl", [{"id": "p1", "messages": build_messages("x", _gold_tsv())}])
    preds = _write_jsonl(tmp_path / "preds.jsonl", [{"id": "other", "output": "", "complete": True}])
    with pytest.raises(ValueError, match="no prediction id"):
        evaluate_files(ds, preds)  # Before the fix: the score 1.0 for 0 documents


def test_evaluate_files_uses_the_last_line_of_a_duplicate_id(tmp_path: Path) -> None:
    tsv = _gold_tsv()
    ds = _write_jsonl(tmp_path / "test.jsonl", [{"id": "p1", "messages": build_messages("x", tsv)}])
    preds = _write_jsonl(
        tmp_path / "preds.jsonl",
        [{"id": "p1", "output": "", "complete": False}, {"id": "p1", "output": tsv, "complete": True}],
    )
    summary = evaluate_files(ds, preds)["summary"]
    assert summary["duplicate_predictions"] == ["p1"]
    assert summary["documents"] == 1 and summary["row"]["f1"] == 1.0


@pytest.mark.parametrize("honours_flag", [True, False])
def test_render_prompt_is_non_thinking(honours_flag: bool) -> None:
    proc = StubProcessor(StubTokenizer(honours_flag))
    msgs = build_messages("# Paper\nMus spretus 66.2 mm", "ANSWER_SENTINEL")
    prompt = render_prompt(proc, msgs)
    assert prompt.endswith("<|im_start|>assistant\n" + NO_THINK_PREFIX)
    assert "ANSWER_SENTINEL" not in prompt  # assistant turn excluded
    assert not check_prompt(proc, msgs[:2])
    text = render_training_text(proc, msgs)
    assert text == prompt + "ANSWER_SENTINEL<|im_end|>"  # ends exactly with EOS


def test_prepare_training_texts_drops_not_truncates() -> None:
    proc = StubProcessor(StubTokenizer())
    rows = [
        {"id": "short", "messages": build_messages("a", "T")},
        {"id": "long", "messages": build_messages("word " * 5000, "T")},
    ]
    kept, dropped = prepare_training_texts(proc, rows, max_seq_length=2000)
    assert [r["id"] for r in kept] == ["short"] and dropped[0][0] == "long"


def test_render_with_real_transformers_template() -> None:
    """Runs where transformers is installed (the training env): real apply_chat_template."""
    pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    raw = Tokenizer(models.WordLevel({"<unk>": 0, "<|im_end|>": 1}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, eos_token="<|im_end|>", unk_token="<unk>"
    )
    tok.chat_template = (  # Qwen-style: empty think block only when enable_thinking is False
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n"
        "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n"
        "{% endif %}{% endif %}"
    )
    prompt = render_prompt(tok, build_messages("Mus spretus", None))
    assert prompt.endswith("<|im_start|>assistant\n" + NO_THINK_PREFIX)
    assert prompt.count(NO_THINK_PREFIX) == 1
