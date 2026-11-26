"""The rewards and the rows of GRPO for the mapping task (grpo.py). No GPU."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from conftest import make_table

from bioparser_ft.grpo import grpo_rows, make_rewards, without_decision

HTML = (
    "<table><tr><td></td><td>M. ater</td><td>M. nigra</td></tr>"
    "<tr><td>FA</td><td>40.1</td><td>41.5</td></tr><tr><td>GLS</td><td>15.2</td><td>15.9</td></tr></table>"
)
TABLE = make_table(HTML)
MAPPING: dict[str, Any] = {
    "table": "T1",
    "traits_in": "rows",
    "fields": {"unit": "mm"},
    "groups": [{"lines": [1, 2], "from": {"taxon": 0}}],
    "traits": [{"index": 1}, {"index": 2}],
}
TARGET = json.dumps(MAPPING)
NO_RECORDS = json.dumps({"table": "T1", "records": False})
reward_records, reward_format = make_rewards(lambda article, table: TABLE)


def call(reward: Callable[..., list[float]], completions: Sequence[str], target: str = TARGET) -> list[float]:
    n = len(completions)
    return reward(completions, target=[target] * n, article=["a"] * n, table=["T1"] * n)


def test_the_rewards_of_the_mapping_task() -> None:
    half = json.dumps({**MAPPING, "groups": [{"index": 1, "from": {"taxon": 0}}]})  # Only M. ater
    bad = json.dumps({**MAPPING, "groups": [{"index": 9}]})  # Line 9 is not in the table
    completions = [TARGET, half, bad, NO_RECORDS, "not json"]
    rewards = call(reward_records, completions)
    assert rewards[0] == 1.0 and 0.0 < rewards[1] < 1.0 and rewards[2:] == [0.0, 0.0, 0.0]
    assert call(reward_format, completions) == [0.0, 0.0, -1.0, 0.0, -1.0]
    assert call(reward_records, [NO_RECORDS, TARGET], target=NO_RECORDS) == [1.0, 0.0]


class Tok:
    """A stub tokenizer: a ChatML template, and one token for each word."""

    eos_token = "<|im_end|>"
    chat_template = "chatml"

    def apply_chat_template(self, messages: Sequence[dict[str, str]], **kwargs: Any) -> str:
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + "<|im_start|>assistant\n"

    def __call__(self, texts: Sequence[str], add_special_tokens: bool = False) -> dict[str, list[list[str]]]:
        return {"input_ids": [t.split() for t in texts]}


def test_grpo_rows() -> None:
    def row(target: str, i: int) -> dict[str, Any]:
        messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "the table"}]
        return {
            "id": f"a#T{i}",
            "task": "mapping",
            "article_id": "a",
            "table": f"T{i}",
            "messages": [*messages, {"role": "assistant", "content": target}],
        }

    rows = [row(TARGET, 1), row(NO_RECORDS, 2)]
    kept = grpo_rows(rows, Tok(), max_prompt_tokens=100, max_gold_tokens=100)
    assert [(r["article"], r["table"], r["target"]) for r in kept] == [("a", "T1", TARGET)]
    assert TARGET not in kept[0]["prompt"]  # The prompt does not contain the target
    assert len(grpo_rows(rows, Tok(), max_prompt_tokens=100, max_gold_tokens=100, include_empty=True)) == 2
    assert grpo_rows(rows, Tok(), max_prompt_tokens=100, max_gold_tokens=1) == []
    # A variant has its lines at other places than the table of the rewards: not a GRPO row
    variant = {**row(TARGET, 1), "id": "a#T1#v1", "variant": True}
    assert grpo_rows([variant], Tok(), max_prompt_tokens=100, max_gold_tokens=100) == []


def test_the_block_rewards() -> None:
    from bioparser_ft.grpo import make_block_rewards
    from bioparser_ft.rowformat import to_model_text
    from bioparser_ft.schema import NO_RECORDS

    reward_rows, reward_format = make_block_rewards()
    rows = [
        {"verbatimScientificName": "Myotis ater", "verbatimTraitName": "FA", "verbatimTraitValue": "40.1"},
        {"verbatimScientificName": "Myotis ater", "verbatimTraitName": "GLS", "verbatimTraitValue": "15.2"},
    ]
    target = to_model_text(rows)
    block = "Myotis ater: FA 40.1 mm, GLS 15.2 mm."
    outputs = [target, to_model_text(rows[:1]), "hello", NO_RECORDS]
    scores = reward_rows(outputs, target=[target] * 4)
    assert scores[0] == 1.0 and 0.0 < scores[1] < 1.0 and scores[2] == scores[3] == 0.0
    assert reward_rows([NO_RECORDS, target], target=[NO_RECORDS] * 2) == [1.0, 0.0]  # A block without records
    invented = to_model_text([dict(rows[0], verbatimTraitValue="99.9")])
    assert reward_format([target, "hello", NO_RECORDS, invented], block=[block] * 4) == [0.0, -1.0, 0.0, -1.0]


def test_grpo_rows_of_the_block_model() -> None:
    from bioparser_ft.rowformat import to_model_text
    from bioparser_ft.schema import NO_RECORDS

    def row(target: str, i: int) -> dict[str, Any]:
        messages = [{"role": "system", "content": "S"}, {"role": "user", "content": f"block {i}"}]
        return {
            "id": f"a#{i}",
            "task": "records",
            "article_id": "a",
            "messages": [*messages, {"role": "assistant", "content": target}],
        }

    records = to_model_text([{"verbatimScientificName": "Myotis ater", "verbatimTraitValue": "40.1"}])
    kept = grpo_rows([row(records, 1), row(NO_RECORDS, 2)], Tok(), max_prompt_tokens=100, max_gold_tokens=100)
    assert [(r["id"], r["block"], r["table"]) for r in kept] == [("a#1", "block 1", "")]


def test_a_grpo_adapter_does_not_keep_the_decision_threshold_of_the_sft_adapter() -> None:
    meta = {"config": {"lora_r": 16}, "prompt_version": "ets-v6", "decision": {"threshold": 0.63}}
    out = without_decision(meta)
    assert "decision" not in out  # GRPO changes P("no"): the GRPO adapter is calibrated again
    assert out["config"] == {"lora_r": 16} and out["prompt_version"] == "ets-v6"
    assert meta["decision"] == {"threshold": 0.63}  # The input does not change
