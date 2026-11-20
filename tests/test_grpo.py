"""The GRPO rewards and the selection of the GRPO rows (no GPU)."""

from __future__ import annotations

from bioparser_ft.grpo import block_text, grpo_rows, reward_extraction, reward_format, reward_invented
from bioparser_ft.rowformat import to_model_text
from bioparser_ft.schema import block_messages

GOLD = to_model_text(
    [
        {"verbatimScientificName": "Myotis ater", "verbatimTraitName": "FA", "verbatimTraitValue": "37.4"},
        {"verbatimScientificName": "Myotis ater", "verbatimTraitName": "Mass", "verbatimTraitValue": "5.8"},
    ]
)
BLOCK = "Myotis ater: FA 37.4 mm, mass 5.8 g."


def test_the_gold_records_get_the_best_extraction_reward() -> None:
    half = to_model_text(
        [{"verbatimScientificName": "Myotis ater", "verbatimTraitName": "FA", "verbatimTraitValue": "37.4"}]
    )
    rewards = reward_extraction([GOLD, half, "no records"], gold=[GOLD] * 3)
    assert rewards[0] == 1.0 and 0 < rewards[1] < 1 and rewards[2] == 0.0
    assert reward_extraction(["no records"], gold=["no records"]) == [1.0]  # A block without measurements


def test_an_invented_number_lowers_the_reward() -> None:
    invented = GOLD.replace("5.8", "6.1")  # 6.1 is not in the block
    assert reward_invented([GOLD, invented, "no records"], block=[BLOCK] * 3) == [0.0, -0.25, 0.0]


def test_a_loop_and_text_lines_lower_the_format_reward() -> None:
    loop = "\n".join(f"taxon=Mus\tvalue={i % 2}.5" for i in range(60))
    assert reward_format([GOLD, "no records", loop, GOLD + "\nThese are all the values."]) == [
        0.0,
        0.0,
        -1.0,
        -1 / 3,
    ]


def test_completions_as_messages_are_read_too() -> None:
    assert reward_extraction([[{"role": "assistant", "content": GOLD}]], gold=[GOLD]) == [1.0]


class WordProcessor:
    """A processor stub for render_prompt and count_tokens: one token for each word."""

    eos_token = "<|im_end|>"
    chat_template = "stub"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        return (
            "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
            + "<|im_start|>assistant\n"
        )

    def __call__(self, texts: list[str], add_special_tokens: bool = False) -> dict[str, list[list[str]]]:
        return {"input_ids": [t.split() for t in texts]}


def test_grpo_rows_keep_the_short_records_examples() -> None:
    short = {"id": "a", "messages": block_messages(BLOCK, GOLD)}
    long = {"id": "b", "messages": block_messages(BLOCK + " word" * 5_000, GOLD)}
    traits = {
        "id": "a:traits",
        "task": "traits",
        "messages": block_messages(BLOCK, "taxon=Myotis ater\ttraits=FA"),
    }
    rows = grpo_rows([short, long, traits], WordProcessor(), max_prompt_tokens=2_000, max_gold_tokens=100)
    assert [r["id"] for r in rows] == ["a"]
    empty = {"id": "e", "messages": block_messages(BLOCK, "no records")}
    assert [
        r["id"]
        for r in grpo_rows([short, empty], WordProcessor(), max_prompt_tokens=2_000, max_gold_tokens=100)
    ] == ["a"]
    with_empty = grpo_rows(
        [short, empty], WordProcessor(), max_prompt_tokens=2_000, max_gold_tokens=100, include_empty=True
    )
    assert [r["id"] for r in with_empty] == ["a", "e"]
    assert rows[0]["gold"] == GOLD and rows[0]["block"] == BLOCK
    assert rows[0]["prompt"].endswith("<think>\n\n</think>\n\n")  # The prompt of the training
    assert block_text(block_messages("text", part=2, parts=3, head="# T")) == "# T\n\n[...]\n\ntext"
