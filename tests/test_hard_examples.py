"""More copies of the hard training blocks (hard_examples.py)."""

from __future__ import annotations

from bioparser_ft.hard_examples import block_rewards, upsample


def row(block_id: str) -> dict[str, object]:
    return {
        "id": block_id,
        "messages": [
            {"role": "user", "content": f"block {block_id}"},
            {"role": "assistant", "content": "target"},
        ],
    }


def test_the_hard_blocks_get_more_copies() -> None:
    outputs = {"a": [("r1", "good"), ("r2", "bad")], "b": [("r1", "good")]}
    rewards_of = {"good": 1.0, "bad": 0.0}

    def verify(output: str, target: str, block: str) -> float:
        assert target == "target" and block.startswith("block ")
        return rewards_of[output]

    rewards = block_rewards([row("a"), row("b"), row("c")], outputs, verify)
    assert rewards == {"a": 0.5, "b": 1.0}  # "c" has no held-out outputs
    out = upsample([row("a"), row("b"), row("c")], rewards, threshold=0.7, copies=3)
    assert [r["id"] for r in out] == ["a", "b", "c", "a~hard1", "a~hard2"]
    assert out[3]["hard"] == 0.5 and out[3]["messages"] == row("a")["messages"]
