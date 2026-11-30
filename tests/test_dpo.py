"""DPO of the block model (dpo.py): the pairs, the verifier, and the parts of the loss. No GPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bioparser_ft.dpo import block_verifier, build_pairs, chunked_logps, dpo_weights, held_out_outputs

BLOCK = "Table 1. Myotis ater: forearm 40.1 mm, mass 8.5 g."
TARGET = "taxon=Myotis ater\trank=Species\ttrait=FA\tunit=mm\tvalue=40.1"


def row(block_id: str, target: str = TARGET) -> dict[str, object]:
    return {
        "id": block_id,
        "messages": [
            {"role": "system", "content": "Extract."},
            {"role": "user", "content": BLOCK},
            {"role": "assistant", "content": target},
        ],
    }


def test_the_pairs_reject_the_worse_outputs_first() -> None:
    rewards = {TARGET: 1.0, "bad": 0.2, "half": 0.5, "close": 0.97}

    def verify(output: str, target: str, block: str) -> float:
        assert target == TARGET and block == BLOCK
        return rewards[output]

    outputs = {"b1": [("r1", "half"), ("r2", "bad"), ("r3", "close"), ("r4", "bad")]}
    pairs, counts = build_pairs([row("b1"), row("b2")], outputs, verify, margin=0.05)
    assert [(p["rejected"], p["run"]) for p in pairs] == [("bad", "r4"), ("half", "r1")]  # One "bad"
    assert pairs[0]["messages"] == row("b1")["messages"][:2]  # type: ignore[index]
    assert pairs[0]["chosen"] == TARGET and pairs[0]["reward_rejected"] == 0.2
    assert counts == {"blocks": 2, "blocks without outputs": 1, "outputs too good": 1, "pairs": 2}
    one, _ = build_pairs([row("b1")], outputs, verify, max_per_block=1)
    assert [p["rejected"] for p in one] == ["bad"]


def test_the_held_out_outputs_of_complete_generations(tmp_path: Path) -> None:
    for run, fold, items in (
        (
            "a",
            1,
            [{"id": "b1", "output": "x", "complete": True}, {"id": "b2", "output": "cut", "complete": False}],
        ),
        ("b", 3, [{"id": "b1", "output": "y"}, {"id": "b3", "output": "  "}]),
    ):
        (tmp_path / f"{run}_f{fold}").mkdir()
        (tmp_path / f"{run}_f{fold}" / "preds_test.jsonl").write_text(
            "".join(json.dumps(i) + "\n" for i in items)
        )
    assert held_out_outputs(["a", "b", "c"], tmp_path) == {"b1": [("a", "x"), ("b", "y")]}


def test_the_verifier_of_the_block_rows() -> None:
    verify = block_verifier()
    assert verify(TARGET, TARGET, BLOCK) == pytest.approx(1.0)
    invented = TARGET.replace("40.1", "47.3")  # A number that is not in the block
    assert verify(invented, TARGET, BLOCK) < 0.5
    assert verify("no rows here", TARGET, BLOCK) == pytest.approx(-1.0)  # No records, no NO_RECORDS


def test_chunked_logps_is_the_sum_of_the_log_softmax() -> None:
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(0)
    hidden = torch.randn(7, 5, generator=gen, requires_grad=True)
    weight = torch.randn(11, 5, generator=gen)
    targets = torch.tensor([0, 3, 10, 2, 2, 7, 1])
    direct = torch.log_softmax(hidden @ weight.T, dim=-1).gather(-1, targets.unsqueeze(-1)).sum()
    chunked = chunked_logps(hidden, weight, targets, chunk=3)
    assert float(chunked.detach()) == pytest.approx(float(direct.detach()), abs=1e-5)
    (grad_direct,) = torch.autograd.grad(direct, hidden)
    (grad_chunked,) = torch.autograd.grad(chunked, hidden)
    assert torch.allclose(grad_direct, grad_chunked, atol=1e-5)
    with torch.no_grad():
        assert float(chunked_logps(hidden, weight, targets, chunk=2)) == pytest.approx(
            float(direct), abs=1e-5
        )


@pytest.mark.parametrize(("chosen", "rejected"), [(-120.0, -150.0), (-150.0, -120.0), (-100.0, -100.0)])
def test_the_dpo_weights_are_the_gradient_of_the_loss(chosen: float, rejected: float) -> None:
    torch = pytest.importorskip("torch")
    reference, beta, alpha, n = (-130.0, -135.0), 0.1, 1.0, 40
    pc = torch.tensor(chosen, dtype=torch.float64, requires_grad=True)
    pr = torch.tensor(rejected, dtype=torch.float64, requires_grad=True)
    z = (pc - reference[0]) - (pr - reference[1])
    loss = -torch.nn.functional.logsigmoid(beta * z) + alpha * (-pc / n)
    loss.backward()
    value, d_chosen, d_rejected = dpo_weights((chosen, rejected), reference, n, beta, alpha)
    assert value == pytest.approx(float(loss.detach()))
    assert (d_chosen, d_rejected) == pytest.approx((float(pc.grad), float(pr.grad)))


@pytest.mark.parametrize(("chosen", "rejected", "nc", "nr"), [(-800.0, -30.0, 2000, 10), (-40.0, -400.0, 50, 500)])
def test_dpo_weights_length_normalized_matches_autograd(chosen: float, rejected: float, nc: int, nr: int) -> None:
    torch = pytest.importorskip("torch")
    ref, beta, alpha, gamma = (-820.0, -25.0), 2.0, 0.5, 0.2
    pc = torch.tensor(chosen, dtype=torch.float64, requires_grad=True)
    pr = torch.tensor(rejected, dtype=torch.float64, requires_grad=True)
    z = (pc - ref[0]) / nc - (pr - ref[1]) / nr - gamma
    loss = -torch.nn.functional.logsigmoid(beta * z) + alpha * (-pc / nc)
    loss.backward()
    value, d_chosen, d_rejected = dpo_weights(
        (chosen, rejected), ref, nc, beta, alpha, n_rejected=nr, length_norm=True, gamma=gamma
    )
    assert value == pytest.approx(float(loss.detach()))
    assert (d_chosen, d_rejected) == pytest.approx((float(pc.grad), float(pr.grad)))
