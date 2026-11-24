"""The decision loss on the first answer token (decision.py). No GPU: a small torch model."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional

from bioparser_ft.decision import IGNORE, add_decision_loss, answer_start, decision_term  # noqa: E402

THINK, END_THINK, NEWLINES = 7, 8, 9  # The token ids of the fake tokenizer


def test_the_decision_token_is_the_first_trained_token_after_the_thinking_block() -> None:
    skip = frozenset({THINK, END_THINK, NEWLINES})
    labels = [IGNORE, IGNORE, THINK, NEWLINES, END_THINK, NEWLINES, 3, 4, 5]
    assert answer_start(labels, skip) == 6
    assert answer_start([IGNORE, IGNORE], skip) is None
    assert answer_start([IGNORE, 2, 3], skip) == 1  # No thinking block


def test_the_decision_term_is_the_cross_entropy_of_that_token() -> None:
    torch.manual_seed(0)
    hidden = torch.randn(2, 5, 4)
    head = torch.randn(10, 4)
    input_ids = torch.tensor([[1, 2, THINK, 3, 4], [1, THINK, 5, 6, 0]])
    labels = torch.tensor([[IGNORE, IGNORE, THINK, 3, 4], [IGNORE, THINK, 5, 6, IGNORE]])
    term = decision_term(hidden, head, input_ids, labels, frozenset({THINK}))
    assert term is not None
    ce, n, _ = term
    want = F.cross_entropy(hidden[0, 2] @ head.T, torch.tensor(3)) + F.cross_entropy(
        hidden[1, 1] @ head.T, torch.tensor(5)
    )
    assert n == 2 and float(ce) == pytest.approx(float(want), rel=1e-5)


class _Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(12, 4)

    def forward(self, input_ids: Any) -> Any:
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = _Decoder()
        self.head = nn.Linear(4, 12, bias=False)

    def get_output_embeddings(self) -> Any:
        return self.head

    def forward(self, input_ids: Any, labels: Any) -> Any:
        logits = self.head(self.model.language_model(input_ids).last_hidden_state)
        return F.cross_entropy(logits[:, :-1].reshape(-1, 12), labels[:, 1:].reshape(-1), ignore_index=IGNORE)


class _Tok:
    unk_token_id = None

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<think>": THINK, "</think>": END_THINK}[token]

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [NEWLINES]}


class _Trainer:
    def __init__(self, model: Any) -> None:
        self.model = model
        self.args = SimpleNamespace(per_device_train_batch_size=1, gradient_accumulation_steps=4)
        self.logged: list[dict[str, float]] = []

    def compute_loss(
        self, model: Any, inputs: dict[str, Any], return_outputs: bool = False, num_items_in_batch: Any = None
    ) -> Any:
        return model(**inputs)

    def log(self, logs: dict[str, float]) -> None:
        self.logged.append(dict(logs))


def test_the_trainer_loss_gets_the_weighted_decision_loss_and_the_logs() -> None:
    torch.manual_seed(0)
    model = _Model().train()
    trainer = _Trainer(model)
    plain = trainer.compute_loss
    add_decision_loss(trainer, _Tok(), weight=2.0)
    inputs = {
        "input_ids": torch.tensor([[1, 2, THINK, NEWLINES, END_THINK, NEWLINES, 3, 4]]),
        "labels": torch.tensor([[IGNORE, IGNORE, THINK, NEWLINES, END_THINK, NEWLINES, 3, 4]]),
    }
    with torch.no_grad():
        base = float(plain(model, dict(inputs)))
        hidden = model.model.language_model(inputs["input_ids"]).last_hidden_state
        ce = float(F.cross_entropy(model.head(hidden[0, 5]), torch.tensor(3)))
    # With num_items_in_batch: the mean over the 1 x 4 examples of the step
    with_items = trainer.compute_loss(model, dict(inputs), num_items_in_batch=torch.tensor(6))
    assert float(with_items.detach()) == pytest.approx(base + 2.0 * ce / 4, rel=1e-5)
    # Without it, the trainer divides the whole loss by the accumulation steps
    without = trainer.compute_loss(model, dict(inputs))
    assert float(without.detach()) == pytest.approx(base + 2.0 * ce, rel=1e-5)
    with_items.backward()  # The decision term has a gradient
    assert model.head.weight.grad is not None
    trainer.log({"loss": 0.5})
    assert trainer.logged[-1]["decision_loss"] == pytest.approx(ce, abs=1e-4)
    assert set(trainer.logged[-1]) == {"loss", "decision_loss", "decision_accuracy"}
    model.eval()  # No decision term outside the training
    assert float(trainer.compute_loss(model, dict(inputs)).detach()) == pytest.approx(base, rel=1e-5)
