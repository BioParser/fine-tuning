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


class _Decoder(nn.Module):  # type: ignore[misc, name-defined, unused-ignore]
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(12, 4)

    def forward(self, input_ids: Any) -> Any:
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class _Model(nn.Module):  # type: ignore[misc, name-defined, unused-ignore]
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


def test_the_threshold_separates_a_drifted_adapter() -> None:
    from bioparser_ft.decision import choose_threshold

    # A drifted adapter: all values near 1, but the blocks without records are higher
    p_no = [0.88, 0.91, 0.94, 0.95, 0.985, 0.99, 0.995]
    empty = [False, False, False, False, True, True, True]
    threshold, accuracy = choose_threshold(p_no, empty)
    assert 0.95 < threshold < 0.985 and accuracy == 1.0
    # A healthy adapter keeps a threshold that separates as well as 0.5
    threshold, accuracy = choose_threshold([0.01, 0.02, 0.9, 0.97], [False, False, True, True])
    assert 0.02 < threshold < 0.9 and accuracy == 1.0
    with pytest.raises(ValueError):
        choose_threshold([], [])


def test_the_decision_processor_acts_on_the_first_token_only() -> None:
    from bioparser_ft.decision import DecisionProcessor

    scores = torch.tensor([[2.0, 0.0, 1.0]])  # Token 0 is "no" here: P(no) = 0.67
    prompt = torch.zeros((1, 5), dtype=torch.long)
    high = DecisionProcessor(no_id=0, threshold=0.9, prompt_tokens=5)
    out = high(prompt, scores)
    assert out[0, 0] == float("-inf") and torch.isfinite(out[0, 1:]).all()  # "no" not allowed
    assert high.p_no == pytest.approx(float(torch.softmax(scores[0], -1)[0]))
    low = DecisionProcessor(no_id=0, threshold=0.5, prompt_tokens=5)
    out = low(prompt, scores)
    assert out[0, 0] == 2.0 and (out[0, 1:] == float("-inf")).all()  # Only "no"
    later = torch.zeros((1, 6), dtype=torch.long)
    assert torch.equal(low(later, scores), scores)  # Not the first generated token


def test_the_threshold_option_of_an_adapter(tmp_path: Any) -> None:
    import json

    from bioparser_ft.infer import decision_threshold_of

    (tmp_path / "bioparser_ft.json").write_text(json.dumps({"decision": {"threshold": 0.97}}))
    assert decision_threshold_of(tmp_path) == 0.97
    assert decision_threshold_of(tmp_path, "none") is None
    assert decision_threshold_of(tmp_path, "0.3") == 0.3
    (tmp_path / "bioparser_ft.json").write_text(json.dumps({}))
    assert decision_threshold_of(tmp_path) is None  # Not calibrated: the most probable token


def test_the_calibrated_threshold_only_corrects_a_drift_toward_no_records() -> None:
    from bioparser_ft.decision import DECISION_FLOOR, calibrated_threshold

    drifted = calibrated_threshold([0.9, 0.93, 0.99, 0.995], [False, False, True, True])
    assert drifted[0] == drifted[1] and drifted[0] > 0.93  # Raised above the drift
    healthy = calibrated_threshold([0.01, 0.2, 0.3, 0.9], [False, False, True, True])
    assert healthy[1] < DECISION_FLOOR and healthy[0] == DECISION_FLOOR  # Never under the floor


def test_the_platt_threshold_is_smooth_and_separates() -> None:
    from bioparser_ft.decision import choose_threshold, platt_threshold

    # Separable data: the threshold is between the two groups
    t = platt_threshold([0.88, 0.91, 0.94, 0.95, 0.985, 0.99, 0.995], [False] * 4 + [True] * 3)
    assert 0.95 < t < 0.985
    # Two separate ranges with the best accuracy: choose_threshold jumps with a small change, the fit
    # moves little
    p_no = [0.1, 0.2, 0.32, 0.35, 0.37, 0.43, 0.5, 0.52, 0.62, 0.64, 0.65, 0.8, 0.9]
    empty = [False, False, False, False, True, True, True, False, False, True, False, True, True]
    moved = [*p_no[:8], 0.6, 0.66, *p_no[10:]]
    assert abs(choose_threshold(p_no, empty)[0] - choose_threshold(moved, empty)[0]) > 0.2
    assert abs(platt_threshold(p_no, empty) - platt_threshold(moved, empty)) < 0.05
    # No ranking: 0.5
    assert platt_threshold([0.9, 0.1], [False, True]) == 0.5
    with pytest.raises(ValueError):
        platt_threshold([0.5], [])


def test_the_start_of_an_answer_with_records_is_one_token() -> None:
    from bioparser_ft.decision import RECORDS_START, records_start_tokens

    class Tok:
        def __init__(self, pieces: dict[str, list[int]]) -> None:
            self.pieces = pieces

        def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
            return {"input_ids": self.pieces[text]}

    assert RECORDS_START == "ref"  # Not "ref=": the model writes "=" (or "=B", "=S", ...) itself
    assert records_start_tokens(Tok({"ref": [1062]})) == [1062]
    with pytest.raises(ValueError):
        records_start_tokens(Tok({"ref": [10, 62]}))
