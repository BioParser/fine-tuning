"""The scripts of the CV runs: scripts/collect_cv.py and scripts/select_samples.py. No GPU."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _jsonl(path: Path, items: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in items), encoding="utf-8")


def _lines(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_collect_cv_keeps_the_folds_that_are_not_collected_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k in (0, 1):
        _jsonl(tmp_path / f"data/base_f{k}/test.jsonl", [{"id": f"a{k}#1", "article_id": f"a{k}"}])
        _jsonl(tmp_path / f"runs/r_f{k}/preds_test.jsonl", [{"id": f"a{k}#1", "output": "no records"}])
    out = tmp_path / "pred.jsonl"
    old = [
        {"run": "r", "fold": 0, "article": "a0", "records": [{"x": "old"}]},
        {"run": "r", "fold": 1, "article": "a1", "records": [{"x": "old"}]},
        {"run": "other", "fold": 1, "article": "a1", "records": []},
    ]
    _jsonl(out, old)
    argv = ["collect_cv.py", "r", "--out", str(out), "--runs-dir", str(tmp_path / "runs")]
    argv += ["--data-dir", str(tmp_path / "data"), "--folds", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    _script("collect_cv").main()
    lines = _lines(out)
    assert old[0] in lines and old[2] in lines  # Fold 0 of r and the other run stay
    assert {"run": "r", "fold": 1, "article": "a1", "records": []} in lines and old[1] not in lines


def test_a_vote_text_is_complete_also_if_an_output_was_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def line(trait: str, value: str) -> str:
        return f"ref=X\ttaxon=Myotis ater\trank=Species\ttrait={trait}\tunit=mm\tvalue={value}"

    r1, r2, r3 = line("FA", "40.1"), line("HB", "55.2"), line("TL", "38.7")
    samples = tmp_path / "samples.jsonl"
    outputs = [f"{r1}\n{r2}", f"{r1}\n{r3}", f"{r2}\n{r3}\nref=X\ttaxon=Myo"]  # The third output was cut
    _jsonl(samples, [{"id": "a#1", "outputs": outputs, "complete": [True, True, False]}])
    out = tmp_path / "preds.jsonl"
    argv = ["select_samples.py", "--samples", str(samples), "--out", str(out), "--method", "vote"]
    monkeypatch.setattr(sys, "argv", [*argv, "--min-votes", "2"])
    _script("select_samples").main()
    (item,) = _lines(out)
    text = str(item["output"])
    assert all(v in text for v in ("40.1", "55.2", "38.7"))  # Each value has 2 votes
    assert item["selected"] == -1  # A new text: not one of the outputs
    assert item["complete"] is True  # Its last record is whole, so it must not be dropped
