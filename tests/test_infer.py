"""check_prompt_version and check_base_model need no GPU stack, so CI runs these tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bioparser_ft.infer import base_model_of_adapter, check_base_model, check_prompt_version
from bioparser_ft.rowformat import to_model_text
from bioparser_ft.schema import build_messages


def test_check_prompt_version_without_metadata(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    check_prompt_version(tmp_path)  # No file, for example a Hub id: a warning, not an error
    assert "Cannot examine the prompt version" in caplog.text


def _model_with_commit(commit: str | None) -> SimpleNamespace:
    return SimpleNamespace(config=SimpleNamespace(_commit_hash=commit))


def test_check_base_model(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    (tmp_path / "bioparser_ft.json").write_text(json.dumps({"base_model_commit": "aaa"}), encoding="utf-8")
    assert check_base_model(_model_with_commit("aaa"), tmp_path)
    assert check_base_model(_model_with_commit(None), tmp_path)  # A local base model has no commit
    assert check_base_model(_model_with_commit("bbb"), tmp_path / "no-metadata")
    assert not caplog.text
    assert not check_base_model(_model_with_commit("bbb"), tmp_path)  # The Hub gave a newer commit
    assert "is not the commit of the training" in caplog.text


def test_base_model_of_adapter(tmp_path: Path) -> None:
    assert base_model_of_adapter(tmp_path) is None  # No adapter
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-4B"}))
    assert base_model_of_adapter(tmp_path) is None  # No commit of the training
    (tmp_path / "bioparser_ft.json").write_text(json.dumps({"base_model_commit": "abc"}))
    assert base_model_of_adapter(tmp_path) == ("Qwen/Qwen3.5-4B", "abc")


def test_check_prompt_version(tmp_path: Path) -> None:
    from bioparser_ft.infer import check_prompt_version
    from bioparser_ft.maptask import MAPPING_PROMPT_VERSION

    check_prompt_version(tmp_path)  # No bioparser_ft.json (for example a Hub id): only a warning
    (tmp_path / "bioparser_ft.json").write_text(json.dumps({"prompt_version": MAPPING_PROMPT_VERSION}))
    check_prompt_version(tmp_path)
    (tmp_path / "bioparser_ft.json").write_text(json.dumps({"prompt_version": "map-v0"}))
    with pytest.raises(ValueError, match="map-v0"):
        check_prompt_version(tmp_path)


def test_predict_dataset_shows_running_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The GPU parts are stubs: the test examines the loop, the output file and the metrics."""
    from bioparser_ft import infer

    gold = to_model_text([{"verbatimTraitValue": "1.5"}])
    ds = tmp_path / "test.jsonl"
    rows = [
        {"id": "right", "messages": build_messages("x", gold)},
        {"id": "empty", "messages": build_messages("y", gold)},
        {"id": "no-gold", "messages": build_messages("z")},  # Not scored: no assistant turn
    ]
    ds.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    outputs = iter([gold, "", gold])

    def fake_generate(model: object, processor: object, messages: object, **kw: object) -> infer.Generation:
        return infer.Generation(next(outputs), True, prompt_tokens=10, new_tokens=5, seconds=0.1)

    monkeypatch.setattr(infer, "load_for_inference", lambda *a, **kw: (None, None))
    monkeypatch.setattr(infer, "generate_from_messages", fake_generate)
    out = tmp_path / "preds.jsonl"
    infer.main(["--model", "m", "--dataset", str(ds), "--out", str(out)])

    assert [json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()] == [
        "right",
        "empty",
        "no-gold",
    ]
    text = capsys.readouterr().out
    assert "all articles: cell P 1.000 R 1.000 F1 1.000" in text  # After the first article
    assert "all articles: cell P 1.000 R 0.500 F1 0.667" in text  # The empty table finds nothing
    assert '"exact_match": 0.5' in text and '"documents": 2' in text  # The final summary


def test_generate_from_messages_gives_the_new_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")  # CI does not install the GPU stack

    from bioparser_ft import infer

    class Encoding(dict[str, Any]):
        def to(self, device: str) -> Encoding:
            return self

    class Tokenizer:
        eos_token_id, pad_token_id = 9, 0

        def __call__(self, text: str, return_tensors: str = "", add_special_tokens: bool = False) -> Encoding:
            return Encoding(input_ids=torch.tensor([[1, 2, 3]]))

        def convert_tokens_to_ids(self, token: str) -> int:
            return 9

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(str(i) for i in ids if i != 9)

    class Model:
        device = "cpu"

        def generate(self, input_ids: Any, **kwargs: Any) -> Any:
            return torch.cat([input_ids, torch.tensor([[5, 6, 9]])], dim=1)  # The prompt, then 3 new tokens

    monkeypatch.setattr(infer, "render_prompt", lambda processor, messages: "the prompt")
    gen = infer.generate_from_messages(
        Model(), Tokenizer(), [{"role": "user", "content": "x"}], max_new_tokens=10
    )
    assert (gen.text, gen.complete, gen.prompt_tokens, gen.new_tokens) == ("5 6", True, 3, 3)


def test_extract_cache_key_and_path(tmp_path: Path) -> None:
    from bioparser_ft.infer import extract_cache_key, extract_cache_path
    from bioparser_ft.schema import PROMPT_VERSION

    meta = {
        "prompt_version": PROMPT_VERSION,
        "prompt": "full",
        "block_chars": 36000,
        "output_format": "keyed",
    }
    (tmp_path / "bioparser_ft.json").write_text(json.dumps(meta), encoding="utf-8")
    key = extract_cache_key(tmp_path, None, max_new_tokens=20000, max_seq_length=32768)
    assert key == {
        "prompt_version": PROMPT_VERSION,
        "prompt": "full",
        "block_chars": 36000,
        "two_step": False,
        "output_format": "keyed",
        "glossary": False,
        "max_new_tokens": 20000,
        "max_seq_length": 32768,
    }
    with_threshold = extract_cache_key(tmp_path, 0.97, max_new_tokens=20000, max_seq_length=32768)
    assert with_threshold["decision_threshold"] == 0.97
    article = Path("parsed/001.zip")
    a = extract_cache_path(tmp_path / "cache", tmp_path, article, "text", key)
    b = extract_cache_path(tmp_path / "cache", tmp_path, article, "text", with_threshold)
    c = extract_cache_path(tmp_path / "cache", tmp_path, article, "other text", key)
    assert a.name.startswith("001.") and a.parent == b.parent and len({a, b, c}) == 3
    # Weights SHA-256 and extra decoding settings invalidate stale caches
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights-v1")
    k1 = extract_cache_key(tmp_path, None, max_new_tokens=20000, max_seq_length=32768, extra={"samples": 8})
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights-v2")
    k2 = extract_cache_key(tmp_path, None, max_new_tokens=20000, max_seq_length=32768, extra={"samples": 8})
    k3 = extract_cache_key(tmp_path, None, max_new_tokens=20000, max_seq_length=32768, extra={"samples": 0})
    assert k1["weights_sha256"] != k2["weights_sha256"] and k2["samples"] != k3["samples"]


def test_stop_loop_cuts_at_the_first_looping_line() -> None:
    from bioparser_ft.infer import LOOP_WINDOW, stop_loop

    rows = [f"taxon=T{i}\tvalue={i}" for i in range(10)]
    assert stop_loop("\n".join(rows)) == ("\n".join(rows), False)
    looping = rows + ["taxon=T\tvalue=1"] * (LOOP_WINDOW + 5)
    text, looped = stop_loop("\n".join(looping))
    assert looped and len(text.split("\n")) < len(looping)


def test_merged_weights_of_a_qlora_training_load_in_16_bits(tmp_path: Path) -> None:
    from bioparser_ft.infer import loads_in_4bit
    from bioparser_ft.train import merged_metadata

    meta: dict[str, Any] = {"prompt_version": "ets-v6", "config": {"load_in_4bit": True, "lora_r": 16}}
    adapter, merged = tmp_path / "lora_adapter", tmp_path / "merged_16bit"
    for folder, data in ((adapter, meta), (merged, merged_metadata(meta))):
        folder.mkdir()
        (folder / "bioparser_ft.json").write_text(json.dumps(data), encoding="utf-8")
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert loads_in_4bit(adapter) is True  # The adapter of a QLoRA training: a 4-bit base, as in the training
    assert loads_in_4bit(merged) is False  # The merged weights are 16-bit
    assert merged_metadata(meta)["config"] == {"load_in_4bit": False, "lora_r": 16}
    assert meta["config"]["load_in_4bit"] is True  # The input does not change
    (merged / "bioparser_ft.json").write_text(json.dumps(meta), encoding="utf-8")
    assert loads_in_4bit(merged) is False  # Also with the file of an older merged folder
