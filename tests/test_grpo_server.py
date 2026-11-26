"""GRPO with a vLLM server (grpo_server.py): the client, the advantages and the output tokens. No GPU."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from bioparser_ft.grpo_server import (
    HOST_ROOT,
    Sample,
    VllmServer,
    group_advantages,
    records_only_rows,
    response_tokens,
    sample_groups,
)
from bioparser_ft.schema import NO_RECORDS


def test_the_advantages_of_a_group() -> None:
    advantages = group_advantages([1.0, 0.0, 0.5, 0.5])
    assert advantages == pytest.approx([0.5, -0.5, 0.0, 0.0])  # r - mean
    scaled = group_advantages([1.0, 0.0, 0.5, 0.5], scale=True)
    assert scaled is not None and scaled[0] == pytest.approx(0.5 / (0.125**0.5))  # (r - mean) / std
    small = group_advantages([0.70, 0.69], scale=False)
    assert small == pytest.approx([0.005, -0.005])  # A small difference stays small
    assert group_advantages([0.7, 0.7, 0.7]) is None  # No signal: the group is skipped


class _Tok:
    eos_token_id = 9

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [len(w) for w in text.split()]}


def test_the_tokens_of_an_output_end_with_one_eos() -> None:
    assert response_tokens(Sample("a bb", [4, 5], cut=False), _Tok()) == [4, 5, 9]
    assert response_tokens(Sample("a bb", [4, 5, 9], cut=False), _Tok()) == [4, 5, 9]
    assert response_tokens(Sample("a bb", [], cut=False), _Tok()) == [1, 2, 9]  # The ids of the text


def test_the_client_of_the_server() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            if self.path == "/v1/models":
                models = [{"id": "base", "parent": None}, {"id": "old", "parent": "base"}]
                self.wfile.write(json.dumps({"data": models}).encode())

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            if self.path == "/v1/completions":
                choices = [
                    {"index": 1, "text": "cut", "token_ids": [3], "finish_reason": "length"},
                    {"index": 0, "text": "no records", "token_ids": [1, 2], "finish_reason": "stop"},
                ]
                reply = json.dumps({"choices": choices}).encode()
            else:
                reply = b"Success"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(reply)

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        server = VllmServer(f"http://127.0.0.1:{httpd.server_port}")
        server.wait(seconds=5)
        server.load_adapter("step1", HOST_ROOT / "outputs" / "x" / "step1")
        samples = server.sample("step1", [5, 6], 2, temperature=0.8, max_tokens=100, seed=1)
        server.unload_adapter("sft")
        server.load_adapter("old", HOST_ROOT / "outputs" / "x" / "old")  # Loaded before: unload, load
        base = server.base_model()
    finally:
        httpd.shutdown()
    assert base == "base"
    assert samples == [Sample("no records", [1, 2], cut=False), Sample("cut", [3], cut=True)]
    assert calls[0] == (
        "/v1/load_lora_adapter",
        {"lora_name": "step1", "lora_path": "/project/outputs/x/step1"},
    )
    assert calls[1][1]["n"] == 2 and calls[1][1]["prompt"] == [5, 6] and calls[1][1]["model"] == "step1"
    assert calls[2] == ("/v1/unload_lora_adapter", {"lora_name": "sft"})
    assert [c[0] for c in calls[3:]] == ["/v1/unload_lora_adapter", "/v1/load_lora_adapter"]


def test_a_path_outside_the_project_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        VllmServer("http://127.0.0.1:1").container_path(tmp_path / "x")


class _FakeServer:
    """Records the requests of sample_groups; each output gives its block and seed."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.lock = threading.Lock()

    def sample(
        self,
        model: str,
        prompt: list[int],
        n: int,
        *,
        temperature: float,
        max_tokens: int,
        seed: int,
        min_p: float = 0.0,
    ) -> list[Sample]:
        with self.lock:
            self.calls.append(
                {
                    "model": model,
                    "prompt": prompt,
                    "n": n,
                    "max_tokens": max_tokens,
                    "seed": seed,
                    "min_p": min_p,
                }
            )
        return [Sample(f"{prompt[0]}:{seed}:{k}", [k], cut=False) for k in range(n)]


def test_the_groups_of_a_step_keep_the_order_of_the_blocks() -> None:
    server = _FakeServer()
    batch = [
        {"prompt": [1] * 100, "n_target": 40},  # limit: 1.5 x 40 + 256 = 316
        {"prompt": [2] * 900, "n_target": 4000},  # limit: the sequence length 1,000 - 900 = 100
    ]
    groups = sample_groups(
        server,  # type: ignore[arg-type]
        "step3",
        batch,
        samples=3,
        temperature=0.8,
        max_seq_length=1000,
        seed=50,
    )
    assert [[s.text for s in g] for g in groups] == [
        ["1:50:0", "1:50:1", "1:50:2"],
        ["2:51:0", "2:51:1", "2:51:2"],
    ]
    by_block = {c["prompt"][0]: c for c in server.calls}
    assert by_block[1]["max_tokens"] == 316 and by_block[2]["max_tokens"] == 100
    assert {c["model"] for c in server.calls} == {"step3"} and {c["n"] for c in server.calls} == {3}
    assert {c["min_p"] for c in server.calls} == {0.0}  # No limit unless it is given


def test_the_groups_of_a_step_give_min_p_to_the_server() -> None:
    server = _FakeServer()
    sample_groups(
        server,  # type: ignore[arg-type]
        "step1",
        [{"prompt": [1] * 10, "n_target": 5}],
        samples=2,
        temperature=1.0,
        max_seq_length=1000,
        seed=0,
        min_p=0.2,
    )
    assert [c["min_p"] for c in server.calls] == [0.2]


def test_records_only_keeps_the_blocks_with_records_and_adds_the_prefix() -> None:
    rows = [
        {"id": "a", "prompt": [1, 2], "target": "ref=x\ttaxon=Myotis", "block": "b", "n_target": 3},
        {"id": "b", "prompt": [3], "target": f" {NO_RECORDS}\n", "block": "c", "n_target": 2},
    ]
    out = records_only_rows(rows, "ref=", [7, 8])
    assert [r["id"] for r in out] == ["a"]  # The block without records is not trained
    assert out[0]["prompt"] == [1, 2, 7, 8] and out[0]["prefix"] == "ref="
    assert rows[0]["prompt"] == [1, 2]  # The input rows do not change
