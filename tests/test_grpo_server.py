"""GRPO with a vLLM server (grpo_server.py): the client, the advantages and the output tokens. No GPU."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from bioparser_ft.grpo_server import HOST_ROOT, Sample, VllmServer, group_advantages, response_tokens


def test_the_advantages_of_a_group() -> None:
    advantages = group_advantages([1.0, 0.0, 0.5, 0.5])
    assert advantages is not None
    assert sum(advantages) == pytest.approx(0.0)
    assert advantages[0] > 0 > advantages[1] and advantages[2] == pytest.approx(0.0)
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
    finally:
        httpd.shutdown()
    assert samples == [Sample("no records", [1, 2], cut=False), Sample("cut", [3], cut=True)]
    assert calls[0] == (
        "/v1/load_lora_adapter",
        {"lora_name": "step1", "lora_path": "/project/outputs/x/step1"},
    )
    assert calls[1][1]["n"] == 2 and calls[1][1]["prompt"] == [5, 6] and calls[1][1]["model"] == "step1"
    assert calls[2] == ("/v1/unload_lora_adapter", {"lora_name": "sft"})


def test_a_path_outside_the_project_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        VllmServer("http://127.0.0.1:1").container_path(tmp_path / "x")
