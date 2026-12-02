"""Tests for the stdlib-only vLLM HTTP client (vllm_client.py). No GPU."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from bioparser_ft.vllm_client import HOST_ROOT, Sample, VllmServer


def test_vllm_client_lifecycle_and_sampling() -> None:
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
            if self.path == "/v1/completions" and body.get("max_tokens") == 1:
                choices = [{"index": 0, "text": "no", "logprobs": {"top_logprobs": [{"no": math.log(0.75)}]}}]
                reply = json.dumps({"choices": choices}).encode()
            elif self.path == "/v1/completions":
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
        samples = server.sample("step1", [5, 6], 2, temperature=0.8, max_tokens=100, seed=1, min_p=0.2)
        p_no = server.first_token_probability("step1", [5, 6], "no")
        p_missing = server.first_token_probability("step1", [5, 6], "ref")
        server.unload_adapter("sft")
        server.load_adapter("old", HOST_ROOT / "outputs" / "x" / "old")  # Already loaded: unload then load
        base = server.base_model()
    finally:
        httpd.shutdown()

    assert base == "base"
    assert samples == [Sample("no records", [1, 2], cut=False), Sample("cut", [3], cut=True)]
    assert p_no == pytest.approx(0.75)
    assert p_missing == 0.0
    assert calls[0] == (
        "/v1/load_lora_adapter",
        {"lora_name": "step1", "lora_path": "/project/outputs/x/step1"},
    )
    assert calls[1][1]["n"] == 2 and calls[1][1]["min_p"] == 0.2 and calls[1][1]["model"] == "step1"
    assert calls[4] == ("/v1/unload_lora_adapter", {"lora_name": "sft"})
    assert [c[0] for c in calls[5:]] == ["/v1/unload_lora_adapter", "/v1/load_lora_adapter"]


def test_container_path_rejects_path_outside_project(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        VllmServer("http://127.0.0.1:1").container_path(tmp_path / "x")
