"""HTTP client for an OpenAI-compatible vLLM server with runtime LoRA loading (stdlib only).

Used by scripts/vllm_predict.py, scripts/vllm_extract.py, and scripts/vllm_check.py against the
container launched by scripts/vllm_server.sh.
"""

from __future__ import annotations

import json
import math
import os
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

HOST_ROOT = (
    Path(__file__).resolve().parents[2]
)  # Project root mounted at /project inside the server container
MAX_RESPONSE_BYTES = 64 * 1024 * 1024


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse 3xx redirects so a compromised or misconfigured endpoint cannot redirect requests."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(
            req.full_url, code, f"refused redirect ({code}) to {newurl}", headers, fp
        )


def _validate_server_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if not cleaned or any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F for c in cleaned):
        raise ValueError(f"vLLM server URL contains whitespace or control characters: {url!r}")
    parsed = urlsplit(cleaned)
    if (
        parsed.scheme.lower() not in ("http", "https")
        or not parsed.hostname
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            f"vLLM server URL must use http:// or https:// with a host (no query/fragment): {url!r}"
        )
    return cleaned


@dataclass(frozen=True)
class Sample:
    text: str
    tokens: list[int]
    cut: bool  # True when generation stopped at max_tokens (finish_reason == "length")
    token_logprobs: tuple[float, ...] = ()


class VllmServer:
    """Minimal stdlib-only client for vLLM's completions, health, and runtime LoRA endpoints."""

    def __init__(
        self,
        url: str,
        timeout: float = 3600.0,
        container_root: str = "/project",
        *,
        api_key: str | None = None,
        ssl_context: ssl.SSLContext | None = None,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> None:
        self.url = _validate_server_url(url)
        self.timeout = timeout
        self.container_root = container_root
        self.api_key = api_key if api_key is not None else os.environ.get("VLLM_API_KEY") or None
        self.max_response_bytes = max_response_bytes
        handlers: list[urllib.request.BaseHandler] = [
            urllib.request.HTTPHandler(),
            urllib.request.HTTPSHandler(context=ssl_context),
            urllib.request.HTTPErrorProcessor(),
            urllib.request.HTTPDefaultErrorHandler(),
            _NoRedirectHandler(),
        ]
        self._opener = urllib.request.OpenerDirector()
        for handler in handlers:
            self._opener.add_handler(handler)

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        headers = dict(extra or {})
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _read_bounded(self, response: Any) -> bytes:
        data: bytes = response.read(self.max_response_bytes + 1)
        if len(data) > self.max_response_bytes:
            raise ValueError(f"{self.url}: response exceeded {self.max_response_bytes} bytes")
        return data

    def _get(self, path: str, *, timeout: float) -> tuple[int, bytes]:
        request = urllib.request.Request(self.url + path, headers=self._headers(), method="GET")
        with self._opener.open(request, timeout=timeout) as response:
            return int(response.status), self._read_bounded(response)

    def _post(self, path: str, body: Mapping[str, Any]) -> Any:
        request = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode(),
            headers=self._headers({"Content-Type": "application/json"}),
            method="POST",
        )
        with self._opener.open(request, timeout=self.timeout) as response:
            text = self._read_bounded(response).decode("utf-8")
        return json.loads(text) if text.strip().startswith(("{", "[")) else text

    def wait(self, seconds: float = 900.0) -> None:
        """Wait until the server responds with HTTP 200 on /health."""
        end = time.monotonic() + seconds
        while True:
            try:
                status, _ = self._get("/health", timeout=10)
                if status == 200:
                    return
            except OSError:
                pass
            if time.monotonic() > end:
                raise TimeoutError(f"{self.url}: no answer on /health in {seconds} s")
            time.sleep(5)

    def container_path(self, path: Path) -> str:
        """Translate a path under the repository root into its path inside the server container."""
        return f"{self.container_root}/{path.resolve().relative_to(HOST_ROOT).as_posix()}"

    def _model_list(self) -> list[dict[str, Any]]:
        _, data = self._get("/v1/models", timeout=60)
        return list(json.loads(data)["data"])

    def models(self) -> list[str]:
        """Return the IDs of the base model and all loaded LoRA adapters."""
        return [m["id"] for m in self._model_list()]

    def base_model(self) -> str:
        """Return the ID of the base model served by vLLM (the entry without a parent)."""
        bases = [str(m["id"]) for m in self._model_list() if not m.get("parent")]
        if len(bases) != 1:
            raise RuntimeError(f"{self.url}: not one base model: {bases}")
        return bases[0]

    def load_adapter(self, name: str, path: Path) -> None:
        """Load a LoRA adapter under `name`, replacing any stale adapter with the same name."""
        if name in self.models():
            self.unload_adapter(name)
        self._post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": self.container_path(path)})

    def unload_adapter(self, name: str) -> None:
        self._post("/v1/unload_lora_adapter", {"lora_name": name})

    def first_token_probability(self, model: str, prompt: list[int], token: str) -> float:
        """Return the probability of `token` as the first generated token from the top-20 logprobs."""
        reply = self._post(
            "/v1/completions",
            {"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0, "logprobs": 20},
        )
        top = reply["choices"][0]["logprobs"]["top_logprobs"][0]
        return math.exp(top[token]) if token in top else 0.0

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
        top_p: float = 1.0,
        logit_bias: Mapping[int, float] | None = None,
        return_logprobs: bool = False,
    ) -> list[Sample]:
        """Generate `n` completions for token IDs `prompt`."""
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "n": n,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "seed": seed,
            "return_token_ids": True,
            "skip_special_tokens": True,
        }
        if min_p > 0:
            body["min_p"] = min_p
        if logit_bias:
            body["logit_bias"] = {str(token): bias for token, bias in logit_bias.items()}
        if return_logprobs:
            body["logprobs"] = 1
        reply = self._post("/v1/completions", body)
        out = []
        for choice in sorted(reply["choices"], key=lambda c: c["index"]):
            tokens = choice.get("token_ids") or []
            raw_lps = (choice.get("logprobs") or {}).get("token_logprobs") or []
            token_lps = tuple(float(lp) if lp is not None else 0.0 for lp in raw_lps)
            out.append(
                Sample(
                    text=choice["text"],
                    tokens=list(tokens),
                    cut=choice.get("finish_reason") == "length",
                    token_logprobs=token_lps,
                )
            )
        return out
