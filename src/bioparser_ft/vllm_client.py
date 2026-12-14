"""HTTP client for an OpenAI-compatible vLLM server with runtime LoRA loading (stdlib only).

Used by scripts/vllm_predict.py, scripts/vllm_extract.py, and scripts/vllm_check.py against the
container launched by scripts/vllm_server.sh.
"""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import math
import os
import queue
import ssl
import time
import urllib.error
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


def _discover_host_root() -> Path:
    """Resolve repository/project root mounted at /project in the vLLM container (wheel-safe)."""
    if env_root := os.environ.get("BIOPARSER_PROJECT_ROOT"):
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    for candidate in (Path.cwd().resolve(), *Path.cwd().resolve().parents, *here.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


HOST_ROOT = _discover_host_root()
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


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
        max_retries: int = 3,
        retry_backoff: float = 1.0,
        max_pool_size: int = 16,
    ) -> None:
        self.url = _validate_server_url(url)
        self.timeout = timeout
        self.container_root = container_root
        self.api_key = api_key if api_key is not None else os.environ.get("VLLM_API_KEY") or None
        self.max_response_bytes = max_response_bytes
        self.max_retries = max(1, max_retries)
        self.retry_backoff = max(0.0, retry_backoff)
        parsed = urlsplit(self.url)
        self._scheme = parsed.scheme.lower()
        assert parsed.hostname is not None
        self._host = parsed.hostname
        self._port = parsed.port
        self._base_path = parsed.path.rstrip("/")
        self._ssl_context = ssl_context
        self._pool: queue.LifoQueue[http.client.HTTPConnection] = queue.LifoQueue(
            maxsize=max(1, max_pool_size)
        )

    def __enter__(self) -> VllmServer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close all idle keep-alive HTTP connections held by this client."""
        while True:
            try:
                conn = self._pool.get_nowait()
            except queue.Empty:
                return
            with contextlib.suppress(Exception):
                conn.close()

    def _new_conn(self, timeout: float) -> http.client.HTTPConnection:
        if self._scheme == "https":
            return http.client.HTTPSConnection(
                self._host, self._port, timeout=timeout, context=self._ssl_context
            )
        return http.client.HTTPConnection(self._host, self._port, timeout=timeout)

    def _acquire_conn(self, timeout: float) -> tuple[http.client.HTTPConnection, bool]:
        try:
            conn = self._pool.get_nowait()
        except queue.Empty:
            return self._new_conn(timeout), False
        conn.timeout = timeout
        if conn.sock is not None:
            with contextlib.suppress(OSError):
                conn.sock.settimeout(timeout)
        return conn, True

    def _release_conn(self, conn: http.client.HTTPConnection) -> None:
        try:
            self._pool.put_nowait(conn)
        except queue.Full:
            with contextlib.suppress(Exception):
                conn.close()

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        headers = {"Connection": "keep-alive", **(dict(extra) if extra else {})}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _read_bounded(self, response: http.client.HTTPResponse) -> bytes:
        data: bytes = response.read(self.max_response_bytes + 1)
        if len(data) > self.max_response_bytes:
            raise ValueError(f"{self.url}: response exceeded {self.max_response_bytes} bytes")
        return data

    def _retry_delay(self, attempt: int, retry_after: str | None = None) -> float:
        if retry_after:
            try:
                wait = float(retry_after.strip())
                if math.isfinite(wait) and wait >= 0:
                    return min(wait, 60.0)
            except ValueError:
                pass
        return float(self.retry_backoff * (2**attempt))

    def _send_once(
        self,
        method: str,
        path: str,
        body: bytes | None,
        headers: Mapping[str, str],
        timeout: float,
    ) -> tuple[int, bytes]:
        full_path = f"{self._base_path}{path}"
        full_url = self.url + path
        for _ in range(2):
            conn, reused = self._acquire_conn(timeout)
            try:
                conn.request(method, full_path, body=body, headers=dict(headers))
                resp = conn.getresponse()
                status = int(resp.status)
                if 300 <= status < 400:
                    loc = resp.getheader("Location") or ""
                    resp_headers = resp.headers
                    conn.close()
                    raise urllib.error.HTTPError(
                        full_url, status, f"refused redirect ({status}) to {loc}", resp_headers, None
                    )
                raw = self._read_bounded(resp)
                keep = not resp.will_close and (resp.getheader("Connection") or "").lower() != "close"
                if keep:
                    self._release_conn(conn)
                else:
                    conn.close()
                if status >= 400:
                    raise urllib.error.HTTPError(full_url, status, resp.reason, resp.headers, io.BytesIO(raw))
                return status, raw
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                ConnectionResetError,
                BrokenPipeError,
            ):
                with contextlib.suppress(Exception):
                    conn.close()
                if reused:
                    # Pooled keep-alive socket went stale on server side; retry once on a fresh connection.
                    continue
                raise
            except Exception:
                with contextlib.suppress(Exception):
                    conn.close()
                raise
        raise RuntimeError("unreachable")

    def _open_with_retries(
        self,
        method: str,
        path: str,
        body: bytes | None,
        headers: Mapping[str, str],
        *,
        timeout: float,
        retries: int | None = None,
    ) -> tuple[int, bytes]:
        attempts = max(1, self.max_retries if retries is None else retries)
        for attempt in range(attempts):
            try:
                return self._send_once(method, path, body, headers, timeout)
            except urllib.error.HTTPError as exc:
                if exc.code not in _RETRYABLE_STATUS or attempt == attempts - 1:
                    raise
                delay = self._retry_delay(attempt, exc.headers.get("Retry-After") if exc.headers else None)
                if delay > 0:
                    time.sleep(delay)
            except TimeoutError:
                raise
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, TimeoutError) or attempt == attempts - 1:
                    raise
                delay = self._retry_delay(attempt)
                if delay > 0:
                    time.sleep(delay)
            except (OSError, http.client.HTTPException):
                if attempt == attempts - 1:
                    raise
                delay = self._retry_delay(attempt)
                if delay > 0:
                    time.sleep(delay)
        raise RuntimeError("unreachable")

    def _get(self, path: str, *, timeout: float, retries: int | None = None) -> tuple[int, bytes]:
        return self._open_with_retries("GET", path, None, self._headers(), timeout=timeout, retries=retries)

    def _post(self, path: str, body: Mapping[str, Any]) -> Any:
        payload = json.dumps(body).encode("utf-8")
        _, raw = self._open_with_retries(
            "POST",
            path,
            payload,
            self._headers({"Content-Type": "application/json"}),
            timeout=self.timeout,
        )
        text = raw.decode("utf-8")
        return json.loads(text) if text.strip().startswith(("{", "[")) else text

    def wait(self, seconds: float = 900.0) -> None:
        """Wait until the server responds with HTTP 200 on /health."""
        end = time.monotonic() + seconds
        while True:
            try:
                status, _ = self._get("/health", timeout=10, retries=1)
                if status == 200:
                    return
            except (OSError, http.client.HTTPException):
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
