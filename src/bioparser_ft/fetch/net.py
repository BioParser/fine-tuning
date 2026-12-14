"""This module does polite HTTP requests. It has these functions:

- a rate limit for each host, also when many threads send requests at the same time
- a limit for the number of open requests to each host
- a new request after a temporary error
- a cache on the disk for the API answers
- a size limit for downloads
"""

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import os
import re
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpcore
import httpx

from .. import __version__

# Many publisher sites refuse clients that are not browsers, also for open-access pages.
# For this reason, web requests (not API requests) identify as a desktop browser.
BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
)
WEB_HEADERS = {
    "User-Agent": BROWSER_UA,
    "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_PDF_BYTES = 150 * 1024 * 1024
MAX_JSON_BYTES = 16 * 1024 * 1024
# httpx limits the time of each read, not the time of the full body. A server that sends one byte
# every 25 seconds can keep a worker for days. This is the limit for the full body.
MAX_DOWNLOAD_SECONDS = 300.0
MAX_JSON_SECONDS = 60.0
# The minimum time in seconds between the starts of two requests to one host. The API values are
# below the published limits of the services. All other hosts (the publishers and the
# repositories) use the `delay` value, 1 second by default.
HOST_DELAYS = {
    "api.crossref.org": 0.2,
    "api.openalex.org": 0.2,
    "api.unpaywall.org": 0.2,
    "www.ebi.ac.uk": 0.2,
    "api.datacite.org": 0.2,
    "api.semanticscholar.org": 1.1,  # The shared pool of Semantic Scholar gives 1 request each second
    "api.core.ac.uk": 1.0,
    # doi.org only sends redirects. The publisher after the redirect has its own rate limit.
    "doi.org": 0.2,
    "dx.doi.org": 0.2,
}
RESOLVERS = {"doi.org", "dx.doi.org"}
MAX_PER_HOST = 2  # The maximum number of open requests to the first host of a URL at the same time


_NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")
_SENSITIVE_REDIRECT_HEADERS = ("x-api-key", "api-key", "authorization", "proxy-authorization")


class _SSRFRefusedError(httpx.ConnectError):
    """Raised when a host or resolved IP is blocked by the SSRF policy (never retried)."""


class _PinnedSSRFError(httpcore.ConnectError):
    """Raised by _PinnedPublicBackend when DNS resolution yields a non-public IP (never retried)."""


def _is_ssrf_error(exc: BaseException) -> bool:
    return (
        isinstance(exc, (_SSRFRefusedError, _PinnedSSRFError))
        or isinstance(exc.__cause__, _PinnedSSRFError)
        or isinstance(exc.__context__, _PinnedSSRFError)
    )


def host_of(url: httpx.URL) -> str:
    return url.host if url.port is None else f"{url.host}:{url.port}"


def is_public_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only for globally routable unicast IP addresses.

    Rejects loopback, private, link-local, multicast, reserved, unspecified, RFC 6052/8215 NAT64
    prefixes, and IPv6 transition encodings wrapping non-public IPv4 addresses.
    """
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return is_public_ip(addr.ipv4_mapped)
        if addr in _NAT64_WELL_KNOWN or addr in _NAT64_LOCAL:
            return False
        if addr.sixtofour is not None and not is_public_ip(addr.sixtofour):
            return False
        if addr.teredo is not None and not all(is_public_ip(part) for part in addr.teredo):
            return False
    return bool(
        addr.is_global
        and not (
            addr.is_multicast
            or addr.is_reserved
            or addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_unspecified
            or getattr(addr, "is_site_local", False)
        )
    )


def resolve_public_ips(host: str) -> list[str]:
    """Resolve `host` and return all unique IP strings if and only if every IP is public.

    Fails closed (returns []) on empty host, DNS errors, empty results, or any non-public IP.
    """
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if not cleaned:
        return []
    try:
        literal = ipaddress.ip_address(cleaned.split("%", 1)[0])
    except ValueError:
        literal = None
    if literal is not None:
        return [str(literal)] if is_public_ip(literal) else []
    try:
        ascii_host = cleaned.encode("idna").decode("ascii")
        infos = socket.getaddrinfo(ascii_host, None, proto=socket.IPPROTO_TCP)
    except (OSError, UnicodeError):
        return []
    if not infos:
        return []
    resolved: list[str] = []
    seen: set[str] = set()
    for info in infos:
        raw_ip = str(info[4][0]).split("%", 1)[0]
        try:
            addr = ipaddress.ip_address(raw_ip)
        except ValueError:
            return []
        if not is_public_ip(addr):
            return []
        ip_str = str(addr)
        if ip_str not in seen:
            seen.add(ip_str)
            resolved.append(ip_str)
    return resolved


def is_public_host(host: str) -> bool:
    """Return True if `host` resolves exclusively to globally routable public unicast IP addresses.

    Fails closed on DNS errors or empty answers so proxy/internal hostnames cannot bypass SSRF guards.
    """
    return bool(resolve_public_ips(host))


def is_public_url(
    url: str, *, allow_private: bool = False, schemes: tuple[str, ...] = ("http", "https")
) -> bool:
    """Validate that `url` uses an allowed scheme with a host permitted by the SSRF policy."""
    if not url or any(ord(c) < 0x20 or ord(c) == 0x7F for c in url):
        return False
    # Reject backslashes before query/fragment to prevent WHATWG vs RFC 3986 authority differentials.
    authority_and_path = url.split("#", 1)[0].split("?", 1)[0]
    if "\\" in authority_and_path:
        return False
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.scheme.lower() not in schemes or not parts.hostname:
        return False
    return True if allow_private else is_public_host(parts.hostname)


class _PinnedPublicBackend(httpcore.SyncBackend):
    """Resolve DNS once at connect time, verify every IP is public, and dial the pinned IP literal."""

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.NetworkStream:
        ips = resolve_public_ips(host)
        if not ips:
            raise _PinnedSSRFError(f"refused: {host} is not a public address")
        last_exc: Exception | None = None
        for ip in ips:
            try:
                return super().connect_tcp(
                    ip,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc


class _PinnedPublicTransport(httpx.HTTPTransport):
    """HTTPTransport backed by _PinnedPublicBackend to eliminate DNS rebinding (TOCTOU)."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs["trust_env"] = False
        super().__init__(**kwargs)
        ssl_context = getattr(self._pool, "_ssl_context", None)
        self._pool = httpcore.ConnectionPool(
            ssl_context=ssl_context,
            max_connections=100,
            max_keepalive_connections=20,
            keepalive_expiry=5.0,
            http1=True,
            http2=False,
            network_backend=_PinnedPublicBackend(),
        )


def _same_origin(a: httpx.URL, b: httpx.URL) -> bool:
    return a.scheme == b.scheme and a.host == b.host and a.port == b.port


def _is_https_upgrade(src: httpx.URL, dst: httpx.URL) -> bool:
    return (
        src.scheme == "http"
        and dst.scheme == "https"
        and src.host == dst.host
        and src.port in (None, 80)
        and dst.port in (None, 443)
    )


class _SafeHttpClient(httpx.Client):
    """httpx.Client that also strips custom API key headers on cross-origin redirects."""

    def _redirect_headers(self, request: httpx.Request, url: httpx.URL, method: str) -> httpx.Headers:
        headers = super()._redirect_headers(request, url, method)
        if not _same_origin(request.url, url) and not _is_https_upgrade(request.url, url):
            for name in _SENSITIVE_REDIRECT_HEADERS:
                headers.pop(name, None)
        return headers


@dataclass
class Fetched:
    url: str  # The last URL after all redirects
    status: int
    content_type: str
    body: bytes


class PoliteClient:
    """An HTTP client for many threads. All threads share the rate limits, the cache and the cookies."""

    def __init__(
        self,
        *,
        email: str | None = None,
        cache_dir: Path | None = None,
        delay: float = 1.0,
        timeout: float = 30.0,
        refresh: bool = False,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_per_host: int = MAX_PER_HOST,
    ):
        self.email = email
        self.cache_dir = cache_dir
        self.delay = delay
        self.refresh = refresh
        self.max_per_host = max_per_host
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next: dict[str, float] = {}  # The earliest start time of the next request to each host
        self._server_delay: dict[str, float] = {}  # From the rate-limit headers of the server
        self._slots: dict[str, threading.BoundedSemaphore] = {}
        ua = f"bioparser-ft-fetch/{__version__}" + (f" (mailto:{email})" if email else "")
        self.api_headers = {"User-Agent": ua, "Accept": "application/json"}
        # One client has one cookie jar. For this reason, the PDF request sends the cookies of the
        # landing page. The connection pool and the cookie jar of httpx have locks for threads.
        hooks: list[Callable[[httpx.Request], None]] = [self._before_request]
        if transport is None:  # The real network. The tests use a mock transport and no DNS.
            hooks.insert(0, self._refuse_internal_host)
            effective_transport: httpx.BaseTransport = _PinnedPublicTransport()
        else:
            effective_transport = transport
        self.http = _SafeHttpClient(
            follow_redirects=True,
            max_redirects=10,
            timeout=httpx.Timeout(timeout, connect=10.0),
            transport=effective_transport,
            trust_env=False,
            # The hooks run before each request and before each redirect. For this reason, the rate
            # limit of a publisher and the address check also apply to the requests through doi.org.
            event_hooks={"request": hooks},
        )

    def close(self) -> None:
        self.http.close()

    # ------------------------------------------------------------------ rate limits
    def delay_for(self, host: str) -> float:
        # An API host always uses its own value. With min(HOST_DELAYS[host], delay), a small --delay
        # also made the APIs faster, for example 10 requests each second to Semantic Scholar.
        base = HOST_DELAYS.get(host, self.delay)
        return max(base, self._server_delay.get(host, 0.0))

    def _before_request(self, request: httpx.Request) -> None:
        self._throttle(host_of(request.url))

    def _refuse_internal_host(self, request: httpx.Request) -> None:
        if request.url.scheme not in ("http", "https") or not is_public_host(request.url.host):
            raise _SSRFRefusedError(f"refused: {request.url.host} is not a public address", request=request)

    def _throttle(self, host: str) -> None:
        """Wait for the next free start time of the host.

        Each thread reserves its own start time. For this reason, two threads do not start
        requests to one host at the same moment.
        """
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next.get(host, 0.0))
            self._next[host] = start + self.delay_for(host)
        if start > now:
            self._sleep(start - now)

    def _pause_host(self, host: str, seconds: float) -> None:
        """Stop all requests to the host for some seconds, for example after an HTTP 429 answer."""
        with self._lock:
            self._next[host] = max(self._next.get(host, 0.0), time.monotonic() + seconds)

    def _slot(self, host: str) -> contextlib.AbstractContextManager[object]:
        if host in RESOLVERS:
            return contextlib.nullcontext()  # A redirect is fast: the publisher limits the open requests
        with self._lock:
            if host not in self._slots:
                self._slots[host] = threading.BoundedSemaphore(self.max_per_host)
            return self._slots[host]

    def _note_rate_limit(self, host: str, headers: httpx.Headers) -> None:
        """Obey the rate limit that the server gives, for example Crossref: 50 requests in 1 second."""
        limit = headers.get("x-rate-limit-limit", "").strip()
        interval = re.fullmatch(r"(\d+(?:\.\d+)?)s?", headers.get("x-rate-limit-interval", "").strip())
        if limit.isdigit() and int(limit) > 0 and interval:
            with self._lock:
                self._server_delay[host] = float(interval.group(1)) / int(limit)

    # ------------------------------------------------------------------ internal functions
    def _request_bounded(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        attempts: int = 3,
        max_bytes: int = MAX_JSON_BYTES,
        max_seconds: float = MAX_JSON_SECONDS,
    ) -> tuple[int, httpx.URL, bytes] | None:
        try:
            if urlsplit(url).scheme.lower() not in ("http", "https"):
                return None
            host = host_of(httpx.URL(url))
        except (ValueError, httpx.InvalidURL):
            return None
        for attempt in range(attempts):
            try:
                with (
                    self._slot(host),
                    self.http.stream("GET", url, params=params, headers=headers) as resp,
                ):
                    final = host_of(resp.url)  # The host after the redirects
                    self._note_rate_limit(final, resp.headers)
                    if resp.status_code in RETRY_STATUS and attempt < attempts - 1:
                        retry_after = resp.headers.get("Retry-After", "")
                        wait = float(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1)
                        self._pause_host(final, min(wait, 60.0))  # All threads wait, not only this thread
                        continue
                    deadline = time.monotonic() + max_seconds
                    chunks, size = [], 0
                    for chunk in resp.iter_bytes():
                        size += len(chunk)
                        if size > max_bytes or time.monotonic() > deadline:
                            return None
                        chunks.append(chunk)
                    return resp.status_code, resp.url, b"".join(chunks)
            except httpx.HTTPError as exc:
                if _is_ssrf_error(exc) or attempt == attempts - 1:
                    return None
                self._sleep(2 ** (attempt + 1))
                continue
        return None

    def _cache_path(self, url: str, params: dict[str, Any] | None) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.sha256(
            json.dumps([url, sorted((params or {}).items())], default=str).encode()
        ).hexdigest()
        return self.cache_dir / "api" / f"{key[:2]}" / f"{key}.json"

    # ------------------------------------------------------------------ public functions
    def get_json(
        self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None
    ) -> Any | None:
        """Send a GET request to a JSON API.

        Return None for a 404 answer or an error. The cache keeps the 200 and 404 answers.
        """
        path = self._cache_path(url, params)
        if path and path.exists() and not self.refresh:
            try:
                return json.loads(path.read_text(encoding="utf-8"))["data"]
            except (OSError, ValueError, KeyError, RecursionError):
                pass  # A damaged cache file: send the request again
        got = self._request_bounded(url, params=params, headers={**self.api_headers, **(headers or {})})
        if got is None:
            return None  # A temporary problem or oversized body: do not keep it in the cache
        status, final_url, body = got
        if status not in (200, 404):
            return None
        data = None
        if status == 200:
            try:
                data = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, ValueError, RecursionError):
                return None
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
            # Do not write the API key to the disk. The URL in the file is only for persons to read.
            stored_url = final_url.copy_remove_param("api_key")
            tmp.write_text(json.dumps({"url": str(stored_url), "data": data}), encoding="utf-8")
            tmp.replace(path)  # An atomic write: other threads read the old file or the new file
        return data

    def get_web(
        self,
        url: str,
        *,
        referer: str | None = None,
        max_bytes: int = MAX_PDF_BYTES,
        max_seconds: float = MAX_DOWNLOAD_SECONDS,
    ) -> Fetched | None:
        """Send a GET request like a browser, for landing pages and PDF files.

        The answer comes as a stream. The function stops when the answer is larger than max_bytes,
        or when the body takes more than max_seconds.
        """
        try:
            if urlsplit(url).scheme.lower() not in ("http", "https"):
                return None
            host = host_of(httpx.URL(url))
        except (ValueError, httpx.InvalidURL):
            return None
        headers = dict(WEB_HEADERS)
        if referer:
            headers["Referer"] = referer
        attempts = 3
        for attempt in range(attempts):
            try:
                # The request hook does the rate limit of each host, also after a redirect
                with self._slot(host), self.http.stream("GET", url, headers=headers) as resp:
                    final = host_of(resp.url)
                    self._note_rate_limit(final, resp.headers)
                    if resp.status_code in RETRY_STATUS and attempt < attempts - 1:
                        retry_after = resp.headers.get("Retry-After", "")
                        wait = float(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1)
                        self._pause_host(final, min(wait, 60.0))
                        continue
                    deadline = time.monotonic() + max_seconds
                    chunks, size = [], 0
                    for chunk in resp.iter_bytes():
                        size += len(chunk)
                        if size > max_bytes or time.monotonic() > deadline:
                            return None
                        chunks.append(chunk)
                    return Fetched(
                        url=str(resp.url),
                        status=resp.status_code,
                        content_type=resp.headers.get("content-type", "").split(";")[0].strip().lower(),
                        body=b"".join(chunks),
                    )
            except httpx.HTTPError as exc:
                if _is_ssrf_error(exc) or attempt == attempts - 1:
                    return None
                self._sleep(2 ** (attempt + 1))
        return None
