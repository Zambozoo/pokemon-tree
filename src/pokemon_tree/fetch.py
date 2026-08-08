"""Pooled HTTPS GETs with retry, exponential backoff with full jitter, and a rate ceiling."""

from __future__ import annotations

import gzip
import http.client
import logging
import random
import socket
import ssl
import threading
import time
import zlib
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime

log = logging.getLogger(__name__)

USER_AGENT = "pokemon-tree/0.1 (+https://github.com/PokeAPI/sprites)"
RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
RETRYABLE_EXC = (
    socket.timeout,
    ConnectionError,
    http.client.RemoteDisconnected,
    http.client.IncompleteRead,
    http.client.BadStatusLine,
    ssl.SSLError,
    OSError,
)
MAX_RETRY_AFTER = 60.0
MAX_BACKOFF = 30.0


class FetchError(Exception):
    pass


class NotFound(FetchError):
    pass


class TokenBucket:
    def __init__(self, rps: float) -> None:
        self._rate = rps
        self._capacity = max(rps, 1.0)
        self._tokens = self._capacity
        self._updated = time.monotonic()
        self._lock = threading.Lock()

    def take(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(
                    self._capacity, self._tokens + (now - self._updated) * self._rate
                )
                self._updated = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait = (1.0 - self._tokens) / self._rate
            time.sleep(wait)


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(int(value))
    except ValueError:
        pass
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError):
        return None


def _decode(headers, body: bytes) -> bytes:
    encoding = (headers.get("Content-Encoding") or "").lower()
    if encoding == "gzip":
        return gzip.decompress(body)
    if encoding == "deflate":
        return zlib.decompress(body, -zlib.MAX_WBITS)
    return body


class Fetcher:
    """One persistent connection per worker thread, reconnecting on error.

    urllib.request would open a fresh TLS connection per request; over ~1250
    requests that handshake cost dominates.
    """

    def __init__(
        self,
        host: str,
        *,
        rps: float = 20.0,
        timeout: float = 10.0,
        max_attempts: int = 5,
        connection_factory: Callable[..., http.client.HTTPSConnection] | None = None,
    ) -> None:
        self.host = host
        self.timeout = timeout
        self.max_attempts = max_attempts
        self._bucket = TokenBucket(rps)
        self._factory = connection_factory or http.client.HTTPSConnection
        self._local = threading.local()
        self._all: list[http.client.HTTPSConnection] = []
        self._all_lock = threading.Lock()

    def _connection(self) -> http.client.HTTPSConnection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._factory(self.host, timeout=self.timeout)
            self._local.conn = conn
            with self._all_lock:
                self._all.append(conn)
        return conn

    def _discard(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._local.conn = None

    def get(self, path: str) -> bytes:
        delay = 0.0
        last: Exception | None = None
        for attempt in range(self.max_attempts):
            if delay:
                time.sleep(delay)
            delay = min(MAX_BACKOFF, random.uniform(0.0, 0.5 * 2**attempt))
            self._bucket.take()
            try:
                conn = self._connection()
                conn.request(
                    "GET",
                    path,
                    headers={
                        "Host": self.host,
                        "User-Agent": USER_AGENT,
                        "Accept-Encoding": "gzip",
                        "Connection": "keep-alive",
                    },
                )
                response = conn.getresponse()
                # Always drain, otherwise the connection cannot be reused.
                body = response.read()
            except RETRYABLE_EXC as exc:
                self._discard()
                last = exc
                log.debug("%s%s: %r (attempt %d)", self.host, path, exc, attempt + 1)
                continue

            status = response.status
            if status == 200:
                return _decode(response.headers, body)
            if status == 404:
                raise NotFound(f"{self.host}{path}: 404")

            throttled = status in RETRYABLE_STATUS or (
                # raw.githubusercontent signals throttling this way; a bare 403 is fatal.
                status == 403
                and (
                    response.headers.get("Retry-After")
                    or response.headers.get("X-RateLimit-Remaining") == "0"
                )
            )
            if not throttled:
                raise FetchError(f"{self.host}{path}: HTTP {status}")

            last = FetchError(f"{self.host}{path}: HTTP {status}")
            hinted = _retry_after(response.headers.get("Retry-After"))
            if hinted is not None:
                if hinted > MAX_RETRY_AFTER:
                    raise FetchError(
                        f"{self.host}{path}: asked to back off {hinted:.0f}s, giving up"
                    )
                delay = hinted
            log.debug("%s%s: HTTP %d, retrying in %.1fs", self.host, path, status, delay)

        raise FetchError(f"{self.host}{path}: giving up after {self.max_attempts} attempts") from last

    def map(
        self, paths: Iterable[str], workers: int = 8
    ) -> Iterable[tuple[str, bytes | Exception]]:
        """Yield (path, body-or-exception) as results arrive. Never raises for a single path."""

        def one(path: str) -> tuple[str, bytes | Exception]:
            try:
                return path, self.get(path)
            except FetchError as exc:
                return path, exc

        with ThreadPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(one, paths)

    def close(self) -> None:
        with self._all_lock:
            connections, self._all = self._all, []
        for conn in connections:
            try:
                conn.close()
            except Exception:
                pass

    def __enter__(self) -> Fetcher:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
