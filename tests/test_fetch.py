from __future__ import annotations

import gzip
import http.client
import socket

import pytest

from pokemon_tree.fetch import FetchError, Fetcher, NotFound, TokenBucket


class Response:
    def __init__(self, status: int, body: bytes = b"", headers: dict | None = None):
        self.status = status
        self._body = body
        self.headers = headers or {}

    def read(self) -> bytes:
        return self._body


class StubConnection:
    """Replays a scripted sequence of responses; an Exception in the script is raised."""

    def __init__(self, script: list):
        self.script = script
        self.requests: list[tuple[str, dict]] = []
        self.closed = 0

    def request(self, method, path, headers=None):
        self.requests.append((path, headers or {}))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        self._pending = step

    def getresponse(self):
        return self._pending

    def close(self):
        self.closed += 1


def factory_for(*scripts):
    """Hands out one StubConnection per script, in order. Keeps them for assertions."""
    made: list[StubConnection] = []
    remaining = list(scripts)

    def factory(host, timeout=None):
        conn = StubConnection(remaining.pop(0))
        made.append(conn)
        return conn

    factory.made = made
    return factory


@pytest.fixture(autouse=True)
def no_sleeping(monkeypatch):
    monkeypatch.setattr("pokemon_tree.fetch.time.sleep", lambda _: None)


def build(factory, **kwargs):
    return Fetcher("example.test", connection_factory=factory, rps=1e9, **kwargs)


def test_successful_get_returns_the_body():
    factory = factory_for([Response(200, b'{"name":"pikachu"}')])
    assert build(factory).get("/x") == b'{"name":"pikachu"}'


def test_gzip_responses_are_decoded():
    body = gzip.compress(b'{"name":"snorlax"}')
    factory = factory_for([Response(200, body, {"Content-Encoding": "gzip"})])
    assert build(factory).get("/x") == b'{"name":"snorlax"}'


def test_gzip_is_requested():
    factory = factory_for([Response(200, b"ok")])
    build(factory).get("/x")
    _, headers = factory.made[0].requests[0]
    assert headers["Accept-Encoding"] == "gzip"
    assert headers["User-Agent"].startswith("pokemon-tree/")


def test_429_is_retried_until_it_succeeds():
    factory = factory_for([Response(429), Response(429), Response(200, b"ok")])
    assert build(factory).get("/x") == b"ok"
    assert len(factory.made[0].requests) == 3


def test_500_is_retried():
    factory = factory_for([Response(503), Response(200, b"ok")])
    assert build(factory).get("/x") == b"ok"


def test_retries_are_bounded_by_max_attempts():
    factory = factory_for([Response(500)] * 3)
    with pytest.raises(FetchError, match="giving up after 3"):
        build(factory, max_attempts=3).get("/x")


def test_404_is_fatal_and_distinguishable():
    factory = factory_for([Response(404)])
    with pytest.raises(NotFound):
        build(factory).get("/x")


def test_bare_403_is_fatal():
    factory = factory_for([Response(403), Response(200, b"ok")])
    with pytest.raises(FetchError, match="HTTP 403"):
        build(factory).get("/x")


def test_403_with_a_rate_limit_header_is_retried():
    """This is how raw.githubusercontent signals throttling rather than denial."""
    factory = factory_for(
        [Response(403, headers={"X-RateLimit-Remaining": "0"}), Response(200, b"ok")]
    )
    assert build(factory).get("/x") == b"ok"


def test_retry_after_is_honoured(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr("pokemon_tree.fetch.time.sleep", slept.append)
    factory = factory_for([Response(429, headers={"Retry-After": "7"}), Response(200, b"ok")])
    assert build(factory).get("/x") == b"ok"
    assert 7.0 in slept


def test_an_absurd_retry_after_gives_up_rather_than_stalling():
    factory = factory_for([Response(503, headers={"Retry-After": "3600"})])
    with pytest.raises(FetchError, match="asked to back off"):
        build(factory).get("/x")


def test_backoff_grows_with_each_attempt(monkeypatch):
    monkeypatch.setattr("pokemon_tree.fetch.random.uniform", lambda lo, hi: hi)
    slept: list[float] = []
    monkeypatch.setattr("pokemon_tree.fetch.time.sleep", slept.append)
    factory = factory_for([Response(500)] * 4 + [Response(200, b"ok")])
    build(factory, max_attempts=5).get("/x")
    assert slept == [0.5, 1.0, 2.0, 4.0]


def test_transport_errors_drop_the_connection_and_retry():
    factory = factory_for(
        [socket.timeout("timed out")],
        [http.client.RemoteDisconnected("bye")],
        [Response(200, b"ok")],
    )
    assert build(factory).get("/x") == b"ok"
    assert factory.made[0].closed == 1
    assert len(factory.made) == 3


def test_map_reports_failures_per_path_without_raising():
    # One worker means one thread-local connection serving both paths.
    factory = factory_for([Response(200, b"a"), Response(404)])
    results = dict(build(factory).map(["/a", "/b"], workers=1))
    assert results["/a"] == b"a"
    assert isinstance(results["/b"], NotFound)


def test_close_releases_every_connection():
    factory = factory_for([Response(200, b"ok")])
    fetcher = build(factory)
    fetcher.get("/x")
    fetcher.close()
    assert factory.made[0].closed == 1


def test_token_bucket_limits_the_rate(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("pokemon_tree.fetch.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "pokemon_tree.fetch.time.sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    bucket = TokenBucket(2.0)
    for _ in range(6):
        bucket.take()
    # Two tokens are free at the start; the other four cost 1/rps each.
    assert clock[0] == pytest.approx(2.0)
