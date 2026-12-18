import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.backend.rag import ratelimit as rl


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_parse_rate():
    assert rl.parse_rate("20/min") == (20, 60.0)
    assert rl.parse_rate("5 / s") == (5, 1.0)
    with pytest.raises(ValueError):
        rl.parse_rate("fast")


def test_token_bucket_allows_burst_then_blocks_then_refills():
    clock = FakeClock()
    limiter = rl.TokenBucketLimiter(3, 60.0, clock=clock)
    assert [limiter.check("a")[0] for _ in range(3)] == [True, True, True]
    allowed, retry = limiter.check("a")
    assert not allowed and 15 < retry <= 20.0  # one token every 20 s
    assert limiter.check("b")[0]  # other clients are unaffected
    clock.now += 20.5
    assert limiter.check("a")[0]


def test_bucket_eviction_keeps_memory_bounded():
    clock = FakeClock()
    limiter = rl.TokenBucketLimiter(1, 1.0, clock=clock, max_keys=5)
    for i in range(5):
        limiter.check(f"k{i}")
    clock.now += 10
    limiter.check("new")
    assert len(limiter._buckets) <= 2


def _app():
    app = FastAPI()

    @app.get("/x", dependencies=[Depends(rl.rate_limited("unit", "2/min"))])
    def x():
        return {"ok": True}

    return TestClient(app)


def test_dependency_returns_429_with_retry_after(monkeypatch):
    rl.reset_limiters()
    monkeypatch.delenv("RATE_LIMIT_ENABLED", raising=False)
    client = _app()
    assert client.get("/x").status_code == 200
    assert client.get("/x").status_code == 200
    blocked = client.get("/x")
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    rl.reset_limiters()


def test_limiter_can_be_disabled(monkeypatch):
    rl.reset_limiters()
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "0")
    client = _app()
    assert all(client.get("/x").status_code == 200 for _ in range(10))
    rl.reset_limiters()


def test_forwarded_headers_ignored_unless_trusted(monkeypatch):
    rl.reset_limiters()
    monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)
    client = _app()
    # A client rotating X-Forwarded-For must NOT get a fresh bucket each time.
    statuses = [client.get("/x", headers={"X-Forwarded-For": f"1.2.3.{i}"}).status_code for i in range(4)]
    assert statuses == [200, 200, 429, 429]
    rl.reset_limiters()
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "1")
    statuses = [client.get("/x", headers={"X-Forwarded-For": f"1.2.3.{i}"}).status_code for i in range(4)]
    assert statuses == [200, 200, 200, 200]
    rl.reset_limiters()
