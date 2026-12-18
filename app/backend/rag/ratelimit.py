"""In-memory token-bucket rate limiting as a FastAPI dependency.

Limits are per client and per named bucket, configured through environment
variables (e.g. ``RATE_LIMIT_ASK=20/min``). State is per process: on a multi-machine
deployment each machine enforces its own budget, which is a deliberate trade-off for
a zero-dependency default (swap in Redis if you need a global limit).
"""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Callable, Optional

from fastapi import HTTPException, Request

_UNITS = {"s": 1.0, "sec": 1.0, "m": 60.0, "min": 60.0, "h": 3600.0, "hour": 3600.0}


def parse_rate(spec: str) -> tuple[int, float]:
    """'20/min' -> (20, 60.0). Raises ValueError for malformed specs."""
    match = re.fullmatch(r"\s*(\d+)\s*/\s*(s|sec|m|min|h|hour)\s*", spec or "", re.IGNORECASE)
    if not match:
        raise ValueError(f"Invalid rate spec {spec!r}; expected e.g. '20/min'")
    return int(match.group(1)), _UNITS[match.group(2).lower()]


class TokenBucketLimiter:
    def __init__(self, capacity: int, per_seconds: float, *, clock: Callable[[], float] = time.monotonic, max_keys: int = 10_000):
        if capacity < 1 or per_seconds <= 0:
            raise ValueError("capacity and per_seconds must be positive")
        self.capacity = float(capacity)
        self.refill_rate = capacity / per_seconds
        self._clock = clock
        self._max_keys = max_keys
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, float]:
        """Consume one token. Returns (allowed, retry_after_seconds)."""
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.refill_rate)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                allowed, retry = True, 0.0
            else:
                self._buckets[key] = (tokens, now)
                allowed, retry = False, (1.0 - tokens) / self.refill_rate
            if len(self._buckets) > self._max_keys:
                self._evict(now)
        return allowed, retry

    def _evict(self, now: float) -> None:
        # Drop buckets that have fully refilled: they carry no information.
        full_after = self.capacity / self.refill_rate
        for key in [k for k, (_, last) in self._buckets.items() if now - last > full_after]:
            self._buckets.pop(key, None)


_limiters: dict[tuple[str, str], TokenBucketLimiter] = {}
_limiters_lock = threading.Lock()


def get_limiter(name: str, default: str) -> Optional[TokenBucketLimiter]:
    if os.environ.get("RATE_LIMIT_ENABLED", "1").lower() in ("0", "false", "off", "no"):
        return None
    spec = os.environ.get(f"RATE_LIMIT_{name.upper()}", default)
    with _limiters_lock:
        limiter = _limiters.get((name, spec))
        if limiter is None:
            capacity, per_seconds = parse_rate(spec)
            limiter = _limiters[(name, spec)] = TokenBucketLimiter(capacity, per_seconds)
        return limiter


def reset_limiters() -> None:
    """Test helper."""
    with _limiters_lock:
        _limiters.clear()


def client_key(request: Request) -> str:
    """Best-effort client identity.

    Forwarded-for headers are trivially spoofable unless a trusted proxy sets them, so
    they are only honoured when TRUST_PROXY_HEADERS=1 (set it on Fly.io/Vercel).
    """
    if os.environ.get("TRUST_PROXY_HEADERS", "0").lower() in ("1", "true", "yes"):
        fly = request.headers.get("fly-client-ip")
        if fly:
            return fly.strip()
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def rate_limited(name: str, default: str):
    """FastAPI dependency factory: ``Depends(rate_limited("ask", "20/min"))``."""

    def dependency(request: Request) -> None:
        limiter = get_limiter(name, default)
        if limiter is None:
            return
        allowed, retry_after = limiter.check(f"{name}:{client_key(request)}")
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please slow down.",
                headers={"Retry-After": str(max(1, int(retry_after + 0.999)))},
            )

    return dependency
