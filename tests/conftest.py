"""Shared test fixtures: isolate process-wide state (rate limiters, demo mode, RAG runtime)."""

import pytest

from app.backend.rag.ratelimit import reset_limiters


@pytest.fixture(autouse=True)
def _isolate_global_state(monkeypatch):
    monkeypatch.delenv("KAIROS_DEMO", raising=False)
    monkeypatch.delenv("SHOTSPOT_DEMO", raising=False)
    monkeypatch.delenv("RATE_LIMIT_ENABLED", raising=False)
    reset_limiters()
    yield
    reset_limiters()
