"""Vector-store adapters.

`AtlasStore` wraps the existing ``db.search`` (MongoDB Atlas ``$vectorSearch``).
`InMemoryStore` implements the same interface for unit tests and for the
credential-free demo corpus.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Optional, Protocol

import numpy as np

# Frame documents carry up to five vectors (~10 KB of floats each in BSON). Retrieval
# never needs them back, so every query projects them away: this cuts the payload of a
# hybrid query (5 signals x 40 candidates) from megabytes to a few KB.
VECTOR_FIELDS = (
    "embedding",
    "visual_embedding",
    "transcript_embedding",
    "ocr_embedding",
    "text_embedding",
)


def no_vectors() -> dict:
    """A *fresh* exclusion projection per call.

    Never share one module-level dict with a database driver: some (mongomock, for one) add
    keys such as ``_id: 1`` to the projection they are given, which silently changed every
    later query that reused it.
    """
    return {field: 0 for field in VECTOR_FIELDS}


class Store(Protocol):
    def vector_search(
        self, vector: list[float], *, path: str, limit: int, sources: Optional[list[str]] = None
    ) -> list[dict]: ...

    def corpus_scan(self, sources: Optional[list[str]] = None) -> Optional[list[dict]]: ...


def _source_set(sources: Optional[Iterable[str]]) -> Optional[set[str]]:
    return set(sources) if sources else None


class AtlasStore:
    """Atlas Vector Search with a defensive source filter.

    The Atlas ``source`` filter requires the field to be declared as a ``filter`` field in
    the index. If it is not, the legacy code silently retried *without* the filter, which
    leaks results from other sources. Here the retry is followed by an in-process filter,
    so the allow-list is enforced either way.
    """

    def __init__(self, search_fn: Callable[..., list[dict]]):
        self._search = search_fn

    def vector_search(
        self, vector: list[float], *, path: str, limit: int, sources: Optional[list[str]] = None
    ) -> list[dict]:
        allowed = _source_set(sources)
        kwargs: dict[str, Any] = dict(
            top_k=limit,
            vector_path=path,
            projection=no_vectors(),
            num_candidates=max(limit * 10, 100),
        )
        filter_query = {"source": {"$in": sorted(allowed)}} if allowed else None
        try:
            docs = self._search(vector, filter_query=filter_query, **kwargs)
        except Exception as exc:  # noqa: BLE001 - only one error class is recoverable
            if allowed and "needs to be indexed as filter" in str(exc):
                docs = self._search(vector, filter_query=None, **kwargs)
            else:
                raise
        if allowed:
            docs = [d for d in docs if d.get("source") in allowed]
        return docs

    def corpus_scan(self, sources: Optional[list[str]] = None) -> Optional[list[dict]]:
        # Scanning a production collection per query is not acceptable; lexical
        # matching therefore only re-ranks the dense candidate pool on Atlas.
        return None


class InMemoryStore:
    """Cosine search over documents held in memory (tests, demo corpus)."""

    def __init__(self, docs: Iterable[dict]):
        self.docs = [dict(d) for d in docs]
        for index, doc in enumerate(self.docs):
            doc.setdefault("_id", f"mem-{index}")

    def vector_search(
        self, vector: list[float], *, path: str, limit: int, sources: Optional[list[str]] = None
    ) -> list[dict]:
        allowed = _source_set(sources)
        query = np.asarray(vector, dtype=np.float64)
        norm = np.linalg.norm(query) or 1.0
        scored: list[tuple[float, dict]] = []
        for doc in self.docs:
            if allowed and doc.get("source") not in allowed:
                continue
            candidate = doc.get(path)
            if candidate is None:
                continue
            vec = np.asarray(candidate, dtype=np.float64)
            denom = (np.linalg.norm(vec) or 1.0) * norm
            scored.append((float(vec @ query / denom), doc))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        out = []
        for score, doc in scored[:limit]:
            item = {k: v for k, v in doc.items() if k not in VECTOR_FIELDS}
            item["score"] = score
            out.append(item)
        return out

    def corpus_scan(self, sources: Optional[list[str]] = None) -> Optional[list[dict]]:
        allowed = _source_set(sources)
        return [
            {k: v for k, v in doc.items() if k not in VECTOR_FIELDS}
            for doc in self.docs
            if not allowed or doc.get("source") in allowed
        ]
