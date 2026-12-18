"""scripts/backfill_text_embeddings.py against an in-memory MongoDB."""

import mongomock
import pytest

from app.backend.rag.embeddings import SEMANTIC_DIM
from scripts.backfill_text_embeddings import backfill


class FakeEmbedder:
    model_name = "fake-bge"

    def __init__(self):
        self.calls = []

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [[float(len(t) % 7)] * SEMANTIC_DIM for t in texts]


class MongomockCollection:
    """mongomock's bulk_write predates the newer pymongo UpdateOne signature; replay the ops one by one."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def bulk_write(self, operations, ordered=True):
        for op in operations:
            self._inner.update_one(op._filter, op._doc)


@pytest.fixture
def frames():
    coll = MongomockCollection(mongomock.MongoClient().db.frames)
    coll.insert_many(
        [
            {"_id": 1, "source": "a", "title": "T", "text_context": "shared transcript", "ocr_text": "", "embedding": [0.1]},
            {"_id": 2, "source": "a", "title": "T", "text_context": "shared transcript", "ocr_text": "", "embedding": [0.1]},
            {"_id": 3, "source": "b", "title": "U", "text_context": "another one", "ocr_text": "SLIDE", "embedding": [0.1]},
            {"_id": 4, "source": "b", "title": "", "text_context": "", "ocr_text": ""},
            {"_id": 5, "source": "b", "title": "V", "text_context": "done", "text_embedding": [0.0] * SEMANTIC_DIM},
        ]
    )
    return coll


def test_dry_run_counts_without_writing_or_loading_a_model(frames):
    stats = backfill(frames, embedder=None, dry_run=True)
    assert stats["frames_missing"] == 4 and stats["unique_texts"] == 2 and stats["frames_without_text"] == 1
    assert stats["frames_written"] == 0 and frames.count_documents({"text_embedding": {"$exists": True}}) == 1


def test_identical_texts_are_embedded_once_and_the_vector_is_shared(frames):
    embedder = FakeEmbedder()
    stats = backfill(frames, embedder, batch_size=1)
    assert stats["frames_written"] == 3
    assert sum(len(c) for c in embedder.calls) == 2  # "shared transcript" embedded once for frames 1 and 2
    one, two = frames.find_one({"_id": 1}), frames.find_one({"_id": 2})
    assert one["text_embedding"] == two["text_embedding"] and one["text_embedding_model"] == "fake-bge"
    assert "text_embedding" not in frames.find_one({"_id": 4})  # nothing to embed -> left alone


def test_backfill_is_resumable_and_idempotent(frames):
    backfill(frames, FakeEmbedder())
    again = FakeEmbedder()
    stats = backfill(frames, again)
    assert stats["frames_written"] == 0 and again.calls == []


def test_source_filter_and_limit(frames):
    stats = backfill(frames, FakeEmbedder(), source="a")
    assert stats["frames_written"] == 2 and frames.find_one({"_id": 3}).get("text_embedding") is None
    assert backfill(frames, FakeEmbedder(), limit=1)["frames_written"] == 1


def test_wrong_dimension_is_rejected_before_anything_is_written(frames):
    class Bad(FakeEmbedder):
        def embed_documents(self, texts):
            return [[0.0, 1.0] for _ in texts]

    with pytest.raises(RuntimeError):
        backfill(frames, Bad())
    assert frames.count_documents({"text_embedding": {"$exists": True}}) == 1
