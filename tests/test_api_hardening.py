"""Security and correctness fixes in the HTTP layer, plus the hybrid /search mode."""

import io
import json
import zipfile

import mongomock
import pytest
from fastapi.testclient import TestClient

import app.backend.api as api
import db
from app.backend.rag.routes import runtime
from app.backend.rag.store import no_vectors

client = TestClient(api.app)

SPOOFED_URLS = [
    "https://evil.example/?next=youtube.com/watch?v=abc12345",  # host appears only in the query string
    "https://youtube.com.evil.io/watch?v=abc12345",  # look-alike suffix
    "https://www.youtube.com@evil.io/watch?v=abc12345",  # credentials trick: host is evil.io
    "https://user:pw@www.youtube.com/watch?v=abc12345",  # embedded credentials
    "http://localhost:8000/watch?v=abc12345",
    "http://169.254.169.254/latest/meta-data/",
    "file:///etc/passwd",
    "javascript:alert(1)//youtube.com/watch?v=abc12345",
    "https://www.twitch.tv.evil.io/videos/123456",
    "https://www.youtube.com:8443/watch?v=abc12345",
    "https://www.youtube.com/watch?v=" + "a" * 5000,
]
GOOD_URLS = [
    "https://www.youtube.com/watch?v=abc12345",
    "https://youtu.be/abc12345",
    "https://www.youtube.com/shorts/abc12345",
    "https://www.twitch.tv/videos/123456789",
    "https://www.twitch.tv/somechannel/clip/FunnyClipSlug-abc123",
]


# ---------------------------------------------------------------- URL allow-list -------------------


def test_scrape_rejects_every_spoofed_host_and_accepts_real_video_urls():
    response = client.post("/scrape", json={"urls": SPOOFED_URLS + GOOD_URLS})
    body = response.json()
    assert body["valid"] == GOOD_URLS
    assert body["invalid"] == SPOOFED_URLS


def test_scrape_caps_the_number_of_urls():
    assert client.post("/scrape", json={"urls": ["https://youtu.be/abc12345"] * 101}).status_code == 422


# ---------------------------------------------------------------- ingestion entry points -----------


def test_ingest_start_rejects_non_video_urls_before_any_job_is_queued(monkeypatch):
    def forbidden(*_a, **_k):
        raise AssertionError("an invalid URL must never reach the job queue or Modal")

    monkeypatch.setattr(api, "queue_job", forbidden)
    for url in ("https://example.com/video", "http://169.254.169.254/", "https://youtube.com.evil.io/watch?v=abc12345"):
        response = client.post("/ingest/start", params={"source_url": url, "prompt": "cats"})
        assert response.status_code == 400, url


def test_ingest_start_validates_prompt_and_scale_bounds():
    url = "https://www.youtube.com/watch?v=abc12345"
    assert client.post("/ingest/start", params={"source_url": url, "prompt": ""}).status_code == 422
    assert client.post("/ingest/start", params={"source_url": url, "prompt": "x" * 501}).status_code == 422
    assert client.post("/ingest/start", params={"source_url": url, "prompt": "ok", "scale": 1000}).status_code == 422


def test_ingest_start_hides_internal_errors(monkeypatch):
    monkeypatch.setattr(api, "queue_job", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("mongodb://u:hunter2@host")))
    monkeypatch.setattr(api, "fail_job", lambda *a, **k: None)
    response = client.post(
        "/ingest/start", params={"source_url": "https://www.youtube.com/watch?v=abc12345", "prompt": "cats"}
    )
    assert response.status_code == 200 and response.json()["ok"] is False
    assert "hunter2" not in response.text


def test_dataset_create_caps_url_list_and_rejects_unsafe_entries(monkeypatch):
    assert client.post("/dataset/create", json={"prompt": "x", "urls": ["https://youtu.be/abc12345"] * 21}).status_code == 422

    class FakeModalFunction:
        class spawn:
            @staticmethod
            async def aio(url):
                return type("Call", (), {"object_id": "fc-1"})()

    monkeypatch.setattr(api.modal.Function, "from_name", staticmethod(lambda *a, **k: FakeModalFunction))
    monkeypatch.setattr(api, "queue_job", lambda *a, **k: None)
    monkeypatch.setattr(api, "attach_remote_job", lambda *a, **k: None)
    body = client.post(
        "/dataset/create",
        json={"prompt": "demo", "urls": ["https://www.youtube.com/watch?v=abc12345", "http://169.254.169.254/x"]},
    ).json()
    assert [j["status"] for j in body["jobs"]] == ["started", "rejected"]


# ---------------------------------------------------------------- legacy search hardening ----------


def _two_source_docs():
    return [
        {"_id": "a", "score": 0.9, "time": 5, "source": "https://www.youtube.com/watch?v=allowed1", "title": "A"},
        {"_id": "b", "score": 0.8, "time": 9, "source": "https://www.youtube.com/watch?v=OTHER001", "title": "B"},
    ]


def test_missing_atlas_filter_index_no_longer_leaks_other_sources(monkeypatch):
    monkeypatch.setattr(api, "embed_text", lambda _q: [1.0, 0.0])
    calls = []

    def fake_search(_vector, **kwargs):
        calls.append(kwargs)
        if kwargs.get("filter_query"):
            raise RuntimeError("Path 'source' needs to be indexed as filter")
        return _two_source_docs()

    monkeypatch.setattr(api, "search", fake_search)
    response = client.post(
        "/search",
        json={"query": "x", "allowed_sources": ["https://www.youtube.com/watch?v=allowed1"], "min_score": -1},
    )
    ids = [r["id"] for r in response.json()["results"]]
    assert ids == ["a"]  # the unfiltered retry is re-filtered in Python
    assert calls[0]["filter_query"] == {"source": {"$in": ["https://www.youtube.com/watch?v=allowed1"]}}


def test_search_projects_away_embedding_vectors(monkeypatch):
    monkeypatch.setattr(api, "embed_text", lambda _q: [1.0, 0.0])
    captured = {}
    monkeypatch.setattr(api, "search", lambda _v, **kw: captured.update(kw) or [])
    client.post("/search", json={"query": "x"})
    assert captured["projection"] == no_vectors()


def test_search_errors_do_not_leak_connection_strings(monkeypatch):
    monkeypatch.setattr(api, "embed_text", lambda _q: [1.0, 0.0])
    monkeypatch.setattr(api, "search", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("mongodb+srv://admin:hunter2@cluster")))
    response = client.post("/search", json={"query": "x"})
    assert response.json()["ok"] is False and "hunter2" not in response.text


# ---------------------------------------------------------------- hybrid search --------------------


@pytest.fixture
def demo_mode(monkeypatch):
    monkeypatch.setenv("SHOTSPOT_DEMO", "1")
    monkeypatch.setattr(runtime, "_demo_store", None)
    monkeypatch.setattr(runtime, "semantic", None)
    monkeypatch.setattr(runtime, "reranker", None)


def test_hybrid_search_returns_explainable_results(demo_mode):
    body = client.post("/search", json={"query": "parachute altitude", "mode": "hybrid", "top_k": 3}).json()
    assert body["ok"] and body["mode"] == "hybrid" and body["results"]
    top = body["results"][0]
    assert "parachute" in top["transcript"]
    assert top["matched_by"] == ["lexical"] and 0 < top["confidence"] <= 1
    assert top["score"] == top["confidence"]  # legacy clients read `score`
    assert top["start_seconds"] <= top["timestamp_seconds"] <= top["end_seconds"]
    assert body["retrieval"]["signals_used"] == ["lexical"]


def test_demo_mode_routes_legacy_modes_to_hybrid_instead_of_calling_modal(demo_mode, monkeypatch):
    monkeypatch.setattr(api, "embed_text", lambda _q: (_ for _ in ()).throw(AssertionError("must not embed in demo mode")))
    body = client.post("/search", json={"query": "mozzarella basil", "mode": "fused"}).json()
    assert body["ok"] and body["results"] and body["mode"] == "hybrid"


def test_hybrid_search_respects_source_filter(demo_mode):
    body = client.post(
        "/search",
        json={"query": "flour", "mode": "hybrid", "source_url": "https://demo.invalid/q3-product-keynote"},
    ).json()
    assert body["results"] == []


def test_hybrid_search_rejects_unknown_signals():
    assert client.post("/search", json={"query": "x", "mode": "hybrid", "signals": ["magic"]}).status_code == 422


def test_hybrid_search_reports_an_outage_as_503_not_an_empty_result(monkeypatch):
    monkeypatch.setattr(api, "embed_text", lambda _q: [1.0, 0.0])
    monkeypatch.setattr(api, "search", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("atlas down")))
    response = client.post("/search", json={"query": "x", "mode": "hybrid"})
    assert response.status_code == 503 and "atlas" not in response.text.lower()


def test_search_is_rate_limited(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_SEARCH", "2/min")
    monkeypatch.setattr(api, "embed_text", lambda _q: [1.0, 0.0])
    monkeypatch.setattr(api, "search", lambda *a, **k: [])
    codes = [client.post("/search", json={"query": "x"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


# ---------------------------------------------------------------- export ---------------------------


def test_export_omits_embedding_vectors(monkeypatch):
    collection = mongomock.MongoClient().db.frames
    collection.insert_one(
        {"title": "T", "source": "s", "time": 1, "embedding": [0.1] * 4, "visual_embedding": [0.2] * 4, "text_context": "hello"}
    )
    monkeypatch.setattr(api, "get_collection", lambda *a, **k: collection)
    response = client.get("/dataset/export")
    assert response.status_code == 200
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    doc = json.loads(archive.read([n for n in archive.namelist() if n.startswith("data/")][0]))
    assert doc["text_context"] == "hello" and "embedding" not in doc and "visual_embedding" not in doc


# ---------------------------------------------------------------- db layer -------------------------


class CapturingCollection:
    def __init__(self):
        self.pipeline = None

    def aggregate(self, pipeline):
        self.pipeline = pipeline
        return iter([])


def test_search_attaches_score_before_projection():
    coll = CapturingCollection()
    db.search([1.0, 0.0], collection=coll, projection=no_vectors())
    stages = [next(iter(stage)) for stage in coll.pipeline]
    assert stages == ["$vectorSearch", "$addFields", "$project"]
    assert coll.pipeline[2]["$project"] == no_vectors()


def test_inclusion_projection_cannot_drop_the_score():
    coll = CapturingCollection()
    db.search([1.0, 0.0], collection=coll, projection={"title": 1})
    assert coll.pipeline[-1]["$project"] == {"title": 1, "score": 1}


def test_vector_index_can_include_the_dedicated_text_embedding_field():
    default = db.vector_index_definition()
    assert all(f["path"] != "text_embedding" for f in default["fields"])
    extended = db.vector_index_definition(512, 384)
    text_field = next(f for f in extended["fields"] if f.get("path") == "text_embedding")
    assert text_field == {"type": "vector", "path": "text_embedding", "numDimensions": 384, "similarity": "cosine"}
    assert {"type": "filter", "path": "source"} in extended["fields"]


def test_projection_dict_is_never_shared_with_the_driver():
    """Regression: mongomock adds `_id: 1` to a projection it is handed. When that dict was a shared
    module constant, every later query lost its `_id` and merged distinct moments together."""
    first = no_vectors()
    first["_id"] = 1  # what a driver may do to the dict it receives
    assert "_id" not in no_vectors()
    collection = mongomock.MongoClient().db.frames
    collection.insert_one({"x": 1, "embedding": [1.0]})
    list(collection.find({}, no_vectors()))
    assert no_vectors() == {f: 0 for f in ("embedding", "visual_embedding", "transcript_embedding", "ocr_embedding", "text_embedding")}
