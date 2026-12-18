import pytest

from app.backend.rag import retrieval as r
from app.backend.rag.store import AtlasStore, InMemoryStore, no_vectors

V1 = "https://www.youtube.com/watch?v=video_one"
V2 = "https://www.youtube.com/watch?v=video_two"


def vec(*xs):
    return list(xs)


def make_docs():
    return [
        # id, source, time, transcript, ocr, vectors
        {"_id": "a1", "source": V1, "title": "Rocket Show", "time": 0, "text_context": "the rocket launch countdown begins", "ocr_text": "T-MINUS 10",
         "embedding": vec(1, 0, 0), "visual_embedding": vec(0.9, 0.1, 0), "transcript_embedding": vec(1, 0, 0), "ocr_embedding": vec(0.8, 0.2, 0)},
        {"_id": "a2", "source": V1, "title": "Rocket Show", "time": 5, "text_context": "the rocket launch countdown begins", "ocr_text": "",
         "embedding": vec(0.95, 0.05, 0), "visual_embedding": vec(0.85, 0.15, 0), "transcript_embedding": vec(1, 0, 0)},
        {"_id": "b1", "source": V1, "title": "Rocket Show", "time": 60, "text_context": "chefs prepare pizza dough with flour", "ocr_text": "FLOUR 500 G",
         "embedding": vec(0, 1, 0), "visual_embedding": vec(0, 1, 0), "transcript_embedding": vec(0, 1, 0), "ocr_embedding": vec(0, 1, 0)},
        {"_id": "c1", "source": V2, "title": "Kitchen", "time": 0, "text_context": "bake the pizza for ninety seconds", "ocr_text": "",
         "embedding": vec(0.1, 0.9, 0), "visual_embedding": vec(0.2, 0.8, 0), "transcript_embedding": vec(0.1, 0.9, 0)},
    ]


def clip_embed(query):
    q = query.lower()
    if "rocket" in q:
        return vec(1, 0, 0)
    if "pizza" in q:
        return vec(0, 1, 0)
    return vec(0, 0, 1)


def retriever(**kwargs):
    return r.HybridRetriever(InMemoryStore(make_docs()), clip_embed=clip_embed, **kwargs)


def test_hybrid_ranks_consensus_moment_first_and_reports_signals():
    result = retriever().retrieve("rocket launch countdown", top_k=3)
    assert result.hits[0].id == "a1"
    assert set(result.signals_used) >= {"fused", "visual", "transcript", "lexical"}
    assert "lexical" in result.hits[0].matched_by
    assert result.top_confidence > 0.5


def test_adjacent_frames_merge_into_one_moment_but_distant_ones_do_not():
    result = retriever().retrieve("rocket launch countdown", top_k=5)
    ids = [h.id for h in result.hits]
    assert "a2" not in ids  # absorbed by a1 (5 s apart, same video)
    moment = result.hits[0]
    assert {m[0] for m in moment.members} == {"a1", "a2"}
    assert (moment.start, moment.end) == (0, 10)
    assert "b1" in ids  # 60 s away -> separate moment


def test_same_timestamp_in_different_videos_is_not_merged():
    docs = make_docs()
    result = r.HybridRetriever(InMemoryStore(docs), clip_embed=clip_embed).retrieve("pizza", top_k=5)
    assert {h.source for h in result.hits} == {V1, V2}


def test_source_filter_is_enforced():
    result = retriever().retrieve("pizza", top_k=5, sources=[V2])
    assert result.hits and all(h.source == V2 for h in result.hits)


def test_failing_signal_degrades_gracefully_and_hides_error_details():
    class FlakyStore(InMemoryStore):
        def vector_search(self, vector, *, path, limit, sources=None):
            if path == "ocr_embedding":
                raise RuntimeError("mongodb://user:secret@host/internal-details")
            return super().vector_search(vector, path=path, limit=limit, sources=sources)

    result = r.HybridRetriever(FlakyStore(make_docs()), clip_embed=clip_embed).retrieve("rocket", top_k=3)
    assert result.hits
    assert "ocr" not in result.signals_used
    assert result.signal_errors == {"ocr": "RuntimeError"}
    assert "secret" not in str(result.signal_errors)


def test_clip_embedder_failure_leaves_lexical_signal_working():
    def broken(_q):
        raise TimeoutError("modal down")

    result = r.HybridRetriever(InMemoryStore(make_docs()), clip_embed=broken).retrieve("pizza dough flour", top_k=3)
    assert result.signals_used == ["lexical"]
    assert result.signal_errors["clip_embedding"] == "TimeoutError"
    assert result.hits[0].id == "b1"


def test_explicitly_requested_unavailable_signal_is_reported():
    result = r.HybridRetriever(InMemoryStore(make_docs())).retrieve("pizza", signals=["visual", "semantic", "bogus"])
    assert result.signal_errors == {
        "visual": "CLIP query embedder not configured",
        "semantic": "semantic embedder not enabled",
        "bogus": "unknown signal",
    }


def test_single_signal_ablation_runs_only_that_signal():
    result = retriever().retrieve("rocket", signals=["visual"])
    assert result.signals_used == ["visual"]


def test_semantic_signal_uses_its_own_embedder_and_vectors():
    class Sem:
        model_name = "fake"

        def embed_query(self, text):
            return vec(0, 1)

    docs = [
        {"_id": "s1", "source": V1, "title": "T", "time": 0, "text_context": "alpha", "text_embedding": vec(0, 1)},
        {"_id": "s2", "source": V1, "title": "T", "time": 100, "text_context": "beta", "text_embedding": vec(1, 0)},
    ]
    result = r.HybridRetriever(InMemoryStore(docs), semantic_embedder=Sem()).retrieve("anything", signals=["semantic"])
    assert result.hits[0].id == "s1"
    assert result.hits[0].raw["semantic"] == pytest.approx(1.0)


# ------------------------------- confidence ---------------------------------- #


def test_unanswerable_query_scores_low_confidence_and_answerable_scores_high():
    good = retriever().retrieve("rocket launch countdown")
    bad = retriever().retrieve("quantum chromodynamics lattice")
    assert good.top_confidence >= 0.6
    assert bad.top_confidence < RETRIEVAL_ABSTAIN
    assert bad.top_confidence < good.top_confidence


RETRIEVAL_ABSTAIN = r.RetrievalConfig().abstain_below


def test_lexical_only_corpus_confidence_reflects_query_term_coverage():
    store = InMemoryStore(make_docs())
    ret = r.HybridRetriever(store)  # no embedders at all (demo-like)
    full = ret.retrieve("pizza dough flour")
    partial = ret.retrieve("pizza submarine volcano")
    none = ret.retrieve("submarine volcano")
    assert full.top_confidence > partial.top_confidence > none.top_confidence
    assert none.hits == []  # nothing matches, nothing is invented


def test_confidence_is_bounded():
    result = retriever().retrieve("rocket launch countdown T-MINUS")
    assert all(0.0 <= h.confidence <= 1.0 for h in result.hits)


# ------------------------------- routing ------------------------------------- #


@pytest.mark.parametrize(
    "query,expected",
    [
        ('the slide that reads "67% of buyers"', "ocr"),
        ("what does the speaker say about revenue", "speech"),
        ("man wearing a red jacket holding a ball", "visual"),
        ("something unusual happening", "mixed"),
    ],
)
def test_route_query_types(query, expected):
    kind, weights = r.route_query(query)
    assert kind == expected
    assert all(w >= 1.0 for w in weights.values())


# ------------------------------- reranking ----------------------------------- #


def _hit(id_, text="", t=0):
    return r.Hit(id=id_, source=V1, title="T", time=t, transcript=text)


def test_reranker_only_permutes_slots_of_text_bearing_hits():
    class Rev:
        def score(self, query, passages):
            return [float(i) for i in range(len(passages))]  # later passages score higher

    hits = [_hit("t1", "text one"), _hit("visual", ""), _hit("t2", "text two"), _hit("t3", "text three")]
    out = r.rerank_hits("q", hits, Rev(), top_n=4)
    assert [h.id for h in out] == ["t3", "visual", "t2", "t1"]  # 'visual' kept slot 1


def test_reranker_failure_is_reported_not_raised():
    class Boom:
        def score(self, *_):
            raise ValueError("model missing")

    result = retriever(reranker=Boom()).retrieve("rocket launch countdown", top_k=3)
    assert result.hits and not result.reranked
    assert result.signal_errors["rerank"] == "ValueError"


# ------------------------------- Atlas adapter ------------------------------- #


def test_atlas_store_projects_vectors_away_and_passes_filter():
    seen = {}

    def fake_search(vector, **kwargs):
        seen.update(kwargs)
        return [{"_id": "x", "source": V1, "score": 0.9}]

    docs = AtlasStore(fake_search).vector_search([1.0], path="embedding", limit=5, sources=[V1])
    assert seen["projection"] == no_vectors()
    assert seen["filter_query"] == {"source": {"$in": [V1]}}
    assert seen["vector_path"] == "embedding" and seen["num_candidates"] >= 100
    assert len(docs) == 1


def test_atlas_filter_fallback_still_enforces_source_allow_list():
    calls = []

    def fake_search(vector, filter_query=None, **kwargs):
        calls.append(filter_query)
        if filter_query:
            raise RuntimeError("Path 'source' needs to be indexed as filter")
        return [{"_id": "ok", "source": V1}, {"_id": "leak", "source": V2}]

    docs = AtlasStore(fake_search).vector_search([1.0], path="embedding", limit=5, sources=[V1])
    assert calls[0] is not None and calls[1] is None  # retried without the DB filter...
    assert [d["_id"] for d in docs] == ["ok"]  # ...but the other video's frame is dropped in code


def test_atlas_other_errors_propagate():
    def fake_search(vector, **kwargs):
        raise RuntimeError("connection refused")

    with pytest.raises(RuntimeError):
        AtlasStore(fake_search).vector_search([1.0], path="embedding", limit=5, sources=[V1])
