"""FastAPI wiring for the RAG layer: POST /ask, GET /pipeline/info, hybrid /search backend."""

from __future__ import annotations

import os
import threading
import uuid
from typing import Any, Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Path, Request

from . import demo
from .embeddings import EMBEDDING_CATALOG, get_semantic_embedder, semantic_status
from .entailment import EntailmentChecker, entailment_status, get_entailment_checker
from .generation import AnthropicLLM, LLMClient, get_llm
from . import evalreport, injection_model
from .feedback import REASONS, AnswerLog, FeedbackLog, FeedbackUnavailable, UnknownRequest, feedback_enabled
from .guardrails import GUARDRAIL_POLICY, check_query
from .media import pretty_time, source_link, thumbnail_url
from .memory import SESSION_ID_PATTERN, ConversationMemory, MemoryConfig
from .ratelimit import rate_limited
from .retrieval import ALL_SIGNALS, HybridRetriever, RetrievalConfig, get_reranker
from .schemas import AskRequest, AskResponse, FeedbackRequest
from .service import AskService, RetrievalUnavailable
from .store import AtlasStore, Store

router = APIRouter()
_UNSET: Any = object()


class Runtime:
    """Lazily-built singletons. Tests (and api.py) override attributes directly."""

    def __init__(self) -> None:
        self.clip_embed: Optional[Callable[[str], list[float]]] = None
        self.search_fn: Optional[Callable[..., list[dict]]] = None
        self.store: Optional[Store] = None  # explicit override (tests)
        self.llm: Any = _UNSET
        self.semantic: Any = _UNSET
        self.reranker: Any = _UNSET
        self.entailment: Any = _UNSET
        self.memory: Any = _UNSET
        self.answers: Any = _UNSET
        self.feedback: Any = _UNSET
        self.config = RetrievalConfig()
        self._demo_store: Optional[Store] = None
        self._lock = threading.Lock()

    def get_llm(self) -> Optional[LLMClient]:
        if self.llm is _UNSET:
            self.llm = get_llm()
        return self.llm

    def get_semantic(self):
        if self.semantic is _UNSET:
            self.semantic = get_semantic_embedder()
        return self.semantic

    def get_reranker(self):
        if self.reranker is _UNSET:
            self.reranker = get_reranker()
        return self.reranker

    def get_entailment(self) -> Optional[EntailmentChecker]:
        if self.entailment is _UNSET:
            self.entailment = get_entailment_checker()
        return self.entailment

    def get_memory(self) -> ConversationMemory:
        if self.memory is _UNSET:
            self.memory = ConversationMemory(config=MemoryConfig.from_env())
        self.memory.llm = self.get_llm()  # only used for MEMORY_REWRITE=llm; follows test/runtime overrides
        return self.memory

    def get_answers(self) -> AnswerLog:
        if self.answers is _UNSET:
            self.answers = AnswerLog()
        return self.answers

    def get_feedback(self) -> FeedbackLog:
        if self.feedback is _UNSET:
            self.feedback = FeedbackLog(self.get_answers())
        return self.feedback

    def get_store(self) -> Store:
        if self.store is not None:
            return self.store
        if demo.demo_enabled():
            with self._lock:
                if self._demo_store is None:
                    self._demo_store = demo.build_demo_store(self.get_semantic())
            return self._demo_store
        if self.search_fn is None:
            raise RuntimeError("search function not configured")
        return AtlasStore(lambda *a, **k: self.search_fn(*a, **k))  # type: ignore[misc]

    def make_retriever(self) -> HybridRetriever:
        in_demo = demo.demo_enabled() and self.store is None
        return HybridRetriever(
            self.get_store(),
            clip_embed=None if in_demo else self.clip_embed,
            semantic_embedder=self.get_semantic(),
            reranker=self.get_reranker(),
            config=self.config,
        )


runtime = Runtime()
injection_model.configure_from_env()  # INJECTION_DETECTOR=model|both adds the learned classifier; the default leaves patterns only


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or uuid.uuid4().hex[:12]


@router.post("/ask", response_model=AskResponse, dependencies=[Depends(rate_limited("ask", "20/min"))])
def ask(req: AskRequest, request: Request):
    """Grounded question answering over indexed videos (citations, verification, abstention)."""
    service = AskService(
        runtime.make_retriever,
        llm=runtime.get_llm(),
        entailment=runtime.get_entailment(),
        config=runtime.config,
        memory=runtime.get_memory(),
    )
    try:
        response = service.ask(req, _request_id(request))
    except RetrievalUnavailable:
        raise HTTPException(status_code=503, detail="Search backend unavailable. Please try again shortly.")
    if feedback_enabled():
        runtime.get_answers().remember(response)  # so the user can rate this answer afterwards
    return response


@router.get("/memory/{session_id}", dependencies=[Depends(rate_limited("memory", "60/min"))])
def show_memory(session_id: str = Path(pattern=SESSION_ID_PATTERN)):
    """What a conversation remembers: the user's own (PII-redacted) questions, nothing else."""
    snapshot = runtime.get_memory().snapshot(session_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="No such session. It may have expired or been forgotten.")
    return {"ok": True, **snapshot}


@router.delete("/memory/{session_id}", dependencies=[Depends(rate_limited("memory", "60/min"))])
def forget_memory(session_id: str = Path(pattern=SESSION_ID_PATTERN)):
    """Erase a conversation's memory now. Idempotent."""
    return {"ok": True, "forgotten": runtime.get_memory().forget(session_id)}


@router.post("/feedback", dependencies=[Depends(rate_limited("feedback", "30/min"))])
def submit_feedback(req: FeedbackRequest):
    """Rate an answer. The record is built from this server's own copy of the answer; see feedback.py."""
    if not feedback_enabled():
        raise HTTPException(status_code=404, detail="Feedback is switched off on this server.")
    try:
        outcome = runtime.get_feedback().submit(req.request_id, req.rating, req.reason, req.comment)
    except UnknownRequest:
        raise HTTPException(status_code=404, detail="Unknown or expired answer id; feedback can only rate a recent answer from this server.")
    except FeedbackUnavailable:
        raise HTTPException(status_code=503, detail="Feedback could not be stored right now.")
    return {"ok": True, **outcome}


def hybrid_search(
    *, query: str, top_k: int, sources: Optional[list[str]], signals: Optional[list[str]]
) -> dict:
    """Backend of POST /search for mode=hybrid|semantic (response is a superset of the legacy shape)."""
    guard = check_query(query, for_llm=False)
    if guard.action == "block":
        return {"ok": False, "error": guard.reason or "Query rejected."}
    retrieval = runtime.make_retriever().retrieve(guard.text, top_k=top_k, sources=sources, signals=signals)
    if not retrieval.hits and not retrieval.signals_used and retrieval.signal_errors:
        raise HTTPException(status_code=503, detail="Search backend unavailable. Please try again shortly.")

    cfg = runtime.config
    results = []
    for hit in retrieval.hits:
        results.append(
            {
                "id": hit.id,
                "url": thumbnail_url(hit.source),
                "timestamp": pretty_time(hit.time),
                "timestamp_seconds": int(hit.time),
                "start_seconds": int(hit.start),
                "end_seconds": int(hit.end),
                "score": hit.confidence,  # legacy field: shown as "% match" by older clients
                "confidence": hit.confidence,
                "fusion_score": round(hit.fusion, 5),
                "low_confidence": hit.confidence < cfg.low_confidence_below,
                "matched_by": hit.matched_by,
                "signal_scores": {k: round(v, 4) for k, v in hit.raw.items()},
                "merged_frames": len(hit.members),
                "source_url": source_link(hit.source, hit.time),
                "title": hit.title,
                "transcript": hit.transcript,
                "ocr_text": hit.ocr_text,
            }
        )
    return {
        "ok": True,
        "mode": "semantic" if signals == ["semantic"] else "hybrid",
        "results": results,
        "retrieval": retrieval.as_meta(),
        "guardrails": {"input": guard.as_dict()},
    }


@router.get("/evals/summary")
def evals_summary():
    """The committed evaluation baselines (hallucination verifier, answer layer, guardrail red-team) as one document."""
    return evalreport.summary()


@router.get("/pipeline/info")
def pipeline_info():
    """Machine-readable description of the models, retrieval signals, LLM and guardrails in use."""
    llm = runtime.get_llm()
    in_demo = demo.demo_enabled()
    semantic = semantic_status()
    clip_backend = "unavailable in demo mode" if in_demo else os.environ.get("EMBEDDING_BACKEND", "modal")
    return {
        "demo": in_demo,
        "corpus": "demo (fictional, in-memory)" if in_demo else "MongoDB Atlas",
        "embeddings": EMBEDDING_CATALOG,
        "retrieval": {
            "signals": list(ALL_SIGNALS),
            "clip_query_backend": clip_backend,
            "semantic": semantic,
            "fusion": f"weighted Reciprocal Rank Fusion (k={runtime.config.rrf_k})",
            "merge_window_seconds": runtime.config.merge_window_s,
            "abstain_below": runtime.config.abstain_below,
            "reranker": {"enabled": runtime.get_reranker() is not None, "model": os.environ.get("RERANKER_MODEL")},
            "note": "router weights, confidence anchors and the abstention threshold are priors; calibrate with evals/rag_eval.py --sweep",
        },
        "generation": {
            "configured": llm is not None,
            "provider": getattr(llm, "provider", None),
            "model": getattr(llm, "model", None),
            "effort": getattr(llm, "effort", None),
            "endpoint": getattr(llm, "host", None),
            "modes": ["auto", "generative", "extractive"],
            "structured_output": True,
            "verification": ["citation", "verbatim quote", "lexical support", "numbers", "entities", "local NLI entailment (nli)", "second-pass LLM judge (strict)"],
            "verify_modes": ["standard", "nli", "strict"],
            "extractive_fallback": True,
        },
        "verification": {"nli": entailment_status(runtime.get_entailment())},
        "injection_detector": injection_model.status(),
        "memory": runtime.get_memory().status(),
        "feedback": {"enabled": feedback_enabled(), "reasons": list(REASONS)},
        "guardrails": GUARDRAIL_POLICY,
    }
