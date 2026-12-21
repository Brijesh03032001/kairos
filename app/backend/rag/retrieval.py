"""Multi-signal hybrid retrieval with Reciprocal Rank Fusion.

Signals (each is an independent ranked list of frames):

    fused / visual / transcript / ocr   CLIP vectors already in the index (512-d)
    semantic                            dedicated text embedding (BGE, 384-d), optional
    lexical                             BM25 over title + transcript + OCR text

The benchmark in docs/BENCHMARK_RESULTS.md shows that no single modality wins every
query type (visual-only leads on visual queries, OCR-only on text-on-screen queries).
Instead of choosing one, we run all available signals, fuse the rankings with weighted
Reciprocal Rank Fusion (Cormack et al., 2009), merge temporally adjacent frames into one
"moment", and attach a confidence score that downstream code uses to abstain.

IMPORTANT honesty note: the router weights, confidence anchors and abstention threshold
below are *priors*, not tuned values. `python -m evals.rag_eval --sweep` reports how the
threshold trades precision for recall on a labelled set so they can be calibrated.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

from .guardrails import strip_redactions
from .store import Store
from .text import BM25, CONTEXT_WEIGHT, index_text, tokenize

CLIP_SIGNALS = ("fused", "visual", "transcript", "ocr")
SIGNAL_PATHS = {
    "fused": "embedding",
    "visual": "visual_embedding",
    "transcript": "transcript_embedding",
    "ocr": "ocr_embedding",
    "semantic": "text_embedding",
}
ALL_SIGNALS = (*CLIP_SIGNALS, "semantic", "lexical")

# Signals are not independent votes: `fused` is literally a sum of visual + transcript + ocr
# vectors, and transcript/ocr/fused all come from the same CLIP text tower. Agreement is
# therefore counted across *families* of genuinely different evidence.
SIGNAL_FAMILY = {
    "visual": "visual",
    "fused": "clip_text",
    "transcript": "clip_text",
    "ocr": "clip_text",
    "semantic": "semantic",
    "lexical": "lexical",
}

logger = logging.getLogger("kairos.retrieval")
_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="retrieve")


@dataclass(frozen=True)
class RetrievalConfig:
    pool: int = 40  # candidates fetched per dense signal
    rrf_k: int = 60  # standard RRF constant
    merge_window_s: float = 10.0  # frames closer than this (same video) form one moment
    frame_interval_s: float = 5.0  # ingestion samples one frame every 5 s
    matched_rank_cutoff: int = 10  # a signal "found" a moment if it ranked within this
    abstain_below: float = 0.30  # confidence under which /ask refuses to answer
    # Extractive answers must cover at least this share of the question's content words with the
    # quoted sentences; otherwise the quotes are about the *topic*, not an answer, and /ask abstains.
    # A lexical prior (0.5 = "at least half the question is in the quote"): too high rejects
    # paraphrased questions, too low lets topically-near questions through.
    min_answer_coverage: float = 0.5
    # When a cross-encoder ran, extractive answers quote only moments whose raw logit is above this.
    # 0.0 is the model's own yes/no boundary; lower it (e.g. -1.0) to trade precision for recall.
    min_relevance_logit: float = 0.0
    low_confidence_below: float = 0.35  # UI flag for /search results
    rerank_top: int = 15
    # Raw-cosine anchors (floor, ceiling) used ONLY for signals whose absolute cosine range is
    # well-behaved: CLIP image<->text, and BGE query<->passage. CLIP text<->text cosines are
    # compressed into a narrow high band (the cone effect), so for transcript/ocr/fused we use
    # rank agreement and lexical coverage instead of raw cosine.
    anchors: dict = field(default_factory=lambda: {"visual": (0.12, 0.30), "semantic": (0.45, 0.80)})
    confidence_weights: dict = field(
        default_factory=lambda: {"dense": 0.45, "lexical": 0.35, "agreement": 0.20, "rerank": 0.30}
    )


@dataclass
class Hit:
    id: str
    source: str
    title: str
    time: float
    transcript: str = ""
    ocr_text: str = ""  # own OCR + neighbours' OCR, for display
    own_ocr: str = ""  # the representative frame's OCR only
    neighbour_ocr: list = field(default_factory=list)  # OCR of frames merged into this moment, one entry each
    raw: dict = field(default_factory=dict)  # signal -> best raw score (cosine / BM25)
    ranks: dict = field(default_factory=dict)  # signal -> best (lowest) rank
    fusion: float = 0.0
    confidence: float = 0.0
    rerank: Optional[float] = None
    members: list = field(default_factory=list)  # (id, time) of frames merged into this moment
    start: float = 0.0
    end: float = 0.0

    @property
    def matched_by(self) -> list[str]:
        return sorted(self.ranks, key=lambda s: self.ranks[s])

    @property
    def text(self) -> str:
        return " ".join(p for p in (self.transcript, self.ocr_text) if p)


@dataclass
class Retrieval:
    query: str
    hits: list[Hit]
    signals_used: list[str]
    signal_errors: dict
    query_type: str
    weights: dict
    candidates: int
    timings_ms: dict
    top_confidence: float = 0.0
    reranked: bool = False

    def as_meta(self) -> dict:
        return {
            "signals_used": self.signals_used,
            "signal_errors": self.signal_errors,
            "query_type": self.query_type,
            "weights": self.weights,
            "candidates": self.candidates,
            "top_confidence": round(self.top_confidence, 4),
            "reranked": self.reranked,
            "timings_ms": self.timings_ms,
        }


# --------------------------------------------------------------------------- #
# Query routing (heuristic weights for RRF)
# --------------------------------------------------------------------------- #

_OCR_HINT = re.compile(
    r"\"[^\"]{2,}\"|\d|%|\$|\b(slide|sign|caption|subtitle|logo|label|banner|headline|written|reads?|"
    r"title card|on[- ]screen|text)\b",
    re.IGNORECASE,
)
_SPEECH_HINT = re.compile(
    r"\b(said|says?|saying|mention(?:s|ed)?|talk(?:s|ed|ing)? about|explain(?:s|ed)?|discuss(?:es|ed)?|"
    r"narrat\w*|speaker|voice|interview\w*|announce\w*|tells?|told|asked|answer(?:s|ed)?)\b",
    re.IGNORECASE,
)
_VISUAL_HINT = re.compile(
    r"\b(wearing|holding|shot|close-?up|scene|looks?|person|man|woman|crowd|car|red|blue|green|yellow|"
    r"purple|pink|black|white|jacket|jersey|field|stage|screen|camera|walking|running)\b",
    re.IGNORECASE,
)


def route_query(query: str) -> tuple[str, dict]:
    """Classify the query and return RRF weights per signal. Heuristic and untuned."""
    ocr = len(_OCR_HINT.findall(query))
    speech = len(_SPEECH_HINT.findall(query))
    visual = len(_VISUAL_HINT.findall(query))
    weights = {name: 1.0 for name in ALL_SIGNALS}
    best = max(ocr, speech, visual)
    if best == 0 or [ocr, speech, visual].count(best) > 1:
        return "mixed", weights
    if best == ocr:
        weights.update(ocr=1.5, lexical=1.25)
        return "ocr", weights
    if best == speech:
        weights.update(transcript=1.5, semantic=1.5, lexical=1.25)
        return "speech", weights
    weights.update(visual=1.5, fused=1.1)
    return "visual", weights


# --------------------------------------------------------------------------- #
# Reranking (optional)
# --------------------------------------------------------------------------- #


class CrossEncoderReranker:
    """Cross-encoder relevance scoring of (query, passage) pairs (needs sentence-transformers)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name)
        return [float(s) for s in self._model.predict([(query, p) for p in passages])]


def get_reranker() -> Optional[CrossEncoderReranker]:
    import importlib.util
    import os

    if os.environ.get("RERANKER", "off").lower() not in ("cross-encoder", "cross_encoder"):
        return None
    if importlib.util.find_spec("sentence_transformers") is None:
        return None
    return CrossEncoderReranker(os.environ.get("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))


def rerank_hits(query: str, hits: list[Hit], reranker, top_n: int) -> list[Hit]:
    """Reorder hits that carry text evidence; visual-only hits keep their slots.

    A text cross-encoder cannot judge a frame that has no text, so it must not be allowed
    to push such frames down: we only permute the positions occupied by text-bearing hits.
    """
    head = hits[:top_n]
    slots = [i for i, h in enumerate(head) if h.text.strip()]
    if len(slots) < 2:
        return hits
    scores = reranker.score(query, [index_text({"title": head[i].title, "text_context": head[i].transcript, "ocr_text": head[i].ocr_text}) for i in slots])
    for slot, score in zip(slots, scores):
        head[slot].rerank = score
    ordered = sorted((head[i] for i in slots), key=lambda h: h.rerank if h.rerank is not None else -1e9, reverse=True)
    for slot, hit in zip(slots, ordered):
        head[slot] = hit
    return head + hits[top_n:]


# --------------------------------------------------------------------------- #
# Confidence
# --------------------------------------------------------------------------- #


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def compute_confidence(
    hit: Hit,
    query_tokens: Sequence[str],
    *,
    families_with_results: int,
    config: RetrievalConfig,
    context_tokens: Sequence[str] = (),
) -> float:
    """Blend of three independent kinds of evidence, each in [0, 1].

    dense      raw cosine mapped through per-signal anchors (visual, semantic only)
    lexical    share of the query's content words found in the moment's text (words carried over from
               earlier turns of a conversation, ``context_tokens``, count a quarter as much)
    agreement  share of result-bearing evidence families (visual / CLIP-text / semantic /
               lexical) that ranked the moment in their top-N
    rerank     sigmoid(cross-encoder logit), when a reranker ran

    Components that are unavailable for a query/hit are left out and the remaining
    weights renormalised, so a text-only demo corpus and a full multimodal index both
    yield a meaningful 0..1 value. A moment must be supported by *something*: a query
    that matches no words, no visual similarity and no other signal scores near 0.
    """
    weights = config.confidence_weights
    parts: dict[str, tuple[float, float]] = {}

    dense_scores = []
    for signal, (lo, hi) in config.anchors.items():
        if signal in hit.raw:
            dense_scores.append(_clip01((hit.raw[signal] - lo) / (hi - lo)))
    if dense_scores:
        parts["dense"] = (max(dense_scores), weights["dense"])

    if query_tokens:
        text_tokens = set(tokenize(index_text({"title": hit.title, "text_context": hit.transcript, "ocr_text": hit.ocr_text})))
        context = set(context_tokens)
        own = set(query_tokens) - context
        weight_total = len(own) + CONTEXT_WEIGHT * len(context)
        found = len(own & text_tokens) + CONTEXT_WEIGHT * len(context & text_tokens)
        parts["lexical"] = (found / weight_total, weights["lexical"])

    if families_with_results >= 2:
        found = {
            SIGNAL_FAMILY[sig] for sig, rank in hit.ranks.items() if rank <= config.matched_rank_cutoff
        }
        parts["agreement"] = (len(found) / families_with_results, weights["agreement"])

    if hit.rerank is not None:
        parts["rerank"] = (1.0 / (1.0 + math.exp(-hit.rerank)), weights["rerank"])

    total_weight = sum(w for _, w in parts.values())
    if not total_weight:
        return 0.0
    return round(sum(v * w for v, w in parts.values()) / total_weight, 4)


# --------------------------------------------------------------------------- #
# The retriever
# --------------------------------------------------------------------------- #


class HybridRetriever:
    def __init__(
        self,
        store: Store,
        *,
        clip_embed: Optional[Callable[[str], list[float]]] = None,
        semantic_embedder=None,
        reranker=None,
        config: Optional[RetrievalConfig] = None,
    ):
        self.store = store
        self.clip_embed = clip_embed
        self.semantic = semantic_embedder
        self.reranker = reranker
        self.config = config or RetrievalConfig()

    # -- helpers ----------------------------------------------------------- #

    def _plan(self, signals: Optional[Iterable[str]]) -> tuple[list[str], dict]:
        """Which signals to run, and why any requested signal cannot run."""
        requested = list(dict.fromkeys(signals)) if signals else list(ALL_SIGNALS)
        errors: dict[str, str] = {}
        runnable: list[str] = []
        for name in requested:
            if name not in ALL_SIGNALS:
                errors[name] = "unknown signal"
            elif name in CLIP_SIGNALS and self.clip_embed is None:
                errors[name] = "CLIP query embedder not configured"
            elif name == "semantic" and self.semantic is None:
                errors[name] = "semantic embedder not enabled"
            else:
                runnable.append(name)
        # When nothing was explicitly requested, unavailable optional signals are not errors.
        if not signals:
            errors = {}
        return runnable, errors

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 10,
        sources: Optional[list[str]] = None,
        signals: Optional[Iterable[str]] = None,
        context: str = "",
    ) -> Retrieval:
        """``context``: words in ``query`` that came from earlier turns of a conversation (see memory.py).

        They help find the moment but are not what the user asked, so they weigh a quarter as much in the confidence.
        """
        cfg = self.config
        t_start = time.perf_counter()
        timings: dict[str, float] = {}
        # "[REDACTED_EMAIL]" placeholders protect privacy but would dilute lexical/semantic matching.
        query = strip_redactions(query)
        query_tokens = tokenize(query)
        context_tokens = [t for t in tokenize(context) if t in set(query_tokens)] if context else []
        query_type, weights = route_query(query)
        runnable, signal_errors = self._plan(signals)
        pool_size = max(cfg.pool, top_k * 3)

        # 1. embed the query (CLIP and semantic concurrently)
        t0 = time.perf_counter()
        vectors: dict[str, list[float]] = {}
        futures = {}
        if any(s in CLIP_SIGNALS for s in runnable):
            futures["clip"] = _executor.submit(self.clip_embed, query)  # type: ignore[arg-type]
        if "semantic" in runnable:
            futures["semantic"] = _executor.submit(self.semantic.embed_query, query)  # type: ignore[union-attr]
        for key, future in futures.items():
            try:
                vectors[key] = future.result()
            except Exception as exc:  # noqa: BLE001 - one failing model must not kill the request
                signal_errors["clip_embedding" if key == "clip" else "semantic_embedding"] = _short(exc)
        timings["embed"] = round((time.perf_counter() - t0) * 1000, 1)

        # 2. dense searches, concurrently
        t0 = time.perf_counter()
        jobs = {}
        for name in runnable:
            if name in CLIP_SIGNALS and "clip" in vectors:
                jobs[name] = _executor.submit(
                    self.store.vector_search, vectors["clip"], path=SIGNAL_PATHS[name], limit=pool_size, sources=sources
                )
            elif name == "semantic" and "semantic" in vectors:
                jobs[name] = _executor.submit(
                    self.store.vector_search, vectors["semantic"], path=SIGNAL_PATHS[name], limit=pool_size, sources=sources
                )
        pool: dict[str, Hit] = {}
        signals_with_results: list[str] = []
        for name, future in jobs.items():
            try:
                docs = future.result()
            except Exception as exc:  # noqa: BLE001
                signal_errors[name] = _short(exc)
                continue
            if not docs:
                continue
            signals_with_results.append(name)
            for rank, doc in enumerate(docs, start=1):
                hit = self._upsert(pool, doc)
                hit.ranks[name] = rank
                hit.raw[name] = float(doc.get("score", 0.0))
        timings["search"] = round((time.perf_counter() - t0) * 1000, 1)

        # 3. lexical signal over the pool (+ whole corpus when the store can scan it cheaply)
        t0 = time.perf_counter()
        if "lexical" in runnable and query_tokens:
            scanned = self.store.corpus_scan(sources)
            if scanned:
                for doc in scanned:
                    self._upsert(pool, doc)
            if pool:
                ordered = list(pool.values())
                bm25 = BM25([tokenize(index_text(_doc_view(h))) for h in ordered])
                scores = bm25.scores(query_tokens)
                ranked = sorted(
                    ((s, h) for s, h in zip(scores, ordered) if s > 0), key=lambda pair: pair[0], reverse=True
                )
                if ranked:
                    signals_with_results.append("lexical")
                for rank, (score, hit) in enumerate(ranked, start=1):
                    hit.ranks["lexical"] = rank
                    hit.raw["lexical"] = score
        timings["lexical"] = round((time.perf_counter() - t0) * 1000, 1)

        # 4. weighted RRF
        for hit in pool.values():
            hit.fusion = sum(weights.get(sig, 1.0) / (cfg.rrf_k + rank) for sig, rank in hit.ranks.items())
        # Docs pulled in by a corpus scan that matched nothing have no rank in any signal:
        # they are not results.
        ranked_hits = sorted((h for h in pool.values() if h.ranks), key=lambda h: h.fusion, reverse=True)

        # 5. merge neighbouring frames into moments
        moments = self._merge(ranked_hits)

        # 6. optional rerank, then confidence
        reranked = False
        if self.reranker is not None and moments:
            t0 = time.perf_counter()
            try:
                moments = rerank_hits(query, moments, self.reranker, cfg.rerank_top)
                reranked = True
            except Exception as exc:  # noqa: BLE001
                signal_errors["rerank"] = _short(exc)
            timings["rerank"] = round((time.perf_counter() - t0) * 1000, 1)

        n_families = len({SIGNAL_FAMILY[s] for s in signals_with_results})
        for hit in moments:
            hit.confidence = compute_confidence(
                hit, query_tokens, families_with_results=n_families, config=cfg, context_tokens=context_tokens
            )
        moments = moments[:top_k]
        timings["total"] = round((time.perf_counter() - t_start) * 1000, 1)

        return Retrieval(
            query=query,
            hits=moments,
            signals_used=sorted(signals_with_results, key=ALL_SIGNALS.index),
            signal_errors=signal_errors,
            query_type=query_type,
            weights={k: v for k, v in weights.items() if v != 1.0} or {},
            candidates=len(pool),
            timings_ms=timings,
            top_confidence=max((h.confidence for h in moments), default=0.0),
            reranked=reranked,
        )

    @staticmethod
    def _upsert(pool: dict[str, Hit], doc: dict) -> Hit:
        doc_id = str(doc.get("_id") or doc.get("id"))
        hit = pool.get(doc_id)
        if hit is None:
            hit = pool[doc_id] = Hit(
                id=doc_id,
                source=str(doc.get("source") or ""),
                title=str(doc.get("title") or "Untitled"),
                time=float(doc.get("time") or 0.0),
                transcript=str(doc.get("text_context") or ""),
                ocr_text=str(doc.get("ocr_text") or ""),
                own_ocr=str(doc.get("ocr_text") or ""),
            )
        return hit

    def _merge(self, ranked: list[Hit]) -> list[Hit]:
        """Greedy temporal non-maximum suppression: the best frame represents its neighbours."""
        window = self.config.merge_window_s
        kept: list[Hit] = []
        for hit in ranked:
            host = next((k for k in kept if k.source == hit.source and abs(k.time - hit.time) <= window), None)
            if host is None:
                hit.members = [(hit.id, hit.time)]
                hit.start = hit.time
                hit.end = hit.time + self.config.frame_interval_s
                kept.append(hit)
                continue
            host.members.append((hit.id, hit.time))
            host.start = min(host.start, hit.time)
            host.end = max(host.end, hit.time + self.config.frame_interval_s)
            for sig, rank in hit.ranks.items():
                host.ranks[sig] = min(rank, host.ranks.get(sig, rank))
            for sig, raw in hit.raw.items():
                host.raw[sig] = max(raw, host.raw.get(sig, raw))
            if hit.ocr_text and hit.ocr_text not in host.ocr_text:
                host.ocr_text = (host.ocr_text + " " + hit.ocr_text).strip()
                # Kept per frame so the evidence guardrail can drop one poisoned neighbour
                # without discarding the (clean) moment it was merged into.
                host.neighbour_ocr.append(hit.ocr_text)
            if not host.transcript and hit.transcript:
                host.transcript = hit.transcript
        return kept


def _doc_view(hit: Hit) -> dict:
    return {"title": hit.title, "text_context": hit.transcript, "ocr_text": hit.ocr_text}


def _short(exc: Exception) -> str:
    """Client-safe error label: the exception class only. Details go to the server log,
    because driver errors can contain hostnames, index names or other internals."""
    logger.warning("retrieval signal failed: %s: %s", type(exc).__name__, str(exc)[:300])
    return type(exc).__name__
