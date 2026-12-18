"""Retrieval-augmented answering for ShotSpot.

Layers (each independently testable, each degrades gracefully):

    guardrails   input / URL / evidence / output safety checks
    retrieval    multi-signal hybrid retrieval (CLIP x4 + semantic text + BM25) with RRF
    generation   grounded answer generation (Claude) + deterministic extractive fallback
    verification claim-level hallucination detection (citations, quotes, numbers, entities)
    service      orchestration of the above for POST /ask
    routes       FastAPI wiring

See docs/RAG_AND_GUARDRAILS.md for the design and the reasoning behind each layer.
"""
