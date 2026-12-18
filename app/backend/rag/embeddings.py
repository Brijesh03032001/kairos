"""Embedding models used by ShotSpot, and the optional dedicated text-embedding backend.

Why a second text model?  The pipeline embeds transcripts and OCR text with the CLIP
*text tower*. CLIP's text encoder is trained on short image captions and truncates at 77
tokens, so it is a weak semantic retriever for spoken language (transcript-only Recall@5
was 0.575 in docs/BENCHMARK_RESULTS.md, the lowest of any modality). A dedicated
sentence-embedding model (BGE) is trained for passage retrieval, so `semantic` is
offered as an additional signal whose vectors are backfilled from the text already
stored in MongoDB (scripts/backfill_text_embeddings.py) — no video re-ingestion needed.
"""

from __future__ import annotations

import importlib.util
import os
import threading
from typing import Optional, Protocol

DEFAULT_SEMANTIC_MODEL = "BAAI/bge-small-en-v1.5"
SEMANTIC_DIM = 384

# model-family -> (query prefix, document prefix). BGE needs an instruction on the query
# side only; E5 needs both. Using the wrong prefix silently degrades retrieval.
_PREFIXES = {
    "bge": ("Represent this sentence for searching relevant passages: ", ""),
    "e5": ("query: ", "passage: "),
}


def prefixes_for(model_name: str) -> tuple[str, str]:
    lowered = model_name.lower()
    for family, prefixes in _PREFIXES.items():
        if family in lowered:
            return prefixes
    return "", ""


class SemanticEmbedder(Protocol):
    model_name: str

    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class LocalSemanticEmbedder:
    """sentence-transformers in-process (needs requirements-local.txt)."""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or os.environ.get("SEMANTIC_MODEL", DEFAULT_SEMANTIC_MODEL)
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_query(self, text: str) -> list[float]:
        query_prefix, _ = prefixes_for(self.model_name)
        vec = self._load().encode([query_prefix + text], normalize_embeddings=True)[0]
        return [float(x) for x in vec]

    def embed_documents(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        _, doc_prefix = prefixes_for(self.model_name)
        vecs = self._load().encode(
            [doc_prefix + t for t in texts], normalize_embeddings=True, batch_size=batch_size
        )
        return [[float(x) for x in v] for v in vecs]


class ModalSemanticEmbedder:
    """Remote embedding via the deployed Modal app (keeps torch out of the API image)."""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or os.environ.get("SEMANTIC_MODEL", DEFAULT_SEMANTIC_MODEL)

    def embed_query(self, text: str) -> list[float]:
        from modal_infra.embedder import embed_semantic

        return embed_semantic.remote(text, True)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        from modal_infra.embedder import embed_semantic

        return [embed_semantic.remote(t, False) for t in texts]


_embedder: Optional[SemanticEmbedder] = None
_embedder_lock = threading.Lock()


def semantic_backend() -> str:
    return os.environ.get("SEMANTIC_EMBEDDING_BACKEND", "off").strip().lower()


def get_semantic_embedder() -> Optional[SemanticEmbedder]:
    """Configured semantic embedder, or None when disabled/unavailable."""
    global _embedder
    backend = semantic_backend()
    if backend in ("", "off", "none", "false", "0"):
        return None
    with _embedder_lock:
        if _embedder is not None:
            return _embedder
        if backend == "local":
            if importlib.util.find_spec("sentence_transformers") is None:
                return None
            _embedder = LocalSemanticEmbedder()
        elif backend == "modal":
            _embedder = ModalSemanticEmbedder()
        else:
            return None
        return _embedder


def reset_semantic_embedder() -> None:
    """Test helper."""
    global _embedder
    with _embedder_lock:
        _embedder = None


def semantic_status() -> dict:
    backend = semantic_backend()
    if backend in ("", "off", "none", "false", "0"):
        return {"enabled": False, "backend": "off", "model": None, "reason": "SEMANTIC_EMBEDDING_BACKEND is off"}
    if backend == "local" and importlib.util.find_spec("sentence_transformers") is None:
        return {
            "enabled": False,
            "backend": "local",
            "model": None,
            "reason": "sentence-transformers is not installed (pip install -r requirements-local.txt)",
        }
    if backend not in ("local", "modal"):
        return {"enabled": False, "backend": backend, "model": None, "reason": "unknown backend"}
    return {
        "enabled": True,
        "backend": backend,
        "model": os.environ.get("SEMANTIC_MODEL", DEFAULT_SEMANTIC_MODEL),
        "reason": None,
    }


# Documentation-as-data: what every model in the pipeline is and what it produces.
# Served by GET /pipeline/info and rendered by the UI's "How it works" panel.
EMBEDDING_CATALOG: list[dict] = [
    {
        "id": "clip_image",
        "model": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "kind": "embedding",
        "modality": "frame (image)",
        "dimensions": 512,
        "field": "visual_embedding",
        "stage": "ingestion",
        "notes": "CLIP image tower; one L2-normalised vector per sampled frame (every 5 s).",
    },
    {
        "id": "clip_transcript",
        "model": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "kind": "embedding",
        "modality": "transcript (text)",
        "dimensions": 512,
        "field": "transcript_embedding",
        "stage": "ingestion",
        "notes": "CLIP text tower over the 15 s segment transcript (77-token limit; shared by the segment's frames).",
    },
    {
        "id": "clip_ocr",
        "model": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "kind": "embedding",
        "modality": "on-screen text (text)",
        "dimensions": 512,
        "field": "ocr_embedding",
        "stage": "ingestion",
        "notes": "CLIP text tower over EasyOCR output for the frame (confidence >= 0.35).",
    },
    {
        "id": "fused",
        "model": "normalised sum of the available vectors above",
        "kind": "fusion",
        "modality": "visual + transcript + OCR",
        "dimensions": 512,
        "field": "embedding",
        "stage": "ingestion",
        "notes": "Equal-weight late fusion over whichever modalities exist for the frame.",
    },
    {
        "id": "clip_query",
        "model": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "kind": "embedding",
        "modality": "query (text)",
        "dimensions": 512,
        "field": "-",
        "stage": "query",
        "notes": "The same CLIP text tower embeds the question and is compared (cosine) against any of the four fields.",
    },
    {
        "id": "semantic",
        "model": DEFAULT_SEMANTIC_MODEL,
        "kind": "embedding",
        "modality": "title + transcript + OCR (text)",
        "dimensions": SEMANTIC_DIM,
        "field": "text_embedding",
        "stage": "backfill + query",
        "optional": True,
        "notes": "Dedicated passage-retrieval model; backfilled from stored text, enabled with SEMANTIC_EMBEDDING_BACKEND.",
    },
    {
        "id": "whisper",
        "model": "openai/whisper-tiny",
        "kind": "speech-to-text",
        "modality": "audio",
        "dimensions": None,
        "field": "text_context",
        "stage": "ingestion",
        "notes": "ASR, not an embedding. Fast but error-prone; known to hallucinate boilerplate over silence.",
    },
    {
        "id": "easyocr",
        "model": "EasyOCR (en)",
        "kind": "ocr",
        "modality": "frame (image)",
        "dimensions": None,
        "field": "ocr_text",
        "stage": "ingestion",
        "notes": "Detects on-screen text; not an embedding.",
    },
]
