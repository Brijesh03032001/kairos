"""Backfill the dedicated semantic text embedding (`text_embedding`) onto existing frames.

Why: frames ingested before the semantic signal existed only carry CLIP vectors. CLIP's text
tower is trained to match *images*, so text<->text similarity (transcript vs. question) is its
weak spot. A passage-retrieval model (BGE-small, 384-d) is much better at that, and it can be
added to existing data without re-downloading or re-processing a single video, because it only
needs the text already stored on each frame.

Cost model: many frames share one transcript segment (one Whisper segment covers ~3 frames), so
identical texts are embedded once and the vector is reused.

    # 1. see what would happen (no writes, no model load)
    python scripts/backfill_text_embeddings.py --dry-run
    # 2. embed + write (resumable: only frames without `text_embedding` are touched)
    python scripts/backfill_text_embeddings.py --batch 128
    # 3. add the 384-d field to the Atlas index (takes a minute to become queryable)
    python scripts/backfill_text_embeddings.py --update-index
    # 4. enable the signal on the API:  SEMANTIC_EMBEDDING_BACKEND=local   (or modal)

Needs MONGODB_URI/MONGODB_DB in .env and `pip install -r requirements-local.txt`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.backend.rag.embeddings import SEMANTIC_DIM  # noqa: E402
from app.backend.rag.text import index_text  # noqa: E402

TEXT_FIELDS = {"title": 1, "text_context": 1, "ocr_text": 1}


def backfill(
    collection,
    embedder,
    *,
    limit: Optional[int] = None,
    batch_size: int = 128,
    dry_run: bool = False,
    source: Optional[str] = None,
) -> dict[str, Any]:
    """Embed `index_text(frame)` for frames missing `text_embedding`. Returns a stats dict."""
    query: dict = {"text_embedding": {"$exists": False}}
    if source:
        query["source"] = source
    cursor = collection.find(query, TEXT_FIELDS)
    if limit:
        cursor = cursor.limit(limit)
    docs = list(cursor)

    by_text: dict[str, list] = {}
    skipped_empty = 0
    for doc in docs:
        text = index_text(doc).strip()
        if not text:
            skipped_empty += 1  # nothing to embed (visual-only frame): the signal simply won't fire for it
            continue
        by_text.setdefault(text, []).append(doc["_id"])

    stats = {
        "frames_missing": len(docs),
        "frames_without_text": skipped_empty,
        "unique_texts": len(by_text),
        "frames_written": 0,
        "dry_run": dry_run,
        "model": getattr(embedder, "model_name", None),
    }
    if dry_run or not by_text:
        return stats

    from pymongo import UpdateOne

    texts = list(by_text)
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        vectors = embedder.embed_documents(chunk)
        if len(vectors) != len(chunk) or any(len(v) != SEMANTIC_DIM for v in vectors):
            raise RuntimeError(f"embedder must return {SEMANTIC_DIM}-d vectors, one per text")
        operations = [
            UpdateOne(
                {"_id": doc_id},
                {"$set": {"text_embedding": vector, "text_embedding_model": stats["model"]}},
            )
            for text, vector in zip(chunk, vectors)
            for doc_id in by_text[text]
        ]
        collection.bulk_write(operations, ordered=False)
        stats["frames_written"] += len(operations)
        print(f"  wrote {stats['frames_written']} frames ({min(start + batch_size, len(texts))}/{len(texts)} unique texts)")
    return stats


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="count only; no model load, no writes")
    parser.add_argument("--limit", type=int, help="process at most N frames (try 200 first)")
    parser.add_argument("--batch", type=int, default=128, help="texts per embedding batch")
    parser.add_argument("--source", help="only backfill frames of this video URL")
    parser.add_argument("--update-index", action="store_true", help="add text_embedding to the Atlas vector index and exit")
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    import db

    if args.update_index:
        print(db.update_vector_index(semantic_dimensions=SEMANTIC_DIM))
        print("Index update submitted; wait until it is READY in Atlas before enabling the signal.")
        return 0

    collection = db.get_collection()
    embedder = None
    if not args.dry_run:
        from app.backend.rag.embeddings import LocalSemanticEmbedder

        embedder = LocalSemanticEmbedder()
    stats = backfill(collection, embedder, limit=args.limit, batch_size=args.batch, dry_run=args.dry_run, source=args.source)
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
