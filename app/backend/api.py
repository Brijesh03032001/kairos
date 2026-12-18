# app/backend/api.py
import os
import sys
import hmac
from typing import Any, List, Literal, Optional
import time

# Load env vars from the root .env file
from dotenv import load_dotenv
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(os.path.join(project_root, ".env"))

# Ensure project root is on sys.path for top-level modules (db, time_stamp_grouping)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
import modal
import requests
import zipfile
import io
import json

# --- MongoDB Integration ---
from db import get_client, get_collection, search
from ingestion_jobs import (
    attach_remote_job,
    fail_job,
    get_job,
    initialize_job,
    public_job_status,
    queue_job,
    record_segment,
)

try:
    from time_stamp_grouping import get_timestamps as get_timestamp_segments
except ImportError:
    get_timestamp_segments = None

# --- RAG layer: hybrid retrieval, grounded answers, guardrails (see docs/RAG_AND_GUARDRAILS.md) ---
import logging
import uuid

from app.backend.rag import demo as rag_demo
from app.backend.rag.guardrails import is_valid_video_url as _is_valid_video_url
from app.backend.rag.ratelimit import rate_limited
from app.backend.rag.routes import hybrid_search, router as rag_router, runtime as rag_runtime
from app.backend.rag.media import pretty_time, source_link, thumbnail_url
from app.backend.rag.store import no_vectors

logger = logging.getLogger("shotspot.api")

# --- CLIP query embedding ---
# Production defaults to the deployed Modal embedder so the API container stays
# small. Set EMBEDDING_BACKEND=local and install requirements-local.txt to run
# the same text encoder in-process for offline development.
MODEL_ID = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
_local_processor = None
_local_model = None


def _load_local_embedder():
    global _local_processor, _local_model
    if _local_model is None:
        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Local embedding requires requirements-local.txt"
            ) from exc
        _local_processor = CLIPProcessor.from_pretrained(MODEL_ID)
        _local_model = CLIPModel.from_pretrained(MODEL_ID).eval()
    return _local_processor, _local_model

def embed_text(text: str) -> List[float]:
    backend = os.environ.get("EMBEDDING_BACKEND", "modal").lower()
    if backend == "local":
        processor, model = _load_local_embedder()
        import torch

        inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            text_features = model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        return text_features[0].tolist()
    if backend == "modal":
        try:
            from modal_infra.embedder import embed_text as remote_embed
            return remote_embed.remote(text)
        except ImportError as exc:
            raise HTTPException(
                status_code=503,
                detail="Search unavailable: Modal embedder is not installed.",
            ) from exc
        except Exception as e:
            raise HTTPException(
                status_code=503,
                detail="Search unavailable: remote embedding failed.",
            ) from e
    raise RuntimeError("EMBEDDING_BACKEND must be 'modal' or 'local'")

app = FastAPI(
    title="ShotSpot API",
    description="Just-in-Time Dataset Factory API",
    docs_url="/docs",
    openapi_url="/openapi.json",
    root_path=os.environ.get("ROOT_PATH", ""),
)

allowed_origins = [
    origin.strip()
    for origin in os.environ.get(
        "ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Request id for log correlation + conservative response headers."""
    request_id = uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Server-Timing"] = f"app;dur={(time.perf_counter() - started) * 1000:.1f}"
    return response


# The RAG router reuses this module's CLIP query embedder and vector-search function
# (late-bound lambdas so tests can monkeypatch `embed_text` / `search`).
rag_runtime.clip_embed = lambda text: embed_text(text)
rag_runtime.search_fn = lambda *args, **kwargs: search(*args, **kwargs)
app.include_router(rag_router)

# --- Request/Response models 

class ScrapeRequest(BaseModel):
    urls: List[str] = Field(max_length=100)
    output_format: str = "json"

class CreateDatasetRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=500)
    urls: List[str] = Field(default_factory=list, max_length=20)
    scale: int = Field(default=10, ge=1, le=100)

class FrameUpload(BaseModel):
    model_config = ConfigDict(extra="allow")
    embedding: Optional[List[float]] = None
    vector: Optional[List[float]] = None
    visual_embedding: Optional[List[float]] = None
    transcript_embedding: Optional[List[float]] = None
    ocr_embedding: Optional[List[float]] = None
    ocr_text: Optional[str] = None
    source: Optional[str] = None
    timestamp: Optional[float] = None
    title: Optional[str] = None

class FrameUploadBulk(BaseModel):
    frames: List[FrameUpload]
    segment_id: Optional[str] = None

class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=24, ge=1, le=100)
    source_url: Optional[str] = None
    allowed_sources: Optional[List[str]] = Field(default=None, max_length=50)
    # fused/visual/transcript/ocr: single CLIP vector (legacy). hybrid: all signals fused
    # with RRF + calibrated confidence. semantic: dedicated text-embedding signal only.
    mode: Literal["fused", "visual", "transcript", "ocr", "hybrid", "semantic"] = "fused"
    signals: Optional[List[Literal["visual", "transcript", "ocr", "semantic", "lexical"]]] = None
    min_score: float = Field(default=0.18, ge=-1.0, le=1.0)


SEARCH_VECTOR_PATHS = {
    "fused": "embedding",
    "visual": "visual_embedding",
    "transcript": "transcript_embedding",
    "ocr": "ocr_embedding",
}

# --- Stats Tracking ---
# Simple in-memory stats for the demo
class GlobalStats:
    total_frames_processed = 0
    total_bytes_processed = 0
    last_check_time = time.time()
    last_frames_count = 0
    last_bytes_count = 0
    current_workers_target = 0
    last_frame_arrival_time = 0

stats_tracker = GlobalStats()


class IngestionInitRequest(BaseModel):
    url: str
    total_segments: int = Field(ge=1)

# --- Video Discovery ---
YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY", "")


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = os.environ.get("API_KEY")
    if expected and (x_api_key is None or not hmac.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _best_effort_fail_job(source_url: str, error: str) -> None:
    try:
        fail_job(source_url, error)
    except Exception as progress_error:
        print(f"Failed to persist ingestion failure: {progress_error}")


def is_valid_video_url(url: str) -> bool:
    """True only for a specific YouTube/Twitch video, clip or short on an allow-listed host.

    Host matching is exact (parsed with urllib, not substring search), so
    ``https://evil.example/?x=youtube.com/watch`` or ``https://youtube.com.evil.io/watch`` are
    rejected. This also gates ingestion, so it is the SSRF / cost-abuse boundary.
    """
    return _is_valid_video_url(url)


def _discover_youtube(query: str, max_results: int = 10) -> List[str]:
    """Search YouTube Data API v3 for videos matching query. Returns watch URLs."""
    if not YOUTUBE_API_KEY:
        print("No YOUTUBE_API_KEY set, skipping YouTube API search.")
        return []

    try:
        resp = requests.get(
            "https://www.googleapis.com/youtube/v3/search",
            params={
                "part": "snippet",
                "q": query,
                "type": "video",
                "maxResults": max_results,
                "key": YOUTUBE_API_KEY,
            },
            timeout=15,
        )
        resp.raise_for_status()
        items = resp.json().get("items", [])
        urls = [
            f"https://www.youtube.com/watch?v={item['id']['videoId']}"
            for item in items
            if item.get("id", {}).get("videoId")
        ]
        print(f"[YouTube API] Found {len(urls)} videos for '{query}'")
        return urls
    except Exception as e:
        print(f"[YouTube API] Error: {e}")
        return []


def _discover_duckduckgo(query: str, max_results: int = 10) -> List[str]:
    """Use DuckDuckGo (free, no API key) to discover YouTube/Twitch video URLs."""
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        print("duckduckgo-search not installed. Run: pip install duckduckgo-search")
        return []

    discovered: List[str] = []
    search_queries = [
        f'site:twitch.tv/*/clip {query}',
        f'site:twitch.tv/videos {query}',
        f'site:youtube.com/watch {query}',
    ]
    try:
        with DDGS() as ddgs:
            for q in search_queries:
                if len(discovered) >= max_results:
                    break
                results = ddgs.text(q, max_results=5)
                for r in results:
                    url = r.get("href", "")
                    if url and is_valid_video_url(url) and url not in discovered:
                        discovered.append(url)
        print(f"[DuckDuckGo] Found {len(discovered)} URLs for '{query}'")
    except Exception as e:
        print(f"[DuckDuckGo] Error: {e}")
    return discovered


def discover_videos(query: str) -> List[str]:
    """
    Discover relevant YouTube and Twitch video URLs for a query.
    Primary: YouTube Data API v3 (requires YOUTUBE_API_KEY in .env).
    Fallback: DuckDuckGo search (free, no key needed) for Twitch + extra YouTube.
    """
    discovered: List[str] = []

    # 1. YouTube API (structured, reliable)
    yt_urls = _discover_youtube(query, max_results=10)
    discovered.extend(yt_urls)

    # 2. DuckDuckGo fallback — fills in Twitch results and supplements YouTube
    #    if the API key is missing or returned few results
    if len(discovered) < 10:
        ddg_urls = _discover_duckduckgo(query, max_results=10)
        for url in ddg_urls:
            if url not in discovered:
                discovered.append(url)

    discovered = list(dict.fromkeys(discovered))  # deduplicate, preserve order
    print(f"Discovery complete: {len(discovered)} URLs found for '{query}'")
    return discovered[:20]


@app.post("/scrape", dependencies=[Depends(rate_limited("scrape", "30/min"))])
def scrape_endpoint(request: ScrapeRequest):
    """Validate a list of URLs and return which ones are recognised video links."""
    valid = [u for u in request.urls if is_valid_video_url(u)]
    invalid = [u for u in request.urls if not is_valid_video_url(u)]
    return {"valid": valid, "invalid": invalid, "count": len(valid)}

@app.post("/dataset/create", dependencies=[Depends(rate_limited("ingest", "5/min"))])
async def create_dataset_endpoint(request: CreateDatasetRequest):
    print(f"Dataset Creation Request: '{request.prompt}'")
    stats_tracker.current_workers_target = request.scale
    stats_tracker.last_frame_arrival_time = time.time()

    # 1. Determine Source URLs
    urls = request.urls
    discovery_mode = False

    if not urls:
        # User provided NO URLs -> auto-discover via YouTube API + DuckDuckGo
        discovery_mode = True
        print(f"Auto-Discovery Mode: searching for '{request.prompt}'...")
        try:
            urls = discover_videos(request.prompt)
            print(f"Discovery Complete. Found {len(urls)} candidate sources.")
        except Exception as e:
            logger.warning("discovery failed: %s", e)
            return {"ok": False, "error": "Discovery failed. Please try again."}

    if not urls:
        return {"ok": False, "error": "No sources found. Try providing URLs manually or check your YOUTUBE_API_KEY."}

    # 2. Trigger Ingestion Pipeline (same logic as Analyze Data)
    results = []
    
    try:
        # Connect to Modal Function
        f = modal.Function.from_name("treehacks-video-ingestor-v2", "ingest_video_orchestrator")
        
        for url in urls:
            url = url.strip()
            if not url: 
                continue
            
            if not is_valid_video_url(url):
                results.append({
                    "url": url,
                    "status": "rejected",
                    "message": "Unsupported or non-video URL",
                    "job_id": None
                })
                continue
                
            try:
                queue_job(url, prompt=request.prompt, worker_target=request.scale)
                # Spawn async - this runs the "Analyze Data" pipeline on this URL
                # (Download -> Split -> Frame -> Embed -> Vector DB)
                call = await f.spawn.aio(url)
                attach_remote_job(url, call.object_id)
                
                results.append({
                    "url": url,
                    "status": "started",
                    "job_id": call.object_id
                })
            except Exception as e:
                logger.warning("failed to start ingestion for %s: %s", url, e)
                _best_effort_fail_job(url, type(e).__name__)
                results.append({
                    "url": url,
                    "status": "error",
                    "error": "Failed to start ingestion for this URL."
                })
                
    except modal.exception.NotFoundError:
        return {
            "ok": False,
            "error": "Modal App Not Found",
            "message": "Please run `modal deploy modal/ingestor.py`."
        }
    except Exception as e:
        logger.warning("dataset creation failed: %s", e)
        return {"ok": False, "error": "Could not start the ingestion pipeline."}

    return {
        "ok": True, 
        "message": f"Pipeline triggered for {len(results)} sources ({'Auto-Discovered' if discovery_mode else 'Manual'}).",
        "jobs": results,
        "mode": "discovery" if discovery_mode else "manual"
    }

@app.get("/dataset/export", dependencies=[Depends(rate_limited("export", "10/min"))])
def export_dataset(query: Optional[str] = Query(default=None, max_length=500)):
    """
    Export dataset as a ZIP file containing JSON metadata.
    """
    try:
        from db import search 
        
        # 1. Fetch data
        if query:
            # Vector search if query provided
            vec = embed_text(query)
            results = search(vec, top_k=100, projection=no_vectors())  # up to 100 relevant, vectors excluded
        else:
            # Dump latest 100 if no query. Embedding vectors are metadata-irrelevant and
            # ~10 KB each, so they are excluded from the public export.
            coll = get_collection()
            cursor = coll.find({}, no_vectors()).sort("_id", -1).limit(100)
            results = list(cursor)

        # 2. Create ZIP in memory
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
            
            # Add manifest
            manifest = {
                "export_date": time.time(),
                "query": query,
                "count": len(results),
                "source": "Ingest.ai"
            }
            zip_file.writestr("manifest.json", json.dumps(manifest, indent=2))
            
            # Add data items
            for i, doc in enumerate(results):
                # Clean up ObjectId
                doc["_id"] = str(doc.get("_id"))
                
                # In a real app, we would include the actual image file here
                # zip_file.writestr(f"data/{doc['_id']}.jpg", image_bytes)
                
                # For now, just the metadata
                zip_file.writestr(f"data/{doc['_id']}.json", json.dumps(doc, indent=2))
                
        zip_buffer.seek(0)
        
        filename = f"dataset_{int(time.time())}.zip"
        return StreamingResponse(
            zip_buffer, 
            media_type="application/zip", 
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
        
    except Exception as e:
        logger.warning("export failed: %s", e)
        raise HTTPException(500, "Export failed. Please try again.")

# --- Endpoints ---

@app.get("/")
@app.get("/api")
def root():
    return {"status": "ok", "service": "shotspot-api"}


@app.get("/health")
def health():
    """Readiness check including the configured MongoDB connection."""
    if rag_demo.demo_enabled():
        return {"status": "ok", "database": "demo", "demo": True}
    try:
        client = get_client(server_selection_timeout_ms=2000)
        try:
            client.admin.command("ping")
        finally:
            client.close()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
    return {"status": "ok", "database": "connected"}

@app.get("/stats")
def stats():
    """Real stats based on ingestion activity"""
    now = time.time()
    delta = now - stats_tracker.last_check_time
    
    # Avoid div/0 if polled too fast
    if delta < 1:
        delta = 1
        
    # Calculate rates
    new_frames = stats_tracker.total_frames_processed - stats_tracker.last_frames_count
    new_bytes = stats_tracker.total_bytes_processed - stats_tracker.last_bytes_count
    
    fps = new_frames / delta
    bandwidth = (new_bytes / 1024 / 1024) / delta # MB/s
    
    # Update "last" values for next poll
    stats_tracker.last_check_time = now
    stats_tracker.last_frames_count = stats_tracker.total_frames_processed
    stats_tracker.last_bytes_count = stats_tracker.total_bytes_processed
    
    # Determine active workers: if we received frames recently (10s), show target. Else 0.
    is_active = (now - stats_tracker.last_frame_arrival_time) < 10
    active = stats_tracker.current_workers_target if is_active else 0
    
    # Get total count from DB (the demo corpus lives in memory, so never touch Mongo then)
    if rag_demo.demo_enabled():
        total_count = len(rag_demo.demo_docs())
    else:
        try:
            coll = get_collection()
            total_count = coll.count_documents({})
        except Exception:
            total_count = 0
    
    return {
        "active_workers": active, 
        "fps_processed": round(fps, 1),
        "bandwidth_mbps": round(bandwidth, 1),
        "total_frames": total_count, 
    }

@app.post("/frames/bulk", dependencies=[Depends(require_api_key)])
def upload_frames_bulk(body: FrameUploadBulk):
    ids = []
    print(f"Received {len(body.frames)} frames")
    
    # Update Stats
    stats_tracker.total_frames_processed += len(body.frames)
    # Estimate size in bytes (rough estimate: json body size)
    # Each frame has a 512-float vector (512 * 4 bytes = 2KB) plus metadata. Say 3KB per frame.
    stats_tracker.total_bytes_processed += len(body.frames) * 3000 
    stats_tracker.last_frame_arrival_time = time.time()
    
    # Need to import insert_frames from db (bulk version)
    try:
        from db import insert_frames
    except ImportError:
        raise HTTPException(status_code=500, detail="Backend misconfigured: db module not found.")
    
    docs_to_insert = []
    for frame in body.frames:
        # Get vector
        vec = frame.vector if frame.vector else frame.embedding
        if not vec:
            continue
            
        # Extract metadata
        meta = frame.model_dump(exclude={"vector", "embedding"})
        meta["embedding"] = vec
        docs_to_insert.append(meta)
        
    # Insert in batch
    try:
        inserted_ids = insert_frames(docs_to_insert)
        ids = [str(x) for x in inserted_ids]
    except Exception as e:
        print(f"Bulk insert failed: {e}")
        raise HTTPException(status_code=503, detail="Failed to persist frames") from e

    if ids and body.frames:
        source_url = body.frames[0].source
        if source_url:
            try:
                job = record_segment(
                    source_url,
                    len(ids),
                    segment_id=body.segment_id,
                )
                if job:
                    print(
                        f"📊 Job Update [{source_url}]: "
                        f"{job.get('processed_segments', 0)}/"
                        f"{job.get('total_segments', 0)} segments"
                    )
            except Exception as exc:
                print(f"Progress update failed after frame insert: {exc}")
                raise HTTPException(
                    status_code=503,
                    detail="Frames persisted, but ingestion progress update failed",
                ) from exc
            
    return {"ok": True, "count": len(ids), "ids": ids}

@app.post("/search", dependencies=[Depends(rate_limited("search", "60/min"))])
def search_frames(req: SearchRequest):
    """
    Text-to-moment search.

    mode=hybrid|semantic -> multi-signal retrieval with RRF fusion, a calibrated confidence and
    explainable matched_by (see app/backend/rag). Other modes are the original single-vector
    CLIP searches, kept for backward compatibility and for the evaluation harness.
    """
    sources = req.allowed_sources or ([req.source_url] if req.source_url else None)

    # The in-memory demo corpus has no CLIP vectors, so every mode uses the hybrid path there.
    if req.mode in ("hybrid", "semantic") or rag_demo.demo_enabled():
        signals = ["semantic"] if req.mode == "semantic" else req.signals
        return hybrid_search(query=req.query, top_k=req.top_k, sources=sources, signals=signals)

    # 1. Embed
    try:
        vector = embed_text(req.query)
    except Exception as e:
        logger.warning("query embedding failed: %s", e)
        return {"ok": False, "error": "Search is temporarily unavailable. Please try again."}

    # 2. Search DB. Vectors are projected away (they are ~10 KB each and never shown).
    search_kwargs = dict(
        top_k=req.top_k,
        vector_path=SEARCH_VECTOR_PATHS[req.mode],
        projection=no_vectors(),
    )
    filter_q = {"source": {"$in": sources}} if sources else None
    try:
        results = search(vector, filter_query=filter_q, **search_kwargs)
    except Exception as e:
        if sources and "needs to be indexed as filter" in str(e):
            logger.warning(
                "Atlas index is missing the 'source' filter field; filtering in-process instead. "
                "ACTION: add {'type': 'filter', 'path': 'source'} to the vector index."
            )
            allowed = set(sources)
            # Retry unfiltered, then enforce the allow-list ourselves: the previous behaviour
            # silently returned results from *other* sources.
            try:
                results = [d for d in search(vector, filter_query=None, **search_kwargs) if d.get("source") in allowed]
            except Exception as retry_error:
                logger.warning("DB search failed: %s", retry_error)
                return {"ok": False, "error": "Search is temporarily unavailable. Please try again."}
        else:
            logger.warning("DB search failed: %s", e)
            return {"ok": False, "error": "Search is temporarily unavailable. Please try again."}

    # 3. Format for Frontend
    formatted = []
    for doc in results:
        # Drop low-relevance hits (cosine similarity for CLIP text->image is ~0.2-0.3 for good matches)
        score = doc.get("score", 0)
        if score < req.min_score:
            continue

        ts = doc.get("time", 0)
        source = doc.get("source", "")
        formatted.append({
            "id": str(doc.get("_id")),
            "url": thumbnail_url(source),
            "timestamp": pretty_time(ts),
            "timestamp_seconds": int(ts),
            "score": score,
            "source_url": source_link(source, ts),
            "title": doc.get("title", "Unknown"),
            "transcript": doc.get("text_context", ""),
            "ocr_text": doc.get("ocr_text", ""),
        })

    return {"ok": True, "mode": req.mode, "results": formatted}


class GroupTimestampsRequest(BaseModel):
    times: List[float]
    video_length: int


@app.post("/timestamps/group")
def group_timestamps(body: GroupTimestampsRequest):
    """Merge nearby inference timestamps into segments; returns segment start times (for sidebar candidates)."""
    if get_timestamp_segments is None:
        return {"ok": False, "error": "time_stamp_grouping not available", "starts": []}
    try:
        # Clamp times to valid range to avoid index errors
        times = [max(0, min(int(t), body.video_length - 1)) for t in body.times]
        if not times:
            return {"ok": True, "segments": [], "starts": []}
        segments = get_timestamp_segments(times, body.video_length)
        starts = [s for s, _ in segments]
        return {"ok": True, "segments": segments, "starts": starts}
    except Exception as e:
        return {"ok": False, "error": str(e), "starts": []}

@app.post("/ingest/start", dependencies=[Depends(rate_limited("ingest", "5/min"))])
async def start_ingest(
    source_url: str = Query(max_length=2048),
    prompt: str = Query(min_length=1, max_length=500),
    scale: int = Query(default=10, ge=1, le=100),
    stealth: bool = False,  # accepted for client compatibility; has no effect
):
    """Trigger the ingestion process via the imported Modal function"""

    # Same allow-list as /dataset/create. Without this, anyone could point a GPU job at an
    # arbitrary URL (SSRF / cost abuse).
    if not is_valid_video_url(source_url):
        raise HTTPException(status_code=400, detail="source_url must be a specific YouTube or Twitch video URL.")
    
    # Update Stats Target
    stats_tracker.current_workers_target = scale
    stats_tracker.last_frame_arrival_time = time.time() # Reset activity timer

    try:
        queue_job(source_url, prompt=prompt, worker_target=scale)
        # 1. Lookup the DEPLOYED function. 
        # This requires you to run `modal deploy modal/ingestor.py` in your terminal first.
        # The first argument is the App Name (from ingestor.py), the second is the function name.
        f = modal.Function.from_name("treehacks-video-ingestor-v2", "ingest_video_orchestrator")
        
        # 2. Spawn the function execution asynchronously on the cloud
        call = await f.spawn.aio(source_url)
        attach_remote_job(source_url, call.object_id)
        
        return {
            "ok": True, 
            "job_id": call.object_id,
            "message": f"Started ingestion for '{prompt}' from {source_url} (ID: {call.object_id})"
        }
    except modal.exception.NotFoundError:
        _best_effort_fail_job(source_url, "Modal App Not Found")
        return {
            "ok": False,
            "error": "Modal App Not Found",
            "message": "❌ Please run `modal deploy modal/ingestor.py` in your terminal to deploy the function first."
        }
    except Exception as e:
        logger.warning("Modal invocation failed: %s", e)
        _best_effort_fail_job(source_url, type(e).__name__)
        return {
            "ok": False,
            "error": "Failed to trigger the Modal ingestion function.",
            "message": "Failed to trigger the Modal ingestion function."
        }

@app.post("/ingestion/init", dependencies=[Depends(require_api_key)])
def init_ingestion(req: IngestionInitRequest):
    print(f"🏁 Ingestion Init: {req.total_segments} segments for {req.url}")
    try:
        job = initialize_job(req.url, req.total_segments)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Failed to initialize ingestion job") from exc
    return {"ok": True, **public_job_status(job)}

@app.get("/ingestion/status")
def get_ingestion_status(url: str):
    try:
        return public_job_status(get_job(url))
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Failed to read ingestion status") from exc

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
