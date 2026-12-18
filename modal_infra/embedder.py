import modal
import os
import sys

# Add project root to path to allow imports from ingestor
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import shared configuration
from modal_infra.ingestor import image, MODEL_REPO

app = modal.App("clip-embedder")

@app.cls(
    image=image,
    gpu="A10G",
    min_containers=0,
    scaledown_window=60
)
class CLIPEmbedder:
    def __enter__(self):
        from transformers import CLIPProcessor, CLIPModel
        import torch
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"⚡ Loading CLIP model on {self.device}...")
        
        # Load model (cached in image)
        self.model = CLIPModel.from_pretrained(MODEL_REPO).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(MODEL_REPO)
        print("✅ CLIP model ready.")

    @modal.method()
    def embed_text(self, text: str):
        import torch
        import numpy as np

        inputs = self.processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(self.device)
        with torch.no_grad():
            emb = self.model.get_text_features(**inputs)
            emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
            return emb.cpu().numpy()[0].tolist()

    @modal.fastapi_endpoint(method="POST", label="embed")
    def web_embed(self, item: dict):
        """
        Web endpoint for embedding text.
        Usage: POST /embed {"text": "your text here"}
        """
        text = item.get("text")
        if not text:
            return {"error": "No text provided"}
        
        return {"embedding": self.embed_text.local(text)}

# --- Warm-container model cache -------------------------------------------------------------
# The original module-level `embed_text` reloaded CLIP from disk on *every* call (seconds of
# latency per query, plus GPU memory churn). Keep the model per container instead.
_CLIP = {}


def _clip():
    if "model" not in _CLIP:
        from transformers import CLIPProcessor, CLIPModel
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _CLIP["device"] = device
        _CLIP["model"] = CLIPModel.from_pretrained(MODEL_REPO).to(device).eval()
        _CLIP["processor"] = CLIPProcessor.from_pretrained(MODEL_REPO)
    return _CLIP["model"], _CLIP["processor"], _CLIP["device"]


@app.function(image=image, gpu="A10G", min_containers=0, scaledown_window=60)
def embed_text(text: str) -> list:
    """Module-level function so api.py can do: from modal_infra.embedder import embed_text; embed_text.remote(t)"""
    import torch

    model, processor, device = _clip()
    inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        emb = model.get_text_features(**inputs)
        emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
    return emb.cpu().numpy()[0].tolist()


# --- Dedicated semantic text embedding (optional signal, see app/backend/rag/embeddings.py) ---
# CPU-sized on purpose: bge-small is 33M parameters and a query is one short sentence.
SEMANTIC_MODEL = "BAAI/bge-small-en-v1.5"
_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

semantic_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "sentence-transformers>=3.0.0", "torch", "numpy"
)


@app.function(image=semantic_image, min_containers=0, scaledown_window=120)
def embed_semantic(text: str, is_query: bool = True) -> list:
    """384-d L2-normalised BGE embedding; queries get the retrieval instruction prefix."""
    global _SEMANTIC
    try:
        _SEMANTIC
    except NameError:
        from sentence_transformers import SentenceTransformer

        _SEMANTIC = SentenceTransformer(SEMANTIC_MODEL)
    vector = _SEMANTIC.encode(
        (_QUERY_PREFIX + text) if is_query else text, normalize_embeddings=True
    )
    return [float(x) for x in vector]


@app.local_entrypoint()
def main(text: str = "test query"):
    print(f"Embedding '{text}'...")
    vector = embed_text.remote(text)
    print(f"Vector (first 5 dim): {vector[:5]}... Total dims: {len(vector)}")
