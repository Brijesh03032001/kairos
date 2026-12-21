# Embeddings in Kairos

An **embedding** turns something (an image, a sentence) into a list of numbers, a *vector*, so that
things with similar meaning end up close together. Search then becomes "find the stored vectors
nearest to the query's vector". Kairos keeps several kinds of vector because each model is good at
a different job. This page lists every one, where it lives, and how to turn on the optional ones.

The same list is available live from the running API (`GET /pipeline/info`) and in the **Trust**
tab, generated from `EMBEDDING_CATALOG` in `app/backend/rag/embeddings.py`.

## 1. Everything the pipeline uses

| # | Model | Kind | Input | Dim | Stored in field | When computed |
|---|---|---|---|---:|---|---|
| 1 | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` (image tower) | embedding | one video frame, every 5 s | 512 | `visual_embedding` | ingestion (Modal GPU) |
| 2 | same CLIP (text tower) | embedding | the 15 s segment transcript | 512 | `transcript_embedding` | ingestion |
| 3 | same CLIP (text tower) | embedding | EasyOCR text found in the frame | 512 | `ocr_embedding` | ingestion |
| 4 | normalised sum of whichever of 1–3 exist | fusion | (not a model) | 512 | `embedding` | ingestion |
| 5 | same CLIP (text tower) | embedding | the user's **query** | 512 | not stored | each search |
| 6 | `BAAI/bge-small-en-v1.5` *(optional)* | embedding | title + transcript + OCR text | 384 | `text_embedding` | backfill script + each search |
| 7 | `cross-encoder/ms-marco-MiniLM-L-6-v2` *(optional)* | re-ranker | (query, passage) pairs | n/a | not stored | each search, top results only |
| 8 | `openai/whisper-tiny` | speech-to-text | audio of each segment | n/a | `text_context` | ingestion |
| 9 | EasyOCR (English) | OCR | the frame at source resolution | n/a | `ocr_text` | ingestion |
| 10 | `cross-encoder/nli-deberta-v3-xsmall` *(optional)* | entailment checker | (evidence, sentence) pairs | n/a | not stored | each answer, per sentence (`verify: "nli"`) |
| 11 | `protectai/deberta-v3-base-prompt-injection-v2` *(optional)* | injection classifier | the question and each piece of evidence | n/a | not stored | each request (`INJECTION_DETECTOR=model\|both`) |

Models 8 and 9 are **not embeddings**; they produce the *text* that models 2, 3 and 6 embed. They are
listed because their errors flow into everything downstream. Models 10 and 11 are not embeddings either:
they never retrieve anything, they **check** (section 5b).

Ingestion details (`modal_infra/ingestor.py`): the video is split into overlapping 15-second
segments; one frame is sampled every 5 seconds, so about three frames share one transcript. OCR keeps
only detections with confidence ≥ 0.35.

## 2. Why CLIP, and where it is weak

CLIP learns one shared space for **images and short text**, so a text query like "a red car on a
mountain road" can be compared directly with frame vectors. That is what makes searching *pictures*
by words possible, and it is why the project is built on it.

Weaknesses, all of which motivated the additions below:

* **Text-to-text is its weak spot.** The text tower was trained to match *images*, not to match a
  question against a paragraph of speech. A paraphrased spoken answer ("the shield reached about 1,650
  degrees" vs "how hot does the heat shield get?") is often missed.
* **77-token limit.** Transcripts and OCR longer than 77 tokens are truncated before embedding.
* **Fusion is a blunt average.** The fused vector adds whichever modalities exist with equal weight; a
  frame with a long OCR block and a weak image can be dominated by the OCR.
* **English-centric**, and no notion of "nothing here matches": cosine similarity always returns the
  nearest vector, however far.

## 3. The five retrieval signals

At query time `HybridRetriever` (`app/backend/rag/retrieval.py`) queries up to five embedding fields
plus a keyword signal, then combines the ranked lists:

| Signal | Source | Needs |
|---|---|---|
| `fused` | CLIP query vs `embedding` | Atlas + CLIP query embedder |
| `visual` | CLIP query vs `visual_embedding` | same |
| `transcript` | CLIP query vs `transcript_embedding` | same |
| `ocr` | CLIP query vs `ocr_embedding` | same |
| `semantic` | BGE query vs `text_embedding` | backfill + `SEMANTIC_EMBEDDING_BACKEND` |
| `lexical` | BM25 over the candidate pool's title/transcript/OCR | nothing (always on) |

They are merged with **weighted Reciprocal Rank Fusion** (`weight / (60 + rank)`): using *ranks*
rather than raw scores avoids having to calibrate CLIP cosines against BGE cosines, which live on
different scales. A tiny **query router** counts keyword hints and shifts weights: on-screen-text
questions (digits, quotes, "slide", "written", "reads") favour `ocr` and `lexical`; spoken-content
questions ("said", "mentions", "explains") favour `transcript`, `semantic` and `lexical`; visual
questions (colours, "wearing", "close-up") favour `visual` and `fused`. A tie or no hints leaves every
weight at 1.0 ("mixed"). The router is a regex heuristic and untuned.

`lexical` is a pure keyword match computed over the *same candidate pool*, not a separate index, so
it adds exact-word recall (names, numbers, product codes that embeddings blur) at no storage cost.

Signals degrade gracefully: if a signal fails or is not configured, the others still answer and the
response reports which signals were used (`retrieval.signals_used`, `retrieval.signal_errors`).

## 4. The optional semantic text embedding (BGE)

`BAAI/bge-small-en-v1.5` is a 384-dimension model trained for **passage retrieval**, i.e. matching a
question to the text that answers it. It is small (~130 MB) and runs on CPU.

* **Query side** gets an instruction prefix (`Represent this sentence for searching relevant
  passages: `); documents get none. This is required for BGE; using the wrong prefix silently hurts
  retrieval, which is why it is in `prefixes_for()` and unit-tested.
* **Document side** embeds `title + transcript + OCR` for each frame. Many frames share one
  transcript, so identical texts are embedded once and reused.
* Vectors are L2-normalised so cosine similarity is a dot product.

### Turning it on for an existing index (no re-ingestion)

The backfill only needs the text already stored on each frame, so no video is re-downloaded or
re-processed.

```bash
pip install -r requirements-local.txt                       # sentence-transformers
python scripts/backfill_text_embeddings.py --dry-run        # 1. report only; no writes, no model load
python scripts/backfill_text_embeddings.py --batch 128      # 2. embed + write (resumable)
python scripts/backfill_text_embeddings.py --update-index   # 3. add the 384-d field to the Atlas index
export SEMANTIC_EMBEDDING_BACKEND=local                      # 4. use it at query time (or: modal)
```

Notes:

* The script only touches frames **without** `text_embedding`, so it is safe to re-run or stop.
* Step 3 changes the Atlas index definition; the new field takes about a minute to become
  queryable. Do step 3 *after* step 2 so queries are never routed to an empty field.
* `--source URL` restricts the backfill to one video; `--limit N` caps the work for a trial.
* `SEMANTIC_EMBEDDING_BACKEND=modal` calls the `embed_semantic` Modal function (own image) instead of
  loading the model in the API process; deploy `modal_infra/embedder.py` first.
* **New videos** are ingested by the Modal pipeline, which does not yet compute `text_embedding`.
  Re-run the backfill after ingesting (it picks up only the new frames).

## 5. The optional cross-encoder re-ranker

A **bi-encoder** (CLIP, BGE) embeds the query and the document *separately*, so it is fast but
coarse. A **cross-encoder** reads the query and one passage *together* and outputs a relevance
score, which is slower but much sharper. Kairos runs it only on the already-fused top results.

Enable with `RERANKER=cross-encoder` (model: `RERANKER_MODEL`). Its raw score (a logit) is used two
ways: blended into the confidence score, and, in extractive mode, as a gate: items with logit ≤ 0 are
not quoted. On the dev set the logits separated cleanly (answerable, exact wording: +3.9 to +8.9;
unanswerable hard negatives: -1.5 to -11). **Paraphrased** answerable questions also scored negative
(-3.8 to -8.2), which is the trade-off: it never guessed, but it also declined three valid questions.
See [RAG_AND_GUARDRAILS.md](RAG_AND_GUARDRAILS.md) §10.

## 5b. Two small models that check instead of retrieve

Both run locally on CPU, are off or optional by default, and need `requirements-local.txt`.

* **NLI entailment checker** (`ENTAILMENT_BACKEND=local`, then `verify: "nli"` per request). Natural-language
  inference asks whether a premise (the cited video text) *entails* a hypothesis (the answer sentence). It
  catches what word overlap cannot: negation and swapped roles ("the rover landed on Mars" vs "Mars landed on
  the rover"). On a 90-claim challenge set it caught 92% [82–97] of unsupported sentences where the word-level
  checks caught 25%, at 3% [0–13] false rejects and about 8 ms per sentence. Its known gap is causal reversal.
  A sentence is kept only if entailment is at least `ENTAILMENT_THRESHOLD` (0.5, chosen on a dev split).
* **Prompt-injection classifier** (`INJECTION_DETECTOR=model` or `both`). A DeBERTa model fine-tuned to
  tell instructions-to-a-model from ordinary text. It exists because keyword patterns cannot see a paraphrase
  with no trigger words: on 891 disguised attempts the patterns alone stopped 85% and with the classifier 91%,
  at 15% of harmless look-alikes flagged. It over-fires on ordinary instructional speech (it flagged "Read
  the instructions on the box before you begin."), which is why the default stays `heuristic`.
  `INJECTION_THRESHOLD` (0.9999) was chosen on half the trials and confirmed on the other half.

Numbers, intervals and caveats: [EVALS.md](EVALS.md).

## 6. Atlas index

One index (`frame_vectors` on collection `frames`) holds all vector fields, each `cosine`:

```json
{
  "fields": [
    {"type": "vector", "path": "embedding",            "numDimensions": 512, "similarity": "cosine"},
    {"type": "vector", "path": "visual_embedding",     "numDimensions": 512, "similarity": "cosine"},
    {"type": "vector", "path": "transcript_embedding", "numDimensions": 512, "similarity": "cosine"},
    {"type": "vector", "path": "ocr_embedding",        "numDimensions": 512, "similarity": "cosine"},
    {"type": "vector", "path": "text_embedding",       "numDimensions": 384, "similarity": "cosine"},
    {"type": "filter", "path": "source"}
  ]
}
```

The `text_embedding` entry is only added when you pass `semantic_dimensions=384` (the
`--update-index` flag does this); the default definition is unchanged. The `source` **filter** field
matters for security: without it, source-restricted searches cannot be filtered inside Atlas. The API
re-checks the source in code, so a missing filter index can no longer leak other sources' frames, but
filtering after the nearest-neighbour step can return fewer than `k` results. See
[ATLAS_VECTOR_INDEX.md](ATLAS_VECTOR_INDEX.md).

## 7. What would improve retrieval most (not done)

1. **Caption each frame with a vision-language model at ingestion** and embed the caption with BGE.
   This turns "what is on screen" from a CLIP-only guess into searchable text, and gives the answer
   writer something real to quote for visual questions (today a frame with no text is "visual only"
   and the writer is told it cannot describe it). This is the single biggest quality gain.
2. **Replace Whisper-tiny** with a larger ASR model (and keep word timestamps). Most "wrong
   transcript" problems start here. Note: the model is hard-coded as `model_id = "openai/whisper-tiny"`
   in `modal_infra/ingestor.py`; the `WHISPER_MODEL` constant at the top of that file (and in
   `modal_infra/transcription.py`) is **not used by the ingestion path**, so changing it does nothing.
3. **Chunk long transcripts** instead of truncating to 77 CLIP tokens; BGE accepts 512.
4. **Atlas `$search` (BM25) + `$vectorSearch` hybrid** server-side instead of the in-pool lexical
   signal, so keyword recall is not limited to the vector candidates.
5. **Tune** the router weights, confidence anchors and fusion constant on labelled data from your own
   videos with `evals/run.py` and `evals/rag_eval.py --sweep`.
6. Evaluate a stronger multilingual or larger text embedding (e.g. a `bge-base` or `e5` family model);
   `prefixes_for()` already knows the BGE and E5 prefix conventions.

> I have **not** measured the recall improvement from the BGE signal on a real index: only the
> answer-layer eval on the demo corpus (§10 of the RAG doc) and unit tests were run. Run
> `python -m evals.run --mode hybrid` against your labelled benchmark and compare with `--mode fused`
> before claiming a gain.
