"""Record and replay LLM calls (a "cassette", like VCR for model APIs).

Why: the generative path is the hardest part of a RAG system to test. A live model costs money, needs
credentials, and answers differently every run, so a regression in prompts, parsing or verification
cannot be told apart from model noise. A cassette removes the noise:

* ``record`` calls the real model once per distinct request and writes request-hash -> response to a JSON tape.
* ``replay`` never touches the network. A request that is not on the tape raises ``cassette_miss``, so a
  prompt change cannot silently reuse a stale answer; it fails loudly and asks for a re-record.
* ``auto`` (default) replays what it has and records what it does not.

With a tape the evaluation (``python -m evals.rag_eval``) and the verification pipeline run offline, in CI, with
identical model output every time: only your code can change the result.

    LLM_CASSETTE=evals/cassettes/demo.json LLM_CASSETTE_MODE=record   # once, with credentials
    LLM_CASSETTE=evals/cassettes/demo.json LLM_CASSETTE_MODE=replay   # everywhere else

The key is a hash of the exact system prompt, user prompt, schema and token limit; the tape stores a short preview
of the question for humans, and the model's response, which quotes your corpus. Treat a tape made from private
videos as private data.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Optional

from .generation import LLMClient, LLMError, LLMResult

TAPE_VERSION = 1
MODES = ("record", "replay", "auto")


def request_key(system: str, user: str, schema: dict, max_tokens: int) -> str:
    """Stable identity of one model request (independent of dict ordering)."""
    canonical = json.dumps([system, user, schema, max_tokens], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CassetteLLM:
    """An LLM client backed by a tape; wraps a real client for recording, or stands alone for replay."""

    def __init__(self, inner: Optional[LLMClient], path: Path | str, mode: str = "auto"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "record" and inner is None:
            raise ValueError("record mode needs a real LLM client to record from")
        self.inner = inner
        self.path = Path(path)
        self.mode = mode
        self._lock = threading.Lock()
        self._tape: dict[str, Any] = {"version": TAPE_VERSION, "model": getattr(inner, "model", None), "entries": {}}
        if self.path.exists():
            self._tape = self._read()  # a record run extends an existing tape; delete the file to start over
        self.hits = 0
        self.misses = 0

    # -- attributes other code reads from an LLM client -------------------------------------------------------------
    @property
    def model(self) -> str:
        return getattr(self.inner, "model", None) or self._tape.get("model") or "cassette"

    @property
    def provider(self) -> str:
        inner = getattr(self.inner, "provider", None)
        return f"{inner}+cassette" if inner else "cassette"

    @property
    def effort(self):
        return getattr(self.inner, "effort", None)

    @property
    def host(self):
        return getattr(self.inner, "host", None)

    # -- tape -------------------------------------------------------------------------------------------------------
    def _read(self) -> dict[str, Any]:
        try:
            tape = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise LLMError("cassette_unreadable") from exc
        if not isinstance(tape, dict) or tape.get("version") != TAPE_VERSION or not isinstance(tape.get("entries"), dict):
            raise LLMError("cassette_format_unsupported")
        return tape

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(handle, "w") as fh:
                json.dump(self._tape, fh, indent=1, ensure_ascii=False, sort_keys=True)
                fh.write("\n")
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def __len__(self) -> int:
        return len(self._tape["entries"])

    # -- the client interface ---------------------------------------------------------------------------------------
    def complete_json(self, *, system: str, user: str, schema: dict, max_tokens: int = 4096) -> LLMResult:
        key = request_key(system, user, schema, max_tokens)
        with self._lock:
            entry = None if self.mode == "record" else self._tape["entries"].get(key)
            if entry is not None:
                self.hits += 1
                return LLMResult(
                    data=copy.deepcopy(entry["data"]),
                    model=entry.get("model") or self.model,
                    input_tokens=int(entry.get("input_tokens") or 0),
                    output_tokens=int(entry.get("output_tokens") or 0),
                    request_id=entry.get("request_id"),
                )
            self.misses += 1
            if self.mode == "replay" or self.inner is None:
                raise LLMError("cassette_miss")  # a changed prompt must be re-recorded, never answered from a stale tape
        result = self.inner.complete_json(system=system, user=user, schema=schema, max_tokens=max_tokens)
        with self._lock:
            self._tape["model"] = result.model
            self._tape["entries"][key] = {
                "preview": user.strip().replace("\n", " ")[:160],
                "data": result.data,
                "model": result.model,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "request_id": result.request_id,
            }
            self._save()
        return result


def wrap_from_env(inner: Optional[LLMClient]) -> Optional[LLMClient]:
    """Apply ``LLM_CASSETTE`` / ``LLM_CASSETTE_MODE`` to the configured client (no-op when unset)."""
    path = os.environ.get("LLM_CASSETTE", "").strip()
    if not path:
        return inner
    mode = os.environ.get("LLM_CASSETTE_MODE", "auto").strip().lower()
    if mode not in MODES:
        mode = "auto"
    if mode == "record" and inner is None:
        return None  # nothing to record from: fall back to extractive answers rather than failing the API
    if inner is None and not Path(path).exists():
        return None
    return CassetteLLM(inner, path, mode)
