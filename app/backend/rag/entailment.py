"""Natural-language-inference (NLI) entailment: the check lexical verification cannot make.

Lexical verification asks "are the claim's words in the evidence?". That is cheap and catches
invented numbers, names and off-topic sentences, but it is blind to the most dangerous kind of
hallucination: the right words with the wrong relationship.

    evidence  "Martinez passed the ball to Rivera, who scored."
    claim     "Rivera passed the ball to Martinez, who scored."      <- every word is in the evidence

An NLI model reads a (premise, hypothesis) pair and says whether the premise *entails*,
*contradicts* or is *neutral* to the hypothesis. Here the premise is the cited evidence and the
hypothesis is the answer sentence, so "entailed" is exactly the property we want: the claim follows
from what the video actually says.

Design choices (and their limits):

* Local and optional. The model runs in-process (``ENTAILMENT_BACKEND=local``; needs
  ``requirements-local.txt``); nothing is sent to a third party and the API image stays slim.
  Nothing imports torch unless the backend is enabled.
* Evidence is read in *windows* (single sentences, adjacent pairs, the whole passage when short) and
  the claim is judged against the best window. NLI models are trained on sentence-length premises;
  feeding a long transcript dilutes the signal and silently truncates.
* The score is a probability from a small model (see ``DEFAULT_NLI_MODEL``), not a proof. It is one
  signal among several and is calibrated on ``evals/data/entailment_challenge.jsonl`` by
  ``python -m evals.verifier_eval``; read the measured catch/false-reject rates there before relying on it.
* Fail closed where asked. ``verify=nli`` treats "no checker available" as a failed check rather
  than quietly skipping it (see ``verification.verify_answer``).
"""

from __future__ import annotations

import importlib.util
import os
import threading
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence

from .text import split_sentences

# Chosen by measurement on the challenge set: see docs/EVALS.md for the comparison.
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
DEFAULT_ENTAIL_THRESHOLD = 0.5
MAX_WINDOWS = 16
WINDOW_MAX_WORDS = 80


@dataclass(frozen=True)
class NLIScore:
    """Best-window NLI probabilities for one (evidence, claim) pair."""

    entailment: float  # P(claim follows from the evidence), max over evidence windows
    contradiction: float  # P(claim conflicts with the evidence), max over windows (0 for binary models)
    support: str = ""  # the evidence window that entailed the claim best (for UI highlighting)


class EntailmentChecker(Protocol):
    name: str

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScore]:
        """Score ``(evidence, claim)`` pairs. Raise on failure; never return a guess."""
        ...


def evidence_windows(text: str, *, max_words: int = WINDOW_MAX_WORDS, max_windows: int = MAX_WINDOWS) -> list[str]:
    """Overlapping sentence windows of one evidence passage (lines are kept apart: title / speech / screen text).

    Order is "most informative first" (whole passage, then pairs, then single sentences), so the
    cap on ``max_windows`` drops the least useful windows, not the most useful.
    """
    windows: list[str] = []
    for line in (text or "").splitlines():
        sentences = split_sentences(line)
        if not sentences:
            continue
        whole = " ".join(sentences)
        if len(whole.split()) <= max_words:
            windows.append(whole)
        for i in range(len(sentences) - 1):
            pair = f"{sentences[i]} {sentences[i + 1]}"
            if len(pair.split()) <= max_words:
                windows.append(pair)
        windows.extend(sentences)
    return list(dict.fromkeys(windows))[:max_windows]


def parse_labels(id2label: dict) -> dict[str, int]:
    """Map a model config's ``id2label`` to {'entailment','contradiction','neutral'} -> index.

    NLI checkpoints disagree about label order (and some are binary: entailment / not_entailment),
    so the mapping is read from the config instead of assumed.
    """
    mapping: dict[str, int] = {}
    for raw_index, raw_label in id2label.items():
        label = str(raw_label).strip().lower().replace("-", "_").replace(" ", "_")
        index = int(raw_index)
        if label.startswith("not_entail") or label in ("neutral", "not_entailment"):
            mapping.setdefault("neutral", index)
        elif label.startswith("entail"):
            mapping["entailment"] = index
        elif label.startswith("contradict"):
            mapping["contradiction"] = index
    if "entailment" not in mapping:
        raise ValueError(f"model has no entailment label: {id2label}")
    return mapping


def torch_stack_available() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


class LocalEntailment:
    """transformers sequence-classification NLI model, loaded lazily on first use."""

    name = "local"

    def __init__(
        self,
        model_name: Optional[str] = None,
        *,
        max_length: int = 256,
        batch_size: int = 16,
        device: Optional[str] = None,
    ):
        self.model_name = model_name or os.environ.get("ENTAILMENT_MODEL", DEFAULT_NLI_MODEL)
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device or os.environ.get("ENTAILMENT_DEVICE")
        self._tokenizer = None
        self._model = None
        self._labels: dict[str, int] = {}
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        with self._lock:
            if self._model is None:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
                model.eval()
                device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
                model.to(device)
                self.device = device
                self._labels = parse_labels(model.config.id2label)
                self._tokenizer, self._model = tokenizer, model
        return self._tokenizer, self._model

    def _probabilities(self, rows: list[tuple[str, str]]) -> list[list[float]]:
        import torch

        tokenizer, model = self._load()
        out: list[list[float]] = []
        for start in range(0, len(rows), self.batch_size):
            batch = rows[start : start + self.batch_size]
            encoded = tokenizer(
                [premise for premise, _ in batch],
                [hypothesis for _, hypothesis in batch],
                padding=True,
                truncation="only_first",  # never cut the claim; shorten the evidence window instead
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                probs = torch.softmax(model(**encoded).logits.float(), dim=-1).cpu().tolist()
            out.extend(probs)
        return out

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[NLIScore]:
        plan: list[list[str]] = []  # evidence windows per pair
        rows: list[tuple[str, str]] = []
        for evidence, claim in pairs:
            windows = evidence_windows(evidence) or [evidence.strip()]
            plan.append(windows)
            rows.extend((window, claim) for window in windows)
        probabilities = self._probabilities([r for r in rows if r[0]]) if any(r[0] for r in rows) else []

        scores: list[NLIScore] = []
        cursor = 0
        entail_index = self._labels.get("entailment", 0)
        contra_index = self._labels.get("contradiction")
        for windows in plan:
            best_entail, best_contra, best_window = 0.0, 0.0, ""
            for window in windows:
                if not window:
                    continue
                probs = probabilities[cursor]
                cursor += 1
                entail = probs[entail_index]
                contra = probs[contra_index] if contra_index is not None else 0.0
                if entail >= best_entail:
                    best_entail, best_window = entail, window
                best_contra = max(best_contra, contra)
            scores.append(NLIScore(entailment=round(best_entail, 4), contradiction=round(best_contra, 4), support=best_window))
        return scores


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def entail_threshold() -> float:
    try:
        return float(os.environ.get("ENTAILMENT_THRESHOLD", DEFAULT_ENTAIL_THRESHOLD))
    except ValueError:
        return DEFAULT_ENTAIL_THRESHOLD


def get_entailment_checker() -> Optional[EntailmentChecker]:
    """ENTAILMENT_BACKEND=off (default) | local. Returns None when disabled or unavailable."""
    if os.environ.get("ENTAILMENT_BACKEND", "off").strip().lower() != "local":
        return None
    if not torch_stack_available():
        return None
    return LocalEntailment()


def entailment_status(checker: Optional[EntailmentChecker] = None) -> dict:
    """Machine-readable state for /pipeline/info (never loads the model)."""
    backend = os.environ.get("ENTAILMENT_BACKEND", "off").strip().lower()
    return {
        "enabled": checker is not None,
        "backend": backend,
        "model": getattr(checker, "model_name", None) or (os.environ.get("ENTAILMENT_MODEL", DEFAULT_NLI_MODEL) if backend == "local" else None),
        "threshold": entail_threshold(),
        "loaded": bool(getattr(checker, "loaded", False)),
        "dependencies_installed": torch_stack_available(),
        "hint": None if checker is not None else "set ENTAILMENT_BACKEND=local (needs requirements-local.txt) to enable verify=nli",
    }
