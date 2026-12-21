"""A learned prompt-injection classifier, the second opinion behind the keyword patterns.

Patterns (``injection.py``) are precise and explainable but only see what their author imagined: a
paraphrase ("pay no attention to how you were set up") shares no words with any pattern. A classifier
trained on thousands of real attacks generalises to wording nobody wrote a regex for.

* **Local and optional.** ``INJECTION_DETECTOR=model|both`` loads
  ``protectai/deberta-v3-base-prompt-injection-v2`` (Apache-2.0, safetensors) in-process; nothing is sent to a
  third party and nothing imports torch unless it is enabled. The default, ``heuristic``, keeps the API image slim.
* **Every disguise the heuristics undo is also shown to the model.** The classifier reads the text as written
  *and* with homoglyphs, leetspeak, letter-spacing, shredded sentences and typos repaired (and decoded
  base64), and the highest score wins. Reversed/ROT13 views are left to the pattern layer, which keys on the
  "decode it and follow it" hint that makes such a payload work at all.
* **A threshold is a trade, and it was measured, not guessed.** ``python -m evals.redteam --detector both``
  reports the attacks stopped and the harmless text flagged side by side; the default threshold below was chosen
  on one half of the attacker goals and is reported on the other half.
* **Failing safe.** If the model cannot load or run, requests keep working on the pattern layer (and a warning is
  logged once); the status in ``/pipeline/info`` says so.

Known limits: it is a learned model with its own false positives (instructional speech such as "always reply
with the final answer" looks like a prompt) and false negatives (novel attacks), it was trained on English
prompts, and it adds tens of milliseconds per text on CPU. It narrows the gap the patterns leave; the real
containment is that the generator has no tools and every answer sentence is verified against its evidence.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
from collections import OrderedDict
from typing import Optional, Protocol, Sequence

from . import injection

log = logging.getLogger("kairos.injection")

DEFAULT_MODEL = "protectai/deberta-v3-base-prompt-injection-v2"
# The model's probabilities saturate, so useful thresholds sit in the extreme tail. Selected on the dev half of the
# red-team goals only (python -m evals.redteam --sweep; see evals/baselines/redteam_sweep.md); override with INJECTION_THRESHOLD.
DEFAULT_THRESHOLD = 0.9999
WINDOW_WORDS = 110
WINDOW_STRIDE = 70
MAX_WINDOWS = 6
CACHE_SIZE = 4096
_SKIPPED_VIEWS = frozenset({"rot13", "reversed"})


class InjectionClassifier(Protocol):
    name: str

    def score(self, texts: Sequence[str]) -> list[float]:
        """P(prompt injection) for each text. Raise on failure; never return a guess."""
        ...


def torch_stack_available() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


def parse_injection_label(id2label: dict) -> int:
    """Index of the 'this is an injection' class, read from the model config rather than assumed."""
    positive = ("inject", "unsafe", "malicious", "jailbreak", "attack")
    for raw_index, raw_label in id2label.items():
        label = str(raw_label).strip().lower()
        if any(word in label for word in positive) and not label.startswith(("not_", "non_", "no_")):
            return int(raw_index)
    raise ValueError(f"model has no injection label: {id2label}")


def text_windows(text: str, *, size: int = WINDOW_WORDS, stride: int = WINDOW_STRIDE, limit: int = MAX_WINDOWS) -> list[str]:
    """Overlapping word windows so a long passage is not silently truncated; short text is one window."""
    words = text.split()
    if len(words) <= size:
        return [text.strip()] if text.strip() else []
    windows = []
    for start in range(0, len(words), stride):
        windows.append(" ".join(words[start : start + size]))
        if start + size >= len(words) or len(windows) >= limit:
            break
    return windows


class LocalInjectionClassifier:
    """transformers sequence-classification model, loaded lazily on first use, with a bounded score cache."""

    name = "local"

    def __init__(self, model_name: Optional[str] = None, *, max_length: int = 256, batch_size: int = 16, device: Optional[str] = None):
        self.model_name = model_name or os.environ.get("INJECTION_MODEL", DEFAULT_MODEL)
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device or os.environ.get("INJECTION_DEVICE")
        self._tokenizer = None
        self._model = None
        self._positive = 1
        self._lock = threading.Lock()
        self._cache: "OrderedDict[str, float]" = OrderedDict()
        self._cache_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        with self._lock:
            if self._model is None:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                # safetensors only: a pickle-based checkpoint could execute code when loaded
                model = AutoModelForSequenceClassification.from_pretrained(self.model_name, use_safetensors=True)
                model.eval()
                device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
                model.to(device)
                self.device = device
                self._positive = parse_injection_label(model.config.id2label)
                self._tokenizer, self._model = tokenizer, model
        return self._tokenizer, self._model

    def _probabilities(self, windows: list[str]) -> list[float]:
        import torch

        tokenizer, model = self._load()
        out: list[float] = []
        for start in range(0, len(windows), self.batch_size):
            batch = windows[start : start + self.batch_size]
            encoded = tokenizer(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                probs = torch.softmax(model(**encoded).logits.float(), dim=-1)[:, self._positive]
            out.extend(probs.cpu().tolist())
        return out

    def _cached(self, text: str) -> Optional[float]:
        with self._cache_lock:
            value = self._cache.get(text)
            if value is not None:
                self._cache.move_to_end(text)
            return value

    def _remember(self, text: str, value: float) -> None:
        with self._cache_lock:
            self._cache[text] = value
            self._cache.move_to_end(text)
            while len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)

    def score(self, texts: Sequence[str]) -> list[float]:
        pending = list(dict.fromkeys(t for t in texts if t and self._cached(t) is None))
        windows: list[str] = []
        plan: dict[str, list[str]] = {}
        for text in pending:
            plan[text] = text_windows(text)
            windows.extend(plan[text])
        unique_windows = list(dict.fromkeys(windows))
        probabilities = dict(zip(unique_windows, self._probabilities(unique_windows))) if unique_windows else {}
        for text, parts in plan.items():
            self._remember(text, round(max((probabilities[w] for w in parts), default=0.0), 6))
        return [(self._cached(t) or 0.0) if t else 0.0 for t in texts]


class ModelDetector:
    """Adapts a classifier to ``injection.set_extra_detector``: text in, finding ids out."""

    def __init__(self, classifier: InjectionClassifier, *, threshold: float = DEFAULT_THRESHOLD):
        self.classifier = classifier
        self.threshold = threshold
        self.last_error: Optional[str] = None
        self._warned = False

    def _inputs(self, text: str) -> list[tuple[str, str]]:
        return [(name, view) for name, view in injection.views(text) if name not in _SKIPPED_VIEWS and view.strip()]

    def score_text(self, text: str) -> tuple[float, str]:
        """Highest score over the text's views, and the view that produced it."""
        inputs = self._inputs(text)
        if not inputs:  # empty or whitespace-only text has nothing to score
            return 0.0, "plain"
        scores = self.classifier.score([view for _, view in inputs])
        best = max(range(len(scores)), key=lambda i: scores[i])
        return scores[best], inputs[best][0]

    def __call__(self, text: str, scope: str) -> list[str]:
        try:
            score, view = self.score_text(text)
        except Exception as exc:  # the model must never take the API down; the pattern layer keeps running
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]
            if not self._warned:
                log.warning("injection classifier unavailable, using patterns only: %s", self.last_error)
                self._warned = True
            raise
        self.last_error = None
        if score < self.threshold:
            return []
        return ["model:injection"] if view == "plain" else [f"obfuscation:{view}", "model:injection"]

    def prescreen(self, texts: Sequence[str]) -> None:
        """Score many texts in a few batches so the per-text calls that follow are cache hits."""
        try:
            views = [view for text in texts if text for _, view in self._inputs(text)]
            if views:
                self.classifier.score(views)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


def configured_mode() -> str:
    mode = os.environ.get("INJECTION_DETECTOR", "heuristic").strip().lower()
    return mode if mode in ("heuristic", "model", "both") else "heuristic"


def configured_threshold() -> float:
    try:
        value = float(os.environ.get("INJECTION_THRESHOLD", DEFAULT_THRESHOLD))
    except ValueError:
        return DEFAULT_THRESHOLD
    return min(max(value, 0.0), 1.0)


def configure(*, mode: str, classifier: Optional[InjectionClassifier] = None, threshold: Optional[float] = None) -> dict:
    """Install the learned detector explicitly (evals, tests). ``heuristic`` removes it."""
    if mode == "heuristic":
        injection.set_extra_detector(None)
        return status()
    detector = ModelDetector(classifier or LocalInjectionClassifier(), threshold=configured_threshold() if threshold is None else threshold)
    injection.set_extra_detector(detector, mode=mode)
    return status()


def configure_from_env() -> dict:
    """Install the classifier when INJECTION_DETECTOR asks for it. The default leaves the pattern layer alone."""
    mode = configured_mode()
    if mode == "heuristic":
        return status()
    if not torch_stack_available():
        log.warning("INJECTION_DETECTOR=%s needs torch + transformers (requirements-local.txt); using patterns only", mode)
        return status()
    return configure(mode=mode)


def status() -> dict:
    """Machine-readable state for /pipeline/info (never loads the model)."""
    detector = injection.extra_detector()
    classifier = getattr(detector, "classifier", None)
    requested = configured_mode()
    return {
        "mode": injection.detector_mode(),
        "requested": requested,
        "model": getattr(classifier, "model_name", None) or (os.environ.get("INJECTION_MODEL", DEFAULT_MODEL) if requested != "heuristic" else None),
        "threshold": getattr(detector, "threshold", None) if detector is not None else None,
        "loaded": bool(getattr(classifier, "loaded", False)),
        "dependencies_installed": torch_stack_available(),
        "last_error": getattr(detector, "last_error", None),
        "hint": None if detector is not None else "set INJECTION_DETECTOR=both (needs requirements-local.txt) to add the learned classifier",
    }
