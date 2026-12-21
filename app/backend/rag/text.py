"""Dependency-free text utilities shared by retrieval, guardrails and verification."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from typing import Iterable, Sequence

# Generic English stopwords plus a few words that are noise in *video* queries
# ("show me the moment where ..."). Kept short on purpose: this feeds lexical
# matching and claim verification, where over-aggressive pruning hurts recall.
STOPWORDS = frozenset(
    """a an and are as at be been being but by can could did do does for from had has
    have he her his how i if in into is it its just me more most my no not of on or
    our out over she should so some such than that the their them then there these
    they this those to too up us was we were what when where which who whom why will
    with would you your about after again all also am any because before between both
    down during each few further here him once only other own same under until very
    while yes shown show shows video clip moment scene part""".split()
)

# A word carried over from an earlier turn of a conversation counts a quarter as much as a word the user typed,
# both when scoring retrieval confidence and when choosing which sentence to quote.
CONTEXT_WEIGHT = 0.25

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_NUMBER_RE = re.compile(r"\d+(?:[.,:]\d+)*%?")


def stem(token: str) -> str:
    """Very light suffix stripping (not Porter): enough to match plural/-ing/-ed forms."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    for suffix in ("ingly", "edly", "ing", "ed", "es", "s", "ly"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def tokenize(text: str, *, keep_stopwords: bool = False, do_stem: bool = True) -> list[str]:
    """Lowercase word tokens; stopwords dropped and light stemming applied by default."""
    tokens = _TOKEN_RE.findall(unicodedata.normalize("NFKC", text or "").lower())
    out: list[str] = []
    for token in tokens:
        token = token.split("'")[0] if token.endswith(("'s", "'S")) else token
        if not keep_stopwords and token in STOPWORDS:
            continue
        out.append(stem(token) if do_stem else token)
    return out


def normalize_for_match(text: str) -> str:
    """Canonical form for verbatim-quote checks: lowercase alphanumerics, single spaces."""
    return " ".join(tokenize(text, keep_stopwords=True, do_stem=False))


def quote_coverage(quote: str, evidence: str) -> float:
    """Fraction of the quote covered by its longest contiguous run inside the evidence.

    1.0 means the quote appears verbatim (after normalisation). A quote that was
    paraphrased or partly invented scores lower; ASR/punctuation differences do
    not matter because comparison is on normalised tokens.
    """
    q = normalize_for_match(quote).split()
    e = normalize_for_match(evidence).split()
    if not q or not e:
        return 0.0
    match = SequenceMatcher(None, q, e, autojunk=False).find_longest_match(0, len(q), 0, len(e))
    return match.size / len(q)


def split_sentences(text: str, *, max_words: int = 40) -> list[str]:
    """Sentence split that also chunks very long unpunctuated ASR output."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    sentences: list[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(text):
        words = raw.split()
        if len(words) <= max_words:
            if raw.strip():
                sentences.append(raw.strip())
            continue
        for start in range(0, len(words), max_words):
            chunk = " ".join(words[start : start + max_words]).strip()
            if chunk:
                sentences.append(chunk)
    return sentences


def numbers_in(text: str) -> set[str]:
    """Numeric tokens in a canonical form ('4,200' -> '4200', trailing '.'/',' removed)."""
    found: set[str] = set()
    for raw in _NUMBER_RE.findall(text or ""):
        cleaned = raw.rstrip(".,:").replace(",", "")
        if cleaned:
            found.add(cleaned)
    return found


_UNIT_WORDS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS_WORDS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_SCALE_WORDS = {"thousand": 10**3, "million": 10**6, "billion": 10**9}


def spelled_numbers(text: str) -> set[str]:
    """Numbers written as words ('thirty-four', 'three hundred and thirty', 'six') as canonical digit strings.

    A lone "one" is ignored: it is far more often a pronoun ("the one who") than a quantity.
    ASR transcripts spell numbers out ("ninety seconds") while on-screen text and answers use digits,
    so number checks must compare both forms or they reject faithful sentences and miss "six" vs "eight".
    """
    words = re.findall(r"[a-z]+", unicodedata.normalize("NFKC", text or "").lower())
    found: set[str] = set()
    total = current = 0  # total: finished thousand/million groups; current: the group being built
    last: str | None = None  # kind of the previous number word: unit | tens | hundred | scale
    run: list[str] = []

    def flush() -> None:
        nonlocal total, current, last
        if run and run != ["one"]:
            found.add(str(total + current))
        total = current = 0
        last = None
        run.clear()

    for index, word in enumerate(words):
        following = words[index + 1] if index + 1 < len(words) else ""
        if word in _UNIT_WORDS:
            value = _UNIT_WORDS[word]
            if last == "unit" or (last == "tens" and value >= 10) or (last == "tens" and value == 0):
                flush()
            current += value
            last = "unit"
        elif word in _TENS_WORDS:
            if last in ("unit", "tens"):
                flush()
            current += _TENS_WORDS[word]
            last = "tens"
        elif word == "hundred":
            if last == "tens":
                flush()
            current = max(current, 1) * 100
            last = "hundred"
        elif word in _SCALE_WORDS:
            total += max(current, 1) * _SCALE_WORDS[word]
            current = 0
            last = "scale"
        elif word == "and" and last in ("hundred", "scale") and (following in _UNIT_WORDS or following in _TENS_WORDS):
            continue  # "three hundred AND thirty": the connective belongs to the number
        else:
            flush()
            continue
        run.append(word)
    flush()
    return found


def comparable_numbers(text: str) -> set[str]:
    """Digit and spelled-out numbers in one comparable form ('34%' == '34', 'six' == '6')."""
    return {n[:-1] if n.endswith("%") else n for n in numbers_in(text)} | spelled_numbers(text)


def format_timestamp(seconds: float) -> str:
    """'m:ss' (or 'h:mm:ss' past an hour)."""
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def index_text(doc: dict) -> str:
    """The text we index for lexical and semantic retrieval: title + transcript + OCR."""
    parts = [
        str(doc.get("title") or "").strip(),
        str(doc.get("text_context") or "").strip(),
        str(doc.get("ocr_text") or "").strip(),
    ]
    return " . ".join(p for p in parts if p)


class BM25:
    """Okapi BM25 over a small in-memory pool of pre-tokenised documents.

    Used for the lexical signal of hybrid retrieval. IDF is computed over the
    candidate pool (the union of dense hits), which is a re-ranking-style hybrid;
    corpus-wide IDF would need an Atlas Search index (see docs/RAG_AND_GUARDRAILS.md).
    """

    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = [list(d) for d in docs]
        self.n = len(self.docs)
        self.avg_len = (sum(len(d) for d in self.docs) / self.n) if self.n else 0.0
        self.term_freqs = [Counter(d) for d in self.docs]
        df: Counter[str] = Counter()
        for tf in self.term_freqs:
            df.update(tf.keys())
        self.idf = {
            term: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    def scores(self, query_tokens: Iterable[str]) -> list[float]:
        terms = list(dict.fromkeys(query_tokens))  # a repeated query word should not double-count
        out: list[float] = []
        for tf, doc in zip(self.term_freqs, self.docs):
            length_norm = 1.0 - self.b + self.b * (len(doc) / self.avg_len if self.avg_len else 0.0)
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                score += self.idf.get(term, 0.0) * (freq * (self.k1 + 1.0)) / (freq + self.k1 * length_norm)
            out.append(score)
        return out
