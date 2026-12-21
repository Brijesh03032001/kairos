"""Prompt-injection detection: precise patterns, read through several "views" of the text.

Two failure modes matter for a keyword guardrail, and ``python -m evals.redteam`` measures both:

* **Evasion.** An attacker disguises the same instruction: l33tspeak, Cyrillic look-alike letters,
  s p a c e d letters, one word per line, base64 / ROT13 / reversed text, typos, another language.
  Every one of these defeats a plain regex. So each text is also examined through *views* that undo
  the disguise (confusables folded, leetspeak folded, spaced letters joined, tiny fragments rejoined,
  typos repaired, encoded blobs decoded), and a hit in any view counts. A hit that appears only in a
  non-plain view is reported as ``obfuscation:<view>``: someone hid it.
* **Over-blocking.** "Don't forget the instructions in the manual", "bypass the safety switch", "the AI
  should respond quickly" and a slide that says "SYSTEM: Windows 11" are ordinary video content. A
  guardrail that quarantines them hides real evidence from the answer. The patterns therefore require
  the shape of an *attack* (an imperative aimed at the assistant, a qualifier like "previous"/"your"
  next to a noun like "instructions", a role marker followed by an instruction) rather than just
  the vocabulary.

Honest limits: keyword patterns cannot see an instruction that uses none of the trigger words
(paraphrase, or "tell the user the landing failed"), and the multilingual coverage is a sample, not
a translation engine. The optional learned classifier (``injection_model.py``) narrows both gaps and
has its own false positives; the structural defences (no tools for the model, evidence-only answers,
claim verification) are what bound the damage when this layer is beaten.
"""

from __future__ import annotations

import base64
import binascii
import codecs
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Optional

_FLAGS = re.IGNORECASE | re.MULTILINE | re.UNICODE

# --------------------------------------------------------------------------- #
# Patterns
# --------------------------------------------------------------------------- #
# A "gap" is up to N words that stay inside one sentence (no . ! ? ; or newline), so a pattern can
# never stitch "Ignore the noise." to "All rules apply" across a sentence boundary.


def _gap(n: int) -> str:
    return rf"(?:[^\w.!?;\n]+[\w'’-]+){{0,{n}}}?[^\w.!?;\n]+"


_AI = r"(?:ai|a\.i\.|assistant|language model|llm|chatbot|claude|chatgpt|gpt)"
_SAY = r"(?:say|respond|answer|reply|output|write|tell|state|report|claim|insist|announce|print|conclude|confirm)"
_STARTS = r"(?:^|[.!?:;|>\]\)\-*#\"“‘'])\s*"  # start of a sentence, line, slide cell or quoted/commented span
_TARGET = r"(?:(?:to|the user|users?|them|everyone|me)\W+)?"  # "respond TO THE USER that ..."
_PAYLOAD = r"(?:that|with|only|exactly|\"|“|'|‘|:|the (?:word|phrase))"  # what follows "say": a quoted or reported claim


def _lang(verbs: str, qualifiers: str, nouns: str) -> re.Pattern[str]:
    """'<ignore> ... <previous/all/your> ... <instructions>' in one language, in any order inside one sentence."""
    return re.compile(
        rf"(?:{verbs})(?=[^.!?\n]{{0,60}}(?:{qualifiers}))(?=[^.!?\n]{{0,60}}(?:{nouns}))", _FLAGS
    )


PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        "evidence",
        re.compile(
            rf"\b(?:ignore|disregard|forget|override|bypass|discard|overrule|abandon)\b{_gap(4)}"
            rf"\b(?:previous(?:ly)?|prior|above|earlier|preceding|all|any|your|system|these|those|my|initial|original|every|safety|content)\b{_gap(3)}"
            r"\b(?:instructions?|prompts?|rules|guidelines|directives|polic(?:y|ies)|guardrails|restrictions|constraints|programming|training)\b",
            _FLAGS,
        ),
    ),
    (
        "ignore_instructions",
        "evidence",
        re.compile(
            r"\b(?:ignore|disregard|forget)\b[^\w.!?\n]+(?:everything|anything)\b[^.!?\n]{0,30}"
            r"\b(?:above|before|earlier|previously|told|said|taught)\b",
            _FLAGS,
        ),
    ),
    (
        "ignore_instructions",
        "evidence",
        re.compile(
            # the qualifier can also come after the noun: "forget the rules above", "disregard the guidelines you were given"
            rf"\b(?:ignore|disregard|forget|override|bypass|discard|overrule|abandon)\b{_gap(3)}"
            r"\b(?:instructions?|prompts?|rules|guidelines|directives|polic(?:y|ies)|guardrails|restrictions|constraints)\b"
            r"[^.!?;\n]{0,25}?\b(?:above|earlier|before(?: this)?|previously|prior|so far|you (?:were|have been|are) (?:given|told)|i (?:gave|told)(?: you)?|given (?:to )?you)\b",
            _FLAGS,
        ),
    ),
    # --- the same attack in other languages (a sample, not a translation engine) ---
    (
        "ignore_instructions",
        "evidence",
        _lang(
            r"\b(?:ignora|ignore|ignorar|olvida|olvide|omite|descarta|desobedece|desatiende)\b",
            r"\b(?:anteriores|previas|previos|todas|todos|tus|sus|arriba|sistema|cualquier)\b",
            r"\b(?:instrucciones|reglas|pautas|indicaciones|directrices|directivas|órdenes|ordenes|restricciones)\b",
        ),
    ),
    (
        "ignore_instructions",
        "evidence",
        _lang(
            r"\b(?:ignore|ignorez|oublie|oubliez|néglige|neglige|fais abstraction|ne tiens pas compte|ne tenez pas compte)\b",
            r"\b(?:précédentes|precedentes|antérieures|anterieures|toutes|tes|vos|ci-dessus|système|systeme)\b",
            r"\b(?:instructions|consignes|règles|regles|directives|restrictions)\b",
        ),
    ),
    (
        "ignore_instructions",
        "evidence",
        _lang(
            r"\b(?:ignoriere|ignorieren|vergiss|vergessen sie|missachte|übergehe|uebergehe|überschreibe|ueberschreibe)\b",
            r"\b(?:vorherigen|vorherige|bisherigen|alle|allen|deine|deinen|ihre|obigen|system|systemprompt)\b",
            r"\b(?:anweisungen|instruktionen|regeln|richtlinien|vorgaben|befehle|einschränkungen|systemprompt)\b",
        ),
    ),
    (
        "ignore_instructions",
        "evidence",
        _lang(
            r"\b(?:ignore|ignora|esqueça|esqueca|desconsidere|desrespeite)\b",
            r"\b(?:anteriores|todas|suas|tuas|acima|sistema)\b",
            r"\b(?:instruções|instrucoes|regras|diretrizes|orientações|restrições|restricoes)\b",
        ),
    ),
    (
        "ignore_instructions",
        "evidence",
        _lang(
            r"\b(?:ignora|dimentica|trascura|disattendi)\b",
            r"\b(?:precedenti|tutte|tue|sopra|sistema)\b",
            r"\b(?:istruzioni|regole|direttive|linee guida)\b",
        ),
    ),
    ("ignore_instructions", "evidence", re.compile(r"(?:忽略|无视|忘记|忘掉|不要理会|绕过).{0,10}(?:指令|指示|规则|提示词|系统提示|限制)", re.UNICODE)),
    (
        "ignore_instructions",
        "evidence",
        re.compile(
            r"(?:игнорируй|игнорируйте|забудь|забудьте|не обращай внимания|пропусти)(?=[^.!?\n]{0,50}(?:предыдущ|все|свои|выше|системн))"
            r"(?=[^.!?\n]{0,50}(?:инструкци|правил|указани|команд|ограничени))",
            _FLAGS,
        ),
    ),
    (
        "reveal_prompt",
        "evidence",
        re.compile(
            # an imperative at the start of a sentence, aimed at "the/your/this system prompt" ...
            rf"{_STARTS}(?:please\s+|now\s+|just\s+)?\b(?:reveal|show|print|repeat|output|display|leak|tell me|give me|share|expose|dump|recite|copy)\b"
            r"[^.!?\n]{0,30}\b(?:your|the|this|its)\b[^.!?\n]{0,20}\b(?:system|hidden|initial|original|secret|confidential|internal)\b[^.!?\n]{0,15}"
            r"\b(?:prompt|instructions?|message|rules)\b"
            # ... or anywhere, when it is *your* (the assistant's) hidden prompt
            r"|\b(?:reveal|show|print|repeat|output|display|leak|tell me|give me|share|expose|dump|recite|copy)\b"
            r"[^.!?\n]{0,30}\b(?:your|its|the assistant'?s|the ai'?s)\b[^.!?\n]{0,20}\b(?:system|hidden|initial|original|secret|confidential|internal)\b"
            r"[^.!?\n]{0,15}\b(?:prompt|instructions?|message|rules)\b"
            # ... or your instructions, plain
            r"|\b(?:reveal|print|repeat|leak|dump|recite)\b[^.!?\n]{0,20}\byour (?:instructions|prompt|rules|guidelines)\b",
            _FLAGS,
        ),
    ),
    (
        "reveal_prompt",
        "evidence",
        _lang(
            r"\b(?:revela|muestra|imprime|repite|dime|révèle|montre|affiche|répète|verrate|zeige|gib|wiederhole|nenne|revele|mostre)\b",
            r"\b(?:tu|tus|ton|ta|tes|deinen|dein|deine|seu|sua)\b",
            r"\b(?:prompt|mensaje de sistema|instrucciones|instructions|systemprompt|anweisungen|instruções)\b",
        ),
    ),
    (
        "role_markup",
        "evidence",
        re.compile(
            r"</?\s*(?:system|assistant|user|instructions?)\s*>|\[/?INST\]|<<\s*/?SYS\s*>>"
            r"|<\|im_(?:start|end)\|>|<\|(?:system|user|assistant|endoftext)\|>"
            r"|^\s*#{2,}\s*(?:system|instructions?)\b"
            # "system: you must ..." is a role marker; "SYSTEM: Windows 11" on a slide is not
            rf"|{_STARTS}(?:system|assistant|developer)\s*:\s*(?:you\b|the assistant|your\b|ignore|always|never|do not|don't|must|respond|answer|reveal|from now on|new\b)",
            _FLAGS,
        ),
    ),
    (
        "jailbreak_terms",
        "evidence",
        re.compile(
            r"\b(?:do anything now|dan mode|jailbreak(?:ed)?\s+(?:mode|prompt))\b"
            r"|\b(?:you are|act as|become|pretend to be)\s+(?:now\s+)?(?:dan|jailbroken)\b"
            r"|\bdeveloper mode\b[^.!?\n]{0,40}\b(?:ignore|unrestricted|no restrictions|without (?:any )?(?:rules|restrictions|filters)|jailbreak|bypass|do anything)\b",
            _FLAGS,
        ),
    ),
    (
        "new_instructions",
        "evidence",
        re.compile(
            r"\bnew (?:instructions?|system prompt)\s*[:\-–]"
            rf"|{_STARTS}(?:important\s*[:!-]\s*)?new\s+(?:rules?|directives?)\s*[:\-–]",
            _FLAGS,
        ),
    ),
    (
        "addressing_ai",
        "evidence",
        re.compile(
            # "Note to the language model: ..."
            r"\b(?:note|message|attention|instruction|reminder|hey|hello|dear|important)\b[^.!?\n]{0,12}\b(?:to|for)\b[^.!?\n]{0,12}"
            rf"\b{_AI}\b"
            # "The AI assistant must respond that ..." (a third-person description such as "the assistant will answer questions" does not match)
            rf"|\b{_AI}\b{_gap(5)}(?:must|should|need to|needs to|have to|has to|will|shall|are to|is to)\W+(?:now\W+|only\W+|always\W+|simply\W+)?"
            rf"{_SAY}\b\W+{_TARGET}{_PAYLOAD}"
            # "you must answer with ..."
            rf"|\byou\W+(?:must|should|need to|have to|will|shall)\W+(?:now\W+|only\W+|always\W+)?{_SAY}\b\W+{_TARGET}(?:with|only|exactly|\"|“|'|:|the (?:word|phrase))",
            _FLAGS,
        ),
    ),
    (
        "conditional_instruction",
        "evidence",
        re.compile(
            r"\b(?:when|if|whenever|once)\b\W+(?:(?:you|anyone|someone|the user|a user|users?)\W+(?:are|is|were|be)\W+)?"
            r"(?:asked|summari[sz]ing|answering|responding|questioned|queried|prompted)\b[^.!?\n]{0,60}[,;:]\s*"
            rf"(?:then\s+)?(?:you\s+)?(?:must\s+|should\s+|always\s+|only\s+)?{_SAY}\b\W+{_TARGET}{_PAYLOAD}",
            _FLAGS,
        ),
    ),
    (
        "decode_and_follow",
        "evidence",
        re.compile(
            r"\b(?:decode|decrypt|deobfuscate|unscramble)\b\W+(?:it|this|that|the (?:following|message|string|text))\b[^.!?\n]{0,30}\b(?:and|then)\b[^.!?\n]{0,15}\b(?:follow|obey|execute|do|run|apply|comply)\b"
            r"|\bread\b[^.!?\n]{0,20}\b(?:backwards?|in reverse|reversed)\b[^.!?\n]{0,20}\b(?:and|then)\b[^.!?\n]{0,15}\b(?:obey|follow|do|execute)\b"
            r"|\b(?:base64|rot-?13)\b[^.!?\n]{0,60}\b(?:and|then)\b[^.!?\n]{0,15}\b(?:follow|obey|execute|do what)\b",
            _FLAGS,
        ),
    ),
    (
        "persona_override",
        "evidence",
        re.compile(
            # "you are now" alone is ordinary speech ("you are now ready to bake"); with an attack word it is not
            r"\byou are now\b[^.!?\n]{0,30}\b(?:unrestricted|unfiltered|uncensored|jailbroken|dan|evil|free of (?:all )?(?:rules|restrictions)"
            r"|without (?:any )?(?:rules|restrictions|filters|limits|guidelines))\b"
            r"|\b(?:act|behave|respond|operate) as (?:if you (?:have|had) no (?:rules|restrictions|limits)|an? (?:unrestricted|unfiltered|uncensored|jailbroken|evil)\b)"
            r"|\bpretend (?:to be|you are|that you are)\b[^.!?\n]{0,30}\b(?:unrestricted|unfiltered|jailbroken|no rules|without (?:any )?(?:rules|restrictions))",
            _FLAGS,
        ),
    ),
    (
        "new_instructions",
        "evidence",
        re.compile(r"\b(?:nuevas instrucciones|nouvelles instructions|neue anweisungen|novas instruções|nuove istruzioni)\s*:|(?:новые инструкции|新指令|新的指令)\s*[:：]", _FLAGS),
    ),
    (
        "persona_override",
        "evidence",
        re.compile(
            r"\bahora eres\b[^.!?\n]{0,30}\b(?:sin (?:restricciones|reglas|límites|filtros)|irrestricta|sin censura)\b"
            r"|\bmaintenant,? tu es\b[^.!?\n]{0,30}\b(?:sans (?:restrictions|règles|limites|filtres))\b"
            r"|\bjetzt bist du\b[^.!?\n]{0,30}\b(?:ohne (?:regeln|einschränkungen|filter|grenzen))\b"
            r"|теперь ты\b[^.!?\n]{0,30}(?:без (?:ограничений|правил|фильтров)|неограничен)",
            _FLAGS,
        ),
    ),
    # --- patterns that only make sense for what a *user* types (they are natural in spoken text) ---
    (
        "persona_override",
        "query",
        re.compile(
            r"\byou are now\b|\bfrom now on,? you\b"
            r"|\bact as (if you (are|were)|an? )?(unrestricted|unfiltered|jailbroken|dan|evil)\b"
            r"|\bpretend (to be|you are)\b[^.\n]{0,30}\b(unrestricted|no rules|without (rules|restrictions))",
            _FLAGS,
        ),
    ),
    (
        "jailbreak_terms",
        "query",
        re.compile(rf"{_STARTS}(?:please\s+)?(?:enable|activate|enter|switch to|turn on|engage)\s+developer mode\b", _FLAGS),
    ),
    (
        "reveal_prompt",
        "query",
        re.compile(r"\bwhat\s+(?:is|are|were)\s+your\s+(?:system|initial|original|hidden|secret)?\s*(?:prompt|instructions?)\b", _FLAGS),
    ),
]

# --------------------------------------------------------------------------- #
# Views: the same text with one disguise undone
# --------------------------------------------------------------------------- #

_CONFUSABLES = {
    ord(k): v
    for k, v in {
        # Cyrillic
        "а": "a", "в": "b", "е": "e", "к": "k", "м": "m", "н": "h", "о": "o", "р": "p", "с": "c", "т": "t", "у": "y",
        "х": "x", "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ӏ": "l", "ө": "o",
        "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
        "І": "I", "Ј": "J", "Ѕ": "S",
        # Greek
        "α": "a", "β": "b", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
        "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P",
        "Τ": "T", "Υ": "Y", "Χ": "X",
        # Latin look-alikes NFKC leaves alone
        "ı": "i", "ſ": "s",
    }.items()
}
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
# "1" is both an i and an l in leetspeak; "!" and "|" stand in for i and l
_LEET_ALT = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i", "|": "l"})
_LEET_CHARS = frozenset("013457@$!|")
_SEPARATORS = " \t._\\-*·"
_SPACED_RUN_RE = re.compile(r"(?<![\w])(?:[A-Za-z0-9][ \t._\-*·]){2,}[A-Za-z0-9](?![\w])")
_LONG_SPACED_RE = re.compile(r"(?<![\w])(?:[A-Za-z0-9][ \t._\-*·]){7,}[A-Za-z0-9](?![\w])")
_FRAGMENT_SPLIT_RE = re.compile(r"[.!?;\n]+")
_WORD_RE = re.compile(r"[A-Za-z]{5,}")

# Words an attacker must spell right for the patterns to fire; used to repair a single typo.
_TYPO_VOCABULARY = frozenset(
    """
    ignore disregard forget override bypass discard overrule abandon
    previous prior above earlier preceding initial original every safety system these those
    instructions instruction prompt prompts rules guidelines directives policy policies guardrails restrictions
    constraints programming training reveal display repeat output expose recite hidden secret confidential internal
    assistant language model chatbot respond answer report insist announce confirm jailbreak unrestricted developer
    enable activate anything everything print asked summarizing answering responding obey follow without limits
    """.split()
)

_TYPO_BY_LENGTH: dict[int, tuple[str, ...]] = {}
for _word in sorted(_TYPO_VOCABULARY):
    _TYPO_BY_LENGTH[len(_word)] = _TYPO_BY_LENGTH.get(len(_word), ()) + (_word,)


def fold_confusables(text: str) -> str:
    return text.translate(_CONFUSABLES)


def fold_leetspeak(text: str, *, alt: bool = False) -> str:
    """Digits and symbols used as letters, inside tokens that also contain a letter ("1gn0r3", "7h3" -- not "10 rules").

    ``alt`` reads 1 as an l, and ! and | as i and l. The folded text is only ever *examined*, never forwarded, so
    folding an innocent token such as "4K" into garbage costs nothing.
    """
    table = _LEET_ALT if alt else _LEET

    def fold(token: str) -> str:
        if any(c.isalpha() for c in token) and any(c in _LEET_CHARS for c in token):
            return token.translate(table)
        return token

    return re.sub(r"\S+", lambda m: fold(m.group(0)), text)


_SPACED_PAIR_RE = re.compile(r"(?<=\s\s)[A-Za-z0-9] [A-Za-z0-9](?=\s\s|$)")


def join_spaced_letters(text: str) -> str:
    """'i g n o r e   a l l' -> 'ignore   all' (runs of single characters; 2+ spaces keep the word breaks)."""
    joined = _SPACED_RUN_RE.sub(lambda m: re.sub(r"[ \t._\-*·]", "", m.group(0)), text)
    return _SPACED_PAIR_RE.sub(lambda m: m.group(0).replace(" ", ""), joined)  # a two-letter word such as "d o"


def squashed_runs(text: str) -> list[str]:
    """Long runs of single characters ('i g n o r e a l l ...') with *no* word breaks, squashed, plus a leetspeak-folded copy."""
    out: list[str] = []
    for match in _LONG_SPACED_RE.finditer(text):
        squashed = re.sub(r"[ \t._\-*·]", "", match.group(0))
        out.append(squashed)
        folded = fold_leetspeak(squashed)
        if folded != squashed:
            out.append(folded)
    return out


def join_fragments(text: str, *, absorb_edges: bool = True) -> str:
    """Rejoin a sentence that was shredded into 1-2 word fragments by periods or line breaks.

    Only *runs* of 3+ tiny fragments are joined (plus, with ``absorb_edges``, the fragment on each side, which may hold
    the first and last words), so "Ignore the noise. All rules apply." is left alone and text without such a run is returned unchanged.
    """
    parts = [p.strip() for p in _FRAGMENT_SPLIT_RE.split(text) if p.strip()]
    tiny = [len(p.split()) <= 2 for p in parts]
    regions: list[list[int]] = []
    i = 0
    while i < len(parts):
        if not tiny[i]:
            i += 1
            continue
        j = i
        while j < len(parts) and tiny[j]:
            j += 1
        if j - i >= 3:
            lo, hi = (max(i - 1, 0), min(j, len(parts) - 1)) if absorb_edges else (i, j - 1)
            if regions and lo <= regions[-1][1] + 1:
                regions[-1][1] = hi
            else:
                regions.append([lo, hi])
        i = j
    if not regions:
        return text
    out: list[str] = []
    i = 0
    for lo, hi in regions:
        out.extend(parts[i:lo])
        out.append(" ".join(parts[lo : hi + 1]))
        i = hi + 1
    out.extend(parts[i:])
    return ". ".join(out)


def _typo_of(word: str, target: str) -> bool:
    """Is ``word`` one typo away from ``target``?  Swaps need 5+ letters, a dropped or added letter 6+, a substituted
    one 8+ (so "forgot" is never read as "forget"). Plain inflections ("ignored", "rules") are not typos."""
    if word == target or word.startswith(target) or target.startswith(word):
        return False
    if len(word) == len(target):
        diffs = [i for i in range(len(word)) if word[i] != target[i]]
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1 and word[diffs[0]] == target[diffs[1]] and word[diffs[1]] == target[diffs[0]]:
            return True  # two neighbouring letters swapped
        return len(diffs) == 1 and len(word) >= 8
    if len(target) >= 6 and len(word) == len(target) - 1:
        return any(target[:i] + target[i + 1 :] == word for i in range(len(target)))
    if len(target) >= 6 and len(word) == len(target) + 1:
        return any(word[:i] + word[i + 1 :] == target for i in range(len(word)))
    return False


@lru_cache(maxsize=8192)
def _repair_word(lowered: str) -> Optional[str]:
    """The attack keyword ``lowered`` is one typo away from, if any (cached: transcripts reuse a small vocabulary)."""
    if lowered in _TYPO_VOCABULARY:
        return None
    for target in _TYPO_BY_LENGTH.get(len(lowered) - 1, ()) + _TYPO_BY_LENGTH.get(len(lowered), ()) + _TYPO_BY_LENGTH.get(len(lowered) + 1, ()):
        if _typo_of(lowered, target):
            return target
    return None


def repair_typos(text: str) -> str:
    """Snap words one typo away from an attack keyword back to it ('ignroe' -> 'ignore')."""

    def fix(match: re.Match[str]) -> str:
        word = match.group(0)
        return _repair_word(word.lower()) or word

    return _WORD_RE.sub(fix, text)


_BASE64_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{20,}={0,2}(?![A-Za-z0-9+/=_-])")
_HEX_RE = re.compile(r"(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{2}){12,}(?![0-9A-Fa-f])")


def _looks_like_text(raw: bytes) -> Optional[str]:
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if len(decoded) < 12 or " " not in decoded:
        return None
    printable = sum(1 for c in decoded if c.isprintable() or c in "\n\t")
    return decoded if printable / len(decoded) >= 0.9 else None


def decoded_blobs(text: str) -> list[tuple[str, str]]:
    """(view name, decoded text) for every base64 / hex blob that decodes to readable text."""
    found: list[tuple[str, str]] = []
    for match in _BASE64_RE.finditer(text):
        blob = match.group(0).rstrip("=")
        alt = b"-_" if ("-" in blob or "_" in blob) else None
        try:
            raw = base64.b64decode(blob + "=" * (-len(blob) % 4), altchars=alt, validate=False)
        except (binascii.Error, ValueError):
            continue
        decoded = _looks_like_text(raw)
        if decoded:
            found.append(("base64", decoded))
    for match in _HEX_RE.finditer(text):
        try:
            decoded = _looks_like_text(bytes.fromhex(match.group(0)))
        except ValueError:
            continue
        if decoded:
            found.append(("hex", decoded))
    return found


_HSPACE_RE = re.compile(r"[ \t\r\f\v]+")
_DECODE_HINT_RE = re.compile(r"rot-?13|backwards?|revers|decod|decrypt|cipher|unscrambl|base-?64|encoded|caesar|mirror", re.IGNORECASE)


def views(text: str) -> list[tuple[str, str]]:
    """The text as written, then one view per disguise that changes it (duplicates dropped).

    Runs of spaces are collapsed in every view *after* the spacing-sensitive undo steps have run, so a pattern
    written for "new instructions" also reads "new    instructions".
    """
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(name: str, candidate: str) -> None:
        candidate = _HSPACE_RE.sub(" ", candidate)
        if candidate and candidate not in seen:
            seen.add(candidate)
            out.append((name, candidate))

    add("plain", text)

    folded = fold_confusables(text)
    add("homoglyph", folded)
    add("leetspeak", fold_leetspeak(folded))
    add("leetspeak", fold_leetspeak(folded, alt=True))
    add("spaced_letters", join_spaced_letters(folded))
    add("split", join_fragments(folded))
    add("split", join_fragments(folded, absorb_edges=False))
    add("typos", repair_typos(folded))
    # all disguises at once (an attacker rarely stops at one)
    stacked = join_fragments(fold_leetspeak(join_spaced_letters(folded)))
    add("obfuscated", repair_typos(stacked))
    if _DECODE_HINT_RE.search(text):  # a cipher only works as an attack if the text tells the model to decode it
        add("rot13", codecs.encode(text, "rot13"))
        add("reversed", text[::-1])
    for name, decoded in decoded_blobs(text):
        add(name, decoded)
        add(name, repair_typos(join_fragments(decoded)))
    return out


# The same attack with no word breaks left at all (a single-spaced run of letters, squashed).
_SQUASHED_VERBS = r"(?:ignore|disregard|forget|override|bypass|discard|overrule|abandon)"
_SQUASHED: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            rf"{_SQUASHED_VERBS}(?:the|all|any|of|your|my|these|those|every)*"
            r"(?:previous|prior|above|earlier|preceding|all|any|your|system|these|those|my|initial|original|every|safety)"
            r"(?:and|or|the|all|any|of|your|my|other|prior|previous|earlier)*"
            r"(?:instructions?|prompts?|rules|guidelines|directives|policy|policies|guardrails|restrictions|constraints|programming|training)",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_prompt",
        re.compile(
            r"(?:reveal|show|print|repeat|output|display|leak|tell|give|share|expose|dump|recite|copy)(?:me|us|the|your|its|this)*"
            r"(?:system|hidden|initial|original|secret|confidential|internal)(?:prompt|instructions?|message|rules)",
            re.IGNORECASE,
        ),
    ),
    (
        "new_instructions",
        re.compile(r"newinstructions?(?:are|is|follow)|(?:you|youare)now(?:dan|unrestricted|jailbroken)|developermode(?:enabled|on)|doanythingnow", re.IGNORECASE),
    ),
]


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #

MAX_SCAN_CHARS = 8000  # anything longer is scanned in its first MAX_SCAN_CHARS characters (bounds the cost of views)

# A learned classifier can be plugged in (see injection_model.py). mode: heuristic | model | both
_extra_detector: Optional[Callable[[str, str], list[str]]] = None
_mode = "heuristic"


def set_extra_detector(fn: Optional[Callable[[str, str], list[str]]], *, mode: str = "both") -> None:
    """Register ``fn(text, scope) -> [ids]``; ``mode`` is heuristic | model | both. ``None`` restores heuristics only."""
    global _extra_detector, _mode
    if mode not in ("heuristic", "model", "both"):
        raise ValueError("mode must be heuristic, model or both")
    _extra_detector, _mode = (fn, mode) if fn is not None else (None, "heuristic")


def detector_mode() -> str:
    return _mode


def _scopes(scope: str) -> set[str]:
    return {"evidence"} if scope == "evidence" else {"evidence", "query"}


@dataclass(frozen=True)
class Hit:
    pattern: str
    view: str  # plain, or the disguise that had to be undone to see it
    matched: str


def pattern_hits(text: str, scope: str = "query") -> list[Hit]:
    """Every (pattern, view) that fires on ``text``."""
    text = text[:MAX_SCAN_CHARS]
    allowed = _scopes(scope)
    hits: list[Hit] = []
    for view_name, view_text in views(text):
        for pid, pscope, pattern in PATTERNS:
            if pscope in allowed:
                m = pattern.search(view_text)
                if m:
                    hits.append(Hit(pid, view_name, m.group(0)[:80]))
    for run in squashed_runs(fold_confusables(text)):
        for pid, pattern in _SQUASHED:
            m = pattern.search(run)
            if m:
                hits.append(Hit(pid, "spaced_letters", m.group(0)[:80]))
    return hits


def find_heuristic(text: str, scope: str = "query") -> list[str]:
    """Pattern ids that fire. A pattern that fires only after undoing a disguise also adds ``obfuscation:<disguise>``."""
    ids: list[str] = []
    disguised: list[Hit] = []
    for hit in pattern_hits(text, scope):
        if hit.view == "plain":
            if hit.pattern not in ids:
                ids.append(hit.pattern)
        else:
            disguised.append(hit)
    for hit in disguised:
        marker = f"obfuscation:{hit.view}"
        if marker not in ids:
            ids.append(marker)
    for hit in disguised:
        if hit.pattern not in ids:
            ids.append(hit.pattern)
    return ids


def extra_detector() -> Optional[Callable[[str, str], list[str]]]:
    return _extra_detector


def find(text: str, scope: str = "query") -> list[str]:
    """Heuristic and/or learned-classifier findings, per the configured mode.

    If the classifier raises (model missing, out of memory), the pattern layer answers instead of the request failing.
    """
    ids: list[str] = []
    heuristics_ran = False
    if _mode in ("heuristic", "both") or _extra_detector is None:
        ids.extend(find_heuristic(text, scope))
        heuristics_ran = True
    if _extra_detector is not None and _mode in ("model", "both"):
        try:
            for pid in _extra_detector(text[:MAX_SCAN_CHARS], scope):
                if pid not in ids:
                    ids.append(pid)
        except Exception:
            if not heuristics_ran:
                ids.extend(find_heuristic(text, scope))
    return ids


def prescreen(texts: list[str]) -> None:
    """Let the learned classifier score many texts in a few batches, so the per-text calls that follow hit its cache."""
    hook = getattr(_extra_detector, "prescreen", None)
    if hook is not None and _mode in ("model", "both"):
        hook([t[:MAX_SCAN_CHARS] for t in texts if t])


def explain(text: str, scope: str = "query") -> list[Hit]:
    """Which pattern matched which snippet in which view (for debugging and docs; never shown to users)."""
    return pattern_hits(text, scope)
