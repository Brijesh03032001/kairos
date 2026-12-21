"""Orchestration of POST /ask.

    question ─► [input guardrail] ─► hybrid retrieval ─► [evidence guardrail]
             ─► abstention gate ─► generate (Claude | extractive)
             ─► [claim verification] ─► [output guardrail] ─► response

Every degradation is explicit in the response (`fallback_reason`, `abstain_reason`,
`grounding.removed`) so a user - or a test - can always tell *why* an answer looks the way
it does. The generative path may only fall back to the extractive path, never skip
verification.
"""

from __future__ import annotations

import hashlib
import logging
import time
from typing import Callable, Optional

from .entailment import EntailmentChecker, entail_threshold
from .generation import (
    ANSWER_SCHEMA,
    CANARY,
    SYSTEM_PROMPT,
    LLMClient,
    LLMError,
    LLMRefusal,
    ParseError,
    build_user_prompt,
    extractive_answer,
    parse_answer,
)
from .guardrails import check_output, check_query, prescreen_evidence, sanitize_evidence, strip_redactions
from .media import source_link, thumbnail_url
from .memory import ConversationMemory
from .models import EvidenceItem, SentenceDraft
from .retrieval import HybridRetriever, Retrieval, RetrievalConfig
from .schemas import AskRequest
from .verification import VerificationReport, make_llm_judge, verify_answer

logger = logging.getLogger("kairos.ask")

ABSTAIN_MESSAGES = {
    "no_results": "I couldn't find any matching moments in the indexed videos.",
    "low_confidence": (
        "I couldn't find a moment that answers this with enough confidence, so I won't guess. "
        "The closest matches are listed for you to review."
    ),
    "no_usable_evidence": "The closest moments were excluded by safety filters, so I can't answer from them.",
    "evidence_insufficient": "The retrieved moments don't contain enough information to answer this.",
}


class RetrievalUnavailable(Exception):
    """Every retrieval signal failed: an outage, not an empty result."""


def build_evidence(retrieval: Retrieval, limit: int) -> tuple[list[EvidenceItem], dict]:
    """Apply the evidence guardrail to retrieved moments and number them M1..Mn."""
    items: list[EvidenceItem] = []
    stats = {"quarantined": 0, "dropped_asr_boilerplate": 0, "dropped_neighbour_frames": 0, "flags": []}
    # With the learned injection classifier enabled, score every text in a few batches up front (a no-op otherwise).
    prescreen_evidence([text for hit in retrieval.hits[:limit] for text in (hit.transcript, hit.own_ocr, hit.title, *hit.neighbour_ocr)])
    for hit in retrieval.hits:
        if len(items) >= limit:
            break
        transcript = sanitize_evidence(hit.transcript, kind="transcript")
        own = sanitize_evidence(hit.own_ocr, kind="ocr")
        title = sanitize_evidence(hit.title, max_chars=120, kind="title")
        flags = [*transcript.flags, *own.flags, *(f"title:{f}" for f in title.flags)]
        if transcript.dropped:
            stats["dropped_asr_boilerplate"] += 1

        # The moment is quarantined only if its *own* text is poisoned. Frames merged into it from
        # up to a few seconds away are screened one by one: a poisoned neighbour is dropped, the
        # clean moment survives (one bad slide must not blind the answer to its neighbours).
        ocr_parts = [own.text] if own.text and not own.quarantined else []
        for neighbour in hit.neighbour_ocr:
            check = sanitize_evidence(neighbour, kind="ocr")
            flags.extend(check.flags)
            if check.quarantined:
                stats["dropped_neighbour_frames"] += 1
            elif check.text:
                ocr_parts.append(check.text)
        quarantined = transcript.quarantined or own.quarantined
        if quarantined:
            stats["quarantined"] += 1
        stats["flags"].extend(flags)
        items.append(
            EvidenceItem(
                id=f"M{len(items) + 1}",
                hit_id=hit.id,
                source=hit.source,
                title="Untitled video" if title.quarantined else title.text,
                time=hit.time,
                start=hit.start,
                end=hit.end,
                transcript="" if transcript.dropped else transcript.text,
                ocr_text=" ".join(ocr_parts),
                confidence=hit.confidence,
                matched_by=hit.matched_by,
                flags=flags,
                quarantined=quarantined,
                relevance=hit.rerank,
            )
        )
    stats["flags"] = sorted(set(stats["flags"]))
    return items, stats


def _citation(item: EvidenceItem, used: set[str]) -> dict:
    return {
        "id": item.id,
        "moment_id": item.hit_id,
        "source_url": source_link(item.source, item.start or item.time),
        "title": item.title,
        "timestamp": item.timestamp,
        "timestamp_seconds": int(item.time),
        "start_seconds": int(item.start),
        "end_seconds": int(item.end),
        "thumbnail": thumbnail_url(item.source),
        "transcript": item.transcript,
        "ocr_text": item.ocr_text,
        "kind": item.kind,
        "confidence": item.confidence,
        "matched_by": item.matched_by,
        "used": item.id in used,
        "quarantined": item.quarantined,
        "flags": item.flags,
    }


def _answer_text(sentences: list[dict]) -> str:
    return " ".join(f"{s['text']} [{', '.join(s['cites'])}]" if s["cites"] else s["text"] for s in sentences)


class AskService:
    def __init__(
        self,
        retriever_factory: Callable[[], HybridRetriever],
        *,
        llm: Optional[LLMClient] = None,
        judge_llm: Optional[LLMClient] = None,
        entailment: Optional[EntailmentChecker] = None,
        config: Optional[RetrievalConfig] = None,
        memory: Optional[ConversationMemory] = None,
    ):
        self.retriever_factory = retriever_factory
        self.llm = llm
        self.judge_llm = judge_llm or llm
        self.entailment = entailment
        self.config = config or RetrievalConfig()
        self.memory = memory

    # ------------------------------------------------------------------ #

    def ask(self, req: AskRequest, request_id: str) -> dict:
        # Memory is opt-in per request (session_id / remember). Without it nothing below can see an earlier turn.
        context = self.memory.begin(req.session_id, req.remember) if self.memory else None
        response = self._ask(req, request_id, context)
        if context is not None:
            response["memory"] = context.finish(response)
        return response

    def _ask(self, req: AskRequest, request_id: str, context=None) -> dict:
        t_start = time.perf_counter()
        timings: dict[str, float] = {}

        guard = check_query(req.question, for_llm=True)
        if guard.action == "block":
            return self._response(
                request_id, guard.text, guard.reason or "Request blocked.", "refused", [], [], None,
                guard=guard, retrieval_meta={"abstained": True, "abstain_reason": "input_blocked"},
                timings=timings, t_start=t_start,
            )

        # Memory is a fallback, never an override. The user's own question is tried first; only if that alone cannot be
        # answered is the follow-up re-read with context from earlier turns (screened by the same input guardrail, so two
        # harmless turns cannot be joined into something it would have refused). Context is used only if it does better.
        question = guard.text
        threshold = req.min_confidence if req.min_confidence is not None else self.config.abstain_below
        sources = req.allowed_sources or ([req.source_url] if req.source_url else None)
        resolution = context.resolve(question, lambda text: check_query(text, for_llm=True).action != "block") if context else None

        def look(text: str, carried: str = ""):
            found = self.retriever_factory().retrieve(text, top_k=max(req.top_k * 2, 8), sources=sources, context=carried)
            if not found.hits and not found.signals_used and found.signal_errors:
                raise RetrievalUnavailable()
            items, stats = build_evidence(found, req.top_k)
            top = max((e.confidence for e in items if not e.quarantined), default=0.0)
            return found, items, stats, top

        query = question
        retrieval, evidence, ev_stats, top_usable = look(question)
        if resolution and resolution.used:
            if top_usable >= threshold:
                context.mark_unused("not_needed")  # the question stood on its own: memory never changes such an answer
            else:
                try:
                    resolved = look(resolution.text, " ".join(resolution.carried))
                except RetrievalUnavailable:  # the question alone did work: do not fail the request over the optional retry
                    resolved = None
                if resolved and resolved[3] > top_usable:
                    (retrieval, evidence, ev_stats, top_usable), query = resolved, resolution.text
                else:
                    context.mark_unused("context_did_not_help")
        memory_terms = " ".join(resolution.carried) if resolution and resolution.used and query != question else ""
        timings.update({f"retrieval_{k}": v for k, v in retrieval.timings_ms.items() if k != "total"})

        usable = [e for e in evidence if not e.quarantined]
        meta = {
            **retrieval.as_meta(),
            "threshold": threshold,
            "top_usable_confidence": round(top_usable, 4),
            "abstained": False,
            "abstain_reason": None,
        }

        abstain: Optional[str] = None
        if not retrieval.hits:
            abstain = "no_results"
        elif not usable:
            abstain = "no_usable_evidence"
        elif top_usable < threshold:
            abstain = "low_confidence"
        if abstain:
            return self._abstain(request_id, guard, evidence, ev_stats, meta, abstain, timings, t_start)

        by_id = {e.id: e for e in evidence}
        fallback_reason: Optional[str] = None
        llm_info: Optional[dict] = None
        drafts: Optional[list[SentenceDraft]] = None
        report: Optional[VerificationReport] = None
        rejected_model_sentences: list[dict] = []  # what verification removed before we fell back
        attempted = {"nli_used": False, "judge_used": False}  # checks that ran on a draft we then rejected
        answer_mode = "extractive"
        judge = make_llm_judge(self.judge_llm) if (req.verify == "strict" and self.judge_llm) else None
        strict = req.verify == "strict"
        # nli: the local entailment model is mandatory (fail closed). strict: used when available.
        entailment = self.entailment if req.verify in ("nli", "strict") else None

        wants_llm = req.mode in ("auto", "generative")
        if wants_llm and self.llm is None and req.mode == "generative":
            fallback_reason = "llm_not_configured"
        if wants_llm and self.llm is not None and any(e.has_text for e in usable):
            t0 = time.perf_counter()
            try:
                result = self.llm.complete_json(
                    system=SYSTEM_PROMPT, user=build_user_prompt(query, usable), schema=ANSWER_SCHEMA
                )
                llm_info = {
                    "provider": getattr(self.llm, "provider", "unknown"),
                    "model": result.model,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "request_id": result.request_id,
                }
                can_answer, parsed = parse_answer(result.data)
                if not can_answer or not parsed:
                    timings["generate"] = round((time.perf_counter() - t0) * 1000, 1)
                    return self._abstain(request_id, guard, evidence, ev_stats, meta, "evidence_insufficient", timings, t_start, llm_info)
                drafts = parsed
            except LLMRefusal:
                fallback_reason = "model_refused"
            except ParseError:
                fallback_reason = "invalid_model_output"
            except LLMError as exc:
                fallback_reason = f"llm_error:{exc}"
            except Exception as exc:  # noqa: BLE001 - the extractive path must always remain available
                fallback_reason = f"llm_error:{type(exc).__name__}"
            timings["generate"] = round((time.perf_counter() - t0) * 1000, 1)

            if drafts:
                outputs = [check_output(d.text, canary=CANARY) for d in drafts]
                if any(o.blocked for o in outputs):
                    fallback_reason, drafts = "output_blocked", None
                else:
                    for d, o in zip(drafts, outputs):
                        d.text = o.text
        if drafts:
            t0 = time.perf_counter()
            report = verify_answer(
                drafts, by_id, judge=judge, strict=strict, entailment=entailment,
                require_entailment=req.verify == "nli", entail_threshold=entail_threshold(),
            )
            timings["verify"] = round((time.perf_counter() - t0) * 1000, 1)
            if report.kept:
                answer_mode = "generative"
            else:
                nli_down = any("nli_unavailable" in v.issues for v in report.verdicts)
                rejected_model_sentences = [{"text": v.text, "issues": v.issues} for v in report.removed]
                attempted = {"nli_used": report.nli_used, "judge_used": report.judge_used}
                fallback_reason, drafts, report = ("nli_unavailable" if nli_down else "verification_failed"), None, None

        if report is None:
            drafts = extractive_answer(
                strip_redactions(question),
                usable,
                min_coverage=self.config.min_answer_coverage,
                min_relevance=self.config.min_relevance_logit,
                context=memory_terms,
            )
            t0 = time.perf_counter()
            report = verify_answer(drafts, by_id, strict=False)
            timings["verify"] = round(timings.get("verify", 0.0) + (time.perf_counter() - t0) * 1000, 1)
            answer_mode = "extractive"
            if not report.kept:  # cannot happen for template sentences; defensive
                return self._abstain(request_id, guard, evidence, ev_stats, meta, "evidence_insufficient", timings, t_start, llm_info)

        kept = [v.as_dict() for v in report.kept]
        # Sentences the model wrote that verification removed stay visible even when the whole draft was
        # rejected and replaced by the extractive answer: the user can see what was caught, and why.
        removed = rejected_model_sentences + [{"text": v.text, "issues": v.issues} for v in report.removed]
        return self._response(
            request_id, guard.text, _answer_text(kept), answer_mode, kept, evidence, llm_info,
            guard=guard, retrieval_meta=meta, ev_stats=ev_stats, timings=timings, t_start=t_start,
            fallback_reason=fallback_reason,
            grounding={
                "verdict": report.verdict,
                "faithfulness": report.faithfulness,
                "citation_validity": report.citation_validity,
                "removed": removed,
                "judge_used": report.judge_used or attempted["judge_used"],
                "nli_used": report.nli_used or attempted["nli_used"],
                # What the *displayed* answer went through: an extractive fallback is verbatim quotes only.
                "verification": req.verify if answer_mode == "generative" else "standard",
                "requested_verification": req.verify,
            },
        )

    # ------------------------------------------------------------------ #

    def _abstain(self, request_id, guard, evidence, ev_stats, meta, reason, timings, t_start, llm_info=None) -> dict:
        meta = {**meta, "abstained": True, "abstain_reason": reason}
        return self._response(
            request_id, guard.text, ABSTAIN_MESSAGES[reason], "abstained", [], evidence, llm_info,
            guard=guard, retrieval_meta=meta, ev_stats=ev_stats, timings=timings, t_start=t_start,
        )

    def _response(
        self, request_id, question, answer, mode, sentences, evidence, llm_info, *, guard, retrieval_meta,
        timings, t_start, ev_stats=None, fallback_reason=None, grounding=None,
    ) -> dict:
        used = {c for s in sentences for c in s["cites"]}
        timings["total"] = round((time.perf_counter() - t_start) * 1000, 1)
        grounding = grounding or {
            "verdict": "abstained" if mode == "abstained" else "refused",
            "faithfulness": None,
            "citation_validity": None,
            "removed": [],
            "judge_used": False,
            "nli_used": False,
            "verification": None,
            "requested_verification": None,
        }
        logger.info(
            "ask request_id=%s mode=%s verdict=%s top_conf=%s q_hash=%s ms=%s",
            request_id, mode, grounding["verdict"], retrieval_meta.get("top_confidence"),
            hashlib.sha256(question.encode()).hexdigest()[:12], timings["total"],
        )
        return {
            "ok": True,
            "request_id": request_id,
            "question": question,
            "answer": answer,
            "answer_mode": mode,
            "fallback_reason": fallback_reason,
            "sentences": sentences,
            "citations": [_citation(e, used) for e in evidence],
            "grounding": grounding,
            "retrieval": retrieval_meta,
            "guardrails": {
                "input": guard.as_dict(),
                "evidence": ev_stats or {"quarantined": 0, "dropped_asr_boilerplate": 0, "dropped_neighbour_frames": 0, "flags": []},
                "output": check_output(answer, canary=CANARY).as_dict() if mode in ("generative", "extractive") else {"blocked": False, "flags": []},
            },
            "llm": llm_info,
            "timings_ms": timings,
        }
