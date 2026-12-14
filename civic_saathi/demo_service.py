from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from time import perf_counter
from typing import Any

from civic_saathi import config
from civic_saathi.answer_generator import AnswerGenerationError, detect_response_mode, generate_answer
from civic_saathi.citations import citation_for_result
from civic_saathi.demo_retriever import DemoRetriever
from civic_saathi.evidence_relevance import is_demo1_evidence_sufficient
from civic_saathi.llm_client import embed_texts
from civic_saathi.query_normalizer import is_followup_question, normalize_for_retrieval

_SUPPORTED_DOMAIN_RE = re.compile(
    r"\b(rtc|pahani|record\s+of\s+rights|mutation|inherit\w*|succession|survivorship|"
    r"khata|khatha|land\s+revenue|agricultural\s+land|tahsildar|deputy\s+commissioner|"
    r"assistant\s+commissioner|patta\s+book|survey\w*|sakala|bhoomi|disputed\s+cases|"
    r"varasudarike|bhoomi|hakku|kandaya)\b|"
    r"(ಪಹಣಿ|ಹಕ್ಕುಗಳ\s+ದಾಖಲೆ|ಮ್ಯೂಟೇಶನ್|ಮ್ಯುಟೇಶನ್|ವಾರಸುದಾರಿಕೆ|ಕೃಷಿ\s+ಭೂಮಿ|ಭೂಮಿ|ಕಂದಾಯ|ಖಾತಾ|ತಹಶೀಲ್ದಾರ್)",
    re.IGNORECASE,
)
_UNCOVERED_KARNATAKA_LAW_RE = re.compile(
    r"\b(driving\s+licen[cs]e|rto|vehicle|traffic|challan|passport|bbmp|municipal|"
    r"property\s+tax|trade\s+licen[cs]e|electricity|bescom|water\s+bill|ration\s+card|"
    r"aadhaar|stamp\s+duty|registration\s+fee|rera|labour|tenant\s+rent\s+control|"
    r"police|fir|criminal|divorce|consumer\s+court|income\s+certificate|"
    r"caste\s+certificate|vahana|paravanagi|vidyut|neerina\s+bill|aasti\s+terige|"
    r"mane\s+terige)\b|"
    r"(ಡ್ರೈವಿಂಗ್\s+ಲೈಸೆನ್ಸ್|ವಾಹನ|ಪರವಾನಗಿ|ಮುನಿಸಿಪಲ್|ನಗರಸಭೆ|ಆಸ್ತಿ\s+ತೆರಿಗೆ|ತೆರಿಗೆ|"
    r"ವಿದ್ಯುತ್|ನೀರಿನ\s+ಬಿಲ್|ರೇಷನ್\s+ಕಾರ್ಡ್|ಪಾಸ್‌ಪೋರ್ಟ್|ಪಾಸ್ಪೋರ್ಟ್|ಮುದ್ರಾಂಕ\s+ಶುಲ್ಕ)",
    re.IGNORECASE,
)
_OBVIOUS_UNRELATED_RE = re.compile(
    r"\b(weather|temperature|forecast|rainfall|cricket|football|ipl|score|recipe|"
    r"biryani|movie|film|song|joke|homework|python\s+code|math\s+equation)\b|"
    r"(ಹವಾಮಾನ|ಮಳೆ|ಕ್ರಿಕೆಟ್|ಅಡುಗೆ|ಸಿನಿಮಾ|ಹಾಡು|ಜೋಕ್)",
    re.IGNORECASE,
)


def _conversation_context(
    conversation_history: Sequence[Mapping[str, Any]] | None,
) -> tuple[str, list[dict[str, str]]]:
    """Extract recent user/assistant turns for retrieval rewriting and answer context."""
    if not conversation_history:
        return "", []

    turns: list[dict[str, str]] = []
    for item in conversation_history:
        role = item.get("role")
        if role == "user":
            text = item.get("text") or item.get("content") or ""
            if isinstance(text, str) and text.strip():
                turns.append({"role": "user", "content": text.strip()})
        elif role == "assistant":
            data = item.get("data")
            if isinstance(data, Mapping):
                ans = data.get("answer")
                direct = ans.get("direct_answer", "") if isinstance(ans, Mapping) else ""
                rq = data.get("retrieval_query", "")
                snippet = direct.strip()[:260] if isinstance(direct, str) and direct.strip() else ""
                if isinstance(rq, str) and rq.strip():
                    summary = f"[Topic: {rq.strip()}] {snippet}".strip()
                else:
                    summary = snippet
                if summary:
                    turns.append({"role": "assistant", "content": summary})
            else:
                content = item.get("content") or item.get("text") or ""
                if isinstance(content, str) and content.strip():
                    turns.append({"role": "assistant", "content": content.strip()[:260]})

    recent = turns[-4:]
    context_text = "\n".join(f"{t['role']}: {t['content']}" for t in recent)
    return context_text, recent


def _classify_abstention_scope(
    original_question: str,
    retrieval_query: str,
    *,
    has_prior_land_context: bool = False,
) -> str:
    combined = f"{original_question}\n{retrieval_query}"
    if _UNCOVERED_KARNATAKA_LAW_RE.search(combined) and not _SUPPORTED_DOMAIN_RE.search(combined):
        return "uncovered_karnataka_law"
    if (
        _SUPPORTED_DOMAIN_RE.search(combined)
        or (has_prior_land_context and is_followup_question(original_question))
        or detect_response_mode(original_question) in {"checklist", "letter"}
    ):
        return "supported_insufficient_evidence"
    return "unrelated_question"


def _localized_abstention_copy(scope_category: str, language: str) -> tuple[str, str]:
    """Return natural citizen-facing abstention text and short summary in the selected language."""
    if scope_category == "uncovered_karnataka_law":
        if language == "Kannada":
            msg = (
                "ಈ ಕರ್ನಾಟಕ ಕಾನೂನು ವಿಷಯವು ಸದ್ಯದ Civic Sethu ಡೆಮೊದಲ್ಲಿ ಸೇರಿಲ್ಲ. "
                "ಪ್ರಸ್ತುತ ಆಸ್ತಿ ಮತ್ತು ಭೂ ಕಂದಾಯ (RTC, ವಾರಸುದಾರಿಕೆ ಮತ್ತು ಮ್ಯೂಟೇಶನ್) "
                "ನಿಯಮಗಳಿಗೆ ಮಾತ್ರ ಮಾಹಿತಿ ಲಭ್ಯವಿದೆ; ಮುಂದಿನ ಆವೃತ್ತಿಗಳಲ್ಲಿ ಇತರ ವಿಷಯಗಳನ್ನು ಸೇರಿಸಬಹುದು."
            )
            return msg, "ಈ ಕಾನೂನು ಕ್ಷೇತ್ರವನ್ನು ಸದ್ಯದ ಡೆಮೊದಲ್ಲಿ ಸೇರಿಸಲಾಗಿಲ್ಲ."
        if language == "Kanglish":
            msg = (
                "Ee Karnataka kanoonu vishaya sadya Civic Sethu demo nalli cover aagilla. "
                "Sadya Property mattu Land Revenue (RTC, inheritance, mattu mutation) bagge "
                "maatra mahiti ide; mundina updates nalli bere vishayagalu serabahudu."
            )
            return msg, "Ee Karnataka kanoonu kshetra sadya demo nalli cover aagilla."
        msg = (
            "This area of Karnataka law is not currently covered in the Civic Sethu demo. "
            "Right now, the demo focuses on Property & Land Revenue rules (RTCs, inheritance, "
            "and mutation), and other civic areas may be added in future updates."
        )
        return msg, "This legal area is not covered in the current demo."

    if scope_category == "unrelated_question":
        if language == "Kannada":
            msg = (
                "Civic Sethu ಕರ್ನಾಟಕದ ನಾಗರಿಕ ಮತ್ತು ಆಡಳಿತ ಕಾನೂನುಗಳನ್ನು (ವಿಶೇಷವಾಗಿ ಭೂ ಕಂದಾಯ, RTC, "
                "ವಾರಸುದಾರಿಕೆ ಮತ್ತು ಮ್ಯೂಟೇಶನ್) ಅರ್ಥಮಾಡಿಕೊಳ್ಳಲು ಸಹಾಯ ಮಾಡಲು ವಿನ್ಯಾಸಗೊಳಿಸಲಾಗಿದೆ. "
                "ದಯವಿಟ್ಟು ಕರ್ನಾಟಕ ನಾಗರಿಕ ಕಾನೂನಿಗೆ ಸಂಬಂಧಿಸಿದ ಪ್ರಶ್ನೆಯನ್ನು ಕೇಳಿ."
            )
            return msg, "Civic Sethu ಕರ್ನಾಟಕದ ನಾಗರಿಕ ಕಾನೂನುಗಳಿಗೆ ಮೀಸಲಾಗಿದೆ."
        if language == "Kanglish":
            msg = (
                "Civic Sethu Karnataka nagarika mattu aadalita kanoonugalannu (RTC, inheritance, "
                "land mutation) artha maadikollalu sahaya maadutte. Dayavittu Karnataka civic "
                "kanoonige sambandhisida prashne keli."
            )
            return msg, "Civic Sethu Karnataka civic kanoonugalige maatra seemitavagide."
        msg = (
            "Civic Sethu is designed to help citizens understand Karnataka civic and regulatory "
            "laws—currently focusing on Property & Land Revenue topics like RTCs, inheritance, "
            "and land mutations. Please ask a question related to Karnataka civic law."
        )
        return msg, "Civic Sethu focuses on Karnataka civic and regulatory laws."

    # supported_insufficient_evidence
    if language == "Kannada":
        msg = (
            "ಪ್ರಸ್ತುತ ಲಭ್ಯವಿರುವ ಭೂ ಕಂದಾಯ ದಾಖಲೆಗಳಲ್ಲಿ ಈ ನಿರ್ದಿಷ್ಟ ವಿವರವನ್ನು ಖಚಿತವಾಗಿ ಹೇಳಲು "
            "ಪೂರ್ಣ ಮಾಹಿತಿ ಇಲ್ಲ (ಉದಾಹರಣೆಗೆ ವೈಯಕ್ತಿಕ RTC ಪರಿಶೀಲನೆ, ಪ್ರಸ್ತುತ ಶುಲ್ಕಗಳು ಅಥವಾ ಸ್ಥಳೀಯ ಅರ್ಜಿ ವಿವರಗಳು). "
            "ಖಚಿತ ಮಾಹಿತಿಗಾಗಿ ನಿಮ್ಮ ಗ್ರಾಮ ಲೆಕ್ಕಾಧಿಕಾರಿ ಅಥವಾ ತಹಶೀಲ್ದಾರ್ ಕಚೇರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ; "
            "RTC ವಿವರಗಳು, ವಾರಸುದಾರಿಕೆ ವರದಿ ಅಥವಾ ಮ್ಯೂಟೇಶನ್ ಆಕ್ಷೇಪಣೆಗಳ ಬಗ್ಗೆಯೂ ನೀವು ಕೇಳಬಹುದು."
        )
        return msg, "ಈ ನಿರ್ದಿಷ್ಟ ವಿವರಕ್ಕೆ ಲಭ್ಯವಿರುವ ದಾಖಲೆಗಳಲ್ಲಿ ಪೂರ್ಣ ಆಧಾರವಿಲ್ಲ."
    if language == "Kanglish":
        msg = (
            "Sadya labhyaviruva land-revenue records nalli ee nirdishta vivaravannu khachitavagi "
            "helalu poorna mahiti illa (udaharanege personal RTC lookup, current fees, athava local "
            "filing details). Khachita mahitige nimma village officer athava Tahsildar office nalli "
            "vicharisi; RTC vivara, inheritance report, athava mutation objection bagge keluabahudu."
        )
        return msg, "Ee nirdishta vivarakke labhyaviruva records nalli poorna mahiti illa."
    msg = (
        "I don't have enough specific detail in the connected land-revenue sources to confirm "
        "that reliably (for example, personal RTC record lookups, current local fees, or office-specific "
        "checklists are not accessible here). As a practical next step, you can confirm those local "
        "details with your village officer or Tahsildar's office, or ask about RTC contents, "
        "inheritance reporting, or mutation objections."
    )
    return msg, "The connected sources do not cover that specific detail."


def _answer_evidence(result: Mapping[str, Any]) -> dict[str, Any]:
    text = result.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Retrieved Demo 1 evidence must include passage text.")
    raw_metadata = result.get("metadata")
    metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
    evidence: dict[str, Any] = {
        "text": text,
        "source_metadata": metadata,
        **metadata,
    }
    chunk_id = result.get("chunk_id")
    if isinstance(chunk_id, str) and chunk_id.strip():
        evidence["chunk_id"] = chunk_id
    return evidence


def _verification_limitations(citations: list[dict[str, Any]]) -> list[str]:
    limitations: list[str] = []
    for citation in citations:
        verification = citation.get("verification")
        if not isinstance(verification, str) or not verification.strip():
            warning = "The retrieved source's currentness has not been verified."
        elif verification.casefold() in {"verified", "current"}:
            continue
        else:
            warning = (
                "Extracted from the source document. Current legal status has not yet been verified."
            )
        if warning not in limitations:
            limitations.append(warning)
    return limitations


def _result(
    status: str,
    answer: dict[str, Any] | None,
    evidence: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    limitations: list[str],
    *,
    error: str | None = None,
    timings: Mapping[str, float] | None = None,
    retrieval_query: str,
    retrieval_mode: str = "bm25",
    scope_category: str = "supported",
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": status,
        "answer": answer,
        "retrieved_evidence": evidence,
        "citations": citations,
        "limitations": limitations,
        "timings": dict(timings or {}),
        "retrieval_query": retrieval_query,
        "retrieval_mode": retrieval_mode,
        "scope_category": scope_category,
    }
    if error is not None:
        result["error"] = error
    return result


def answer_demo1_question(
    original_question: str,
    language: str,
    *,
    retriever: DemoRetriever | None = None,
    client_factory: Callable[[], Any] | None = None,
    embed_query_fn: Callable[[str], Sequence[float]] | None = None,
    conversation_history: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Retrieve Demo 1 evidence and generate a grounded, cited answer."""
    timings = {
        "retriever_load_seconds": 0.0,
        "retrieval_seconds": 0.0,
        "llm_seconds": 0.0,
    }
    if retriever is None:
        load_started = perf_counter()
        active_retriever = DemoRetriever.from_demo1()
        timings["retriever_load_seconds"] = perf_counter() - load_started
    else:
        active_retriever = retriever

    context_text, recent_turns = _conversation_context(conversation_history)
    has_prior_land_context = bool(recent_turns) and bool(_SUPPORTED_DOMAIN_RE.search(context_text))

    # Fast, API-independent deterministic gates for uncovered Karnataka laws and
    # obviously unrelated topics so simple scope/refusal cases work without API calls.
    if (
        _UNCOVERED_KARNATAKA_LAW_RE.search(original_question)
        and not _SUPPORTED_DOMAIN_RE.search(original_question)
    ):
        return _abstain(
            original_question,
            language,
            timings,
            "This area of Karnataka law is not yet covered in Demo 1.",
            retrieval_query=original_question,
            scope_category="uncovered_karnataka_law",
        )
    if (
        _OBVIOUS_UNRELATED_RE.search(original_question)
        and not _SUPPORTED_DOMAIN_RE.search(original_question)
    ):
        return _abstain(
            original_question,
            language,
            timings,
            "This question is outside Karnataka civic and regulatory law.",
            retrieval_query=original_question,
            scope_category="unrelated_question",
        )

    retrieval_query = original_question
    needs_normalization = (
        language != "English"
        or (bool(context_text) and is_followup_question(original_question))
    )
    if needs_normalization:
        llm_started = perf_counter()
        try:
            retrieval_query = normalize_for_retrieval(
                original_question,
                language,
                api_key=config.CLOUDFLARE_API_TOKEN,
                model_name=config.CLOUDFLARE_NORMALIZER_MODEL,
                client_factory=client_factory,
                conversation_context=context_text or None,
            )
        except RuntimeError as exc:
            timings["llm_seconds"] += perf_counter() - llm_started
            return _result(
                "answer_unavailable",
                None,
                [],
                [],
                [str(exc)],
                error=str(exc),
                timings=timings,
                retrieval_query=original_question,
            )
        timings["llm_seconds"] += perf_counter() - llm_started

    retrieval_started = perf_counter()
    retrieval_mode_used = "bm25"
    if config.RETRIEVAL_MODE == "hybrid" and hasattr(active_retriever, "retrieve_hybrid"):
        active_embed_fn = embed_query_fn
        if (
            active_embed_fn is None
            and client_factory is None
            and config.AI_PROVIDER == "cloudflare"
            and config.CLOUDFLARE_ACCOUNT_ID
            and config.CLOUDFLARE_API_TOKEN
        ):
            active_embed_fn = lambda query_text: embed_texts([query_text])[0]
        retrieved, retrieval_mode_used = active_retriever.retrieve_hybrid(
            retrieval_query,
            top_k=config.BM25_CANDIDATE_DEPTH,
            min_score=config.BM25_MIN_SCORE,
            embed_query_fn=active_embed_fn,
            candidate_depth=config.HYBRID_CANDIDATE_DEPTH,
            rrf_constant=config.HYBRID_RRF_CONSTANT,
        )
    else:
        retrieved = active_retriever.retrieve(
            retrieval_query,
            top_k=config.BM25_CANDIDATE_DEPTH,
            min_score=config.BM25_MIN_SCORE,
        )
    timings["retrieval_seconds"] += perf_counter() - retrieval_started
    if not retrieved:
        scope_cat = _classify_abstention_scope(
            original_question,
            retrieval_query,
            has_prior_land_context=has_prior_land_context,
        )
        return _abstain(
            original_question,
            language,
            timings,
            "No relevant evidence was retrieved. No legal answer was generated.",
            retrieval_query=retrieval_query,
            retrieval_mode=retrieval_mode_used,
            scope_category=scope_cat,
        )

    if not is_demo1_evidence_sufficient(retrieval_query, retrieved):
        scope_cat = _classify_abstention_scope(
            original_question,
            retrieval_query,
            has_prior_land_context=has_prior_land_context,
        )
        return _abstain(
            original_question,
            language,
            timings,
            "The retrieved passages do not directly support this question. No legal answer was generated.",
            client_factory=client_factory,
            retrieval_query=retrieval_query,
            retrieval_mode=retrieval_mode_used,
            scope_category=scope_cat,
        )

    evidence = [_answer_evidence(item) for item in retrieved]
    citations = [citation_for_result(item) for item in retrieved]
    limitations = _verification_limitations(citations)

    generation_started = perf_counter()
    try:
        answer = generate_answer(
            retrieval_query,
            original_question,
            language,
            evidence,
            citations,
            api_key=config.CLOUDFLARE_API_TOKEN,
            model_name=config.CLOUDFLARE_ANSWER_MODEL,
            client_factory=client_factory,
            conversation_history=recent_turns or None,
        )
    except AnswerGenerationError as exc:
        timings["llm_seconds"] += perf_counter() - generation_started
        limitations.append(str(exc))
        return _result(
            "answer_unavailable",
            None,
            evidence,
            citations,
            limitations,
            error=str(exc),
            timings=timings,
            retrieval_query=retrieval_query,
            retrieval_mode=retrieval_mode_used,
        )
    else:
        timings["llm_seconds"] += perf_counter() - generation_started

    for limitation in answer["limitations"]:
        if limitation not in limitations:
            limitations.append(limitation)
    answer["limitations"] = limitations
    return _result(
        "answered",
        answer,
        evidence,
        citations,
        limitations,
        timings=timings,
        retrieval_query=retrieval_query,
        retrieval_mode=retrieval_mode_used,
    )


def _abstain(
    question: str,
    language: str,
    timings: Mapping[str, float],
    reason: str,
    *,
    client_factory: Callable[[], Any] | None = None,
    retrieval_query: str | None = None,
    retrieval_mode: str = "bm25",
    scope_category: str = "supported_insufficient_evidence",
) -> dict[str, Any]:
    """Return a deterministic abstention; never call the language service without evidence."""
    direct_msg, simple_msg = _localized_abstention_copy(scope_category, language)
    limitations = [reason]
    answer = {
        "direct_answer": direct_msg,
        "simple_explanation": simple_msg,
        "relevant_provisions": [],
        "practical_next_steps": [],
        "checklist_items": [],
        "letter_draft": "",
        "appropriate_authority": "",
        "citations": [],
        "limitations": limitations,
    }
    return _result(
        "insufficient_evidence",
        answer,
        [],
        [],
        limitations,
        timings=timings,
        retrieval_query=retrieval_query or question,
        retrieval_mode=retrieval_mode,
        scope_category=scope_category,
    )
