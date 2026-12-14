from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

_STOP_WORDS = {
    "about", "after", "also", "and", "are", "can", "could", "does", "for",
    "from", "have", "how", "into", "its", "may", "might", "not", "our",
    "please", "should", "that", "the", "their", "then", "there", "these",
    "this", "those", "was", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your", "act", "law", "section",
}
_ACCESS_ACTION = re.compile(
    r"\b(check|view|access|look\s+up|find|get|obtain|download|see)\b",
    re.IGNORECASE,
)
_INHERITANCE = re.compile(r"\b(inheritance|inherited|succession|survivorship)\b", re.I)
_LAND_RECORD = re.compile(
    r"\b(record\s+of\s+rights|register\s+of\s+mutations?|mutation\s+register)\b",
    re.I,
)
_DIRECT_RECORD_ACCESS = (
    re.compile(r"\bapplications?\s+for\s+certified\s+copies\b", re.I),
    re.compile(r"\brecord\s+of\s+rights\s+certificate\b.*\bdesignated\s+officer\b", re.I | re.S),
    re.compile(r"\b(?:online|portal|website)\b.{0,80}\b(?:rtc|record\s+of\s+rights)\b", re.I | re.S),
)


def _normalise_token(token: str) -> str:
    if not token.isascii():
        return token
    if token in {"registration", "registrations", "registering", "registered"}:
        return "register"
    for suffix in ("ies", "ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) > len(suffix) + 2:
            if suffix == "ies":
                return token[:-3] + "y"
            return token[:-len(suffix)]
    return token


def query_terms(query: str) -> set[str]:
    terms = {
        _normalise_token(token)
        for token in re.findall(r"[^\W_]+", query.casefold(), flags=re.UNICODE)
        if len(token) >= 3 and token not in _STOP_WORDS
    }
    if "rtc" in terms or "pahani" in terms:
        terms.update({"record", "right"})
    return terms


def evidence_matches_query(query: str, text: str) -> bool:
    """Require overlap on meaningful query terms, not common legal boilerplate."""
    terms = query_terms(query)
    if not terms:
        return False
    evidence_terms = {
        _normalise_token(token)
        for token in re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)
        if len(token) >= 3 and token not in _STOP_WORDS
    }
    minimum_matches = min(2, len(terms))
    return len(terms.intersection(evidence_terms)) >= minimum_matches


def is_demo1_evidence_sufficient(
    question: str,
    results: Sequence[Mapping[str, Any]],
) -> bool:
    """Reject lexical false positives and require the core legal concepts to be present."""
    if not results:
        return False

    texts = [
        text
        for result in results
        if isinstance((text := result.get("text")), str) and text.strip()
    ]
    if not texts:
        return False
    combined_text = "\n".join(texts)

    if re.search(r"\brtc\b|record\s+of\s+rights", question, re.I) and _ACCESS_ACTION.search(question):
        has_direct_access_source = any(
            pattern.search(combined_text) for pattern in _DIRECT_RECORD_ACCESS
        )
        return has_direct_access_source and evidence_matches_query(question, combined_text)

    if _INHERITANCE.search(question):
        return bool(_INHERITANCE.search(combined_text) and _LAND_RECORD.search(combined_text))

    return any(evidence_matches_query(question, text) for text in texts)
