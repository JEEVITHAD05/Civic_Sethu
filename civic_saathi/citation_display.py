from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from civic_saathi.evidence_relevance import evidence_matches_query, query_terms


def citation_matches_query(citation: Mapping[str, Any], query: str) -> bool:
    """Return whether a retrieved source has a meaningful lexical match to the query."""
    passage = citation.get("passage")
    if not isinstance(passage, str) or not passage.strip():
        return False
    return evidence_matches_query(query, passage)


_SECTION_HEADING_RE = re.compile(
    r"(?m)^[ \t]*(?:\d+\[)?(\d+[A-Z]?)\.[ \t]+"
    r"(?!(?:Inserted|Substituted|Omitted|Adapted|Re-numbered)\b)(?=[A-Z])"
)


def section_for_excerpt(
    passage: str,
    excerpt: str,
    metadata_section: str | None,
) -> str | None:
    """Use an exact section heading in the passage when one differs from chunk metadata."""
    position = passage.find(excerpt) if excerpt else -1
    if position < 0:
        return metadata_section
    headings = [
        heading
        for heading in _SECTION_HEADING_RE.finditer(passage)
        if heading.start() <= position
    ]
    return headings[-1].group(1) if headings else metadata_section


def _sentence_ranges(text: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"[.!?。！？]+(?=\s|$)", text):
        if text[start:match.end()].strip():
            ranges.append((start, match.end()))
        start = match.end()
    if text[start:].strip():
        ranges.append((start, len(text)))
    return ranges


def _opening_excerpt(text: str, max_chars: int) -> str:
    first_sentence_end = next(
        (
            match.end()
            for match in re.finditer(r"[.!?。！？]+(?=\s|$)", text)
            if text[:match.end()].strip()
        ),
        None,
    )
    if first_sentence_end is not None and first_sentence_end <= max_chars:
        return text[:first_sentence_end].strip()

    opening = text[:max_chars]
    if len(text) > max_chars and " " in opening:
        opening = opening.rsplit(" ", 1)[0]
    return opening.strip()


def _heading_matches(passage: str) -> list[re.Match[str]]:
    return list(_SECTION_HEADING_RE.finditer(passage))


def _heading_line_terms(passage: str, match: re.Match[str]) -> set[str]:
    line_end = passage.find("\n", match.start())
    if line_end < 0:
        line_end = len(passage)
    # Inspect just the heading title (up to em-dash or line end).
    heading_slice = passage[match.end():line_end].split("—", 1)[0]
    return query_terms(heading_slice)


def section_title_for_passage(passage: str, section: str | None = None) -> str:
    """Extract the exact statutory section title or service name from retrieved text."""
    if not isinstance(passage, str) or not passage.strip():
        return ""

    target = section.strip() if isinstance(section, str) and section.strip() else None
    for match in _heading_matches(passage):
        if target is not None and match.group(1) != target:
            continue
        tail = passage[match.end():]
        if "—" in tail.split("\n", 1)[0]:
            raw_title = tail.split("—", 1)[0]
        else:
            raw_title = tail.split(".", 1)[0]
        title = re.sub(r"\s+", " ", raw_title).strip(" .:-—")
        if title:
            return title

    service_match = re.search(r"(?im)^Service:\s*(.+)$", passage)
    if service_match:
        return re.sub(r"\s+", " ", service_match.group(1)).strip()
    return ""


def _cited_sections_in_text(text: str) -> list[str]:
    """Return distinct section identifiers mentioned in generated answer text, in order."""
    if not isinstance(text, str) or not text.strip():
        return []
    found: list[str] = []
    # Matches English 'Section 127(1)', 'Sections 128, 129', or Kannada 'ಸೆಕ್ಷನ್ 127'.
    for block in re.finditer(
        r"(?:\b[Ss]ections?|ಸೆಕ್ಷನ್)\s+(\d+[A-Z]?(?:\s*\([^)]+\))?(?:\s*(?:,|and|ಮತ್ತು|&)\s*\d+[A-Z]?(?:\s*\([^)]+\))?)*)",
        text,
    ):
        for sec_match in re.finditer(r"(\d+[A-Z]?)(?:\s*\([^)]+\))?", block.group(1)):
            sec = sec_match.group(1)
            if sec not in found:
                found.append(sec)
    return found


def scoped_section_passage(passage: str, section: str | None) -> str:
    """Return the passage scoped cleanly to Section 129 or 129A when both share a chunk."""
    if not isinstance(passage, str) or not passage.strip():
        return ""
    sec = section.strip() if isinstance(section, str) else ""
    heading_129a = re.search(r"(?m)^[ \t]*(?:\d+\[)?129A\.[ \t]+Patta Book", passage)
    if not heading_129a:
        return passage
    if sec == "129A":
        return passage[heading_129a.start():].strip()
    if sec == "129":
        # Exclude appended 129A Patta Book text when displaying Section 129 mutation law.
        head = passage[:heading_129a.start()].rstrip()
        if head:
            return head
    return passage


def select_primary_citations(
    citations: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    query: str,
    answer_text: str = "",
    *,
    max_citations: int = 2,
) -> list[dict[str, Any]]:
    """Select one primary applicable citation (and at most one extra if genuinely needed)."""
    if max_citations < 1 or not citations:
        return []

    valid = [dict(c) for c in citations if isinstance(c, Mapping)]
    if not valid:
        return []

    cited_order = _cited_sections_in_text(answer_text)
    query_lower = query.casefold() if isinstance(query, str) else ""
    answer_lower = answer_text.casefold() if isinstance(answer_text, str) else ""
    patta_book_asked = "patta book" in query_lower or "129a" in query_lower
    rtc_contents_query = bool(
        re.search(r"\b(rtc|pahani|record\s+of\s+rights)\b", query_lower)
        and re.search(r"\b(information|details?|particulars?|recorded|contains?|include)\b", query_lower)
        and not re.search(r"\b(mutation|inherit|objection|correct|error|appeal|patta\s+book)\b", query_lower)
    )
    inheritance_query = bool(re.search(r"\b(inherit\w*|succession|survivorship|heirs?|death)\b", query_lower))

    # Avoid surfacing incidental 129A Patta Book citations unless Patta Book was discussed.
    if "129A" in cited_order and not patta_book_asked and "patta book" not in answer_lower:
        cited_order = [sec for sec in cited_order if sec != "129A"]

    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    def _key(cit: Mapping[str, Any]) -> tuple[str, str]:
        sec = str(cit.get("section") or cit.get("source_metadata", {}).get("section_number") or "")
        title = str(cit.get("title") or "")
        passage_head = str(cit.get("passage") or "")[:40]
        return (sec or passage_head, title)

    def _supports_exchange(cit: Mapping[str, Any]) -> bool:
        return citation_matches_query(cit, query) or (
            bool(answer_text.strip()) and citation_matches_query(cit, answer_text)
        )

    def _add(cit: dict[str, Any]) -> None:
        k = _key(cit)
        if k not in seen_keys and len(selected) < max_citations:
            seen_keys.add(k)
            selected.append(cit)

    # Topic priority adjustments among retrieved citations only:
    if rtc_contents_query and "127" in cited_order:
        cited_order = ["127"]
    elif inheritance_query and "128" in cited_order:
        cited_order = ["128"] + [s for s in cited_order if s != "128"]

    # First prioritize retrieved citations whose section is explicitly cited and relevant.
    for sec in cited_order:
        base_sec = sec[:-1] if len(sec) > 1 and sec[-1].isalpha() else sec
        for cit in valid:
            cit_sec = str(cit.get("section") or "")
            if cit_sec == sec and _supports_exchange(cit):
                _add(cit)
                break
            if sec.endswith("A") and cit_sec == base_sec and (patta_book_asked or "patta book" in answer_lower):
                matched = dict(cit)
                matched["section"] = sec
                _add(matched)
                break
        if len(selected) >= max_citations:
            return selected

    if selected:
        return selected

    # Fallback when answer text omits section numbers: prefer Section 127 for RTC contents,
    # Section 128 for inheritance, else the top relevant retrieved citation.
    preferred_fallback = "127" if rtc_contents_query else ("128" if inheritance_query else None)
    if preferred_fallback:
        for cit in valid:
            if str(cit.get("section") or "") == preferred_fallback and _supports_exchange(cit):
                _add(cit)
                return selected

    for cit in valid:
        if citation_matches_query(cit, query):
            _add(cit)
            break
    if not selected:
        _add(valid[0])
    return selected


def citation_excerpt(
    passage: str,
    query: str,
    *,
    answer: str = "",
    max_chars: int = 800,
    preferred_section: str | None = None,
) -> tuple[str, bool]:
    """Select a verbatim relevant excerpt, or an explicitly labelled opening excerpt."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive.")
    if not passage.strip():
        return "", False

    query_tokens = query_terms(query)
    answer_tokens = query_terms(answer)
    all_headings = _heading_matches(passage)
    primary_section = (
        preferred_section.strip()
        if isinstance(preferred_section, str) and preferred_section.strip()
        else (all_headings[0].group(1) if all_headings else None)
    )
    heading_terms_by_section = {
        match.group(1): _heading_line_terms(passage, match)
        for match in all_headings
    }

    primary_candidates: list[tuple[int, int, int, int, str]] = []
    secondary_candidates: list[tuple[int, int, int, int, str]] = []
    sentence_ranges = _sentence_ranges(passage)
    for start_index in range(len(sentence_ranges)):
        for window_size in (1, 2):
            end_index = start_index + window_size - 1
            if end_index >= len(sentence_ranges):
                continue
            start = sentence_ranges[start_index][0]
            end = sentence_ranges[end_index][1]
            excerpt = passage[start:end].strip()
            if len(excerpt) > max_chars:
                continue
            excerpt_tokens = query_terms(excerpt)
            query_matches = query_tokens.intersection(excerpt_tokens)
            if not query_matches:
                continue
            answer_matches = answer_tokens.intersection(excerpt_tokens)
            score = 4 * len(query_matches) + len(answer_matches)
            # Break ties toward concise single-sentence windows and earlier subsections.
            candidate = (score, -window_size, -start_index, -len(excerpt), excerpt)

            excerpt_sec = section_for_excerpt(passage, excerpt, primary_section)
            if primary_section and excerpt_sec and excerpt_sec != primary_section:
                sec_terms = heading_terms_by_section.get(excerpt_sec, set())
                explicit_topic_hit = bool(sec_terms) and sec_terms.issubset(
                    query_tokens | answer_tokens
                )
                if explicit_topic_hit:
                    primary_candidates.append(candidate)
                else:
                    secondary_candidates.append(candidate)
            else:
                primary_candidates.append(candidate)

    if primary_candidates:
        return max(primary_candidates)[4], True
    if secondary_candidates:
        return max(secondary_candidates)[4], True
    return _opening_excerpt(passage, max_chars), False
