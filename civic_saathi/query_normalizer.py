from __future__ import annotations

import re

from civic_saathi import config
from civic_saathi.llm_client import citizen_facing_llm_error, create_llm_client

_FOLLOWUP_PATTERNS = (
    re.compile(
        r"\b(why|explain|elaborate|detail|details|next|now|then|after\s+that|what\s+if|"
        r"rejected|denied|refused|where\s+(?:should|do|can)\s+i|documents?|papers?|carry|"
        r"bring|take|apply|submit|fee|fees|how\s+long|time\s+limit|appeal\s+it|"
        r"checklist|check\s+list|steps?|draft|letter|application|complaint|"
        r"it|this|that|those|them|he|she|they)\b",
        re.IGNORECASE,
    ),
)
_STANDALONE_TOPIC_RE = re.compile(
    r"\b(rtc|pahani|record\s+of\s+rights|mutation|inheritance|succession|khata|khatha|"
    r"section\s+\d+|driving\s+licen[cs]e|passport|tax|bbmp)\b",
    re.IGNORECASE,
)


def is_followup_question(question: str) -> bool:
    """Return True when a short or referential question depends on earlier turns."""
    text = question.strip()
    if not text:
        return False
    if _STANDALONE_TOPIC_RE.search(text):
        return False
    words = text.split()
    if len(words) <= 9:
        return True
    return any(pattern.search(text) for pattern in _FOLLOWUP_PATTERNS)


def normalize_for_retrieval(
    question: str,
    language: str,
    *,
    api_key: str | None = None,
    model_name: str | None = None,
    client_factory=None,
    conversation_context: str | None = None,
) -> str:
    """Normalize a Kannada, Kanglish, or follow-up question into a standalone English query."""
    text = question.strip()
    if not text:
        raise ValueError("Question must not be empty.")
    has_context = isinstance(conversation_context, str) and bool(conversation_context.strip())
    needs_followup_resolution = has_context and is_followup_question(text)

    if language == "English" and not needs_followup_resolution:
        return text
    if language not in {"English", "Kannada", "Kanglish"}:
        raise ValueError("Unsupported language.")

    effective_api_key = (
        config.CLOUDFLARE_API_TOKEN if api_key is None else api_key
    )
    effective_model = (
        config.CLOUDFLARE_NORMALIZER_MODEL if model_name is None else model_name
    )
    if not effective_api_key or (
        client_factory is None
        and config.AI_PROVIDER == "cloudflare"
        and not config.CLOUDFLARE_ACCOUNT_ID
    ):
        raise RuntimeError(
            "Civic Sethu's language service is not configured. Please try again later."
        )

    if needs_followup_resolution:
        instruction = (
            "Rewrite the user's latest follow-up question into a concise, standalone "
            "English search query using the preceding conversation context so it can "
            "retrieve the relevant legal provisions. Preserve the core civic topic "
            "from the conversation (such as RTC / Record of Rights, mutation, "
            "inheritance report, correction, or appeal/revision). Never insert access "
            "verbs like 'check', 'get', 'obtain', or 'download' before 'RTC' or "
            "'Record of Rights' unless the user literally asks to obtain a certified "
            "copy or view a personal record. "
            "Follow-up guidelines:\n"
            "- If the user asks 'Why?', 'Can you explain that?', or 'Explain the law in detail', "
            "keep the active statutory topic (e.g., 'Record of Rights Section 127', "
            "'acquisition inheritance report Section 128 Register of Mutations', or "
            "'mutation objection disputed cases Register of Mutations').\n"
            "- If the user asks 'What documents should I carry?', query written report, "
            "surveyor sketch, and certified copy provisions for the active topic "
            "(e.g., 'report sketch certified copy documents inheritance mutation').\n"
            "- If the user asks 'What should I do next?', 'What can I do now?', 'Give me a checklist', "
            "or steps, query the procedure/steps for the active topic.\n"
            "- If the user asks to draft a letter, application, or complaint, query "
            "written report/objection/application provisions for the active topic.\n"
            "- For rejection or appeal follow-ups, focus on 'appeal revision against "
            "mutation entry or order Register of Mutations' (avoid forcing the word "
            "'inheritance' into appeal queries).\n"
            "Expand 'ಪಹಣಿ'/'Pahani' and 'RTC' as 'Record of Rights (RTC)' ONLY when "
            "present in the question or context. If the follow-up "
            "introduces an unrelated topic (such as a driving licence), preserve that "
            "topic instead. Return only the English search query."
        )
        user_payload = f"Recent conversation:\n{conversation_context.strip()}\n\nFollow-up ({language}): {text}"
    elif language == "Kanglish":
        instruction = (
            "Interpret this question written in Roman-script Kannada (Kanglish), "
            "possibly mixed with English words, and translate it literally into a "
            "concise English search query regardless of topic. Expand 'Pahani' or 'RTC' "
            "as 'Record of Rights (RTC)' ONLY if 'Pahani' or 'RTC' appears in the input. "
            "Preserve other legal terms "
            "(such as Record of Rights, mutation, inheritance, appeal, objection) "
            "and section numbers ONLY if they appear in the user's question. "
            "If the question is about another subject (such as a driving licence or "
            "unrelated service), translate that subject accurately—NEVER add words "
            "like 'Karnataka land revenue', 'Record of Rights', or 'legal' unless "
            "present in the input, and NEVER explain why a question is out of scope. "
            "Do not answer the question. Return only the English search query."
        )
        user_payload = text
    else:
        instruction = (
            "Translate this question literally into a concise English search query, "
            "regardless of topic. Expand 'ಪಹಣಿ', 'ಹಕ್ಕುಗಳ ದಾಖಲೆ', or 'RTC' as "
            "'Record of Rights (RTC)' ONLY if those terms appear in the input. "
            "Preserve other legal terms (such as Record of Rights, "
            "mutation, inheritance, appeal, objection) and section numbers ONLY if "
            "they appear in the user's question. If the question is about another "
            "subject (such as a driving licence or unrelated service), translate that "
            "subject accurately—NEVER add words like 'Karnataka land revenue', "
            "'Record of Rights', or 'legal' unless present in the input, and NEVER "
            "explain why a question is out of scope. Do not answer the question. "
            "Return only the English search query."
        )
        user_payload = text

    try:
        client = (
            client_factory()
            if client_factory is not None
            else create_llm_client(api_token=effective_api_key)
        )
        translated = client.complete(
            model=effective_model,
            system_prompt=instruction,
            user_prompt=user_payload,
            max_tokens=400,
            temperature=0.0,
        ).strip()
        if len(translated) >= 2 and translated[0] == translated[-1] and translated[0] in {'"', "'"}:
            translated = translated[1:-1].strip()
        if not translated:
            raise ValueError("The query normaliser returned an empty response.")
        return translated
    except Exception as exc:
        raise RuntimeError(citizen_facing_llm_error(exc)) from exc
