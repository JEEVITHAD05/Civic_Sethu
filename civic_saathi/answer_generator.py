from __future__ import annotations

import inspect
import json
import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any, Callable

from civic_saathi import config
from civic_saathi.llm_client import (
    citizen_facing_llm_error,
    create_llm_client,
    llm_error_category,
)

LEGAL_RESPONSE_KEYS = {
    "direct_answer",
    "simple_explanation",
    "limitations",
}
_LOGGER = logging.getLogger(__name__)

_LETTER_INTENT_RE = re.compile(
    r"\b(?:"
    r"(?:draft|write|prepare)\b.{0,28}\b(?:letter|application|complaint|appeal)|"
    r"(?:letter|application|complaint)\s+(?:bare|bardu|maadi|prepare|draft)"
    r")\b|(ಪತ್ರ|ಅರ್ಜಿ)\s*(ಬರೆ|ಸಿದ್ಧಪಡಿಸ)",
    re.IGNORECASE,
)
_CHECKLIST_INTENT_RE = re.compile(
    r"\b("
    r"check\s*list|"
    r"list\s+(?:the\s+|out\s+)?steps?|"
    r"steps?\s+(?:i\s+need|to\s+follow|for)|"
    r"step[\s-]+by[\s-]+step"
    r")\b|(ಚೆಕ್‌ಲಿಸ್ಟ್|ಹಂತಗಳ\s+ಪಟ್ಟಿ|ಹಂತಗಳು)",
    re.IGNORECASE,
)
_NEXT_STEP_INTENT_RE = re.compile(
    r"\b("
    r"what\s+should\s+i\s+do\s+next|"
    r"what\s+can\s+i\s+do\s+now|"
    r"what\s+next|"
    r"next\s+step"
    r")\b|(ಮುಂದೆ\s+ಏನು\s+ಮಾಡಬೇಕು|ಈಗ\s+ಏನು\s+ಮಾಡಬಹುದು)",
    re.IGNORECASE,
)
_DOCUMENTS_INTENT_RE = re.compile(
    r"\b("
    r"what\s+documents?|"
    r"which\s+documents?|"
    r"documents?\s+(?:should\s+i|to\s+(?:carry|bring|take)|required|needed)|"
    r"papers?\s+(?:should\s+i|to\s+(?:carry|bring|take))"
    r")\b|(ಯಾವ\s+ದಾಖಲೆ|ದಾಖಲೆಗಳು\s+ಬೇಕು)",
    re.IGNORECASE,
)
_DETAIL_INTENT_RE = re.compile(
    r"\b("
    r"explain\s+(?:the\s+law\s+)?in\s+detail|"
    r"in\s+detail|"
    r"detailed\s+explanation|"
    r"elaborate|"
    r"full\s+explanation"
    r")\b|(ವಿವರವಾಗಿ\s+ತಿಳಿಸಿ|ವಿವರವಾಗಿ\s+ಹೇಳಿ)",
    re.IGNORECASE,
)
_CLARIFY_INTENT_RE = re.compile(
    r"^(?:why\??|can\s+you\s+explain\s+that\??|explain\s+that\??|what\s+does\s+that\s+mean\??|"
    r"ಯಾಕೆ\??|ಅದನ್ನು\s+ವಿವರಿಸಿ\??|yaake\??)$",
    re.IGNORECASE,
)


def detect_response_mode(question: str) -> str:
    """Identify distinct user intents: letter, checklist, next_step, documents, detail, clarify, or standard."""
    text = question.strip()
    if not text:
        return "standard"
    if _LETTER_INTENT_RE.search(text):
        return "letter"
    if _CHECKLIST_INTENT_RE.search(text):
        return "checklist"
    if _DOCUMENTS_INTENT_RE.search(text):
        return "documents"
    if _DETAIL_INTENT_RE.search(text):
        return "detail"
    if _NEXT_STEP_INTENT_RE.search(text):
        return "next_step"
    if _CLARIFY_INTENT_RE.match(text):
        return "clarify"
    return "standard"


class AnswerGenerationError(RuntimeError):
    pass


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            cleaned,
            flags=re.DOTALL,
        ).strip()
    try:
        payload = json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise
        payload = json.loads(match.group(), strict=False)
    if not isinstance(payload, dict):
        raise ValueError("The response must be a JSON object.")
    return payload


def generate_answer(
    question: str,
    original_question: str,
    language: str,
    evidence: list[dict[str, Any]],
    citations: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    model_name: str | None = None,
    client_factory: Callable[[], Any] | None = None,
    conversation_history: Sequence[Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Generate a grounded, structured legal explanation from retrieved evidence."""
    if not evidence:
        return {
            "direct_answer": "I could not find adequate supporting legal material for this question.",
            "simple_explanation": "No legal answer is provided without sufficient supporting material.",
            "relevant_provisions": [],
            "practical_next_steps": [],
            "checklist_items": [],
            "letter_draft": "",
            "appropriate_authority": "",
            "citations": citations,
            "limitations": ["The available legal material did not support an answer."],
        }

    effective_api_key = (
        config.CLOUDFLARE_API_TOKEN if api_key is None else api_key
    )
    effective_model = (
        config.CLOUDFLARE_ANSWER_MODEL if model_name is None else model_name
    )
    if not effective_api_key or (
        client_factory is None
        and config.AI_PROVIDER == "cloudflare"
        and not config.CLOUDFLARE_ACCOUNT_ID
    ):
        raise AnswerGenerationError(
            "Civic Sethu's answer service is not configured. Please try again later."
        )

    response_mode = detect_response_mode(original_question)
    mode_instruction = ""
    if response_mode == "checklist":
        mode_instruction = (
            "SPECIAL TASK — PRACTICAL ACTION CHECKLIST:\n"
            "- The user explicitly asked for a checklist or ordered list of steps.\n"
            "- Populate 'checklist_items' with 4 to 6 distinct, ordered items tailored to the "
            "user's current issue and grounded strictly in the retrieved evidence.\n"
            "- Clearly separate ACTION items (e.g., 'Action: Report acquisition orally or in writing "
            "to the prescribed village officer (Section 128(1)).', 'Action: Obtain a written acknowledgment "
            "of the report.') from PREPARATION / DOCUMENT items (e.g., 'Prepare: Certified copy or "
            "surveyor sketch if reporting partition under Section 128(1) proviso.', 'Confirm locally: Check "
            "with the village officer / Tahsildar whether additional supporting documents apply.').\n"
            "- Avoid generic padding, repeating earlier paragraphs, or inventing fees/forms/addresses.\n"
            "- Keep 'direct_answer' to a brief 1–2 sentence helpful intro referring to the checklist.\n"
            "- Set 'letter_draft' to \"\".\n"
        )
    elif response_mode == "next_step":
        mode_instruction = (
            "SPECIAL TASK — IMMEDIATE NEXT PRACTICAL STEP:\n"
            "- The user is asking what to do NEXT based on the ongoing conversation.\n"
            "- Do NOT repeat the previous full answer or dump a generic multi-paragraph recap.\n"
            "- Give the immediate next practical step grounded in the evidence (who to approach next, "
            "written acknowledgment/enquiry/appeal step, and relevant timeframe if stated in the source), "
            "plus one concise confirmation note if office-specific requirements apply.\n"
            "- Keep 'checklist_items' empty [] and 'letter_draft' \"\".\n"
        )
    elif response_mode == "documents":
        mode_instruction = (
            "SPECIAL TASK — DOCUMENTS & ITEMS TO CARRY:\n"
            "- The user is asking what documents to carry for the current issue.\n"
            "- Clearly distinguish TWO groups:\n"
            "  1. **Documents/items mentioned in the law:** e.g., written report (or oral statement) "
            "to the prescribed officer (Section 128(1)), sketch prepared by a licensed surveyor if "
            "reporting partition (Section 128(1) third proviso / Section 131(c)), or relevant certified "
            "copies of Record of Rights / Register of Mutations (Section 132 / 134), and document "
            "production upon officer requisition (Section 130).\n"
            "  2. **Case- or office-dependent documents (not fixed in this Act text):** clearly explain "
            "that exact local supporting proofs (such as identity, relationship, or tax/receipt proofs) "
            "depend on the specific case and should be confirmed with the village officer or Tahsildar office.\n"
            "- Never invent mandatory document checklists as statutory law.\n"
            "- Set 'checklist_items' to [] and 'letter_draft' to \"\".\n"
        )
    elif response_mode == "detail":
        mode_instruction = (
            "SPECIAL TASK — DETAILED LEGAL EXPLANATION:\n"
            "- The user specifically asked to explain the law IN DETAIL. Do NOT give a 1–2 sentence summary.\n"
            "- Write a thorough, well-structured explanation (multiple paragraphs/clear bullets inside 'direct_answer') covering:\n"
            "  * The exact statutory provisions, subsections, and provisos involved (with section numbers)\n"
            "  * What each rule means in plain citizen-friendly language\n"
            "  * How it applies to the user's ongoing issue, including a concrete practical example grounded "
            "in the scenario (without inventing unsupported facts)\n"
            "  * Clear distinction between what the law establishes, what you can practically do, and what "
            "requires local/currentness confirmation.\n"
            "- Do NOT generate checklist_items or letter_draft.\n"
        )
    elif response_mode == "clarify":
        mode_instruction = (
            "SPECIAL TASK — FOCUSED CLARIFICATION ('Why?' / 'Explain that'):\n"
            "- Look at the recent conversation and directly explain the SPECIFIC point or reason the "
            "user is asking about.\n"
            "- Do NOT restart or repeat the entire previous explanation.\n"
            "- Explain clearly why that rule exists or how that specific step works in plain language, "
            "grounded in the applicable statutory provision.\n"
            "- Do NOT generate checklist_items or letter_draft.\n"
        )
    elif response_mode == "letter":
        if language == "Kannada":
            letter_lang_rule = (
                "  * Write EVERY part of 'letter_draft' in natural, formal Kannada script "
                "(ಇವರಿಂದ, ದಿನಾಂಕ, ಇವರಿಗೆ, ವಿಷಯ, ಮಾನ್ಯರೇ, formal Kannada body, ಇಂತಿ ತಮ್ಮ ವಿಶ್ವಾಸಿ, ಸಹಿ) — "
                "NEVER mix English headers like 'Date:' or 'Subject:' into a Kannada letter.\n"
            )
        elif language == "Kanglish":
            letter_lang_rule = (
                "  * Write 'direct_answer' in conversational Kanglish noting you prepared a clean formal "
                "English application suitable for official submission (and offer to write it in formal "
                "Kannada script if they prefer), and write 'letter_draft' in clean formal English—"
                "NEVER put informal mixed Kanglish in 'letter_draft'.\n"
            )
        else:
            letter_lang_rule = (
                "  * Write EVERY part of both 'direct_answer' and 'letter_draft' in clean formal English "
                "(From, Date, To, Subject, Respected Sir/Madam, body, Yours faithfully, Signature). "
                "Do NOT offer Kannada script when English mode is selected.\n"
            )
        mode_instruction = (
            "SPECIAL TASK — FORMAL USABLE LETTER / APPLICATION DRAFT:\n"
            "- Generate a proper, copy-ready formal application or complaint in 'letter_draft' based on "
            "the ongoing conversation—NOT instructions on how to write one.\n"
            "- Include all formal elements clearly formatted with blank lines:\n"
            "  1. Sender block with placeholders ('[Your Name]', '[Your Address]', '[Phone Number]')\n"
            "  2. Date placeholder ('[Date]')\n"
            "  3. Recipient designation grounded in the evidence (e.g., 'The Prescribed Officer / Village "
            "Revenue Officer' or 'The Tahsildar' with '[Village / Taluk Office Address]' placeholder; NEVER "
            "invent real office addresses or phone numbers)\n"
            "  4. Clear Subject line citing the issue and applicable section if supported\n"
            "  5. Formal salutation\n"
            "  6. Structured body explaining the issue from the conversation (using '[Survey Number]', "
            "'[Village Name]', '[Deceased Landowner Name]' placeholders for missing details)\n"
            "  7. Specific request for action (e.g., mutation entry + written acknowledgment under Section 128(1), "
            "or enquiry under Section 129(3)–(4))\n"
            "  8. Formal closing and signature placeholder\n"
            f"{letter_lang_rule}"
            "- Keep 'direct_answer' to a helpful 1–2 sentence intro.\n"
        )
    else:
        mode_instruction = (
            "RESPONSE STRUCTURE (clear, helpful, informative depth inside 'direct_answer'—not a 1–2 sentence stub):\n"
            "1. Direct answer right up front.\n"
            "2. Clear plain-language explanation of what the law says and what it means for the citizen "
            "(include a brief practical example or key details where helpful and supported).\n"
            "3. Practical next steps supported by the evidence, distinguishing what requires local office verification.\n"
            "4. Cite ONLY the statutory section(s) that directly support the explanation.\n"
            "- If the user is continuing an ongoing conversation, build directly on prior turns instead of "
            "repeating what you already explained.\n"
            "- Put the ENTIRE citizen response inside 'direct_answer' (do NOT generate checklist_items or letter_draft).\n"
        )

    schema_fields = [
        "- direct_answer (string)",
        "- simple_explanation (string: one short 1-sentence takeaway)",
        "- limitations (list of strings, [] unless a genuine substantive gap applies).",
    ]
    if response_mode == "checklist":
        schema_fields.insert(2, "- checklist_items (list of strings: 4-6 distinct ordered items)")
    elif response_mode == "letter":
        schema_fields.insert(2, "- letter_draft (string: complete formal letter draft)")

    system_prompt = (
        "You are Civic Sethu, a warm, conversational, citizen-friendly assistant for "
        "Karnataka civic law. Answer using ONLY facts supported by the supplied legal "
        "evidence. Do not invent legal sections, procedures, deadlines, fees, document "
        "checklists, addresses, authorities, or contact details, and do not claim the law "
        "is updated through 2026.\n"
        "Writing & language rules:\n"
        "- Speak in plain, everyday language like a helpful guide—NOT a textbook or law code.\n"
        "- Do not copy raw statutory text verbatim and do not repeat the same point twice.\n"
        "- Stay strictly focused on what the user asked; do not volunteer unrelated sections "
        "(for example, on an RTC contents question, explain Section 127(1) without adding "
        "Patta Book Section 129A unless asked).\n"
        "- Never output robotic phrases like 'The provided text does not specify...' or "
        "'Current legal status has not yet been verified'. If local document lists or fees "
        "are not in the sources, note in one gentle sentence that exact local documents/fees "
        "can be confirmed at the Tahsildar or village revenue office.\n"
        "- STRICT LANGUAGE QUALITY:\n"
        f"  * ALWAYS respond in {language} (matching the latest user question), even if earlier "
        "turns in Recent conversation used a different language.\n"
        "  * English: clear, natural everyday English only.\n"
        "  * Kannada: everyday, conversational, easy-to-read Kannada script (for example, "
        "'ನಿಮ್ಮ ಹೆಸರನ್ನು RTCಯಲ್ಲಿ ಸೇರಿಸಲು ಗ್ರಾಮ ಅಧಿಕಾರಿಗೆ ತಿಳಿಸಿ', '೩ ತಿಂಗಳ ಒಳಗೆ ಅರ್ಜಿ ಕೊಡಿ'). "
        "Do NOT write stiff textbook Sanskritized prose, and do NOT mix English sentences inside "
        "Kannada (only brief terms like RTC or Section 127 when unavoidable).\n"
        "  * Kanglish: natural, colloquial spoken Karnataka Kannada written cleanly in English "
        "letters—easy for an ordinary citizen to read aloud (for example: 'Bhoomi record (RTC) "
        "alli nimma hesaru update aagbekandre, 3 tingala olage village officer ge report maadi. "
        "Late aadre 2 rupayi penalty irutte.'). NEVER use strange, archaic, or meaningless "
        "words like 'nila', 'swattada', 'gedduva varigalu', 'ase', 'vada', 'prastuta', 'haleya' (for "
        "nearby), or Hindi words ('aap'/'karo'), and NEVER fall back to plain English sentences.\n"
        f"{mode_instruction}"
        "Output ONLY a valid JSON object with keys:\n"
        + "\n".join(schema_fields)
    )
    history_block = ""
    if conversation_history:
        recent_lines = []
        for turn in list(conversation_history)[-4:]:
            role = turn.get("role", "user")
            content = (turn.get("content") or "").strip()
            if content:
                recent_lines.append(f"{role}: {content[:300]}")
        if recent_lines:
            history_block = "Recent conversation:\n" + "\n".join(recent_lines) + "\n\n"

    user_prompt = (
        f"{history_block}"
        f"Original question ({language}): {original_question}\n"
        f"Resolved search query: {question}\n"
        f"Legal evidence: {json.dumps(evidence, ensure_ascii=False)}\n"
    )

    try:
        client = (
            client_factory()
            if client_factory is not None
            else create_llm_client(api_token=effective_api_key)
        )
        complete_kwargs: dict[str, Any] = {
            "model": effective_model,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "max_tokens": 2000,
            "temperature": 0.0,
        }
        if "json_mode" in inspect.signature(client.complete).parameters:
            complete_kwargs["json_mode"] = True
        response_text = client.complete(**complete_kwargs)
    except Exception as exc:
        _LOGGER.warning(
            "Language service request failed: category=%s exception_type=%s "
            "status_code=%s api_status=%s",
            llm_error_category(exc),
            type(exc).__name__,
            getattr(exc, "status_code", None),
            getattr(exc, "code", None),
        )
        raise AnswerGenerationError(citizen_facing_llm_error(exc)) from exc

    try:
        if not isinstance(response_text, str) or not response_text.strip():
            raise ValueError("The model returned an empty response.")
        payload = _extract_json(response_text.strip())
        if not LEGAL_RESPONSE_KEYS.issubset(payload):
            raise ValueError("The response omitted required fields.")
        if not isinstance(payload["direct_answer"], str) or not isinstance(
            payload["simple_explanation"], str
        ):
            raise ValueError("The response contained invalid answer fields.")
        if not isinstance(payload["limitations"], list) or any(
            not isinstance(item, str) for item in payload["limitations"]
        ):
            raise ValueError("The response contained invalid list fields.")
        raw_checklist = payload.get("checklist_items", [])
        if raw_checklist is None:
            raw_checklist = []
        if not isinstance(raw_checklist, list) or any(
            not isinstance(item, str) for item in raw_checklist
        ):
            raise ValueError("The response contained invalid checklist items.")
        checklist_items = (
            [item.strip() for item in raw_checklist if item.strip()]
            if response_mode == "checklist"
            else []
        )

        raw_draft = payload.get("letter_draft", "")
        if raw_draft is None:
            raw_draft = ""
        if not isinstance(raw_draft, str):
            raise ValueError("The response contained an invalid letter draft.")
        letter_draft = raw_draft.strip() if response_mode == "letter" else ""
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise AnswerGenerationError(
            "Civic Sethu could not safely read the generated response. Please try again."
        ) from exc

    return {
        "direct_answer": payload["direct_answer"],
        "simple_explanation": payload["simple_explanation"],
        "relevant_provisions": list(
            dict.fromkeys(
                citation["section"]
                for citation in citations
                if isinstance(citation.get("section"), str)
                and citation["section"].strip()
            )
        ),
        "practical_next_steps": [],
        "checklist_items": checklist_items,
        "letter_draft": letter_draft,
        "appropriate_authority": "",
        "citations": citations,
        "limitations": payload["limitations"],
    }
