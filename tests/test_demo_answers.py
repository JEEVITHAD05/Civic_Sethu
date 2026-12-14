import pytest

from civic_saathi import config
from civic_saathi.answer_generator import (
    AnswerGenerationError,
    detect_response_mode,
    generate_answer,
)
from civic_saathi.query_normalizer import is_followup_question, normalize_for_retrieval


def test_missing_api_key_has_a_citizen_facing_message():
    with pytest.raises(AnswerGenerationError, match="not configured"):
        generate_answer(
            "test",
            "test",
            "English",
            [{"text": "evidence"}],
            [],
            api_key="",
            model_name="cf-test",
        )


def test_missing_api_key_has_a_citizen_facing_kannada_message():
    with pytest.raises(RuntimeError, match="not configured"):
        normalize_for_retrieval(
            "ಕೃಷಿ ಭೂಮಿ",
            "Kannada",
            api_key="",
            model_name="cf-test",
        )


def test_english_query_needs_no_api_call():
    assert normalize_for_retrieval(
        "Who receives a diversion application?",
        "English",
        api_key="",
        model_name="cf-test",
    ) == "Who receives a diversion application?"


class _FakeClient:
    def __init__(self, response_text: str | None = None, error: Exception | None = None):
        self.response_text = (
            response_text
            or '{"direct_answer":"test","simple_explanation":"test","limitations":[]}'
        )
        self.error = error

    def complete(self, *, model, system_prompt, user_prompt, max_tokens=1200, temperature=0.0):
        if self.error is not None:
            raise self.error
        return self.response_text


def test_answer_output_replaces_model_citations_and_procedural_fields():
    citations = [{"section": "95(2)", "physical_page": 78}]
    answer = generate_answer(
        "diversion application",
        "Who receives the application?",
        "English",
        [{"text": "submit the request to the designated authority"}],
        citations,
        api_key="test-key",
        model_name="cf-test",
        client_factory=lambda: _FakeClient(),
    )
    assert answer["citations"] == citations
    assert answer["practical_next_steps"] == []
    assert answer["appropriate_authority"] == ""


def test_answer_generation_reports_timeout_without_raw_exception_details(monkeypatch):
    monkeypatch.setattr(config, "LLM_TIMEOUT_SECONDS", 45.0)
    client = _FakeClient(error=TimeoutError("private request details"))
    with pytest.raises(
        AnswerGenerationError,
        match="did not respond within 45 seconds",
    ) as error:
        generate_answer(
            "query",
            "question",
            "English",
            [{"text": "source passage"}],
            [],
            api_key="test-key",
            model_name="test-model",
            client_factory=lambda: client,
        )
    assert "private request details" not in str(error.value)


def test_answer_generation_handles_quota_failure_without_raw_details():
    class QuotaError(Exception):
        status_code = 429

    client = _FakeClient(error=QuotaError("private quota response"))
    with pytest.raises(AnswerGenerationError, match="language service is busy") as error:
        generate_answer(
            "query",
            "question",
            "English",
            [{"text": "source passage"}],
            [],
            api_key="test-key",
            model_name="test-model",
            client_factory=lambda: client,
        )
    assert "private quota response" not in str(error.value)


def test_malformed_model_output_is_rejected_safely():
    client = _FakeClient(response_text="not json")
    with pytest.raises(AnswerGenerationError, match="could not safely read"):
        generate_answer(
            "query",
            "question",
            "English",
            [{"text": "source passage"}],
            [],
            api_key="test-key",
            model_name="test-model",
            client_factory=lambda: client,
        )


def test_default_client_factory_path_wires_cloudflare_client(monkeypatch):
    monkeypatch.setattr(config, "AI_PROVIDER", "cloudflare")
    monkeypatch.setattr(config, "CLOUDFLARE_ACCOUNT_ID", "acct-test")
    monkeypatch.setattr(config, "CLOUDFLARE_API_TOKEN", "tok-test")

    seen = []

    def fake_complete(self, *, model, system_prompt, user_prompt, max_tokens=1200, temperature=0.0):
        seen.append((model, user_prompt))
        if "Translate" in system_prompt:
            return "Record of Rights details"
        return '{"direct_answer":"ok","simple_explanation":"ok","limitations":[]}'

    monkeypatch.setattr("civic_saathi.llm_client.CloudflareWorkersAIClient.complete", fake_complete)

    normalized = normalize_for_retrieval("RTC vivara", "Kannada")
    answer = generate_answer(
        normalized,
        "RTC vivara",
        "Kannada",
        [{"text": "Section 127 Record of Rights"}],
        [{"section": "127"}],
    )

    assert normalized == "Record of Rights details"
    assert answer["direct_answer"] == "ok"
    assert len(seen) == 2


def test_followup_detection_and_context_normalization_and_answer_history():
    assert is_followup_question("What should I do next?")
    assert is_followup_question("Where should I apply?")
    assert is_followup_question("What documents should I take?")
    assert is_followup_question("What if my application is rejected?")
    assert not is_followup_question("What information is recorded in an RTC?")
    assert not is_followup_question("How do I renew my driving licence?")

    captured_prompts = []

    class _CaptureClient:
        def complete(self, *, model, system_prompt, user_prompt, max_tokens=1200, temperature=0.0):
            captured_prompts.append((system_prompt, user_prompt))
            if "follow-up" in system_prompt.casefold():
                return "Appeal process if mutation entry is rejected under Section 136"
            return '{"direct_answer":"You can appeal within 60 days under Section 136.","simple_explanation":"File an appeal within 60 days.","limitations":[]}'

    rewritten = normalize_for_retrieval(
        "What if my application is rejected?",
        "English",
        api_key="test-key",
        model_name="cf-test",
        client_factory=lambda: _CaptureClient(),
        conversation_context="user: How is inheritance updated?\nassistant: Report to the village officer.",
    )
    assert rewritten == "Appeal process if mutation entry is rejected under Section 136"
    assert "Recent conversation:" in captured_prompts[0][1]

    generated = generate_answer(
        rewritten,
        "What if my application is rejected?",
        "English",
        [{"text": "136. Appeal and Revision.—(2) Appeal within sixty days."}],
        [{"section": "136"}],
        api_key="test-key",
        model_name="cf-test",
        client_factory=lambda: _CaptureClient(),
        conversation_history=[{"role": "user", "content": "How is inheritance updated?"}],
    )
    assert "Section 136" in generated["direct_answer"]
    assert "Recent conversation:" in captured_prompts[1][1]


def test_checklist_and_letter_draft_modes_generate_structured_fields():
    assert detect_response_mode("Give me a checklist") == "checklist"
    assert detect_response_mode("List the steps I need to follow.") == "checklist"
    assert detect_response_mode("What can I do now?") == "next_step"
    assert detect_response_mode("What should I do next?") == "next_step"
    assert detect_response_mode("What documents should I carry?") == "documents"
    assert detect_response_mode("Explain the law in detail.") == "detail"
    assert detect_response_mode("Why?") == "clarify"
    assert detect_response_mode("Can you explain that?") == "clarify"
    assert detect_response_mode("Draft me a letter") == "letter"
    assert detect_response_mode("Write an application for RTC mutation") == "letter"
    assert detect_response_mode("Prepare a complaint letter") == "letter"
    assert detect_response_mode("What information is recorded in an RTC?") == "standard"

    seen_prompts = []

    class _ChecklistLetterClient:
        def complete(self, *, model, system_prompt, user_prompt, max_tokens=1200, temperature=0.0, json_mode=False):
            seen_prompts.append((system_prompt, user_prompt))
            if "ACTION CHECKLIST" in system_prompt:
                return (
                    '{"direct_answer":"Follow these steps to report inheritance:",'
                    '"simple_explanation":"Report inheritance within three months.",'
                    '"checklist_items":["Action: Prepare an oral or written report of the inheritance (Section 128(1)).",'
                    '"Action: Submit it to the prescribed village officer and collect a written acknowledgment."],'
                    '"letter_draft":"",'
                    '"limitations":[]}'
                )
            if "FORMAL USABLE LETTER" in system_prompt:
                return (
                    '{"direct_answer":"Here is a formal draft you can fill in and submit:",'
                    '"simple_explanation":"Submit this report to your village revenue officer.",'
                    '"checklist_items":[],'
                    '"letter_draft":"From,\\n[Your Name]\\n[Your Address]\\n\\nDate: [Date]\\n\\nTo,\\nThe Prescribed Officer / Village Revenue Officer\\n[Village / Taluk Office]\\n\\nSubject: Request for mutation entry after inheritance under Section 128(1)\\n\\nRespected Sir/Madam,\\nI am reporting the acquisition of land rights by inheritance for Survey No. [Survey Number].\\n\\nYours faithfully,\\n[Signature]\\n[Your Name]",'
                    '"limitations":[]}'
                )
            return (
                '{"direct_answer":"Detailed or focused response.",'
                '"simple_explanation":"Clear takeaway.",'
                '"checklist_items":[],'
                '"letter_draft":"",'
                '"limitations":[]}'
            )

    checklist_ans = generate_answer(
        "procedure inheritance report mutation",
        "Give me a checklist",
        "English",
        [{"text": "128. Acquisitions of rights to be reported..."}],
        [{"section": "128"}],
        api_key="test-key",
        model_name="cf-test",
        client_factory=lambda: _ChecklistLetterClient(),
    )
    assert len(checklist_ans["checklist_items"]) == 2
    assert checklist_ans["practical_next_steps"] == []
    assert checklist_ans["letter_draft"] == ""

    letter_ans = generate_answer(
        "written report inheritance prescribed officer",
        "Draft me a letter",
        "English",
        [{"text": "128. Acquisitions of rights to be reported..."}],
        [{"section": "128"}],
        api_key="test-key",
        model_name="cf-test",
        client_factory=lambda: _ChecklistLetterClient(),
    )
    assert "Subject:" in letter_ans["letter_draft"]
    assert "[Your Name]" in letter_ans["letter_draft"]
    assert letter_ans["checklist_items"] == []

    # Distinct prompts for follow-up modes (next_step, documents, detail, clarify):
    for q, marker in [
        ("What should I do next?", "IMMEDIATE NEXT PRACTICAL STEP"),
        ("What documents should I carry?", "DOCUMENTS & ITEMS TO CARRY"),
        ("Explain the law in detail.", "DETAILED LEGAL EXPLANATION"),
        ("Why?", "FOCUSED CLARIFICATION"),
    ]:
        res = generate_answer(
            "inheritance report Section 128",
            q,
            "English",
            [{"text": "128. Acquisitions of rights to be reported..."}],
            [{"section": "128"}],
            api_key="test-key",
            model_name="cf-test",
            client_factory=lambda: _ChecklistLetterClient(),
        )
        assert marker in seen_prompts[-1][0]
        assert res["checklist_items"] == []
        assert res["letter_draft"] == ""
