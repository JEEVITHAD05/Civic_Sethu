import json

import pytest

from civic_saathi import config
from civic_saathi.demo_retriever import DemoRetriever
from civic_saathi.demo_service import answer_demo1_question
from civic_saathi.llm_client import LLMStatusError


class _Retriever:
    def __init__(self, ranked):
        self.ranked = ranked
        self.questions = []
        self.options = []

    def retrieve(self, question, top_k, *, min_score):
        self.questions.append(question)
        self.options.append((top_k, min_score))
        return self.ranked


def _result():
    return {
        "chunk_id": "KLR_ACT_S129",
        "text": (
            "The prescribed officer shall enter each mutation in the Register of Mutations. "
            "Acquisition by inheritance is reported and related to the Record of Rights."
        ),
        "source_file": "land-revenue-act.pdf",
        "page_number": 78,
        "metadata": {
            "document_title": "Karnataka Land Revenue Act",
            "source_file": "land-revenue-act.pdf",
            "section": "129",
            "section_number": "129",
            "page_number": 78,
            "source_pdf_pages": [78, 79],
            "verification_status": "source_extracted_not_currentness_verified",
            "source_verification": "source_extracted_not_currentness_verified",
        },
    }


class _FakeLLMClient:
    def __init__(self, responses=None, error=None):
        self.responses = list(responses or [])
        self.error = error
        self.calls = []

    def complete(self, *, model, system_prompt, user_prompt, max_tokens=1200, temperature=0.0):
        self.calls.append((model, system_prompt, user_prompt))
        if self.error is not None:
            raise self.error
        return self.responses.pop(0)


def _answer_response():
    return json.dumps(
        {
            "direct_answer": "Grounded response.",
            "simple_explanation": "Plain-language explanation.",
            "limitations": [],
        }
    )


def _configure_test_provider(monkeypatch):
    monkeypatch.setattr(config, "CLOUDFLARE_ACCOUNT_ID", "test-account")
    monkeypatch.setattr(config, "CLOUDFLARE_API_TOKEN", "test-token")
    monkeypatch.setattr(config, "CLOUDFLARE_NORMALIZER_MODEL", "test-norm-model")
    monkeypatch.setattr(config, "CLOUDFLARE_ANSWER_MODEL", "test-answer-model")
    monkeypatch.setattr(config, "LLM_TIMEOUT_SECONDS", 45.0)


def test_service_generates_answer_with_evidence_citations_and_warning(monkeypatch):
    _configure_test_provider(monkeypatch)
    monkeypatch.setattr(config, "BM25_CANDIDATE_DEPTH", 5)
    monkeypatch.setattr(config, "BM25_MIN_SCORE", 1.0)
    retriever = _Retriever([_result()])
    client = _FakeLLMClient([_answer_response()])

    result = answer_demo1_question(
        "Who registers a mutation?",
        "English",
        retriever=retriever,
        client_factory=lambda: client,
    )

    assert result["status"] == "answered"
    assert result["answer"]["direct_answer"] == "Grounded response."
    assert result["retrieved_evidence"][0]["text"] == _result()["text"]
    assert result["retrieved_evidence"][0]["section"] == "129"
    assert result["retrieved_evidence"][0]["source_pdf_pages"] == [78, 79]
    assert result["citations"][0]["section"] == "129"
    assert result["citations"][0]["source_metadata"]["verification_status"] == (
        "source_extracted_not_currentness_verified"
    )
    assert any(
        "Current legal status has not yet been verified." in item
        for item in result["limitations"]
    )
    assert result["answer"]["limitations"] == result["limitations"]
    assert result["retrieval_query"] == "Who registers a mutation?"
    assert result["timings"]["retriever_load_seconds"] == 0.0
    assert result["timings"]["retrieval_seconds"] >= 0
    assert result["timings"]["llm_seconds"] >= 0
    assert retriever.questions == ["Who registers a mutation?"]
    assert retriever.options == [(5, 1.0)]
    assert len(client.calls) == 1
    assert client.calls[0][0] == "test-answer-model"


def test_service_abstains_without_calling_llm_when_no_evidence(monkeypatch):
    monkeypatch.setattr(config, "CLOUDFLARE_ACCOUNT_ID", "")
    monkeypatch.setattr(config, "CLOUDFLARE_API_TOKEN", "")
    retriever = _Retriever([])

    def unexpected_client():
        raise AssertionError("Language model must not be called without evidence.")

    result = answer_demo1_question(
        "Unrelated English question",
        "English",
        retriever=retriever,
        client_factory=unexpected_client,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["retrieved_evidence"] == []
    assert result["citations"] == []
    assert result["answer"]["direct_answer"]
    assert result["limitations"]
    assert result["timings"]["llm_seconds"] == 0.0
    assert result["retrieval_query"] == "Unrelated English question"
    assert retriever.questions == ["Unrelated English question"]


def test_service_abstains_on_rtc_lookup_without_calling_llm():
    retriever = DemoRetriever.from_demo1()

    def unexpected_client():
        raise AssertionError("Language model must not be called for unsupported RTC lookup evidence.")

    result = answer_demo1_question(
        "How can I check the RTC of my agricultural land?",
        "English",
        retriever=retriever,
        client_factory=unexpected_client,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["retrieved_evidence"] == []
    assert result["citations"] == []
    assert result["timings"]["llm_seconds"] == 0.0
    assert "do not directly support" in result["limitations"][0]


def test_service_accepts_inheritance_evidence_with_mocked_generation(monkeypatch):
    _configure_test_provider(monkeypatch)
    client = _FakeLLMClient([_answer_response()])
    result = answer_demo1_question(
        "How is inheritance reflected in an RTC?",
        "English",
        retriever=DemoRetriever.from_demo1(),
        client_factory=lambda: client,
    )

    assert result["status"] == "answered"
    assert result["retrieved_evidence"][0]["chunk_id"] == "KLR_ACT_S128"
    assert result["citations"]
    assert len(client.calls) == 1


def test_service_normalizes_kannada_before_retrieval(monkeypatch):
    _configure_test_provider(monkeypatch)
    retriever = _Retriever([_result()])
    client = _FakeLLMClient(
        [
            "mutation registration",
            _answer_response(),
        ]
    )

    result = answer_demo1_question(
        "ಮ್ಯೂಟೇಶನ್ ಯಾರು ದಾಖಲಿಸುತ್ತಾರೆ?",
        "Kannada",
        retriever=retriever,
        client_factory=lambda: client,
    )

    assert result["status"] == "answered"
    assert retriever.questions == ["mutation registration"]
    assert len(client.calls) == 2
    assert client.calls[0][0] == "test-norm-model"
    assert client.calls[1][0] == "test-answer-model"
    assert "Original question (Kannada)" in client.calls[1][2]


class _AuthenticationError(Exception):
    status_code = 401


class _QuotaError(Exception):
    status_code = 429


@pytest.mark.parametrize(
    ("error", "expected_message"),
    [
        (_AuthenticationError("private auth details"), "could not authenticate"),
        (_QuotaError("private quota details"), "language service is busy"),
        (TimeoutError("private timeout details"), "did not respond within 45 seconds"),
        (ConnectionError("private connection details"), "could not connect to its language service"),
        (LLMStatusError(504), "did not respond within 45 seconds"),
    ],
)
def test_service_returns_sanitized_llm_errors(
    monkeypatch,
    error,
    expected_message,
):
    _configure_test_provider(monkeypatch)
    retriever = _Retriever([_result()])
    client = _FakeLLMClient(error=error)

    result = answer_demo1_question(
        "Who registers a mutation?",
        "English",
        retriever=retriever,
        client_factory=lambda: client,
    )

    assert result["status"] == "answer_unavailable"
    assert result["answer"] is None
    assert expected_message in result["error"]
    assert str(error) not in result["error"]
    assert result["citations"][0]["section"] == "129"


def test_unexpected_llm_error_is_sanitized_and_logged_by_type(caplog, monkeypatch):
    _configure_test_provider(monkeypatch)
    retriever = _Retriever([_result()])
    client = _FakeLLMClient(error=RuntimeError("private response body and key"))

    result = answer_demo1_question(
        "Who registers a mutation?",
        "English",
        retriever=retriever,
        client_factory=lambda: client,
    )

    assert result["status"] == "answer_unavailable"
    assert "unexpected language-service error" in result["error"]
    assert "private response body" not in result["error"]
    assert "private response body" not in caplog.text
    assert "exception_type=RuntimeError" in caplog.text


def test_rtc_information_retrieves_section_127_and_abstains_without_required_evidence(monkeypatch):
    from civic_saathi.citation_display import citation_excerpt, section_for_excerpt

    _configure_test_provider(monkeypatch)
    query = "What information is recorded in a Record of Rights (RTC)?"
    client = _FakeLLMClient([_answer_response()])
    result = answer_demo1_question(
        query,
        "English",
        retriever=DemoRetriever.from_demo1(),
        client_factory=lambda: client,
    )

    assert result["status"] == "answered"
    s127_citation = next(c for c in result["citations"] if c.get("section") == "127")
    excerpt, reliable = citation_excerpt(s127_citation["passage"], query)
    assert reliable
    assert section_for_excerpt(s127_citation["passage"], excerpt, "127") == "127"
    assert "(a)" in excerpt and "(d)" in excerpt

    # Deterministic abstention when required passage is absent / insufficient
    def unexpected_client():
        raise AssertionError("Language model must not be called when evidence is insufficient.")

    abstain_result = answer_demo1_question(
        query,
        "English",
        retriever=_Retriever([{"chunk_id": "UNRELATED", "text": "Traffic rule penalty.", "metadata": {"document_title": "Other", "source_file": "other.pdf", "page_number": 1, "verification_status": "unverified"}}]),
        client_factory=unexpected_client,
    )
    assert abstain_result["status"] == "insufficient_evidence"
    assert abstain_result["citations"] == []
    assert abstain_result["retrieved_evidence"] == []


def test_service_uses_hybrid_rrf_and_falls_back_to_bm25_on_embed_failure(monkeypatch):
    _configure_test_provider(monkeypatch)
    retriever = DemoRetriever.from_demo1()
    s127_vec = retriever._dense_embeddings[retriever._dense_parent_ids.index("KLR_ACT_S127")].tolist()

    hybrid_res = answer_demo1_question(
        "What information is recorded in a Record of Rights (RTC)?",
        "English",
        retriever=retriever,
        client_factory=lambda: _FakeLLMClient([_answer_response()]),
        embed_query_fn=lambda _q: s127_vec,
    )
    assert hybrid_res["status"] == "answered"
    assert hybrid_res["retrieval_mode"] == "hybrid_rrf"
    assert hybrid_res["citations"][0]["section"] == "127"

    fallback_res = answer_demo1_question(
        "What information is recorded in a Record of Rights (RTC)?",
        "English",
        retriever=retriever,
        client_factory=lambda: _FakeLLMClient([_answer_response()]),
        embed_query_fn=lambda _q: (_ for _ in ()).throw(ConnectionError("offline")),
    )
    assert fallback_res["status"] == "answered"
    assert fallback_res["retrieval_mode"] == "bm25_fallback"


def test_service_abstains_on_uncovered_kannada_law_without_calling_llm(monkeypatch):
    _configure_test_provider(monkeypatch)
    retriever = DemoRetriever.from_demo1()

    def unexpected_client():
        raise AssertionError("Uncovered Karnataka law should abstain without calling LLM.")

    res = answer_demo1_question(
        "ಕರ್ನಾಟಕದಲ್ಲಿ ಡ್ರೈವಿಂಗ್ ಲೈಸೆನ್ಸ್ ನವೀಕರಣ ಹೇಗೆ ಮಾಡುವುದು?",
        "Kannada",
        retriever=retriever,
        client_factory=unexpected_client,
    )
    assert res["status"] == "insufficient_evidence"
    assert res["scope_category"] == "uncovered_karnataka_law"
    assert "ಸದ್ಯದ Civic Sethu ಡೆಮೊದಲ್ಲಿ" in res["answer"]["direct_answer"]


def test_service_abstains_on_out_of_scope_kannada_after_literal_normalization(monkeypatch):
    _configure_test_provider(monkeypatch)
    retriever = DemoRetriever.from_demo1()
    client = _FakeLLMClient(["How to apply for a marriage certificate in Karnataka?"])

    res = answer_demo1_question(
        "ಕರ್ನಾಟಕದಲ್ಲಿ ವಿವಾಹ ನೋಂದಣಿ ಪ್ರಮಾಣಪತ್ರ ಹೇಗೆ ಪಡೆಯುವುದು?",
        "Kannada",
        retriever=retriever,
        client_factory=lambda: client,
    )
    assert res["status"] == "insufficient_evidence"
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    ("question", "language", "expected_scope", "expected_phrase"),
    [
        (
            "How do I renew my driving licence in Karnataka?",
            "English",
            "uncovered_karnataka_law",
            "not currently covered",
        ),
        (
            "driving licence renew madodu hege?",
            "Kanglish",
            "uncovered_karnataka_law",
            "cover aagilla",
        ),
        (
            "What is the weather in Bengaluru today?",
            "English",
            "unrelated_question",
            "Karnataka civic and regulatory",
        ),
        (
            "ಇಂದು ಬೆಂಗಳೂರಿನಲ್ಲಿ ಹವಾಮಾನ ಹೇಗಿದೆ?",
            "Kannada",
            "unrelated_question",
            "ಕರ್ನಾಟಕದ ನಾಗರಿಕ",
        ),
        (
            "Bengaluru weather hege ide?",
            "Kanglish",
            "unrelated_question",
            "Karnataka nagarika",
        ),
    ],
)
def test_service_distinguishes_uncovered_and_unrelated_without_api_calls(
    question,
    language,
    expected_scope,
    expected_phrase,
):
    retriever = DemoRetriever.from_demo1()

    def unexpected_client():
        raise AssertionError("Simple scope/refusal cases must work without API calls.")

    res = answer_demo1_question(
        question,
        language,
        retriever=retriever,
        client_factory=unexpected_client,
    )
    assert res["status"] == "insufficient_evidence"
    assert res["scope_category"] == expected_scope
    assert expected_phrase in res["answer"]["direct_answer"]


def test_supported_followup_resolves_context_and_preserves_scope_on_gap(monkeypatch):
    _configure_test_provider(monkeypatch)
    retriever = DemoRetriever.from_demo1()
    history = [
        {"role": "user", "text": "What should I do if the landowner's name has not been updated after inheritance?"},
        {
            "role": "assistant",
            "data": {
                "retrieval_query": "inheritance agricultural land report mutation Record of Rights",
                "answer": {
                    "direct_answer": "Report inheritance under Section 128 to the village officer within three months."
                },
            },
        },
    ]

    followup_client = _FakeLLMClient(
        [
            "Documents and report required for inheritance mutation under Section 128 and Section 131",
            _answer_response(),
        ]
    )
    res = answer_demo1_question(
        "What documents should I take?",
        "English",
        retriever=retriever,
        client_factory=lambda: followup_client,
        conversation_history=history,
    )
    assert res["status"] == "answered"
    assert "inheritance mutation" in res["retrieval_query"]
    assert len(followup_client.calls) == 2
    assert "Recent conversation:" in followup_client.calls[1][2]

    # If a supported land-revenue follow-up lacks retrieved evidence, classify cleanly as supported_insufficient_evidence.
    empty_res = answer_demo1_question(
        "What should I do next?",
        "English",
        retriever=_Retriever([]),
        client_factory=lambda: _FakeLLMClient(["What is the exact portal fee for inheritance RTC?"]),
        conversation_history=history,
    )
    assert empty_res["status"] == "insufficient_evidence"
    assert empty_res["scope_category"] == "supported_insufficient_evidence"
    assert "connected land-revenue sources" in empty_res["answer"]["direct_answer"]


@pytest.mark.parametrize(
    ("followup", "rewritten_query", "response_json", "expected_field"),
    [
        (
            "What can I do now?",
            "procedure report inheritance acquisition Register of Mutations",
            json.dumps(
                {
                    "direct_answer": "Report the inheritance to the prescribed village officer and collect your written acknowledgment.",
                    "simple_explanation": "Report the inheritance and collect acknowledgment.",
                    "limitations": [],
                }
            ),
            "direct_answer",
        ),
        (
            "Give me a checklist",
            "procedure report inheritance acquisition Register of Mutations",
            json.dumps(
                {
                    "direct_answer": "Follow this step-by-step checklist:",
                    "simple_explanation": "Complete each step to update your RTC.",
                    "checklist_items": [
                        "1. Submit inheritance report to the prescribed village officer (Section 128(1)).",
                        "2. Track mutation entry certification before RTC transfer (Section 129(7)).",
                    ],
                    "letter_draft": "",
                    "limitations": [],
                }
            ),
            "checklist_items",
        ),
        (
            "Draft me a letter",
            "written report acquisition prescribed officer Register of Mutations",
            json.dumps(
                {
                    "direct_answer": "Here is a usable draft you can fill in and submit:",
                    "simple_explanation": "Submit this report to the village officer.",
                    "checklist_items": [],
                    "letter_draft": "To,\nThe Prescribed Officer / Village Revenue Officer\n[Village / Taluk Office]\n\nSubject: Report of acquisition of land rights by inheritance (Section 128(1))\n\nRespected Sir/Madam,\nI request entry of inherited land rights for Survey No. [Survey Number].\n\nYours faithfully,\n[Your Name]",
                    "limitations": [],
                }
            ),
            "letter_draft",
        ),
    ],
)
def test_service_handles_checklist_letter_and_what_can_i_do_now_followups(
    monkeypatch,
    followup,
    rewritten_query,
    response_json,
    expected_field,
):
    _configure_test_provider(monkeypatch)
    retriever = DemoRetriever.from_demo1()
    history = [
        {"role": "user", "text": "What should I do if the landowner's name has not been updated after inheritance?"},
        {
            "role": "assistant",
            "data": {
                "retrieval_query": "inheritance agricultural land report mutation Record of Rights",
                "answer": {"direct_answer": "Report inheritance under Section 128."},
            },
        },
    ]
    client = _FakeLLMClient([rewritten_query, response_json])

    res = answer_demo1_question(
        followup,
        "English",
        retriever=retriever,
        client_factory=lambda: client,
        conversation_history=history,
    )
    assert res["status"] == "answered"
    assert res["citations"]
    assert res["answer"][expected_field]
