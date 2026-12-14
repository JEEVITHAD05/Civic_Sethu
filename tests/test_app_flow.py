from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import app as civic_app
from civic_saathi import demo_service


@pytest.fixture(autouse=True)
def clear_retriever_cache():
    civic_app._load_demo1_retriever.clear()
    yield
    civic_app._load_demo1_retriever.clear()


def _citation():
    passage = (
        "This complete section contains additional legal text not needed in the card. "
        "The authority shall record a mutation in the register. "
        "The remaining section text stays available for inspection."
    )
    return {
        "title": "Karnataka Land Revenue Act",
        "section": "129",
        "physical_page": 78,
        "source_file": "land-revenue-act.pdf",
        "verification": "source_extracted_not_currentness_verified",
        "passage": passage,
        "source_metadata": {
            "document_title": "Karnataka Land Revenue Act",
            "source_file": "land-revenue-act.pdf",
            "section_number": "129",
            "section": "129",
            "page_number": 78,
            "source_pdf_pages": [78, 79],
            "verification_status": "source_extracted_not_currentness_verified",
            "source_verification": "source_extracted_not_currentness_verified",
        },
    }


def _service_result(status="answered"):
    citation = _citation()
    related_second = {
        **citation,
        "section": "128",
        "passage": "128. Acquisitions of rights to be reported.—\nThe prescribed officer shall register each mutation.",
    }
    unrelated = {
        **citation,
        "title": "Unrelated transport source",
        "passage": "A driving licence renewal requires an application and fee.",
    }
    answer = {
        "direct_answer": "Grounded mock response citing Section 129.",
        "simple_explanation": "Mock plain-language explanation.",
        "relevant_provisions": ["129"],
        "practical_next_steps": [],
        "appropriate_authority": "",
        "citations": [citation],
        "limitations": [
            "Source verification status: source_extracted_not_currentness_verified. "
            "Its current legal status has not been confirmed."
        ],
    }
    if status == "insufficient_evidence":
        answer = {
            "direct_answer": "I don't have enough specific detail in the connected land-revenue sources to confirm that reliably.",
            "simple_explanation": "The connected sources do not cover that specific detail.",
            "relevant_provisions": [],
            "practical_next_steps": [],
            "appropriate_authority": "",
            "citations": [],
            "limitations": ["The retrieved passages do not directly support this question."],
        }
    return {
        "status": status,
        "answer": answer if status in {"answered", "insufficient_evidence"} else None,
        "retrieved_evidence": [
            {"chunk_id": "KLR_ACT_S129", "text": citation["passage"]}
        ],
        "citations": [citation, related_second, unrelated]
        if status != "insufficient_evidence"
        else [],
        "limitations": answer["limitations"] if answer else [],
        "retrieval_query": "Who registers a mutation?",
        "scope_category": "supported" if status == "answered" else "supported_insufficient_evidence",
        "timings": {
            "retriever_load_seconds": 0.0,
            "index_initial_load_seconds": 0.004,
            "retrieval_seconds": 0.0001,
            "llm_seconds": 0.25,
        },
        "error": "Civic Sethu is temporarily busy. Please try again later."
        if status == "answer_unavailable"
        else None,
    }


def _app_path():
    return Path(__file__).resolve().parents[1] / "app.py"


def test_app_does_not_call_service_on_load_and_renders_primary_collapsed_citation(monkeypatch):
    calls = []

    def fake_answer(question, language, *, retriever=None, conversation_history=None):
        calls.append((question, language, retriever, conversation_history))
        return _service_result()

    sentinel_retriever = object()
    load_calls = []

    def fake_from_demo1(cls):
        load_calls.append(True)
        return sentinel_retriever

    monkeypatch.setattr(
        civic_app.DemoRetriever,
        "from_demo1",
        classmethod(fake_from_demo1),
    )
    monkeypatch.setattr(demo_service, "answer_demo1_question", fake_answer)
    monkeypatch.setattr(civic_app, "answer_demo1_question", fake_answer)

    app = AppTest.from_file(str(_app_path())).run()
    assert not app.exception
    assert calls == []
    assert load_calls == []

    app.selectbox[0].select("English").run()
    assert calls == []
    app.chat_input[0].set_value("Who registers a mutation?").run()

    assert not app.exception
    assert calls == [("Who registers a mutation?", "English", sentinel_retriever, None)]
    assert load_calls == [True]
    assert any("Grounded mock response citing Section 129." in item.value for item in app.markdown)
    # No repeated full citation dumps or verification warning banners by default.
    assert len(app.warning) == 0
    assert all("How your question was processed" != item.label for item in app.expander)
    assert all("Unrelated transport source" not in item.label for item in app.expander)

    # Exactly one primary collapsed citation expander is rendered by default.
    citation_expanders = [
        item for item in app.expander if "Section 129" in item.label
    ]
    assert len(citation_expanders) == 1
    assert "Karnataka Land Revenue Act" in citation_expanders[0].label
    assert not citation_expanders[0].proto.expanded
    assert all("complete section contains additional legal text" not in item.value for item in app.text)

    # Expanding the citation reveals pages, excerpt, and complete statutory provision.
    app.session_state[citation_expanders[0].key] = True
    app = app.run()
    assert not app.exception
    assert any("complete section contains additional legal text" in item.value for item in app.text)
    assert any("PDF pages 78, 79" in item.value for item in app.caption)


def test_language_selector_switches_three_sample_questions_and_passes_language(monkeypatch):
    calls = []

    def fake_answer(question, language, *, retriever=None, conversation_history=None):
        calls.append((question, language, retriever))
        return _service_result()

    monkeypatch.setattr(civic_app, "_load_demo1_retriever", lambda: (object(), 0.004))
    monkeypatch.setattr(demo_service, "answer_demo1_question", fake_answer)
    monkeypatch.setattr(civic_app, "answer_demo1_question", fake_answer)

    app = AppTest.from_file(str(_app_path())).run()
    # Auto-detect is first/default in dropdown, while sample questions default to English until Kannada/Kanglish is picked.
    assert app.selectbox[0].value == "Auto-detect"
    assert list(app.selectbox[0].options) == ["Auto-detect", "English", "ಕನ್ನಡ (Kannada)", "Kanglish"]
    sample_labels_en = [btn.label for btn in app.button if btn.label != "Clear chat"]
    assert sample_labels_en == [
        "What information is recorded in an RTC?",
        "What should I do if the landowner's name has not been updated after inheritance?",
        "How can I correct incorrect details in my RTC?",
    ]
    assert len(sample_labels_en) == 3

    app.selectbox[0].select("ಕನ್ನಡ (Kannada)").run()
    sample_labels_kn = [btn.label for btn in app.button if btn.label != "Clear chat"]
    assert sample_labels_kn == [
        "RTCಯಲ್ಲಿ ಯಾವ ಮಾಹಿತಿಗಳು ದಾಖಲಾಗಿರುತ್ತವೆ?",
        "ಭೂಮಾಲೀಕರ ಮರಣದ ನಂತರ ವಾರಸುದಾರರ ಹೆಸರು RTCಯಲ್ಲಿ ನವೀಕರಿಸದಿದ್ದರೆ ಏನು ಮಾಡಬೇಕು?",
        "RTCಯಲ್ಲಿ ತಪ್ಪಾದ ವಿವರಗಳಿದ್ದರೆ ಅವುಗಳನ್ನು ಹೇಗೆ ಸರಿಪಡಿಸಬಹುದು?",
    ]
    assert len(sample_labels_kn) == 3

    app.selectbox[0].select("Kanglish").run()
    sample_labels_kg = [btn.label for btn in app.button if btn.label != "Clear chat"]
    assert sample_labels_kg == [
        "RTC alli yaava information record agirutte?",
        "Land owner death aadmele heirs hesaru RTC alli update aagillandre en madbeku?",
        "RTC alli wrong details iddre adanna hege correct madodu?",
    ]
    assert len(sample_labels_kg) == 3

    app.selectbox[0].select("ಕನ್ನಡ (Kannada)").run()
    app.chat_input[0].set_value("ಮ್ಯೂಟೇಶನ್ ಯಾರು ದಾಖಲಿಸುತ್ತಾರೆ?").run()

    assert not app.exception
    assert len(calls) == 1
    assert calls[0][:2] == ("ಮ್ಯೂಟೇಶನ್ ಯಾರು ದಾಖಲಿಸುತ್ತಾರೆ?", "Kannada")


def test_multiturn_followup_passes_history_and_hides_developer_diagnostics(monkeypatch):
    seen_histories = []

    def fake_answer(question, language, *, retriever=None, conversation_history=None):
        seen_histories.append((question, conversation_history))
        return _service_result()

    monkeypatch.setattr(civic_app, "_load_demo1_retriever", lambda: (object(), 0.004))
    monkeypatch.setattr(demo_service, "answer_demo1_question", fake_answer)
    monkeypatch.setattr(civic_app, "answer_demo1_question", fake_answer)

    app = AppTest.from_file(str(_app_path())).run()
    app.chat_input[0].set_value("How is inheritance updated in the RTC?").run()
    app.chat_input[0].set_value("What should I do next?").run()

    assert not app.exception
    assert len(seen_histories) == 2
    assert seen_histories[0][1] is None
    assert len(seen_histories[1][1]) == 2
    assert seen_histories[1][1][0]["role"] == "user"
    assert seen_histories[1][1][1]["role"] == "assistant"

    # Developer diagnostics toggle and internal trace are not shown in the citizen sidebar/UI.
    assert len(app.toggle) == 0
    assert all(item.label != "How your question was processed" for item in app.expander)


def test_app_renders_empty_evidence_naturally_without_answer(monkeypatch):
    calls = []

    def fake_answer(question, language, *, retriever=None, conversation_history=None):
        calls.append((question, language, retriever))
        return _service_result("insufficient_evidence")

    monkeypatch.setattr(civic_app, "_load_demo1_retriever", lambda: (object(), 0.004))
    monkeypatch.setattr(demo_service, "answer_demo1_question", fake_answer)
    monkeypatch.setattr(civic_app, "answer_demo1_question", fake_answer)

    app = AppTest.from_file(str(_app_path())).run()
    app.chat_input[0].set_value("An unsupported question").run()

    assert not app.exception
    assert len(calls) == 1
    assert calls[0][:2] == ("An unsupported question", "English")
    assert len(app.warning) == 0
    assert any("connected land-revenue sources" in item.value for item in app.markdown)
    assert all("Grounded mock response" not in item.value for item in app.markdown)


def test_app_displays_sanitized_answer_service_error(monkeypatch):
    def fake_answer(question, language, *, retriever=None):
        assert question == "Who registers a mutation?"
        assert language == "English"
        return _service_result("answer_unavailable")

    monkeypatch.setattr(civic_app, "_load_demo1_retriever", lambda: (object(), 0.004))
    monkeypatch.setattr(demo_service, "answer_demo1_question", fake_answer)
    monkeypatch.setattr(civic_app, "answer_demo1_question", fake_answer)

    app = AppTest.from_file(str(_app_path())).run()
    app.chat_input[0].set_value("Who registers a mutation?").run()

    assert not app.exception
    assert any("temporarily busy" in item.value for item in app.error)
    assert len(app.error) == 1
    assert len(app.warning) == 0
    assert all("Karnataka Land Revenue Act" not in item.value for item in app.markdown)


def test_unavailable_domains_are_labeled_and_cannot_submit_questions(monkeypatch):
    service_calls = []

    def fake_answer(question, language, *, retriever=None):
        service_calls.append((question, language))
        return _service_result()

    monkeypatch.setattr(civic_app, "_load_demo1_retriever", lambda: (object(), 0.004))
    monkeypatch.setattr(civic_app, "answer_demo1_question", fake_answer)

    app = AppTest.from_file(str(_app_path())).run()
    assert not app.exception
    assert len(app.chat_input) == 1
    assert any("Available" in str(option) for option in app.selectbox[1].options)
    assert any("Coming soon" in str(option) for option in app.selectbox[1].options)

    app.selectbox[1].select("municipal").run()
    assert not app.exception
    assert app.chat_input[0].disabled
    assert any("Evidence sources for this topic are not yet connected" in item.value for item in app.markdown)
    assert service_calls == []

    result = civic_app.answer_question("municipal question", "municipal", "English")
    assert result["status"] == "unsupported_scope"
    assert service_calls == []


def test_cached_retriever_is_loaded_once(monkeypatch):
    civic_app._load_demo1_retriever.clear()
    loaded = []
    retriever = object()

    def fake_from_demo1(cls):
        loaded.append(True)
        return retriever

    monkeypatch.setattr(
        civic_app.DemoRetriever,
        "from_demo1",
        classmethod(fake_from_demo1),
    )
    try:
        first, _ = civic_app._load_demo1_retriever()
        second, _ = civic_app._load_demo1_retriever()
        assert first is retriever
        assert second is retriever
        assert loaded == [True]
    finally:
        civic_app._load_demo1_retriever.clear()


def test_unverified_procedure_is_not_rendered():
    def render_test():
        from app import render_procedures

        render_procedures([{
            "id": "unverified",
            "status": "unverified",
            "name": "UNVERIFIED TEST PROCEDURE",
            "steps": [{"id": "step", "text": "Do not display this."}],
        }])

    test_app = AppTest.from_function(render_test).run()

    assert not test_app.exception
    assert any("not available yet" in item.value for item in test_app.info)
    assert all("UNVERIFIED TEST PROCEDURE" not in item.value for item in test_app.markdown)


def test_unverified_contact_is_not_rendered():
    def render_test():
        from app import render_contacts

        render_contacts([{
            "id": "unverified",
            "verification_status": "unverified",
            "office": "UNVERIFIED TEST OFFICE",
            "contact": "000",
            "jurisdiction": "Test district",
        }])

    test_app = AppTest.from_function(render_test).run()

    assert not test_app.exception
    assert all("UNVERIFIED TEST OFFICE" not in item.value for item in test_app.markdown)


def test_app_passes_kanglish_and_caps_citations_when_multiple_sections_cited(monkeypatch):
    def fake_answer(question, language, *, retriever=None, conversation_history=None):
        assert language == "Kanglish"
        res = _service_result()
        res["answer"]["direct_answer"] = (
            "Section 128 prakaara inheritance report maadi; Section 129 prakaara "
            "mutation register aaguttade."
        )
        return res

    monkeypatch.setattr(civic_app, "_load_demo1_retriever", lambda: (object(), 0.004))
    monkeypatch.setattr(demo_service, "answer_demo1_question", fake_answer)
    monkeypatch.setattr(civic_app, "answer_demo1_question", fake_answer)

    app = AppTest.from_file(str(_app_path())).run()
    app.selectbox[0].select("Kanglish").run()
    app.chat_input[0].set_value("RTC alli wrong details iddre hege correct madodu?").run()

    assert not app.exception
    assert any("Section 128 prakaara" in item.value for item in app.markdown)
    citation_labels = [item.label for item in app.expander]
    assert len(citation_labels) == 2
    assert any("Section 128" in label for label in citation_labels)
    assert any("Section 129" in label for label in citation_labels)
    assert all("Unrelated transport source" not in label for label in citation_labels)


def test_app_renders_interactive_checklist_letter_draft_and_bottom_order(monkeypatch):
    def fake_answer(question, language, *, retriever=None, conversation_history=None):
        res = _service_result()
        if "checklist" in question.casefold():
            res["answer"]["direct_answer"] = "Follow these action steps in order:"
            res["answer"]["checklist_items"] = [
                "1. Report the inheritance to the prescribed village officer (Section 128(1)).",
                "2. Collect a written acknowledgment at once from the officer.",
            ]
        elif "draft" in question.casefold():
            res["answer"]["direct_answer"] = "Here is a usable draft you can fill in and submit:"
            res["answer"]["letter_draft"] = (
                "To,\nThe Prescribed Officer / Village Revenue Officer\n\n"
                "Subject: Inheritance mutation report under Section 128(1)\n\n"
                "Respected Sir/Madam,\nPlease update Survey No. [Survey Number].\n\n"
                "Yours faithfully,\n[Your Name]"
            )
        else:
            res["answer"]["direct_answer"] = "First turn RTC response."
        return res

    monkeypatch.setattr(civic_app, "_load_demo1_retriever", lambda: (object(), 0.004))
    monkeypatch.setattr(demo_service, "answer_demo1_question", fake_answer)
    monkeypatch.setattr(civic_app, "answer_demo1_question", fake_answer)

    app = AppTest.from_file(str(_app_path())).run()
    app.chat_input[0].set_value("What information is recorded in an RTC?").run()
    app.chat_input[0].set_value("Give me a checklist").run()
    app.chat_input[0].set_value("Draft me a letter").run()

    assert not app.exception
    # Interactive checkboxes for checklist turn:
    checkbox_labels = [cb.label for cb in app.checkbox]
    assert len(checkbox_labels) == 2
    assert "Report the inheritance" in checkbox_labels[0]
    app.checkbox[0].check().run()
    assert any("1 of 2 steps completed" in cap.value for cap in app.caption)

    # Formal document preview rendered in markdown (not as an exposed raw code block by default),
    # while Download and expandable Copy clean text keep clean copy capability.
    assert any(
        "letter-doc" in item.value and "Subject: Inheritance mutation report" in item.value
        for item in app.markdown
    )
    assert len(app.code) == 0
    copy_exp = next(item for item in app.expander if item.label == "Copy clean text")
    app.session_state[copy_exp.key] = True
    app = app.run()
    assert any("Subject: Inheritance mutation report" in code.value for code in app.code)

    # Chronological top-to-bottom message ordering (Turn 1 precedes Turn 2 precedes Turn 3):
    md_values = [item.value for item in app.markdown]
    pos_turn1 = next(i for i, v in enumerate(md_values) if "First turn RTC response." in v)
    pos_turn2 = next(i for i, v in enumerate(md_values) if "Follow these action steps in order:" in v)
    pos_turn3 = next(i for i, v in enumerate(md_values) if "Here is a usable draft" in v)
    # Expanding a long citation (>650 chars) reveals the scrollable full statutory provision.
    def fake_long_answer(question, language, *, retriever=None, conversation_history=None):
        res = _service_result()
        long_text = (
            "129. Registration of mutations and register of disputed cases.—"
            + ("The prescribed officer shall record and verify every mutation entry. " * 20)
        )
        res["citations"][0]["passage"] = long_text
        res["retrieved_evidence"][0]["text"] = long_text
        return res

    monkeypatch.setattr(demo_service, "answer_demo1_question", fake_long_answer)
    monkeypatch.setattr(civic_app, "answer_demo1_question", fake_long_answer)
    long_app = AppTest.from_file(str(_app_path())).run()
    long_app.chat_input[0].set_value("Who registers a mutation?").run()
    long_exp = next(item for item in long_app.expander if "Section 129" in item.label)
    long_app.session_state[long_exp.key] = True
    long_app = long_app.run()
    assert not long_app.exception
    assert any("scroll to read" in item.value for item in long_app.markdown)
    assert any("The prescribed officer shall record" in item.value for item in long_app.text)

    assert pos_turn1 < pos_turn2 < pos_turn3


def test_auto_detect_recognizes_kanglish_and_kannada():
    assert civic_app.detect_language("What is in an RTC?", "Auto-detect")[0].startswith("English")
    assert civic_app.detect_language("RTC alli yaava information record agirutte?", "Auto-detect") == (
        "Kanglish",
        "auto-detected",
    )
    assert civic_app.detect_language("RTCಯಲ್ಲಿ ಯಾವ ಮಾಹಿತಿಗಳು ದಾಖಲಾಗಿರುತ್ತವೆ?", "Auto-detect") == (
        "Kannada",
        "script detected",
    )


def test_every_message_follows_actual_input_language_even_when_dropdown_differs(monkeypatch):
    assert civic_app.detect_language("What documents should I carry?", "Kanglish") == (
        "English",
        "input language detected",
    )
    assert civic_app.detect_language("What should I do next?", "ಕನ್ನಡ (Kannada)") == (
        "English",
        "input language detected",
    )
    assert civic_app.detect_language("RTC alli tappu vivara iddre en madbeku?", "English") == (
        "Kanglish",
        "detected in input",
    )
    assert civic_app.detect_language("ಮ್ಯೂಟೇಶನ್ ಯಾರು ದಾಖಲಿಸುತ್ತಾರೆ?", "Kanglish") == (
        "Kannada",
        "script detected",
    )

    seen_languages = []

    def fake_answer(question, language, *, retriever=None, conversation_history=None):
        seen_languages.append((question, language))
        return _service_result()

    monkeypatch.setattr(civic_app, "_load_demo1_retriever", lambda: (object(), 0.004))
    monkeypatch.setattr(demo_service, "answer_demo1_question", fake_answer)
    monkeypatch.setattr(civic_app, "answer_demo1_question", fake_answer)

    app = AppTest.from_file(str(_app_path())).run()
    app.selectbox[0].select("Kanglish").run()
    app.chat_input[0].set_value("What documents should I carry?").run()
    app.chat_input[0].set_value("Munde en madbeku?").run()
    app.chat_input[0].set_value("ದಾಖಲೆಗಳು ಯಾವುವು ಬೇಕು?").run()

    assert not app.exception
    assert seen_languages == [
        ("What documents should I carry?", "English"),
        ("Munde en madbeku?", "Kanglish"),
        ("ದಾಖಲೆಗಳು ಯಾವುವು ಬೇಕು?", "Kannada"),
    ]
