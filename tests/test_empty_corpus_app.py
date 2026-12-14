from pathlib import Path

from streamlit.testing.v1 import AppTest

import app as civic_app
from civic_saathi import demo_service


def test_app_load_is_idle_and_empty_retrieval_abstains_without_llm(monkeypatch):
    calls = []

    def no_evidence(question, language, *, retriever=None):
        calls.append((question, language, retriever))
        return {
            "status": "insufficient_evidence",
            "answer": {
                "direct_answer": "I could not find adequate supporting legal material.",
                "limitations": ["The available legal material did not support an answer."],
            },
            "retrieved_evidence": [],
            "citations": [],
            "limitations": ["The available legal material did not support an answer."],
        }

    monkeypatch.setattr(demo_service, "answer_demo1_question", no_evidence)
    monkeypatch.setattr(civic_app, "answer_demo1_question", no_evidence)
    monkeypatch.setattr(civic_app, "_load_demo1_retriever", lambda: (object(), 0.004))
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run()

    assert not app.exception
    assert calls == []
    assert any(
        "limited evidence set" in element.value
        for element in app.markdown
    )

    app.chat_input[0].set_value("Question with no evidence").run()

    assert not app.exception
    assert len(calls) == 1
    assert calls[0][:2] == ("Question with no evidence", "English")
    assert len(app.warning) == 0
    assert any(
        "I could not find adequate supporting legal material." in item.value
        for item in app.markdown
    )
