from civic_saathi.checklist import (
    checked_count,
    checklist_widget_key,
    get_checklist_state,
    reset_checklist,
)
from streamlit.testing.v1 import AppTest

from app import render_checklist


class SessionState(dict):
    pass


def test_checklist_completion_and_reset():
    procedure = {
        "id": "test-procedure",
        "steps": [
            {"id": "one", "text": "First"},
            {"id": "two", "text": "Second"},
            {"id": "three", "text": "Third"},
        ],
    }
    session = SessionState()
    state = get_checklist_state(session, procedure)
    assert checked_count(state) == 0
    state["one"] = True
    state["three"] = True
    session["checklist-test-procedure"] = state
    assert checked_count(state) == 2
    reset = reset_checklist(session, procedure)
    assert checked_count(reset) == 0


def test_reset_synchronizes_session_values_for_visible_widgets():
    procedure = {
        "id": "reset-ui",
        "steps": [{"id": "one", "text": "First"}, {"id": "two", "text": "Second"}],
    }
    session = SessionState()
    session["checklist-reset-ui"] = {"one": True, "two": True}
    session[checklist_widget_key("reset-ui", "one")] = True
    session[checklist_widget_key("reset-ui", "two")] = True

    reset = reset_checklist(session, procedure)

    assert checked_count(reset) == 0
    assert session["checklist-reset-ui"] == {"one": False, "two": False}
    assert session[checklist_widget_key("reset-ui", "one")] is False
    assert session[checklist_widget_key("reset-ui", "two")] is False


def test_checklist_widgets_check_uncheck_progress_and_reset():
    def render_test():
        from app import render_checklist

        render_checklist({
            "id": "ui-procedure",
            "steps": [{"id": "one", "text": "First"}, {"id": "two", "text": "Second"}],
        })

    app = AppTest.from_function(render_test).run()
    assert not app.exception

    app.checkbox[0].check().run()
    assert app.session_state["checklist-ui-procedure"] == {"one": True, "two": False}
    assert any("1 of 2 steps completed" in element.value for element in app.markdown)

    app.checkbox[0].uncheck().run()
    assert app.session_state["checklist-ui-procedure"] == {"one": False, "two": False}
    assert any("0 of 2 steps completed" in element.value for element in app.markdown)

    app.checkbox[1].check().run()
    app.button[0].click().run()
    assert app.session_state["checklist-ui-procedure"] == {"one": False, "two": False}
    assert app.checkbox[0].value is False
    assert app.checkbox[1].value is False


def test_checklist_state_is_independent_per_procedure():
    first = {
        "id": "first",
        "steps": [{"id": "step", "text": "Step"}],
    }
    second = {
        "id": "second",
        "steps": [{"id": "step", "text": "Step"}],
    }
    session = SessionState()
    first_state = get_checklist_state(session, first)
    second_state = get_checklist_state(session, second)
    first_state["step"] = True
    session["checklist-first"] = first_state
    assert checked_count(second_state) == 0
