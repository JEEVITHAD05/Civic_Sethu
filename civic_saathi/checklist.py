from __future__ import annotations

from typing import Any


def checked_count(state: dict[str, bool]) -> int:
    return sum(1 for checked in state.values() if checked is True)


def checklist_state_key(procedure_id: str) -> str:
    return f"checklist-{procedure_id}"


def checklist_widget_key(procedure_id: str, step_id: str) -> str:
    return f"{procedure_id}::{step_id}"


def get_checklist_state(
    session_state: Any,
    procedure: dict[str, Any],
) -> dict[str, bool]:
    procedure_id = str(procedure["id"])
    key = checklist_state_key(procedure_id)
    existing = session_state.get(key)
    valid_step_ids = {
        str(step["id"])
        for step in procedure.get("steps", [])
        if isinstance(step, dict) and isinstance(step.get("id"), str)
    }
    state = {
        step_id: existing.get(step_id) is True
        for step_id in valid_step_ids
    } if isinstance(existing, dict) else {
        step_id: False for step_id in valid_step_ids
    }
    session_state[key] = state
    return state


def reset_checklist(session_state: Any, procedure: dict[str, Any]) -> dict[str, bool]:
    procedure_id = str(procedure["id"])
    state = {
        str(step["id"]): False
        for step in procedure.get("steps", [])
        if isinstance(step, dict) and isinstance(step.get("id"), str)
    }
    session_state[checklist_state_key(procedure_id)] = state
    for step_id in state:
        session_state[checklist_widget_key(procedure_id, step_id)] = False
    return state
