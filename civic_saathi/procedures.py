from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCEDURES_PATH = PROJECT_ROOT / "demo" / "procedures.json"
logger = logging.getLogger(__name__)


def _valid_url(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = urlsplit(value.strip())
        return (
            parsed.scheme in {"http", "https"}
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
        )
    except ValueError:
        return False


def _valid_step_list(value: object) -> bool:
    if not isinstance(value, list) or not value:
        return False
    ids: set[str] = set()
    for step in value:
        if not isinstance(step, dict):
            return False
        step_id = step.get("id")
        text = step.get("text")
        if (
            not isinstance(step_id, str)
            or not step_id.strip()
            or step_id in ids
            or not isinstance(text, str)
            or not text.strip()
        ):
            return False
        ids.add(step_id)
    return True


def _valid_verified_procedure(item: dict[str, Any]) -> bool:
    if item.get("status") != "verified":
        return False
    if any(
        not isinstance(item.get(key), str) or not item[key].strip()
        for key in ("name", "applicability", "source_organisation", "last_verified_date")
    ):
        return False
    if not _valid_url(item.get("source_url")) or not _valid_step_list(item.get("steps")):
        return False
    optional_strings = (
        "eligibility",
        "relevant_authority",
        "jurisdiction",
        "fees",
        "timelines",
    )
    if any(
        item.get(key) is not None and not isinstance(item.get(key), str)
        for key in optional_strings
    ):
        return False
    if item.get("official_application_portal") is not None and not _valid_url(
        item["official_application_portal"]
    ):
        return False
    if not isinstance(item.get("required_documents", []), list) or any(
        not isinstance(document, str)
        for document in item.get("required_documents", [])
    ):
        return False
    if not isinstance(item.get("limitations", []), list) or any(
        not isinstance(limitation, str)
        for limitation in item.get("limitations", [])
    ):
        return False
    return True


def load_procedures(path: str | Path = DEFAULT_PROCEDURES_PATH) -> list[dict[str, Any]]:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Procedure store could not be read (%s).", type(exc).__name__)
        return []
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        logger.warning("Procedure store has an invalid top-level structure.")
        return []

    valid_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(payload["items"]):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not item["id"].strip()
            or item.get("status") not in {"verified", "unverified"}
        ):
            logger.warning("Skipping malformed procedure record %s.", index)
            continue
        if item["id"] in seen_ids:
            logger.warning("Skipping duplicate procedure record %s.", index)
            continue
        if item["status"] == "verified" and not _valid_verified_procedure(item):
            logger.warning("Skipping incomplete verified procedure record %s.", index)
            continue
        seen_ids.add(item["id"])
        valid_items.append(item)
    return valid_items


def verified_procedures(
    procedures: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    valid_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in procedures:
        if not isinstance(item, dict):
            continue
        procedure_id = item.get("id")
        if (
            not isinstance(procedure_id, str)
            or not procedure_id.strip()
            or procedure_id in seen_ids
            or not _valid_verified_procedure(item)
        ):
            continue
        seen_ids.add(procedure_id)
        valid_items.append(item)
    return valid_items
