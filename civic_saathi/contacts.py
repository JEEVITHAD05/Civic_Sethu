from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONTACTS_PATH = PROJECT_ROOT / "demo" / "contacts.json"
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


def _valid_verified_contact(item: dict[str, Any]) -> bool:
    for key in ("office", "contact", "jurisdiction", "source_organisation", "last_verified_date"):
        if not isinstance(item.get(key), str) or not item[key].strip():
            return False
    return _valid_url(item.get("source_url"))


def load_contacts(path: str | Path = DEFAULT_CONTACTS_PATH) -> list[dict[str, Any]]:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Contact store could not be read (%s).", type(exc).__name__)
        return []
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        logger.warning("Contact store has an invalid top-level structure.")
        return []

    valid_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(payload["items"]):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not item["id"].strip()
            or item.get("verification_status") not in {"verified", "unverified"}
        ):
            logger.warning("Skipping malformed contact record %s.", index)
            continue
        if item["id"] in seen_ids:
            logger.warning("Skipping duplicate contact record %s.", index)
            continue
        if item["verification_status"] == "verified" and not _valid_verified_contact(item):
            logger.warning("Skipping incomplete verified contact record %s.", index)
            continue
        seen_ids.add(item["id"])
        valid_items.append(item)
    return valid_items


def verified_contacts(
    contacts: list[dict[str, Any]],
    jurisdiction: str | None = None,
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in contacts:
        if not isinstance(item, dict):
            continue
        contact_id = item.get("id")
        if (
            not isinstance(contact_id, str)
            or not contact_id.strip()
            or contact_id in seen_ids
            or item.get("verification_status") != "verified"
            or not _valid_verified_contact(item)
        ):
            continue
        seen_ids.add(contact_id)
        matches.append(item)
    if jurisdiction is not None:
        return [item for item in matches if item["jurisdiction"] == jurisdiction]
    return matches
