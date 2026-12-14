from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit


def citation_for_result(result: dict[str, Any]) -> dict[str, Any]:
    raw_metadata = result.get("metadata")
    metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
    citation: dict[str, Any] = {"source_metadata": dict(metadata)}

    title = metadata.get("document_title")
    if isinstance(title, str) and title.strip():
        citation["title"] = title.strip()

    section = metadata.get("section")
    if isinstance(section, str) and section.strip():
        citation["section"] = section.strip()
    elif isinstance(section, list):
        sections = [item.strip() for item in section if isinstance(item, str) and item.strip()]
        if sections:
            citation["section"] = ", ".join(sections)

    page = metadata.get("page_number", result.get("page_number"))
    if isinstance(page, int) and not isinstance(page, bool) and page > 0:
        citation["physical_page"] = page

    source_url = metadata.get("source_url")
    if isinstance(source_url, str):
        try:
            parsed_url = urlsplit(source_url.strip())
            if (
                parsed_url.scheme in {"http", "https"}
                and parsed_url.hostname
                and parsed_url.username is None
                and parsed_url.password is None
            ):
                citation["source_url"] = source_url.strip()
        except ValueError:
            pass

    verification = metadata.get("source_verification")
    if isinstance(verification, str) and verification.strip():
        citation["verification"] = verification.strip()

    passage = result.get("text")
    if isinstance(passage, str) and passage.strip():
        citation["passage"] = passage

    source_file = metadata.get("source_file", result.get("source_file"))
    if isinstance(source_file, str) and source_file.strip():
        citation["source_file"] = source_file.strip()

    return citation
