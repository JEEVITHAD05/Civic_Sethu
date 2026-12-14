from civic_saathi.citations import citation_for_result


def test_citation_uses_source_metadata_without_law_specific_fallback():
    citation = citation_for_result({
        "metadata": {
            "document_title": "New Sample Law",
            "page_number": 3,
            "source_url": "https://example.gov/legal.pdf",
            "section": "4(2)",
        },
    })
    assert citation["source_url"] == "https://example.gov/legal.pdf"
    assert citation["physical_page"] == 3
    assert citation["section"] == "4(2)"
    assert citation["title"] == "New Sample Law"


def test_missing_source_url_does_not_invent_a_citation_link():
    citation = citation_for_result({
        "metadata": {"page_number": 3},
        "sections": [],
    })
    assert "source_url" not in citation
    assert "title" not in citation


def test_incomplete_or_malformed_citation_metadata_does_not_raise():
    citation = citation_for_result(
        {
            "metadata": None,
            "page_number": "not-a-page",
            "sections": ["99"],
            "text": "Exact source passage.",
        }
    )
    assert "physical_page" not in citation
    assert "section" not in citation
    assert "source_url" not in citation
    assert citation["passage"] == "Exact source passage."
    assert citation["source_metadata"] == {}


def test_citation_preserves_original_metadata_and_rejects_invalid_url():
    metadata = {
        "document_title": "Source record",
        "page_number": True,
        "source_url": "javascript:alert(1)",
        "source_verification": "unverified",
    }
    citation = citation_for_result({"metadata": metadata, "text": "passage"})
    assert citation["source_metadata"] == metadata
    assert citation["title"] == "Source record"
    assert "physical_page" not in citation
    assert "source_url" not in citation
    assert citation["verification"] == "unverified"
