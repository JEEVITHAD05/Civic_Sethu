import base64
import json
import pymupdf
import pytest

from civic_saathi.pdf_ingestion import (
    OCRRequiredError,
    PDFIngestionError,
    chunk_pages_by_paragraph,
    chunk_pages_by_section,
    chunk_pages,
    classify_document_part,
    extract_pdf_pages,
    ingest_pdf,
    main,
)


def create_pdf(path, page_texts, title=""):
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    if title:
        document.set_metadata({"title": title})
    document.save(path)
    document.close()


def test_extracts_page_text_and_document_metadata(tmp_path):
    pdf_path = tmp_path / "law.pdf"
    create_pdf(pdf_path, ["First page text.", "Second page text."], "Example Act")

    pages = extract_pdf_pages(pdf_path)

    assert pages == [
        {
            "source_file": "law.pdf",
            "page_number": 1,
            "document_title": "Example Act",
            "text": "First page text.",
        },
        {
            "source_file": "law.pdf",
            "page_number": 2,
            "document_title": "Example Act",
            "text": "Second page text.",
        },
    ]


def test_chunks_are_overlapping_and_never_cross_page_boundaries():
    pages = [
        {"source_file": "law.pdf", "page_number": 1, "text": "alpha beta gamma delta"},
        {"source_file": "law.pdf", "page_number": 2, "text": "epsilon zeta eta theta"},
    ]

    chunks = chunk_pages(pages, chunk_size=12, overlap=4)

    assert [chunk["text"] for chunk in chunks[:3]] == [
        "alpha beta",
        "beta gamma",
        "gamma delta",
    ]
    assert [chunk["metadata"]["page_number"] for chunk in chunks] == [
        1, 1, 1, 2, 2, 2,
    ]
    assert chunks[1]["text"].split()[0] == chunks[0]["text"].split()[-1]
    assert chunks[2]["text"].split()[0] == chunks[1]["text"].split()[-1]
    assert chunks[-1]["metadata"]["page_number"] == 2
    assert all(chunk["metadata"]["source_file"] == "law.pdf" for chunk in chunks)
    assert all("document_title" not in chunk["metadata"] for chunk in chunks)


def test_image_only_pdf_reports_ocr_required(tmp_path):
    pdf_path = tmp_path / "scan.pdf"
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
        "/x8AAwMCAO+/pWQAAAAASUVORK5CYII="
    )
    document = pymupdf.open()
    page = document.new_page()
    page.insert_image(page.rect, stream=png)
    document.save(pdf_path)
    document.close()

    with pytest.raises(OCRRequiredError, match="OCR is required"):
        extract_pdf_pages(pdf_path)


def test_corrupt_and_text_empty_pdfs_have_clear_errors(tmp_path):
    corrupt_path = tmp_path / "corrupt.pdf"
    corrupt_path.write_text("not a PDF", encoding="utf-8")
    with pytest.raises(PDFIngestionError, match="Could not read PDF"):
        extract_pdf_pages(corrupt_path)

    empty_path = tmp_path / "empty.pdf"
    create_pdf(empty_path, [""])
    with pytest.raises(PDFIngestionError, match="no extractable text"):
        extract_pdf_pages(empty_path)


def test_ingestion_cli_writes_chroma_ready_jsonl(tmp_path):
    input_dir = tmp_path / "raw"
    input_dir.mkdir()
    create_pdf(input_dir / "law.pdf", ["Karnataka citizen law."], "Citizen Law")
    output_path = tmp_path / "processed" / "chunks.jsonl"

    exit_code = main(
        ["--input-dir", str(input_dir), "--output", str(output_path)]
    )

    records = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert exit_code == 0
    assert len(records) == 1
    assert records[0]["metadata"]["source_file"] == "law.pdf"
    assert records[0]["metadata"]["page_number"] == 1
    assert records[0]["metadata"]["document_title"] == "Citizen Law"
    assert records[0]["text"] == "Karnataka citizen law."


def test_reports_missing_pdf_path(tmp_path):
    with pytest.raises(PDFIngestionError, match="not a file"):
        ingest_pdf(tmp_path / "missing.pdf")


def test_section_heading_and_subsection_metadata_are_detected():
    chunks = chunk_pages_by_section(
        [
            {
                "source_file": "law.pdf",
                "page_number": 4,
                "text": (
                    "8. Deputy Commissioner.—\n"
                    "(1) The State Government shall appoint a Deputy Commissioner.\n"
                    "(2) The Deputy Commissioner shall exercise the powers."
                ),
            }
        ]
    )

    assert len(chunks) == 1
    assert chunks[0]["metadata"]["section_number"] == "8"
    assert chunks[0]["metadata"]["section_heading"] == "Deputy Commissioner"
    assert "(1)" in chunks[0]["text"]
    assert "(2)" in chunks[0]["text"]


def test_section_continues_across_consecutive_pages():
    chunks = chunk_pages_by_section(
        [
            {
                "source_file": "law.pdf",
                "page_number": 10,
                "text": "8. Deputy Commissioner.—\n(1) First-page provision.",
            },
            {
                "source_file": "law.pdf",
                "page_number": 11,
                "text": "(2) Continuation on the next page.",
            },
            {
                "source_file": "law.pdf",
                "page_number": 12,
                "text": "9. Special Deputy Commissioner.—\n(1) A new section.",
            },
        ]
    )

    section_eight = next(
        chunk for chunk in chunks if chunk["metadata"].get("section_number") == "8"
    )
    assert section_eight["metadata"]["page_number"] == 10
    assert section_eight["metadata"]["page_end"] == 11
    assert "(2) Continuation on the next page." in section_eight["text"]
    assert any(chunk["metadata"].get("section_number") == "9" for chunk in chunks)


def test_multiple_sections_on_one_page_get_distinct_section_ids():
    chunks = chunk_pages_by_section(
        [
            {
                "source_file": "law.pdf",
                "page_number": 1,
                "text": (
                    "8. Deputy Commissioner.—\n(1) First provision.\n"
                    "9. Special Deputy Commissioner.—\n(1) Second provision."
                ),
            }
        ]
    )

    assert [chunk["metadata"]["section_number"] for chunk in chunks] == ["8", "9"]
    assert chunks[0]["id"] != chunks[1]["id"]


def test_long_section_splits_at_subsection_boundaries_first():
    chunks = chunk_pages_by_section(
        [
            {
                "source_file": "law.pdf",
                "page_number": 2,
                "text": (
                    "10. Assistant Commissioners.—\n"
                    "(1) First subsection has several words.\n"
                    "(2) Second subsection has several words.\n"
                    "(3) Third subsection has several words."
                ),
            }
        ],
        chunk_size=75,
        overlap=0,
    )

    assert len(chunks) == 3
    subsection_markers = [
        line.split()[0]
        for chunk in chunks
        for line in chunk["text"].splitlines()
        if line.strip().startswith("(")
    ]
    assert subsection_markers == ["(1)", "(2)", "(3)"]
    assert all(chunk["metadata"]["section_number"] == "10" for chunk in chunks)


def test_oversized_subsection_falls_back_to_sentence_and_word_splitting():
    first_sentence = "The Deputy Commissioner shall administer public lands fairly."
    second_sentence = "The officer shall publish notices and hear objections."
    third_sentence = "The final decision shall be recorded in writing."
    chunks = chunk_pages_by_section(
        [
            {
                "source_file": "law.pdf",
                "page_number": 3,
                "text": (
                    "8. Deputy Commissioner.—\n(1) "
                    f"{first_sentence} {second_sentence} {third_sentence}"
                ),
            }
        ],
        chunk_size=100,
        overlap=8,
    )

    assert len(chunks) > 1
    assert chunks[0]["text"].startswith("8. Deputy Commissioner")
    assert all(chunk["metadata"]["section_heading"] == "Deputy Commissioner" for chunk in chunks)
    combined = " ".join(chunk["text"] for chunk in chunks)
    for sentence in (first_sentence, second_sentence, third_sentence):
        assert sentence in combined
    assert not any(
        chunk["text"].count("8. Deputy Commissioner") > 1 for chunk in chunks
    )


def test_footnotes_and_amendment_notes_are_preserved_with_operative_section():
    note = "1. Inserted by Act 17 of 2007 with effect from 5 January 2007."
    chunks = chunk_pages_by_section(
        [
            {
                "source_file": "law.pdf",
                "page_number": 6,
                "text": (
                    "8. Deputy Commissioner.—\n"
                    "(1) The Deputy Commissioner shall act under this Act.\n"
                    "[1] The State Government may issue a notification.\n"
                    f"{note}"
                ),
            }
        ]
    )

    assert note in chunks[0]["text"]
    assert "[1]" in chunks[0]["text"]
    assert chunks[0]["metadata"]["document_part"] == "operative_text"


def test_table_of_contents_entries_are_preserved_but_not_treated_as_sections():
    chunks = chunk_pages_by_section(
        [
            {
                "source_file": "law.pdf",
                "page_number": 1,
                "text": (
                    "ARRANGEMENT OF SECTIONS\n"
                    "8. Deputy Commissioner.\n"
                    "9. Special Deputy Commissioner.\n"
                    "10. Assistant Commissioners."
                ),
            },
            {
                "source_file": "law.pdf",
                "page_number": 2,
                "text": (
                    "11. Tahsildars.\n"
                    "12. Special Tahsildars.\n"
                    "13. Other Revenue Officers."
                ),
            },
            {
                "source_file": "law.pdf",
                "page_number": 3,
                "text": "8. Deputy Commissioner.—\n(1) Operative provision.",
            },
        ]
    )

    toc_chunks = [chunk for chunk in chunks if chunk["metadata"]["page_number"] < 3]
    assert all(chunk["metadata"]["document_part"] == "table_of_contents" for chunk in toc_chunks)
    assert all("section_number" not in chunk["metadata"] for chunk in toc_chunks)
    assert "Deputy Commissioner." in " ".join(chunk["text"] for chunk in toc_chunks)
    assert any(chunk["metadata"].get("section_number") == "8" for chunk in chunks)
    assert classify_document_part("AMENDMENT HISTORY\nAct 17 of 2007") == "amendment_history"


def test_unclear_heading_text_is_preserved_as_unknown():
    text = "The authority referred to section 8 when explaining the order."
    chunks = chunk_pages_by_section(
        [{"source_file": "law.pdf", "page_number": 7, "text": text}]
    )

    assert len(chunks) == 1
    assert chunks[0]["text"] == text
    assert chunks[0]["metadata"]["document_part"] == "unknown"
    assert "section_number" not in chunks[0]["metadata"]


def test_section_metadata_and_cross_page_provenance_are_chroma_compatible():
    chunks = chunk_pages_by_section(
        [
            {
                "source_file": "law.pdf",
                "page_number": 20,
                "document_title": "Land Revenue Act",
                "text": "8. Deputy Commissioner.—\n(1) First page.",
            },
            {
                "source_file": "law.pdf",
                "page_number": 21,
                "document_title": "Land Revenue Act",
                "text": "(2) Second page.",
            },
        ]
    )
    metadata = chunks[0]["metadata"]

    assert metadata == {
        "source_file": "law.pdf",
        "page_number": 20,
        "page_end": 21,
        "chunk_number": 1,
        "section_number": "8",
        "section_heading": "Deputy Commissioner",
        "document_part": "operative_text",
        "document_title": "Land Revenue Act",
    }
    assert all(
        isinstance(value, (str, int, float, bool))
        for value in metadata.values()
    )


def test_experimental_ids_are_deterministic_and_collision_free():
    pages = [
        {
            "source_file": "law.pdf",
            "page_number": 1,
            "text": (
                "8. Deputy Commissioner.—\n(1) First provision.\n"
                "9. Deputy Commissioner.—\n(1) Repeated heading.\n"
                "Unclassified ending."
            ),
        }
    ]

    first = chunk_pages_by_section(pages, chunk_size=40, overlap=0)
    second = chunk_pages_by_section(pages, chunk_size=40, overlap=0)
    ids = [chunk["id"] for chunk in first]

    assert ids == [chunk["id"] for chunk in second]
    assert len(ids) == len(set(ids))
    assert all(":page-" not in chunk_id for chunk_id in ids)
