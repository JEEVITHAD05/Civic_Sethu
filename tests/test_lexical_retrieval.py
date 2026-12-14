import json

import pytest

from civic_saathi.lexical_retrieval import BM25Index, load_processed_chunks, tokenize


def make_chunk(chunk_id, text, **metadata):
    return {
        "id": chunk_id,
        "text": text,
        "metadata": {
            "source_file": metadata.pop("source_file", "law.pdf"),
            "page_number": metadata.pop("page_number", 1),
            **metadata,
        },
    }


def test_tokenizer_preserves_statutory_references_numbers_and_unicode_words():
    tokens = tokenize("Section 4(1)(a), subsection (5); 2024 — ಭೂಮಿ-law")

    assert "4(1)(a)" in tokens
    assert "4" in tokens
    assert "1" in tokens
    assert "a" in tokens
    assert "5" in tokens
    assert "2024" in tokens
    assert "ಭೂಮಿ" in tokens
    assert "law" in tokens


def test_tokenizer_normalizes_spacing_in_section_references():
    assert tokenize("section 4 ( 5 )") == [
        "section",
        "4(5)",
        "4",
        "5",
    ]


def test_empty_query_returns_no_results():
    index = BM25Index([make_chunk("law:1", "The designated authority appoints an officer.")])

    assert index.search(" \t\n ") == []
    assert index.search("!!!") == []


def test_empty_corpus_returns_no_results():
    assert BM25Index([]).search("section 4(5)") == []


def test_loads_existing_jsonl_records_without_losing_metadata(tmp_path):
    chunk = make_chunk(
        "law.pdf:page-3:chunk-1",
        "Water connection details.",
        page_number=3,
        chunk_number=1,
        document_title="Water Act",
    )
    path = tmp_path / "chunks.jsonl"
    path.write_text(json.dumps(chunk) + "\n", encoding="utf-8")

    loaded = load_processed_chunks(path)
    results = BM25Index(loaded).search("water connection", top_k=1)

    assert loaded == [chunk]
    assert results[0]["metadata"] == chunk["metadata"]


def test_search_ranks_documents_by_lexical_relevance():
    index = BM25Index(
        [
            make_chunk("law:relevant", "Agricultural occupant permission."),
            make_chunk("law:partial", "Agricultural agricultural occupant."),
            make_chunk("law:unrelated", "Mutation register entry."),
        ]
    )

    results = index.search("agricultural permission", top_k=3)

    assert [result["chunk_id"] for result in results] == [
        "law:relevant",
        "law:partial",
        "law:unrelated",
    ]
    assert results[0]["bm25_score"] > results[1]["bm25_score"] > results[2]["bm25_score"]


def test_section_numbers_and_numeric_identifiers_affect_ranking():
    index = BM25Index(
        [
            make_chunk("law:4-5", "Section 4(5) requires a written request."),
            make_chunk("law:4-6", "Section 4(6) identifies the applicant."),
            make_chunk("law:5-1", "Section 5(1) describes review."),
        ]
    )

    results = index.search("section 4(5)", top_k=3)

    assert results[0]["chunk_id"] == "law:4-5"
    assert results[0]["bm25_score"] > results[1]["bm25_score"]
    assert results[1]["bm25_score"] > results[2]["bm25_score"]


def test_equal_scores_keep_original_chunk_order_deterministically():
    index = BM25Index(
        [
            make_chunk("law:first", "same statutory phrase"),
            make_chunk("law:second", "same statutory phrase"),
        ]
    )

    first = index.search("statutory phrase", top_k=2)
    second = index.search("statutory phrase", top_k=2)

    assert [result["chunk_id"] for result in first] == ["law:first", "law:second"]
    assert [result["chunk_id"] for result in second] == ["law:first", "law:second"]
    assert first[0]["bm25_score"] == first[1]["bm25_score"]


def test_result_preserves_source_metadata_and_chunk_text():
    metadata = {
        "source_file": "sample-law.pdf",
        "page_number": 9,
        "chunk_number": 2,
        "document_title": "Sample Law",
        "custom_field": "retained",
    }
    index = BM25Index(
        [
            {
                "id": "sample-law.pdf:page-9:chunk-2",
                "text": "A right shall be reported within three months.",
                "metadata": metadata,
            }
        ]
    )

    result = index.search("three months", top_k=1)[0]

    assert result["chunk_id"] == "sample-law.pdf:page-9:chunk-2"
    assert result["text"] == "A right shall be reported within three months."
    assert result["metadata"] == metadata
    assert result["source_file"] == metadata["source_file"]
    assert result["page_number"] == metadata["page_number"]
    assert result["document_title"] == metadata["document_title"]


@pytest.mark.parametrize(
    "options",
    [
        {"k1": 0},
        {"k1": float("inf")},
        {"b": -0.1},
        {"b": 1.1},
    ],
)
def test_invalid_bm25_parameters_are_rejected(options):
    with pytest.raises(ValueError):
        BM25Index([], **options)


def test_top_k_must_be_a_positive_integer():
    index = BM25Index([])

    with pytest.raises(ValueError, match="top_k"):
        index.search("query", top_k=0)
