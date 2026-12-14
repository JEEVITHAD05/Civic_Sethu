import json
import shutil

import pytest

from civic_saathi.citations import citation_for_result
from civic_saathi.demo_retriever import (
    DEFAULT_DEMO1_PACKAGE_DIR,
    DemoRetriever,
    load_demo1_evidence_dataset,
)
from civic_saathi.lexical_retrieval import ChunkLoadError


def test_retriever_handles_missing_corpus_without_loading_other_data(tmp_path):
    missing = tmp_path / "not-yet-provided.jsonl"
    retriever = DemoRetriever(missing)
    assert retriever.is_empty
    assert retriever.retrieve("citizen question") == []


def test_bm25_retrieves_from_a_new_generic_corpus(tmp_path):
    corpus = tmp_path / "chunks.jsonl"
    corpus.write_text(
        json.dumps({
            "id": "generic:chunk-1",
            "text": "Sample statute section 4 allows a written application.",
            "metadata": {
                "source_file": "new-law.pdf",
                "page_number": 3,
                "document_title": "New Sample Law",
            },
        }) + "\n",
        encoding="utf-8",
    )
    ranked = DemoRetriever(corpus).retrieve("written application", top_k=1)
    assert ranked[0]["source_file"] == "new-law.pdf"
    assert ranked[0]["page_number"] == 3
    assert ranked[0]["bm25_score"] > 0


def test_zero_score_and_below_threshold_results_are_rejected(tmp_path):
    corpus = tmp_path / "chunks.jsonl"
    corpus.write_text(
        json.dumps({
            "id": "generic:chunk-1",
            "text": "The written application is received by the authority.",
            "metadata": {"source_file": "new-law.pdf", "page_number": 3},
        }) + "\n",
        encoding="utf-8",
    )
    retriever = DemoRetriever(corpus)
    assert retriever.retrieve("unrelated terminology", min_score=0.0) == []
    assert retriever.retrieve("written application", min_score=100.0) == []


def test_empty_query_is_rejected():
    try:
        DemoRetriever("missing.jsonl").retrieve("   ")
    except ValueError as exc:
        assert "Question" in str(exc)
    else:
        raise AssertionError("Empty retrieval query must be rejected.")


def test_demo1_package_loads_parent_records_and_citation_metadata():
    evidence = load_demo1_evidence_dataset()
    retriever = DemoRetriever.from_demo1()

    assert len(evidence) == 14
    assert not retriever.is_empty

    ranked = retriever.retrieve("registration of mutations", top_k=1)
    result = ranked[0]
    original = next(row for row in evidence if row["chunk_id"] == result["chunk_id"])
    citation = citation_for_result(result)

    assert result["chunk_id"] == "KLR_ACT_S129"
    assert result["text"] == original["text"]
    assert citation["section"] == original["section_number"]
    assert citation["physical_page"] == original["source_pdf_pages"][0]
    assert citation["source_metadata"]["source_pdf_pages"] == original["source_pdf_pages"]
    assert citation["verification"] == original["verification_status"]
    assert citation["passage"] == original["text"]

    service_result = retriever.retrieve(
        "surviving family member certificate", top_k=1
    )[0]
    service_citation = citation_for_result(service_result)
    assert service_citation["source_metadata"]["source_pdf_pages"] == [52]
    assert service_citation["verification"] == "2023_source_not_currentness_verified"
    assert "section" not in service_citation


def test_demo1_package_loader_rejects_checksum_mismatch(tmp_path):
    for source in DEFAULT_DEMO1_PACKAGE_DIR.glob("demo1_*"):
        if source.is_file():
            shutil.copyfile(source, tmp_path / source.name)

    dense_index = tmp_path / "demo1_dense_index.npz"
    dense_index.write_bytes(dense_index.read_bytes() + b"tampered")

    with pytest.raises(ChunkLoadError, match="checksum mismatch"):
        DemoRetriever.from_demo1(tmp_path)


def test_retrieve_hybrid_fuses_with_rrf_and_falls_back_to_bm25_on_error():
    retriever = DemoRetriever.from_demo1()
    assert retriever._dense_embeddings is not None

    s127_idx = retriever._dense_parent_ids.index("KLR_ACT_S127")
    s127_vec = retriever._dense_embeddings[s127_idx].tolist()

    query = "What information is recorded in a Record of Rights (RTC)?"
    hybrid_results, mode = retriever.retrieve_hybrid(
        query,
        top_k=5,
        min_score=1.0,
        embed_query_fn=lambda _q: s127_vec,
    )
    assert mode == "hybrid_rrf"
    assert hybrid_results[0]["chunk_id"] == "KLR_ACT_S127"

    def broken_embed(_q):
        raise TimeoutError("embedding API timeout")

    fallback_results, fallback_mode = retriever.retrieve_hybrid(
        query,
        top_k=5,
        min_score=1.0,
        embed_query_fn=broken_embed,
    )
    assert fallback_mode == "bm25_fallback"
    assert [r["chunk_id"] for r in fallback_results] == [
        r["chunk_id"] for r in retriever.retrieve(query, top_k=5, min_score=1.0)
    ]
