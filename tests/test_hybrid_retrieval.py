import pytest

from civic_saathi.hybrid_retrieval import reciprocal_rank_fusion
from scripts.evaluate_bm25 import score_answerable_question


def candidate(chunk_id, text=None, metadata=None, **scores):
    return {
        "chunk_id": chunk_id,
        "text": text or f"Text for {chunk_id}.",
        "metadata": metadata
        or {
            "source_file": "law.pdf",
            "page_number": 1,
            "chunk_number": 1,
        },
        **scores,
    }


def test_rrf_uses_reciprocal_ranks_not_raw_scores():
    dense = [
        candidate("shared", bm25_score=0.001, distance=99.0),
        candidate("dense-only", bm25_score=9999.0, distance=0.0),
    ]
    bm25 = [
        candidate("shared", bm25_score=9999.0, distance=0.0),
        candidate("bm25-only", bm25_score=0.001, distance=99.0),
    ]

    results = reciprocal_rank_fusion(
        dense,
        bm25,
        rrf_constant=60,
        candidate_depth=20,
        final_k=3,
    )

    assert results[0]["chunk_id"] == "shared"
    assert results[0]["dense_rrf_contribution"] == 1 / 61
    assert results[0]["bm25_rrf_contribution"] == 1 / 61
    assert results[0]["rrf_score"] == 2 / 61
    assert results[0]["dense_rank"] == 1
    assert results[0]["bm25_rank"] == 1
    assert [item["chunk_id"] for item in results[1:]] == [
        "bm25-only",
        "dense-only",
    ]


def test_candidates_in_only_one_list_remain_eligible():
    results = reciprocal_rank_fusion(
        [candidate("dense-only")],
        [candidate("bm25-only")],
        final_k=2,
    )

    by_id = {item["chunk_id"]: item for item in results}
    assert by_id["dense-only"]["dense_rank"] == 1
    assert by_id["dense-only"]["bm25_rank"] is None
    assert by_id["dense-only"]["rrf_score"] == 1 / 61
    assert by_id["bm25-only"]["dense_rank"] is None
    assert by_id["bm25-only"]["bm25_rank"] == 1


def test_equal_rrf_scores_have_deterministic_chunk_id_tiebreaking():
    dense = [candidate("zeta"), candidate("alpha")]
    bm25 = [candidate("beta"), candidate("gamma")]

    first = reciprocal_rank_fusion(
        dense,
        bm25,
        candidate_depth=1,
        rrf_constant=60,
        final_k=2,
    )
    second = reciprocal_rank_fusion(
        dense,
        bm25,
        candidate_depth=1,
        rrf_constant=60,
        final_k=2,
    )

    assert [item["chunk_id"] for item in first] == ["beta", "zeta"]
    assert [item["chunk_id"] for item in second] == ["beta", "zeta"]


def test_duplicate_ids_within_a_ranked_list_are_rejected():
    with pytest.raises(ValueError, match="Duplicate dense candidate ID"):
        reciprocal_rank_fusion(
            [candidate("same"), candidate("same")],
            [],
        )


def test_empty_candidate_lists_are_safe():
    assert reciprocal_rank_fusion([], []) == []
    assert reciprocal_rank_fusion([candidate("dense")], []) == [
        {
            "chunk_id": "dense",
            "text": "Text for dense.",
            "metadata": {
                "source_file": "law.pdf",
                "page_number": 1,
                "chunk_number": 1,
            },
            "dense_rank": 1,
            "bm25_rank": None,
            "dense_rrf_contribution": 1 / 61,
            "bm25_rrf_contribution": 0.0,
            "rrf_score": 1 / 61,
            "retrieval_sources": ["dense"],
            "source_file": "law.pdf",
            "page_number": 1,
            "rank": 1,
        }
    ]


def test_rrf_constant_is_configurable():
    result = reciprocal_rank_fusion(
        [candidate("shared"), candidate("dense-rank-2")],
        [candidate("bm25-rank-1"), candidate("shared")],
        rrf_constant=1,
        final_k=1,
    )[0]

    assert result["chunk_id"] == "shared"
    assert result["rrf_score"] == 1 / 2 + 1 / 3


def test_candidate_depth_limits_the_ranked_prefix():
    result = reciprocal_rank_fusion(
        [candidate("first"), candidate("outside-depth")],
        [],
        candidate_depth=1,
        final_k=5,
    )

    assert [item["chunk_id"] for item in result] == ["first"]


def test_metadata_text_and_source_provenance_are_preserved():
    metadata = {
        "source_file": "sample-law.pdf",
        "page_number": 5,
        "chunk_number": 2,
        "document_title": "Sample Law",
        "custom": "keep",
    }
    source = candidate(
        "sample-law.pdf:page-5:chunk-2",
        text="Passage text.",
        metadata=metadata,
    )

    result = reciprocal_rank_fusion([source], [source])[0]

    assert result["chunk_id"] == source["chunk_id"]
    assert result["text"] == "Passage text."
    assert result["metadata"] == metadata
    assert result["source_file"] == metadata["source_file"]
    assert result["page_number"] == metadata["page_number"]
    assert result["document_title"] == metadata["document_title"]


def test_same_candidate_with_conflicting_metadata_is_rejected():
    dense = [candidate("shared")]
    bm25 = [candidate("shared", metadata={"source_file": "other.pdf"})]

    with pytest.raises(ValueError, match="Candidate data differs"):
        reciprocal_rank_fusion(dense, bm25)


def test_scoring_preserves_an_alternative_evidence_group():
    scored = score_answerable_question(
        ["required:primary"],
        ["alternative:equivalent"],
        ["alternative:equivalent", "required:primary"],
    )

    assert scored["recall_at_5"] == 1.0
    assert scored["mrr_at_5"] == 1.0
    assert scored["complete_evidence_coverage_at_5"] is True
    assert scored["evidence_groups_total"] == 1
    assert scored["evidence_groups_hit"] == 1
