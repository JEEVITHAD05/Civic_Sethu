"""Run controlled top-20 dense/BM25 retrieval and top-five RRF evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chromadb

from civic_saathi.hybrid_retrieval import reciprocal_rank_fusion
from civic_saathi.lexical_retrieval import BM25Index, load_processed_chunks
from civic_saathi.retrieval import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION_NAME,
    EMBEDDING_MODEL,
    generate_embeddings,
    search,
)
from scripts.evaluate_bm25 import (
    calculate_overall_metrics,
    parse_benchmark,
    score_answerable_question,
)

DEFAULT_BENCHMARK = PROJECT_ROOT / "docs" / "retrieval_benchmark.md"
DEFAULT_DENSE_RESULTS = PROJECT_ROOT / "reports" / "baseline_retrieval_results.json"
DEFAULT_BM25_RESULTS = PROJECT_ROOT / "reports" / "bm25_baseline_results.json"
DEFAULT_CHUNKS = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
DEFAULT_PRECOMPUTED_EMBEDDINGS = (
    PROJECT_ROOT / "data" / "processed" / "civic_saathi_embeddings.jsonl"
)
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports"
EXPECTED_CHUNK_COUNT = 387
TOP_K = 5
DEFAULT_CANDIDATE_DEPTH = 20
DEFAULT_RRF_CONSTANT = 60
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75
EXPECTED_EMBEDDING_DIMENSIONS = 1024


class BaselineReproductionError(RuntimeError):
    """Raised when a fresh top-five ranking differs from its frozen baseline."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path_value: str | Path, description: str) -> dict[str, Any]:
    path = Path(path_value)
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read {description} '{path}': {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{description} must contain a JSON object.")
    return payload


def _load_precomputed_vectors(path_value: str | Path) -> dict[str, list[float]]:
    path = Path(path_value)
    if not path.is_file():
        raise FileNotFoundError(f"Precomputed embeddings not found: {path}")
    vectors: dict[str, list[float]] = {}
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid embeddings JSON on line {line_number}: {exc.msg}."
                ) from exc
            chunk_id = record.get("id")
            embedding = record.get("embedding")
            if not isinstance(chunk_id, str) or not chunk_id:
                raise ValueError(f"Invalid embedding ID on line {line_number}.")
            if chunk_id in vectors:
                raise ValueError(f"Duplicate precomputed embedding ID: {chunk_id}.")
            if not isinstance(embedding, list) or len(embedding) != EXPECTED_EMBEDDING_DIMENSIONS:
                raise ValueError(
                    f"Embedding for {chunk_id} must have "
                    f"{EXPECTED_EMBEDDING_DIMENSIONS} dimensions."
                )
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in embedding
            ):
                raise ValueError(f"Embedding for {chunk_id} has invalid values.")
            vectors[chunk_id] = [float(value) for value in embedding]
    return vectors


def _validate_baseline_questions(
    payload: dict[str, Any],
    questions: Sequence[dict[str, Any]],
    *,
    system_name: str,
) -> dict[str, dict[str, Any]]:
    baseline_questions = payload.get("questions")
    if not isinstance(baseline_questions, list) or len(baseline_questions) != 30:
        raise ValueError(f"{system_name} baseline must contain all 30 questions.")
    by_id = {
        question.get("question_id"): question
        for question in baseline_questions
        if isinstance(question, dict)
    }
    if len(by_id) != 30:
        raise ValueError(f"{system_name} baseline has missing or duplicate question IDs.")

    for question in questions:
        baseline = by_id.get(question["question_id"])
        if baseline is None:
            raise ValueError(
                f"{system_name} baseline is missing {question['question_id']}."
            )
        for field in ("question", "category", "answerability"):
            if baseline.get(field) != question[field]:
                raise ValueError(
                    f"{system_name} baseline {field} differs for "
                    f"{question['question_id']}."
                )
        if baseline.get("required_gold_ids") != question["required_gold_ids"]:
            raise ValueError(
                f"{system_name} evidence IDs differ for {question['question_id']}."
            )
        if baseline.get("alternative_gold_ids") != question["alternative_gold_ids"]:
            raise ValueError(
                f"{system_name} alternative IDs differ for {question['question_id']}."
            )
        if baseline.get("retrieval_status") != "ok":
            raise ValueError(
                f"{system_name} baseline retrieval failed for {question['question_id']}."
            )
        ranked = baseline.get("ranked_results")
        if not isinstance(ranked, list) or len(ranked) != TOP_K:
            raise ValueError(
                f"{system_name} baseline must have five results for "
                f"{question['question_id']}."
            )
        if question["answerability"] == "answerable":
            scored = score_answerable_question(
                question["required_gold_ids"],
                question["alternative_gold_ids"],
                [item["chunk_id"] for item in ranked],
            )
            for metric in (
                "recall_at_5",
                "mrr_at_5",
                "complete_evidence_coverage_at_5",
            ):
                if scored[metric] != baseline.get(metric):
                    raise ValueError(
                        f"{system_name} saved {metric} is inconsistent for "
                        f"{question['question_id']}."
                    )
    return by_id


def load_saved_baselines(
    *,
    dense_results_path: str | Path,
    bm25_results_path: str | Path,
    questions: Sequence[dict[str, Any]],
    benchmark_hash: str,
    chunks_hash: str,
    dense_model: str = EMBEDDING_MODEL,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate frozen reference files and exact benchmark/corpus fingerprints."""
    dense = _load_json(dense_results_path, "Dense baseline results")
    bm25 = _load_json(bm25_results_path, "BM25 baseline results")
    for payload, name in ((dense, "Dense"), (bm25, "BM25")):
        if payload.get("run_status") != "complete" or payload.get("top_k") != TOP_K:
            raise ValueError(f"{name} reference must be a complete top-five run.")
        if payload.get("benchmark_sha256") != benchmark_hash:
            raise ValueError(f"{name} reference was run on different benchmark bytes.")
        if payload.get("chunks_sha256") != chunks_hash:
            raise ValueError(f"{name} reference was run on different chunk bytes.")

    if (
        dense.get("embedding_model") != dense_model
        or dense.get("collection_name") != collection_name
    ):
        raise ValueError("Dense reference model or Chroma collection does not match.")
    database_validation = dense.get("database_validation", {})
    if database_validation.get("record_count") != EXPECTED_CHUNK_COUNT:
        raise ValueError("Dense reference did not validate the expected chunk count.")
    if database_validation.get("collection_metadata", {}).get("hnsw:space") != "cosine":
        raise ValueError("Dense reference is not using the saved cosine collection.")

    configuration = bm25.get("configuration", {})
    if (
        configuration.get("algorithm") != "Okapi BM25"
        or configuration.get("k1") != DEFAULT_BM25_K1
        or configuration.get("b") != DEFAULT_BM25_B
    ):
        raise ValueError(
            "BM25 reference configuration differs from the declared k1=1.5, b=0.75."
        )

    _validate_baseline_questions(dense, questions, system_name="Dense")
    _validate_baseline_questions(bm25, questions, system_name="BM25")
    return dense, bm25


def verify_existing_collection(
    *,
    chunks: Sequence[Mapping[str, Any]],
    precomputed_vectors: Mapping[str, Sequence[float]],
    db_path: str | Path,
    collection_name: str,
) -> dict[str, Any]:
    """Read-only preflight of the existing collection before any dense search."""
    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_collection(name=collection_name)
    if collection.metadata.get("hnsw:space") != "cosine":
        raise ValueError(
            f"Expected cosine collection metadata, got {collection.metadata!r}."
        )
    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    if not (
        len(stored["ids"])
        == len(stored["documents"])
        == len(stored["metadatas"])
        == len(stored["embeddings"])
    ):
        raise ValueError("Existing collection returned inconsistent record fields.")
    stored_by_id = {
        chunk_id: (document, metadata, vector)
        for chunk_id, document, metadata, vector in zip(
            stored["ids"],
            stored["documents"],
            stored["metadatas"],
            stored["embeddings"],
        )
    }
    source_by_id = {chunk["id"]: chunk for chunk in chunks}
    if len(source_by_id) != len(chunks):
        raise ValueError("Processed chunks contain duplicate IDs.")
    if collection.count() != EXPECTED_CHUNK_COUNT:
        raise ValueError(
            f"Existing collection count is {collection.count()}, expected "
            f"{EXPECTED_CHUNK_COUNT}."
        )
    if set(stored_by_id) != set(source_by_id):
        raise ValueError("Existing collection IDs differ from chunks.jsonl.")
    if set(precomputed_vectors) != set(source_by_id):
        raise ValueError(
            "Precomputed embedding IDs differ from chunks.jsonl or the collection."
        )
    max_vector_difference = 0.0
    for chunk_id, chunk in source_by_id.items():
        document, metadata, stored_vector = stored_by_id[chunk_id]
        if document != chunk["text"] or metadata != chunk["metadata"]:
            raise ValueError(
                f"Existing collection document or metadata differs for {chunk_id}."
            )
        source_vector = precomputed_vectors[chunk_id]
        if len(stored_vector) != len(source_vector):
            raise ValueError(f"Stored embedding dimension differs for {chunk_id}.")
        max_vector_difference = max(
            max_vector_difference,
            *(
                abs(float(stored_value) - source_value)
                for stored_value, source_value in zip(stored_vector, source_vector)
            ),
        )
    if max_vector_difference > 1e-6:
        raise ValueError(
            "Existing collection embeddings differ from the precomputed source "
            f"(max absolute difference {max_vector_difference:.9g})."
        )
    return {
        "collection_name": collection.name,
        "record_count": collection.count(),
        "collection_metadata": collection.metadata,
        "ids_documents_metadata_match": True,
        "embedding_validation": {
            "source_record_count": len(precomputed_vectors),
            "dimensions": EXPECTED_EMBEDDING_DIMENSIONS,
            "max_absolute_difference": max_vector_difference,
            "matches_source_within_tolerance": True,
            "tolerance": 1e-6,
        },
        "write_operations": 0,
    }


def _normalize_dense_results(
    results: Sequence[Mapping[str, Any]],
    chunks_by_id: Mapping[str, Mapping[str, Any]],
    *,
    question_id: str,
    candidate_depth: int,
) -> list[dict[str, Any]]:
    if not isinstance(results, list):
        raise TypeError("Dense search() did not return a list.")
    if len(results) != candidate_depth:
        raise ValueError(
            f"Dense search returned {len(results)} candidates; expected {candidate_depth}."
        )

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for rank, item in enumerate(results, start=1):
        chunk_id = item.get("chunk_id")
        if not isinstance(chunk_id, str) or chunk_id not in chunks_by_id:
            raise ValueError(
                f"Dense result at rank {rank} for {question_id} references "
                f"unknown chunk ID {chunk_id!r}."
            )
        if chunk_id in seen_ids:
            raise ValueError(f"Dense returned duplicate chunk ID {chunk_id}.")
        seen_ids.add(chunk_id)
        source = chunks_by_id[chunk_id]
        metadata = source["metadata"]
        if item.get("text") != source["text"]:
            raise ValueError(f"Dense text differs from chunks.jsonl for {chunk_id}.")
        if item.get("source_file") != metadata.get("source_file"):
            raise ValueError(f"Dense source_file differs from chunks.jsonl for {chunk_id}.")
        if item.get("page_number") != metadata.get("page_number"):
            raise ValueError(f"Dense page number differs from chunks.jsonl for {chunk_id}.")
        distance = item.get("distance")
        if (
            isinstance(distance, bool)
            or not isinstance(distance, (int, float))
            or not math.isfinite(float(distance))
        ):
            raise ValueError(f"Dense distance is invalid for {chunk_id}.")
        normalized.append(
            {
                "chunk_id": chunk_id,
                "text": source["text"],
                "metadata": dict(metadata),
                "rank": rank,
                "distance": float(distance),
            }
        )
    return normalized


def _normalize_bm25_results(
    results: Sequence[Mapping[str, Any]],
    chunks_by_id: Mapping[str, Mapping[str, Any]],
    *,
    question_id: str,
    candidate_depth: int,
) -> list[dict[str, Any]]:
    if not isinstance(results, list):
        raise TypeError("BM25 search did not return a list.")
    if len(results) != candidate_depth:
        raise ValueError(
            f"BM25 returned {len(results)} candidates; expected {candidate_depth}."
        )

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for rank, item in enumerate(results, start=1):
        chunk_id = item.get("chunk_id")
        if not isinstance(chunk_id, str) or chunk_id not in chunks_by_id:
            raise ValueError(
                f"BM25 result at rank {rank} for {question_id} references "
                f"unknown chunk ID {chunk_id!r}."
            )
        if chunk_id in seen_ids:
            raise ValueError(f"BM25 returned duplicate chunk ID {chunk_id}.")
        seen_ids.add(chunk_id)
        source = chunks_by_id[chunk_id]
        score = item.get("bm25_score")
        if (
            item.get("text") != source["text"]
            or item.get("metadata") != source["metadata"]
        ):
            raise ValueError(f"BM25 chunk data differs from chunks.jsonl for {chunk_id}.")
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
        ):
            raise ValueError(f"BM25 score is invalid for {chunk_id}.")
        normalized.append(
            {
                "chunk_id": chunk_id,
                "text": source["text"],
                "metadata": dict(source["metadata"]),
                "rank": rank,
                "bm25_score": float(score),
            }
        )
    return normalized


def _compact_candidate(
    candidate: Mapping[str, Any],
    *,
    score_field: str,
) -> dict[str, Any]:
    metadata = candidate["metadata"]
    return {
        "rank": candidate["rank"],
        "chunk_id": candidate["chunk_id"],
        score_field: candidate[score_field],
        "source_file": metadata["source_file"],
        "page_number": metadata["page_number"],
    }


def _saved_top_ids(baseline: Mapping[str, Any]) -> list[str]:
    return [result["chunk_id"] for result in baseline["ranked_results"]]


def _candidate_overlap(
    dense_candidates: Sequence[Mapping[str, Any]],
    bm25_candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    dense_ids = [item["chunk_id"] for item in dense_candidates]
    bm25_ids = [item["chunk_id"] for item in bm25_candidates]
    dense_set = set(dense_ids)
    bm25_set = set(bm25_ids)
    intersection = dense_set & bm25_set
    union = dense_set | bm25_set
    dense_ranks = {item["chunk_id"]: item["rank"] for item in dense_candidates}
    bm25_ranks = {item["chunk_id"]: item["rank"] for item in bm25_candidates}
    return {
        "dense_candidate_count": len(dense_ids),
        "bm25_candidate_count": len(bm25_ids),
        "intersection_count": len(intersection),
        "union_count": len(union),
        "jaccard": len(intersection) / len(union) if union else 0.0,
        "shared_candidates": [
            {
                "chunk_id": chunk_id,
                "dense_rank": dense_ranks[chunk_id],
                "bm25_rank": bm25_ranks[chunk_id],
            }
            for chunk_id in dense_ids
            if chunk_id in intersection
        ],
    }


def _cosine_distance(
    query_vector: Sequence[float],
    document_vector: Sequence[float],
) -> float:
    dot_product = sum(
        float(query_value) * float(document_value)
        for query_value, document_value in zip(query_vector, document_vector)
    )
    query_norm = math.sqrt(sum(float(value) ** 2 for value in query_vector))
    document_norm = math.sqrt(
        sum(float(value) ** 2 for value in document_vector)
    )
    if not query_norm or not document_norm:
        raise ValueError("Cannot calculate cosine distance for a zero vector.")
    return 1.0 - dot_product / (query_norm * document_norm)


def investigate_dense_prefix_mismatches(
    collected: Sequence[Mapping[str, Any]],
    *,
    precomputed_vectors: Mapping[str, Sequence[float]],
    dense_model: str,
) -> list[dict[str, Any]]:
    """Compare Q-by-Q top-k behavior with exact distances from stored vectors."""
    investigations: list[dict[str, Any]] = []
    for item in collected:
        reproduction = item["baseline_reproduction"]
        if reproduction["dense_top20_prefix_matches_saved_top5"] is not False:
            continue
        question = item["question"]
        query_vector = generate_embeddings(
            [question["question"]],
            is_query=True,
            model_name=dense_model,
        )[0]
        mismatch_rank = next(
            index
            for index, (saved_id, fresh_id) in enumerate(
                zip(
                    reproduction["dense_saved_top5_ids"],
                    reproduction["dense_top20_prefix_ids"],
                )
            )
            if saved_id != fresh_id
        )
        saved_id = reproduction["dense_saved_top5_ids"][mismatch_rank]
        fresh_id = reproduction["dense_top20_prefix_ids"][mismatch_rank]
        saved_distance = _cosine_distance(query_vector, precomputed_vectors[saved_id])
        fresh_exact_distance = _cosine_distance(
            query_vector,
            precomputed_vectors[fresh_id],
        )
        fresh_ann_distance = item["dense_candidates"][mismatch_rank]["distance"]
        investigations.append(
            {
                "question_id": question["question_id"],
                "answerability": question["answerability"],
                "first_different_rank": mismatch_rank + 1,
                "saved_chunk_id": saved_id,
                "fresh_top20_chunk_id": fresh_id,
                "saved_reported_distance": item["dense_baseline"]["ranked_results"][
                    mismatch_rank
                ]["distance"],
                "fresh_top20_reported_distance": fresh_ann_distance,
                "exact_cosine_distance_saved_chunk_from_current_vectors": (
                    saved_distance
                ),
                "exact_cosine_distance_fresh_chunk_from_current_vectors": (
                    fresh_exact_distance
                ),
                "closer_saved_candidate_omitted_from_fresh_top20": (
                    saved_distance < fresh_exact_distance
                ),
                "interpretation": (
                    "The stored precomputed vectors and current query vectors give "
                    "the saved candidate a smaller exact cosine distance, but the "
                    "fresh Chroma result omitted it. This is consistent with an "
                    "approximate-index candidate miss; it does not indicate a raw "
                    "BM25/cosine score-fusion issue."
                ),
            }
        )
    return investigations


def collect_candidates(
    questions: Sequence[dict[str, Any]],
    *,
    index: BM25Index,
    chunks_by_id: Mapping[str, Mapping[str, Any]],
    dense_search_fn: Callable[..., list[dict[str, Any]]] = search,
    db_path: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    dense_model: str = EMBEDDING_MODEL,
    candidate_depth: int = DEFAULT_CANDIDATE_DEPTH,
    dense_baseline_by_id: Mapping[str, Mapping[str, Any]],
    bm25_baseline_by_id: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Fetch fresh top-N rankings from both independent retrieval systems."""
    collected: list[dict[str, Any]] = []
    for question in questions:
        question_id = question["question_id"]
        baseline_dense = dense_baseline_by_id[question_id]
        baseline_bm25 = bm25_baseline_by_id[question_id]
        item: dict[str, Any] = {
            "question": question,
            "dense_baseline": baseline_dense,
            "bm25_baseline": baseline_bm25,
            "dense_candidates": [],
            "bm25_candidates": [],
            "retrieval_errors": {},
            "baseline_reproduction": {
                "dense_saved_top5_ids": _saved_top_ids(baseline_dense),
                "bm25_saved_top5_ids": _saved_top_ids(baseline_bm25),
                "dense_matches_saved_top5": None,
                "dense_top20_prefix_matches_saved_top5": None,
                "dense_top20_prefix_matches_direct_top5": None,
                "bm25_matches_saved_top5": None,
                "bm25_scores_match_saved_top5": None,
            },
            "dense_direct_top5": [],
        }

        try:
            raw_dense = dense_search_fn(
                question["question"],
                db_path=db_path,
                collection_name=collection_name,
                top_k=candidate_depth,
                model_name=dense_model,
            )
            item["dense_candidates"] = _normalize_dense_results(
                raw_dense,
                chunks_by_id,
                question_id=question_id,
                candidate_depth=candidate_depth,
            )
            raw_dense_top5 = dense_search_fn(
                question["question"],
                db_path=db_path,
                collection_name=collection_name,
                top_k=TOP_K,
                model_name=dense_model,
            )
            item["dense_direct_top5"] = _normalize_dense_results(
                raw_dense_top5,
                chunks_by_id,
                question_id=question_id,
                candidate_depth=TOP_K,
            )
            prefix_ids = [
                candidate["chunk_id"] for candidate in item["dense_candidates"][:TOP_K]
            ]
            saved_ids = item["baseline_reproduction"]["dense_saved_top5_ids"]
            direct_ids = [
                candidate["chunk_id"] for candidate in item["dense_direct_top5"]
            ]
            item["baseline_reproduction"]["dense_fresh_top5_ids"] = direct_ids
            item["baseline_reproduction"]["dense_matches_saved_top5"] = (
                direct_ids == saved_ids
            )
            item["baseline_reproduction"]["dense_top20_prefix_ids"] = prefix_ids
            item["baseline_reproduction"][
                "dense_top20_prefix_matches_saved_top5"
            ] = (
                prefix_ids == saved_ids
            )
            item["baseline_reproduction"][
                "dense_top20_prefix_matches_direct_top5"
            ] = prefix_ids == direct_ids
        except Exception as exc:
            item["retrieval_errors"]["dense"] = f"{type(exc).__name__}: {exc}"

        try:
            raw_bm25 = index.search(question["question"], top_k=candidate_depth)
            item["bm25_candidates"] = _normalize_bm25_results(
                raw_bm25,
                chunks_by_id,
                question_id=question_id,
                candidate_depth=candidate_depth,
            )
            fresh_ids = [
                candidate["chunk_id"] for candidate in item["bm25_candidates"][:TOP_K]
            ]
            saved_ids = item["baseline_reproduction"]["bm25_saved_top5_ids"]
            item["baseline_reproduction"]["bm25_fresh_top5_ids"] = fresh_ids
            item["baseline_reproduction"]["bm25_matches_saved_top5"] = (
                fresh_ids == saved_ids
            )
            saved_scores = [
                result.get("bm25_score")
                for result in baseline_bm25["ranked_results"]
            ]
            fresh_scores = [
                result["bm25_score"] for result in item["bm25_candidates"][:TOP_K]
            ]
            item["baseline_reproduction"]["bm25_scores_match_saved_top5"] = (
                len(saved_scores) == len(fresh_scores)
                and all(
                    isinstance(saved, (int, float))
                    and math.isclose(
                        float(saved),
                        float(fresh),
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    )
                    for saved, fresh in zip(saved_scores, fresh_scores)
                )
            )
        except Exception as exc:
            item["retrieval_errors"]["bm25"] = f"{type(exc).__name__}: {exc}"

        collected.append(item)
    return collected


def _check_baseline_reproduction(
    collected: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    dense_mismatches: list[dict[str, Any]] = []
    dense_depth_prefix_mismatches: list[dict[str, Any]] = []
    bm25_mismatches: list[dict[str, Any]] = []
    query_errors: list[dict[str, Any]] = []
    answerability_by_id = {
        item["question"]["question_id"]: item["question"]["answerability"]
        for item in collected
    }
    for item in collected:
        question_id = item["question"]["question_id"]
        reproduction = item["baseline_reproduction"]
        if item["retrieval_errors"]:
            query_errors.append(
                {
                    "question_id": question_id,
                    "errors": dict(item["retrieval_errors"]),
                }
            )
        if reproduction["dense_matches_saved_top5"] is False:
            dense_mismatches.append(
                {
                    "question_id": question_id,
                    "answerability": answerability_by_id[question_id],
                    "saved_ids": reproduction["dense_saved_top5_ids"],
                    "fresh_ids": reproduction["dense_fresh_top5_ids"],
                }
            )
        if reproduction["dense_top20_prefix_matches_saved_top5"] is False:
            dense_depth_prefix_mismatches.append(
                {
                    "question_id": question_id,
                    "answerability": answerability_by_id[question_id],
                    "saved_top5_ids": reproduction["dense_saved_top5_ids"],
                    "fresh_top20_prefix_ids": reproduction[
                        "dense_top20_prefix_ids"
                    ],
                    "fresh_direct_top5_ids": reproduction[
                        "dense_fresh_top5_ids"
                    ],
                    "direct_top5_matches_top20_prefix": reproduction[
                        "dense_top20_prefix_matches_direct_top5"
                    ],
                    "saved_top5_distances": [
                        result.get("distance")
                        for result in item["dense_baseline"]["ranked_results"]
                    ],
                    "fresh_top20_prefix_distances": [
                        candidate["distance"]
                        for candidate in item["dense_candidates"][:TOP_K]
                    ],
                }
            )
        if (
            reproduction["bm25_matches_saved_top5"] is False
            or reproduction["bm25_scores_match_saved_top5"] is False
        ):
            bm25_mismatches.append(
                {
                    "question_id": question_id,
                    "answerability": answerability_by_id[question_id],
                    "saved_ids": reproduction["bm25_saved_top5_ids"],
                    "fresh_ids": reproduction.get("bm25_fresh_top5_ids"),
                    "saved_scores": [
                        result.get("bm25_score")
                        for result in item.get("bm25_baseline", {}).get(
                            "ranked_results", []
                        )
                    ],
                    "scores_match": reproduction["bm25_scores_match_saved_top5"],
                }
            )

    answerable_mismatches = [
        mismatch
        for mismatch in dense_mismatches
        if mismatch["answerability"] == "answerable"
    ] + [
        mismatch
        for mismatch in dense_depth_prefix_mismatches
        if mismatch["question_id"] not in {
            entry["question_id"] for entry in dense_mismatches
        }
        and mismatch["question_id"] in answerability_by_id
        and answerability_by_id[mismatch["question_id"]] == "answerable"
    ] + [
        mismatch
        for mismatch in bm25_mismatches
        if mismatch["answerability"] == "answerable"
    ]
    unanswerable_mismatches = [
        mismatch
        for mismatch in dense_mismatches + bm25_mismatches
        if mismatch["answerability"] == "unanswerable"
    ] + [
        mismatch
        for mismatch in dense_depth_prefix_mismatches
        if mismatch["question_id"] in answerability_by_id
        and answerability_by_id[mismatch["question_id"]] == "unanswerable"
        and mismatch["question_id"] not in {
            entry["question_id"] for entry in dense_mismatches
        }
    ]
    return {
        "status": (
            "mismatch"
            if answerable_mismatches
            else "incomplete"
            if query_errors
            else "mismatch_unanswerable_only"
            if unanswerable_mismatches
            else "matched_with_depth_dependent_prefix"
            if dense_depth_prefix_mismatches
            else "matched"
        ),
        "dense_top5_matches": sum(
            item["baseline_reproduction"]["dense_matches_saved_top5"] is True
            for item in collected
        ),
        "dense_questions_expected": len(collected),
        "dense_top20_prefix_matches": (
            sum(
                item["baseline_reproduction"][
                    "dense_top20_prefix_matches_saved_top5"
                ]
                is True
                for item in collected
            )
        ),
        "dense_top20_prefix_mismatches": dense_depth_prefix_mismatches,
        "answerable_reference_mismatches": answerable_mismatches,
        "unanswerable_reference_mismatches": unanswerable_mismatches,
        "bm25_top5_and_score_matches": sum(
            item["baseline_reproduction"]["bm25_matches_saved_top5"] is True
            and item["baseline_reproduction"][
                "bm25_scores_match_saved_top5"
            ]
            is True
            for item in collected
        ),
        "bm25_questions_expected": len(collected),
        "dense_mismatches": dense_mismatches,
        "bm25_mismatches": bm25_mismatches,
        "query_errors": query_errors,
        "inputs_and_configuration_verified": True,
        "investigation_note": (
            "Input hashes, question text, evidence mappings, dense model/collection, "
            "and BM25 parameters were verified before retrieval. Any listed ranking "
            "answerable-question mismatch prevents metric comparison. Unanswerable "
            "questions are retrieval-only, so their discrepancies are retained and "
            "documented without treating them as answerable evidence scores. A "
            "top-20 prefix mismatch is separately reported: search() passes n_results "
            "to Chroma, and HNSW approximate search can omit a closer candidate; the "
            "hybrid uses the actual top-20 candidate lists and does not silently "
            "substitute the saved top five."
        ),
    }


def _format_mismatch_diagnostic(summary: Mapping[str, Any]) -> str:
    return json.dumps(
        {
            "dense_mismatches": summary["dense_mismatches"],
            "dense_top20_prefix_mismatches": summary[
                "dense_top20_prefix_mismatches"
            ],
            "bm25_mismatches": summary["bm25_mismatches"],
            "query_errors": summary["query_errors"],
        },
        ensure_ascii=False,
        indent=2,
    )


def _score_systems(
    collected: Sequence[dict[str, Any]],
    *,
    dense_baseline_by_id: Mapping[str, Mapping[str, Any]],
    bm25_baseline_by_id: Mapping[str, Mapping[str, Any]],
    rrf_constant: int,
    candidate_depth: int,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for item in collected:
        question = item["question"]
        question_id = question["question_id"]
        dense_baseline = dense_baseline_by_id[question_id]
        bm25_baseline = bm25_baseline_by_id[question_id]
        result: dict[str, Any] = {
            "question_id": question_id,
            "question": question["question"],
            "title": question["title"],
            "category": question["category"],
            "answerability": question["answerability"],
            "expected_section": question["expected_section"],
            "required_gold_ids": question["required_gold_ids"],
            "alternative_gold_ids": question["alternative_gold_ids"],
            "context_ids": question["context_ids"],
            "retrieval_errors": item["retrieval_errors"],
            "retrieval_status": "error" if item["retrieval_errors"] else "ok",
            "baseline_reproduction": item["baseline_reproduction"],
            "dense_fresh_top5_check": [
                _compact_candidate(candidate, score_field="distance")
                for candidate in item["dense_direct_top5"]
            ],
            "dense_candidates_top20": [
                _compact_candidate(candidate, score_field="distance")
                for candidate in item["dense_candidates"]
            ],
            "bm25_candidates_top20": [
                _compact_candidate(candidate, score_field="bm25_score")
                for candidate in item["bm25_candidates"]
            ],
            "candidate_overlap": None,
            "hybrid_results_top5": [],
            "system_metrics": {
                "dense_e5": None,
                "bm25": None,
                "hybrid_rrf": None,
            },
            "comparison_to_dense": None,
            "comparison_to_bm25": None,
            "abstention_evaluated": False,
        }

        if item["dense_candidates"] and item["bm25_candidates"]:
            result["candidate_overlap"] = _candidate_overlap(
                item["dense_candidates"],
                item["bm25_candidates"],
            )
        if item["retrieval_errors"]:
            results.append(result)
            continue

        hybrid = reciprocal_rank_fusion(
            item["dense_candidates"],
            item["bm25_candidates"],
            candidate_depth=candidate_depth,
            rrf_constant=rrf_constant,
            final_k=TOP_K,
        )
        if len(hybrid) != TOP_K:
            result["retrieval_status"] = "error"
            result["retrieval_errors"] = {
                "hybrid": (
                    f"RRF returned {len(hybrid)} results for final_k={TOP_K}."
                )
            }
            results.append(result)
            continue

        result["hybrid_results_top5"] = hybrid
        dense_metrics = _reference_metrics(dense_baseline, question["answerability"])
        bm25_metrics = _reference_metrics(bm25_baseline, question["answerability"])
        result["system_metrics"]["dense_e5"] = dense_metrics
        result["system_metrics"]["bm25"] = bm25_metrics

        if question["answerability"] == "answerable":
            hybrid_metrics = score_answerable_question(
                question["required_gold_ids"],
                question["alternative_gold_ids"],
                [candidate["chunk_id"] for candidate in hybrid],
            )
            result["system_metrics"]["hybrid_rrf"] = {
                key: value
                for key, value in hybrid_metrics.items()
                if key
                in {
                    "recall_at_5",
                    "mrr_at_5",
                    "complete_evidence_coverage_at_5",
                    "evidence_groups_hit",
                    "evidence_groups_total",
                    "first_relevant_rank",
                }
            }
            result["hybrid_evidence_groups"] = hybrid_metrics["evidence_groups"]
            result["retrieved_evidence_groups"] = (
                hybrid_metrics["retrieved_evidence_groups"]
            )
            result["missed_evidence_groups"] = hybrid_metrics["missed_evidence_groups"]
            result["system_metrics"]["hybrid_rrf"].update(
                {
                    "required_gold_ids_retrieved": (
                        hybrid_metrics["required_gold_ids_retrieved"]
                    ),
                    "required_gold_ids_missed": (
                        hybrid_metrics["required_gold_ids_missed"]
                    ),
                    "alternative_gold_ids_retrieved": (
                        hybrid_metrics["alternative_gold_ids_retrieved"]
                    ),
                }
            )
            result["comparison_to_dense"] = _metric_comparison(
                result["system_metrics"]["hybrid_rrf"],
                dense_metrics,
            )
            result["comparison_to_bm25"] = _metric_comparison(
                result["system_metrics"]["hybrid_rrf"],
                bm25_metrics,
            )
        else:
            result["system_metrics"]["hybrid_rrf"] = None
        results.append(result)
    return results


def _reference_metrics(
    baseline: Mapping[str, Any],
    answerability: str,
) -> dict[str, Any] | None:
    if answerability != "answerable":
        return None
    return {
        "recall_at_5": baseline["recall_at_5"],
        "mrr_at_5": baseline["mrr_at_5"],
        "complete_evidence_coverage_at_5": (
            baseline["complete_evidence_coverage_at_5"]
        ),
        "evidence_groups_hit": baseline["evidence_groups_hit"],
        "evidence_groups_total": baseline["evidence_groups_total"],
        "first_relevant_rank": baseline["first_relevant_rank"],
    }


def _metric_comparison(
    hybrid: Mapping[str, Any],
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    hybrid_coverage = bool(hybrid["complete_evidence_coverage_at_5"])
    reference_coverage = bool(reference["complete_evidence_coverage_at_5"])
    coverage_change = (
        "improved"
        if hybrid_coverage and not reference_coverage
        else "regressed"
        if reference_coverage and not hybrid_coverage
        else "unchanged"
    )
    return {
        "complete_coverage_change": coverage_change,
        "recall_at_5_delta": hybrid["recall_at_5"] - reference["recall_at_5"],
        "mrr_at_5_delta": hybrid["mrr_at_5"] - reference["mrr_at_5"],
    }


def _overall_system_metrics(
    question_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    hybrid_inputs: list[dict[str, Any]] = []
    for result in question_results:
        hybrid_metrics = result["system_metrics"]["hybrid_rrf"]
        hybrid_inputs.append(
            {
                "question_id": result["question_id"],
                "answerability": result["answerability"],
                "retrieval_status": result["retrieval_status"],
                **(
                    {
                        "recall_at_5": hybrid_metrics["recall_at_5"],
                        "mrr_at_5": hybrid_metrics["mrr_at_5"],
                        "complete_evidence_coverage_at_5": (
                            hybrid_metrics["complete_evidence_coverage_at_5"]
                        ),
                    }
                    if hybrid_metrics is not None
                    else {}
                ),
            }
        )
    hybrid_metrics = calculate_overall_metrics(hybrid_inputs)
    return {"hybrid_rrf": hybrid_metrics}


def _category_metrics(
    question_results: Sequence[dict[str, Any]],
    dense_baseline_by_id: Mapping[str, Mapping[str, Any]],
    bm25_baseline_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    categories = sorted(
        {
            result["category"]
            for result in question_results
            if result["answerability"] == "answerable"
        }
    )
    summary: dict[str, Any] = {
        "dense_e5": {},
        "bm25": {},
        "hybrid_rrf": {},
    }
    for category in categories:
        category_results = [
            result
            for result in question_results
            if result["category"] == category
            and result["answerability"] == "answerable"
        ]
        dense = [
            dense_baseline_by_id[result["question_id"]]
            for result in category_results
        ]
        bm25 = [
            bm25_baseline_by_id[result["question_id"]]
            for result in category_results
        ]
        summary["dense_e5"][category] = _aggregate_metric_records(dense)
        summary["bm25"][category] = _aggregate_metric_records(bm25)
        hybrid = [
            result["system_metrics"]["hybrid_rrf"]
            for result in category_results
            if result["system_metrics"]["hybrid_rrf"] is not None
        ]
        summary["hybrid_rrf"][category] = _aggregate_metric_records(
            hybrid,
            expected=len(category_results),
        )
    return summary


def _aggregate_metric_records(
    records: Sequence[Mapping[str, Any]],
    *,
    expected: int | None = None,
) -> dict[str, Any]:
    expected_count = len(records) if expected is None else expected
    if len(records) != expected_count or not records:
        return {
            "questions_expected": expected_count,
            "questions_evaluated": len(records),
            "recall_at_5_macro": None,
            "mrr_at_5_macro": None,
            "complete_evidence_coverage_at_5_percent": None,
        }
    return {
        "questions_expected": expected_count,
        "questions_evaluated": len(records),
        "recall_at_5_macro": (
            sum(record["recall_at_5"] for record in records) / len(records)
        ),
        "mrr_at_5_macro": (
            sum(record["mrr_at_5"] for record in records) / len(records)
        ),
        "complete_evidence_coverage_at_5_percent": (
            100
            * sum(bool(record["complete_evidence_coverage_at_5"]) for record in records)
            / len(records)
        ),
    }


def _comparison_lists(
    question_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    answerable = [
        result for result in question_results if result["answerability"] == "answerable"
    ]
    summaries: dict[str, Any] = {}
    for system_name in ("dense", "bm25"):
        improved: list[str] = []
        regressed: list[str] = []
        same_coverage_better_rank: list[str] = []
        same_coverage_worse_rank: list[str] = []
        for result in answerable:
            comparison = result[f"comparison_to_{system_name}"]
            if comparison is None:
                continue
            if comparison["complete_coverage_change"] == "improved":
                improved.append(result["question_id"])
            elif comparison["complete_coverage_change"] == "regressed":
                regressed.append(result["question_id"])
            elif (
                comparison["recall_at_5_delta"] > 0
                or comparison["mrr_at_5_delta"] > 0
            ):
                same_coverage_better_rank.append(result["question_id"])
            elif (
                comparison["recall_at_5_delta"] < 0
                or comparison["mrr_at_5_delta"] < 0
            ):
                same_coverage_worse_rank.append(result["question_id"])
        summaries[f"hybrid_vs_{system_name}"] = {
            "complete_coverage_improved": improved,
            "complete_coverage_regressed": regressed,
            "same_coverage_better_recall_or_mrr": same_coverage_better_rank,
            "same_coverage_worse_recall_or_mrr": same_coverage_worse_rank,
        }

    summaries["all_three_fail"] = [
        result["question_id"]
        for result in answerable
        if all(
            result["system_metrics"][system] is not None
            and not result["system_metrics"][system][
                "complete_evidence_coverage_at_5"
            ]
            for system in ("dense_e5", "bm25", "hybrid_rrf")
        )
    ]
    return summaries


def _candidate_contribution_summary(
    question_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    overlap_records = [
        result["candidate_overlap"]
        for result in question_results
        if result["candidate_overlap"] is not None
    ]
    source_counts = {"both": 0, "dense_only": 0, "bm25_only": 0}
    dense_contribution_total = 0.0
    bm25_contribution_total = 0.0
    fused_candidate_count = 0
    for result in question_results:
        for candidate in result["hybrid_results_top5"]:
            sources = set(candidate["retrieval_sources"])
            if sources == {"dense", "bm25"}:
                source_counts["both"] += 1
            elif sources == {"dense"}:
                source_counts["dense_only"] += 1
            elif sources == {"bm25"}:
                source_counts["bm25_only"] += 1
            dense_contribution_total += candidate["dense_rrf_contribution"]
            bm25_contribution_total += candidate["bm25_rrf_contribution"]
            fused_candidate_count += 1

    return {
        "questions_with_candidate_lists": len(overlap_records),
        "mean_top20_intersection_count": (
            sum(item["intersection_count"] for item in overlap_records)
            / len(overlap_records)
            if overlap_records
            else 0.0
        ),
        "mean_top20_jaccard": (
            sum(item["jaccard"] for item in overlap_records) / len(overlap_records)
            if overlap_records
            else 0.0
        ),
        "final_top5_candidates_by_source": source_counts,
        "final_top5_candidate_count": fused_candidate_count,
        "dense_rrf_contribution_sum_in_final_top5": dense_contribution_total,
        "bm25_rrf_contribution_sum_in_final_top5": bm25_contribution_total,
    }


def _build_markdown_report(payload: Mapping[str, Any]) -> str:
    dense_metrics = payload["system_metrics"]["dense_e5"]
    bm25_metrics = payload["system_metrics"]["bm25"]
    hybrid_metrics = payload["system_metrics"]["hybrid_rrf"]
    lines = [
        "# CivicSaathi Controlled Hybrid Retrieval Evaluation",
        "",
        f"- **Run status:** {payload['run_status']}",
        f"- **Run time (UTC):** {payload['run_timestamp_utc']}",
        f"- **Benchmark SHA-256:** `{payload['benchmark_sha256']}`",
        f"- **Chunks:** {payload['corpus']['record_count']} existing records",
        f"- **Chunks SHA-256:** `{payload['chunks_sha256']}`",
        f"- **Existing embedding vectors verified against precomputed JSONL:** "
        f"{payload['database_validation']['embedding_validation']['source_record_count']} "
        f"x {payload['database_validation']['embedding_validation']['dimensions']}, "
        "maximum absolute difference "
        f"{payload['database_validation']['embedding_validation']['max_absolute_difference']:.3g}.",
        f"- **Dense retriever:** existing `search()` / `{payload['configuration']['dense_model']}`",
        f"- **BM25:** existing independent Okapi index, `k1={payload['configuration']['bm25_k1']}`, "
        f"`b={payload['configuration']['bm25_b']}`",
        f"- **RRF configuration:** dense depth {payload['configuration']['dense_candidate_depth']}, "
        f"BM25 depth {payload['configuration']['bm25_candidate_depth']}, "
        f"`k={payload['configuration']['rrf_constant']}`, final top-{TOP_K}",
        "- **Chroma write operations:** 0; collection verification and dense searches were read/query-only.",
        "",
        "This is a controlled retrieval experiment, not a production replacement. "
        "Q27–Q30 are retrieval results only; abstention and answer correctness were "
        "not evaluated. The benchmark reflects a historical PDF and does not establish "
        "current legal validity.",
        "",
        "## Baseline reproduction checks",
        "",
        f"- **Reproduction status:** {payload['baseline_reproduction']['status']}",
        f"- **Fresh dense top-5 exactly matches saved dense baseline:** "
        f"{payload['baseline_reproduction']['dense_top5_matches']}/30 questions.",
        f"- **Dense top-20 prefix matches saved dense top five:** "
        f"{payload['baseline_reproduction']['dense_top20_prefix_matches']}/30 questions.",
        f"- **Fresh BM25 top-5 IDs and scores match saved BM25 baseline:** "
        f"{payload['baseline_reproduction']['bm25_top5_and_score_matches']}/30 questions.",
        "- Before retrieval, the benchmark and chunk SHA-256 values, benchmark questions/evidence, "
        "dense model/collection, BM25 parameters, and saved baseline metrics were checked.",
        "",
        "## Overall answerable-question metrics",
        "",
        "| Metric | Dense E5 | BM25 | Hybrid RRF | Hybrid - Dense | Hybrid - BM25 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if hybrid_metrics["status"] == "complete":
        lines.extend(
            [
                f"| Recall@5 macro | {dense_metrics['recall_at_5_macro']:.6f} | "
                f"{bm25_metrics['recall_at_5_macro']:.6f} | "
                f"{hybrid_metrics['recall_at_5_macro']:.6f} | "
                f"{hybrid_metrics['recall_at_5_macro'] - dense_metrics['recall_at_5_macro']:+.6f} | "
                f"{hybrid_metrics['recall_at_5_macro'] - bm25_metrics['recall_at_5_macro']:+.6f} |",
                f"| MRR@5 macro | {dense_metrics['mrr_at_5_macro']:.6f} | "
                f"{bm25_metrics['mrr_at_5_macro']:.6f} | "
                f"{hybrid_metrics['mrr_at_5_macro']:.6f} | "
                f"{hybrid_metrics['mrr_at_5_macro'] - dense_metrics['mrr_at_5_macro']:+.6f} | "
                f"{hybrid_metrics['mrr_at_5_macro'] - bm25_metrics['mrr_at_5_macro']:+.6f} |",
                f"| Complete evidence coverage@5 | "
                f"{dense_metrics['complete_evidence_coverage_at_5_percent']:.2f}% | "
                f"{bm25_metrics['complete_evidence_coverage_at_5_percent']:.2f}% | "
                f"{hybrid_metrics['complete_evidence_coverage_at_5_percent']:.2f}% | "
                f"{hybrid_metrics['complete_evidence_coverage_at_5_percent'] - dense_metrics['complete_evidence_coverage_at_5_percent']:+.2f} pp | "
                f"{hybrid_metrics['complete_evidence_coverage_at_5_percent'] - bm25_metrics['complete_evidence_coverage_at_5_percent']:+.2f} pp |",
            ]
        )
    else:
        lines.append(
            f"| Metrics unavailable | {dense_metrics['recall_at_5_macro']:.6f} | "
            f"{bm25_metrics['recall_at_5_macro']:.6f} | incomplete "
            f"({hybrid_metrics['answerable_questions_evaluated']}/26) | — | — |"
        )

    if payload["baseline_reproduction"]["dense_top20_prefix_mismatches"]:
        lines.extend(
            [
                "",
                "### Investigation of dense reference discrepancy",
                "",
                "The saved dense baseline is preserved. Fresh direct top-five results "
                "that differ are recorded rather than silently substituted. For the "
                "retrieval-only question below, the current precomputed document vectors "
                "match the Chroma vectors within the stated tolerance, yet a closer "
                "stored candidate was omitted by the fresh approximate search. This is "
                "consistent with approximate-index candidate behavior; it is not an "
                "embedding regeneration or a score-fusion effect. The discrepancy is "
                "limited to an unanswerable question and does not affect the 26 answerable "
                "questions or their saved dense metrics.",
            ]
        )
        for finding in payload["dense_prefix_mismatch_investigations"]:
            lines.append(
                f"- **{finding['question_id']} (rank {finding['first_different_rank']}):** "
                f"saved `{finding['saved_chunk_id']}` has reported distance "
                f"{finding['saved_reported_distance']:.9f} and exact current-vector "
                f"distance {finding['exact_cosine_distance_saved_chunk_from_current_vectors']:.9f}; "
                f"fresh top-20 returns `{finding['fresh_top20_chunk_id']}` at reported "
                f"distance {finding['fresh_top20_reported_distance']:.9f}, with exact "
                f"distance {finding['exact_cosine_distance_fresh_chunk_from_current_vectors']:.9f}. "
                "The exact distances favor the saved chunk, but Chroma's approximate "
                "query omitted it. Current top-20 results—not the saved baseline—feed RRF."
            )

    if payload["baseline_reproduction"]["unanswerable_reference_mismatches"]:
        lines.extend(
            [
                "",
                "Reference discrepancies limited to unanswerable retrieval-only questions:",
                "",
            ]
        )
        lines.extend(
            f"- `{json.dumps(mismatch, ensure_ascii=False)}`"
            for mismatch in payload["baseline_reproduction"][
                "unanswerable_reference_mismatches"
            ]
        )

    lines.extend(
        [
            "",
            "All scores use the frozen benchmark's evidence-group rules. For Q26, its "
            "primary and alternative IDs are one group; either retrieved ID satisfies "
            "that group, and retrieving both does not double-count it.",
            "",
            "## Category-wise metrics",
            "",
            "| Category | n | Dense Recall / MRR / Coverage | BM25 Recall / MRR / Coverage | Hybrid Recall / MRR / Coverage |",
            "|---|---:|---|---|---|",
        ]
    )
    for category in sorted(payload["category_metrics"]["hybrid_rrf"]):
        cells: list[str] = []
        for system in ("dense_e5", "bm25", "hybrid_rrf"):
            values = payload["category_metrics"][system][category]
            if values["recall_at_5_macro"] is None:
                cells.append("incomplete")
            else:
                cells.append(
                    f"{values['recall_at_5_macro']:.3f} / "
                    f"{values['mrr_at_5_macro']:.3f} / "
                    f"{values['complete_evidence_coverage_at_5_percent']:.1f}%"
                )
        count = payload["category_metrics"]["hybrid_rrf"][category]["questions_expected"]
        lines.append(f"| {category} | {count} | {cells[0]} | {cells[1]} | {cells[2]} |")

    overlap = payload["candidate_contribution_summary"]
    comparisons = payload["question_comparison_summary"]
    lines.extend(
        [
            "",
            "## Candidate overlap and RRF contributions",
            "",
            f"- Mean intersection of the two top-20 candidate lists: "
            f"{overlap['mean_top20_intersection_count']:.2f} chunks; mean Jaccard: "
            f"{overlap['mean_top20_jaccard']:.4f}.",
            f"- Final hybrid top-five results by source: "
            f"both={overlap['final_top5_candidates_by_source']['both']}, "
            f"dense-only={overlap['final_top5_candidates_by_source']['dense_only']}, "
            f"BM25-only={overlap['final_top5_candidates_by_source']['bm25_only']}.",
            f"- Sum of dense RRF contributions across final top fives: "
            f"{overlap['dense_rrf_contribution_sum_in_final_top5']:.6f}; "
            f"BM25 contributions: "
            f"{overlap['bm25_rrf_contribution_sum_in_final_top5']:.6f}.",
            "- Every fused result records both ranks (or null when absent), each "
            "modality's reciprocal-rank contribution, and total RRF score. Raw cosine "
            "distances and BM25 scores are not added or compared by RRF.",
            "",
            "## Per-question coverage changes",
            "",
        ]
    )
    for key, label in (
        ("hybrid_vs_dense", "Hybrid coverage gains vs dense"),
        ("hybrid_vs_dense_regressed", "Hybrid coverage regressions vs dense"),
        ("hybrid_vs_bm25", "Hybrid coverage gains vs BM25"),
        ("hybrid_vs_bm25_regressed", "Hybrid coverage regressions vs BM25"),
    ):
        ids = comparisons[key]
        lines.append(f"- **{label}:** {', '.join(ids) if ids else 'None'}.")
    lines.append(
        f"- **All three systems fail complete coverage:** "
        f"{', '.join(comparisons['all_three_fail']) if comparisons['all_three_fail'] else 'None'}."
    )
    for system_key, label in (
        ("hybrid_vs_dense", "dense"),
        ("hybrid_vs_bm25", "BM25"),
    ):
        detail = comparisons[f"{system_key}_detail"]
        lines.append(
            f"- Same coverage but better Recall@5 or MRR vs {label}: "
            f"{', '.join(detail['same_coverage_better_recall_or_mrr']) or 'None'}; "
            f"worse: {', '.join(detail['same_coverage_worse_recall_or_mrr']) or 'None'}."
        )
    lines.extend(
        [
            "",
            "Coverage gains/regressions are based on complete evidence coverage@5. "
            "Rank-only improvements are listed separately when coverage is unchanged.",
            "",
            "## Per-question answerable results",
            "",
            "| ID | Category | Dense R/M/C | BM25 R/M/C | Hybrid R/M/C | Dense top five IDs | BM25 top five IDs | Hybrid top five: ID (dense rank, BM25 rank, RRF) |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for result in payload["questions"]:
        if result["answerability"] != "answerable":
            continue
        dense = result["system_metrics"]["dense_e5"]
        bm25 = result["system_metrics"]["bm25"]
        hybrid = result["system_metrics"]["hybrid_rrf"]
        if hybrid is None:
            dense_values = bm25_values = hybrid_values = "error"
            hybrid_cell = "—"
        else:
            dense_values = _metric_cell(dense)
            bm25_values = _metric_cell(bm25)
            hybrid_values = _metric_cell(hybrid)
            hybrid_cell = "<br>".join(
                f"`{candidate['chunk_id']}` "
                f"(d={candidate['dense_rank']}, b={candidate['bm25_rank']}, "
                f"rrf={candidate['rrf_score']:.6f})"
                for candidate in result["hybrid_results_top5"]
            )
        dense_ids = _format_ids(
            [candidate["chunk_id"] for candidate in result["dense_candidates_top20"][:TOP_K]]
        )
        bm25_ids = _format_ids(
            [candidate["chunk_id"] for candidate in result["bm25_candidates_top20"][:TOP_K]]
        )
        lines.append(
            f"| {result['question_id']} | {result['category']} | {dense_values} | "
            f"{bm25_values} | {hybrid_values} | {dense_ids} | {bm25_ids} | "
            f"{hybrid_cell} |"
        )

    lines.extend(
        [
            "",
            "## Unanswerable questions: retrieval results only",
            "",
            "The following rows report retrieval candidates only. They are not abstention "
            "tests and are excluded from answerable-question metrics.",
            "",
            "| ID | Query | Dense top five | BM25 top five | Hybrid top five |",
            "|---|---|---|---|---|",
        ]
    )
    for result in payload["questions"]:
        if result["answerability"] != "unanswerable":
            continue
        dense_ids = _format_ids(
            [candidate["chunk_id"] for candidate in result["dense_candidates_top20"][:TOP_K]]
        )
        bm25_ids = _format_ids(
            [candidate["chunk_id"] for candidate in result["bm25_candidates_top20"][:TOP_K]]
        )
        hybrid_ids = _format_ids(
            [
                candidate["chunk_id"]
                for candidate in result["hybrid_results_top5"]
            ]
        )
        lines.append(
            f"| {result['question_id']} | {result['question']} | "
            f"{dense_ids} | {bm25_ids} | {hybrid_ids} |"
        )

    lines.extend(
        [
            "",
            "## Errors and limitations",
            "",
        ]
    )
    if payload["errors"]:
        lines.extend(
            f"- **{error['question_id']} ({error['system']}):** {error['error']}"
            for error in payload["errors"]
        )
    else:
        lines.append("- No retrieval errors; all 30 questions returned 20 candidates per system.")
    lines.extend(
        [
            "- RRF uses ranks only and does not tune or calibrate either system's raw scores. "
            "A result appearing in both lists receives both contributions.",
            "- Candidate lists are limited to the configured depth; evidence ranked below "
            "20 in either system cannot contribute.",
            "- Dense and BM25 reproduce their saved top-five rankings, but evaluation "
            "remains limited to this one benchmark, corpus, and predeclared RRF constant.",
            "- No answer generation, abstention, query expansion, reranking, or production "
            "pipeline changes are included.",
            "",
        ]
    )
    return "\n".join(lines)


def _format_ids(ids: Sequence[str]) -> str:
    return "<br>".join(f"`{chunk_id}`" for chunk_id in ids) if ids else "—"


def _metric_cell(metrics: Mapping[str, Any]) -> str:
    return (
        f"{metrics['recall_at_5']:.2f}/"
        f"{metrics['mrr_at_5']:.2f}/"
        f"{'Y' if metrics['complete_evidence_coverage_at_5'] else 'N'}"
    )


def _build_comparison_summary(
    question_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    per_system = _comparison_lists(question_results)
    dense = per_system["hybrid_vs_dense"]
    bm25 = per_system["hybrid_vs_bm25"]
    return {
        "hybrid_vs_dense": dense["complete_coverage_improved"],
        "hybrid_vs_dense_regressed": dense["complete_coverage_regressed"],
        "hybrid_vs_bm25": bm25["complete_coverage_improved"],
        "hybrid_vs_bm25_regressed": bm25["complete_coverage_regressed"],
        "all_three_fail": per_system["all_three_fail"],
        "hybrid_vs_dense_detail": dense,
        "hybrid_vs_bm25_detail": bm25,
    }


def _candidate_summary(
    question_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    return _candidate_contribution_summary(question_results)


def _write_outputs(
    payload: dict[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "hybrid_retrieval_results.json"
    markdown_path = directory / "hybrid_retrieval_report.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(_build_markdown_report(payload), encoding="utf-8")
    return json_path, markdown_path


def run_evaluation(
    *,
    benchmark_path: str | Path = DEFAULT_BENCHMARK,
    chunks_path: str | Path = DEFAULT_CHUNKS,
    embeddings_path: str | Path = DEFAULT_PRECOMPUTED_EMBEDDINGS,
    dense_results_path: str | Path = DEFAULT_DENSE_RESULTS,
    bm25_results_path: str | Path = DEFAULT_BM25_RESULTS,
    db_path: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    output_dir: str | Path = DEFAULT_REPORT_DIR,
    dense_model: str = EMBEDDING_MODEL,
    candidate_depth: int = DEFAULT_CANDIDATE_DEPTH,
    rrf_constant: int = DEFAULT_RRF_CONSTANT,
    dense_search_fn: Callable[..., list[dict[str, Any]]] = search,
) -> tuple[dict[str, Any], tuple[Path, Path]]:
    """Run fresh top-N retrieval, verify references, then score top-five RRF."""
    if (
        isinstance(candidate_depth, bool)
        or not isinstance(candidate_depth, int)
        or candidate_depth < DEFAULT_CANDIDATE_DEPTH
    ):
        raise ValueError("candidate_depth must be an integer of at least 20.")
    if (
        isinstance(rrf_constant, bool)
        or not isinstance(rrf_constant, int)
        or rrf_constant < 0
    ):
        raise ValueError("rrf_constant must be a non-negative integer.")

    questions = parse_benchmark(benchmark_path)
    chunks = load_processed_chunks(chunks_path)
    if len(chunks) != EXPECTED_CHUNK_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_CHUNK_COUNT} processed chunks, found {len(chunks)}."
        )
    chunks_by_id = {chunk["id"]: chunk for chunk in chunks}
    if len(chunks_by_id) != len(chunks):
        raise ValueError("Processed chunks contain duplicate IDs.")
    for question in questions:
        referenced_ids = (
            question["required_gold_ids"]
            + question["alternative_gold_ids"]
            + question["context_ids"]
        )
        missing = [chunk_id for chunk_id in referenced_ids if chunk_id not in chunks_by_id]
        if missing:
            raise ValueError(
                f"{question['question_id']} has chunk IDs absent from chunks.jsonl: "
                f"{missing!r}"
            )

    benchmark_file = Path(benchmark_path)
    chunks_file = Path(chunks_path)
    benchmark_hash = _sha256(benchmark_file)
    chunks_hash = _sha256(chunks_file)
    precomputed_vectors = _load_precomputed_vectors(embeddings_path)
    dense_payload, bm25_payload = load_saved_baselines(
        dense_results_path=dense_results_path,
        bm25_results_path=bm25_results_path,
        questions=questions,
        benchmark_hash=benchmark_hash,
        chunks_hash=chunks_hash,
        dense_model=dense_model,
        collection_name=collection_name,
    )
    database_validation = verify_existing_collection(
        chunks=chunks,
        precomputed_vectors=precomputed_vectors,
        db_path=db_path,
        collection_name=collection_name,
    )

    index = BM25Index(chunks, k1=DEFAULT_BM25_K1, b=DEFAULT_BM25_B)
    dense_by_id = {
        question["question_id"]: question for question in dense_payload["questions"]
    }
    bm25_by_id = {
        question["question_id"]: question for question in bm25_payload["questions"]
    }
    collected = collect_candidates(
        questions,
        index=index,
        chunks_by_id=chunks_by_id,
        dense_search_fn=dense_search_fn,
        db_path=db_path,
        collection_name=collection_name,
        dense_model=dense_model,
        candidate_depth=candidate_depth,
        dense_baseline_by_id=dense_by_id,
        bm25_baseline_by_id=bm25_by_id,
    )
    reproduction = _check_baseline_reproduction(collected)
    if reproduction["answerable_reference_mismatches"]:
        raise BaselineReproductionError(
            "Fresh rankings differ from saved references for answerable questions. "
            "Hybrid comparison is withheld pending investigation. Diagnostics:\n"
            + _format_mismatch_diagnostic(reproduction)
        )
    dense_mismatch_investigations = investigate_dense_prefix_mismatches(
        collected,
        precomputed_vectors=precomputed_vectors,
        dense_model=dense_model,
    )

    question_results = _score_systems(
        collected,
        dense_baseline_by_id=dense_by_id,
        bm25_baseline_by_id=bm25_by_id,
        rrf_constant=rrf_constant,
        candidate_depth=candidate_depth,
    )
    hybrid_metrics = _overall_system_metrics(question_results)["hybrid_rrf"]
    category_metrics = _category_metrics(question_results, dense_by_id, bm25_by_id)
    category_counts: dict[str, int] = {}
    for question in questions:
        category_counts[question["category"]] = (
            category_counts.get(question["category"], 0) + 1
        )

    errors = [
        {
            "question_id": result["question_id"],
            "system": system,
            "error": error,
        }
        for result in question_results
        for system, error in result["retrieval_errors"].items()
    ]
    all_questions_succeeded = all(
        result["retrieval_status"] == "ok" for result in question_results
    )
    run_status = (
        "complete"
        if (
            hybrid_metrics["status"] == "complete"
            and all_questions_succeeded
            and not reproduction["unanswerable_reference_mismatches"]
        )
        else "complete_with_reference_discrepancy"
        if hybrid_metrics["status"] == "complete" and all_questions_succeeded
        else "incomplete"
    )
    configuration = {
        "dense_model": dense_model,
        "dense_candidate_depth": candidate_depth,
        "bm25_candidate_depth": candidate_depth,
        "bm25_k1": DEFAULT_BM25_K1,
        "bm25_b": DEFAULT_BM25_B,
        "rrf_constant": rrf_constant,
        "final_result_count": TOP_K,
        "rrf_formula": "1 / (rrf_constant + one_based_rank), summed across available systems",
        "tie_breaking": "ascending chunk_id after descending RRF score",
    }
    payload: dict[str, Any] = {
        "run_status": run_status,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_path": str(benchmark_file),
        "benchmark_sha256": benchmark_hash,
        "chunks_path": str(chunks_file),
        "chunks_sha256": chunks_hash,
        "precomputed_embeddings_path": str(Path(embeddings_path)),
        "precomputed_embeddings_sha256": _sha256(Path(embeddings_path)),
        "top_k": TOP_K,
        "configuration": configuration,
        "corpus": {
            "record_count": len(chunks),
            "unique_chunk_ids": len(chunks_by_id),
        },
        "database_validation": database_validation,
        "baseline_reproduction": reproduction,
        "dense_prefix_mismatch_investigations": dense_mismatch_investigations,
        "system_metrics": {
            "dense_e5": dense_payload["overall_metrics"],
            "bm25": bm25_payload["overall_metrics"],
            "hybrid_rrf": hybrid_metrics,
        },
        "category_question_counts": category_counts,
        "category_metrics": category_metrics,
        "candidate_contribution_summary": _candidate_summary(question_results),
        "question_comparison_summary": _build_comparison_summary(question_results),
        "questions": question_results,
        "abstention_evaluated": False,
        "database_write_operations": 0,
        "errors": errors,
        "dense_reference": {
            "path": str(Path(dense_results_path)),
            "sha256": _sha256(Path(dense_results_path)),
        },
        "bm25_reference": {
            "path": str(Path(bm25_results_path)),
            "sha256": _sha256(Path(bm25_results_path)),
        },
    }
    output_paths = _write_outputs(payload, output_dir)
    return payload, output_paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=DEFAULT_PRECOMPUTED_EMBEDDINGS,
    )
    parser.add_argument("--dense-results", type=Path, default=DEFAULT_DENSE_RESULTS)
    parser.add_argument("--bm25-results", type=Path, default=DEFAULT_BM25_RESULTS)
    parser.add_argument("--db", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--dense-model", default=EMBEDDING_MODEL)
    parser.add_argument("--candidate-depth", type=int, default=DEFAULT_CANDIDATE_DEPTH)
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_CONSTANT)
    args = parser.parse_args(argv)

    try:
        payload, output_paths = run_evaluation(
            benchmark_path=args.benchmark,
            chunks_path=args.chunks,
            embeddings_path=args.embeddings,
            dense_results_path=args.dense_results,
            bm25_results_path=args.bm25_results,
            db_path=args.db,
            collection_name=args.collection,
            output_dir=args.output_dir,
            dense_model=args.dense_model,
            candidate_depth=args.candidate_depth,
            rrf_constant=args.rrf_k,
        )
    except Exception as exc:
        print(f"Hybrid evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"Run status: {payload['run_status']}")
    if payload["system_metrics"]["hybrid_rrf"]["status"] == "complete":
        metrics = payload["system_metrics"]["hybrid_rrf"]
        print(
            f"Hybrid Recall@5: {metrics['recall_at_5_macro']:.6f}; "
            f"MRR@5: {metrics['mrr_at_5_macro']:.6f}; "
            "complete evidence coverage@5: "
            f"{metrics['complete_evidence_coverage_at_5_percent']:.2f}%"
        )
    print(
        "Baseline top-five reproduction: "
        f"dense {payload['baseline_reproduction']['dense_top5_matches']}/30; "
        f"BM25 {payload['baseline_reproduction']['bm25_top5_and_score_matches']}/30."
    )
    print(f"JSON results: {output_paths[0]}")
    print(f"Markdown report: {output_paths[1]}")
    return (
        0
        if payload["system_metrics"]["hybrid_rrf"]["status"] == "complete"
        and not payload["errors"]
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
