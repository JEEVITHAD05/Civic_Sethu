"""Rank-only Reciprocal Rank Fusion for independent CivicSaathi retrievers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


def _validate_integer(value: int, name: str, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer greater than or equal to {minimum}.")


def _validate_candidates(
    results: Sequence[Mapping[str, Any]],
    system_name: str,
) -> None:
    if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
        raise TypeError(f"{system_name} results must be a sequence of mappings.")
    seen_ids: set[str] = set()
    for rank, result in enumerate(results, start=1):
        if not isinstance(result, Mapping):
            raise TypeError(
                f"{system_name} result at position {rank} must be a mapping."
            )
        chunk_id = result.get("chunk_id")
        text = result.get("text")
        metadata = result.get("metadata")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(
                f"{system_name} result at position {rank} has no valid chunk_id."
            )
        if chunk_id in seen_ids:
            raise ValueError(f"Duplicate {system_name} candidate ID: {chunk_id}")
        seen_ids.add(chunk_id)
        if not isinstance(text, str):
            raise ValueError(
                f"{system_name} candidate {chunk_id} has no string text."
            )
        if not isinstance(metadata, Mapping):
            raise ValueError(
                f"{system_name} candidate {chunk_id} has no metadata mapping."
            )
        if not all(isinstance(key, str) for key in metadata):
            raise ValueError(
                f"{system_name} candidate {chunk_id} metadata keys must be strings."
            )


def reciprocal_rank_fusion(
    dense_results: Sequence[Mapping[str, Any]],
    bm25_results: Sequence[Mapping[str, Any]],
    *,
    candidate_depth: int = 20,
    rrf_constant: int = 60,
    final_k: int = 5,
) -> list[dict[str, Any]]:
    """Fuse ranked candidates using only reciprocal ranks.

    Candidate list position is the one-based rank. Raw similarity, distance, and
    BM25 scores are deliberately ignored. Equal RRF scores are ordered by chunk ID.
    """
    _validate_integer(candidate_depth, "candidate_depth", minimum=1)
    _validate_integer(rrf_constant, "rrf_constant", minimum=0)
    _validate_integer(final_k, "final_k", minimum=1)
    _validate_candidates(dense_results, "dense")
    _validate_candidates(bm25_results, "BM25")

    fused_by_id: dict[str, dict[str, Any]] = {}
    for system_name, candidates in (
        ("dense", dense_results),
        ("bm25", bm25_results),
    ):
        for rank, candidate in enumerate(candidates[:candidate_depth], start=1):
            chunk_id = candidate["chunk_id"]
            text = candidate["text"]
            metadata = dict(candidate["metadata"])
            fused = fused_by_id.get(chunk_id)
            if fused is None:
                fused = {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": metadata,
                    "dense_rank": None,
                    "bm25_rank": None,
                    "dense_rrf_contribution": 0.0,
                    "bm25_rrf_contribution": 0.0,
                }
                fused_by_id[chunk_id] = fused
            elif fused["text"] != text or fused["metadata"] != metadata:
                raise ValueError(
                    f"Candidate data differs between systems for chunk {chunk_id}."
                )

            contribution = 1.0 / (rrf_constant + rank)
            fused[f"{system_name}_rank"] = rank
            fused[f"{system_name}_rrf_contribution"] = contribution

    ranked = list(fused_by_id.values())
    for candidate in ranked:
        candidate["rrf_score"] = (
            candidate["dense_rrf_contribution"]
            + candidate["bm25_rrf_contribution"]
        )
        if not math.isfinite(candidate["rrf_score"]):
            raise ValueError(
                f"Non-finite RRF score for chunk {candidate['chunk_id']}."
            )
        candidate["retrieval_sources"] = [
            source
            for source, rank_key in (
                ("dense", "dense_rank"),
                ("bm25", "bm25_rank"),
            )
            if candidate[rank_key] is not None
        ]
        metadata = candidate["metadata"]
        for field in ("source_file", "page_number", "document_title"):
            if field in metadata:
                candidate[field] = metadata[field]

    ranked.sort(key=lambda candidate: (-candidate["rrf_score"], candidate["chunk_id"]))
    results = ranked[:final_k]
    for rank, candidate in enumerate(results, start=1):
        candidate["rank"] = rank
    return results
