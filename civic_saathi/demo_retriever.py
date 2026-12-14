from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from civic_saathi.hybrid_retrieval import reciprocal_rank_fusion
from civic_saathi.lexical_retrieval import (
    BM25Index,
    ChunkLoadError,
    DEFAULT_CHUNKS_FILE,
    load_processed_chunks,
)

_LOGGER = logging.getLogger(__name__)
_BGE_M3_INDEX_FILE = "demo1_bge_m3_index.npz"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEMO1_PACKAGE_DIR = PROJECT_ROOT / "data" / "processed"
_DEMO1_REQUIRED_FILES = (
    "demo1_evidence_dataset_v2.jsonl",
    "demo1_bm25_index.json",
    "demo1_dense_passages.jsonl",
    "demo1_dense_index.npz",
    "demo1_retrieval_manifest.json",
    "demo1_checksums.json",
)
_DEMO1_CHECKSUMMED_FILES = {
    "demo1_evidence_dataset_v2.jsonl",
    "demo1_bm25_index.json",
    "demo1_dense_passages.jsonl",
    "demo1_dense_index.npz",
}


def _validate_demo1_record(value: object, location: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ChunkLoadError(f"Invalid Demo 1 evidence at {location}: expected an object.")

    required_strings = (
        "chunk_id",
        "record_type",
        "document_title",
        "source_file",
        "text",
        "verification_status",
        "language",
    )
    for field in required_strings:
        if not isinstance(value.get(field), str) or not value[field].strip():
            raise ChunkLoadError(
                f"Invalid Demo 1 evidence at {location}: '{field}' must be a non-empty string."
            )

    section_number = value.get("section_number")
    if section_number is not None and (
        not isinstance(section_number, str) or not section_number.strip()
    ):
        raise ChunkLoadError(
            f"Invalid Demo 1 evidence at {location}: 'section_number' must be a non-empty string when present."
        )

    pages = value.get("source_pdf_pages")
    if (
        not isinstance(pages, list)
        or not pages
        or any(
            isinstance(page, bool) or not isinstance(page, int) or page < 1
            for page in pages
        )
    ):
        raise ChunkLoadError(
            f"Invalid Demo 1 evidence at {location}: 'source_pdf_pages' must contain positive integers."
        )

    return value


def load_demo1_evidence_dataset(
    path: str | Path = DEFAULT_DEMO1_PACKAGE_DIR / "demo1_evidence_dataset_v2.jsonl",
) -> list[dict[str, Any]]:
    """Load parent-level Demo 1 evidence records from JSONL."""
    source = Path(path)
    if not source.is_file():
        raise ChunkLoadError(f"Demo 1 evidence file not found: {source}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    try:
        with source.open("r", encoding="utf-8") as input_file:
            for line_number, line in enumerate(input_file, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ChunkLoadError(
                        f"Invalid JSON in '{source}' on line {line_number}: {exc.msg}."
                    ) from exc
                record = _validate_demo1_record(value, f"'{source}' line {line_number}")
                if record["chunk_id"] in seen_ids:
                    raise ChunkLoadError(
                        f"Duplicate Demo 1 evidence ID on line {line_number}: {record['chunk_id']}"
                    )
                seen_ids.add(record["chunk_id"])
                records.append(record)
    except OSError as exc:
        raise ChunkLoadError(f"Could not read Demo 1 evidence file '{source}': {exc}") from exc
    return records


def _verify_demo1_package(package_dir: str | Path) -> dict[str, Path]:
    directory = Path(package_dir)
    paths = {name: directory / name for name in _DEMO1_REQUIRED_FILES}
    for name, path in paths.items():
        if not path.is_file():
            raise ChunkLoadError(f"Demo 1 package file not found: {path}")

    checksum_path = paths["demo1_checksums.json"]
    try:
        checksums = json.loads(checksum_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ChunkLoadError(
            f"Could not read Demo 1 checksums file '{checksum_path}'."
        ) from exc
    if not isinstance(checksums, dict) or set(checksums) != _DEMO1_CHECKSUMMED_FILES:
        raise ChunkLoadError(
            "Demo 1 checksums must cover the evidence, BM25, dense passage, and dense index files."
        )

    for name, expected in checksums.items():
        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in expected)
        ):
            raise ChunkLoadError(f"Invalid SHA-256 checksum for Demo 1 file '{name}'.")
        try:
            actual = hashlib.sha256(paths[name].read_bytes()).hexdigest()
        except OSError as exc:
            raise ChunkLoadError(f"Could not hash Demo 1 file '{paths[name]}'.") from exc
        if actual.casefold() != expected.casefold():
            raise ChunkLoadError(f"SHA-256 checksum mismatch for Demo 1 file '{name}'.")
    return paths


def _load_bge_m3_dense_index(
    directory: Path,
    valid_parent_ids: set[str],
) -> tuple[list[str], np.ndarray] | tuple[None, None]:
    """Load precomputed BGE-M3 passage vectors if present and aligned."""
    passages_path = directory / "demo1_dense_passages.jsonl"
    index_path = directory / _BGE_M3_INDEX_FILE
    if not passages_path.is_file() or not index_path.is_file():
        return None, None
    try:
        passages = [
            json.loads(line)
            for line in passages_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        passage_ids = [str(item["passage_id"]) for item in passages]
        parent_ids = [str(item["parent_id"]) for item in passages]
        if any(pid not in valid_parent_ids for pid in parent_ids):
            return None, None

        with np.load(index_path, allow_pickle=False) as payload:
            if "embeddings" not in payload or "passage_ids" not in payload:
                return None, None
            loaded_ids = [str(item) for item in payload["passage_ids"].tolist()]
            embeddings = np.asarray(payload["embeddings"], dtype=np.float32)

        if loaded_ids != passage_ids or embeddings.ndim != 2:
            return None, None
        if embeddings.shape[0] != len(parent_ids) or embeddings.shape[1] < 1:
            return None, None
        if not np.all(np.isfinite(embeddings)):
            return None, None
        return parent_ids, embeddings
    except Exception as exc:
        _LOGGER.warning("Could not load BGE-M3 dense index: exception_type=%s", type(exc).__name__)
        return None, None


class DemoRetriever:
    def __init__(self, chunks_path: str | Path | None = None) -> None:
        source = Path(chunks_path) if chunks_path else DEFAULT_CHUNKS_FILE
        chunks = load_processed_chunks(source) if source.is_file() else []
        self.index = BM25Index(chunks)
        self._citation_metadata_by_id: dict[str, dict[str, Any]] = {}
        self._dense_parent_ids: list[str] | None = None
        self._dense_embeddings: np.ndarray | None = None

    @classmethod
    def from_demo1(
        cls,
        package_dir: str | Path = DEFAULT_DEMO1_PACKAGE_DIR,
    ) -> DemoRetriever:
        """Load the verified Demo 1 package and its precomputed BM25 statistics."""
        paths = _verify_demo1_package(package_dir)
        evidence = load_demo1_evidence_dataset(paths["demo1_evidence_dataset_v2.jsonl"])

        index_path = paths["demo1_bm25_index.json"]
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ChunkLoadError(f"Could not read Demo 1 BM25 index '{index_path}'.") from exc
        if not isinstance(payload, dict):
            raise ChunkLoadError("The Demo 1 BM25 index must be a JSON object.")
        if payload.get("index_type") != "BM25" or payload.get("index_version") != "1.0":
            raise ChunkLoadError("Unsupported Demo 1 BM25 index type or version.")
        if payload.get("documents") != evidence:
            raise ChunkLoadError(
                "The Demo 1 BM25 documents do not match the evidence dataset."
            )
        if payload.get("document_count") != len(evidence):
            raise ChunkLoadError(
                "The Demo 1 BM25 document count does not match the evidence dataset."
            )

        parameters = payload.get("parameters")
        if not isinstance(parameters, dict):
            raise ChunkLoadError("The Demo 1 BM25 parameters must be an object.")
        chunks: list[dict[str, Any]] = []
        citation_metadata_by_id: dict[str, dict[str, Any]] = {}
        for record in evidence:
            pages = list(record["source_pdf_pages"])
            metadata = {
                key: value
                for key, value in record.items()
                if key not in {"chunk_id", "text"}
            }
            metadata["page_number"] = pages[0]
            metadata["source_verification"] = record["verification_status"]
            if "section_number" in record:
                metadata["section"] = record["section_number"]

            index_metadata = {
                key: value
                for key, value in metadata.items()
                if isinstance(value, (str, int, float, bool))
            }
            chunks.append(
                {
                    "id": record["chunk_id"],
                    "text": record["text"],
                    "metadata": index_metadata,
                }
            )
            citation_metadata_by_id[record["chunk_id"]] = metadata

        try:
            index = BM25Index.from_precomputed_tokens(
                chunks,
                payload["corpus_tokens"],
                payload["document_frequencies"],
                average_document_length=payload["average_document_length"],
                k1=parameters["k1"],
                b=parameters["b"],
            )
        except KeyError as exc:
            raise ChunkLoadError(
                f"The Demo 1 BM25 index is missing field '{exc.args[0]}'."
            ) from exc

        retriever = cls.__new__(cls)
        retriever.index = index
        retriever._citation_metadata_by_id = citation_metadata_by_id
        dense_parent_ids, dense_embeddings = _load_bge_m3_dense_index(
            Path(package_dir),
            set(citation_metadata_by_id),
        )
        retriever._dense_parent_ids = dense_parent_ids
        retriever._dense_embeddings = dense_embeddings
        return retriever

    @property
    def is_empty(self) -> bool:
        return self.index.is_empty

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        *,
        min_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        if not question.strip():
            raise ValueError("Question must not be empty.")
        if (
            isinstance(min_score, bool)
            or not isinstance(min_score, (int, float))
            or not math.isfinite(min_score)
            or min_score < 0
        ):
            raise ValueError("min_score must be a finite non-negative number.")
        results = self.index.search(question, top_k=top_k)
        for result in results:
            metadata = self._citation_metadata_by_id.get(result["chunk_id"])
            if metadata is not None:
                result["metadata"] = dict(metadata)
                result["source_pdf_pages"] = list(metadata["source_pdf_pages"])
        return [
            result
            for result in results
            if result["bm25_score"] > 0 and result["bm25_score"] >= min_score
        ]

    def _dense_parent_candidates(
        self,
        question: str,
        embed_query_fn: Callable[[str], Sequence[float]],
    ) -> list[dict[str, Any]]:
        if self._dense_embeddings is None or not self._dense_parent_ids:
            raise ValueError("Dense BGE-M3 index is not loaded.")

        raw_vector = embed_query_fn(question)
        query_vec = np.asarray(raw_vector, dtype=np.float32)
        if query_vec.ndim != 1 or query_vec.shape[0] != self._dense_embeddings.shape[1]:
            raise ValueError("Query embedding has unexpected shape.")
        if not np.all(np.isfinite(query_vec)):
            raise ValueError("Query embedding contains non-finite values.")
        norm = float(np.linalg.norm(query_vec))
        if norm <= 0.0:
            raise ValueError("Query embedding has zero norm.")
        query_vec = query_vec / norm

        similarities = (self._dense_embeddings @ query_vec).tolist()
        best_by_parent: dict[str, float] = {}
        for parent_id, score in zip(self._dense_parent_ids, similarities):
            if parent_id not in best_by_parent or score > best_by_parent[parent_id]:
                best_by_parent[parent_id] = float(score)

        # Reuse exact parent text and metadata from BM25 chunks so RRF stays aligned.
        chunk_by_id = {chunk["id"]: chunk for chunk in self.index._chunks}
        ordered = sorted(best_by_parent.items(), key=lambda item: (-item[1], item[0]))
        candidates: list[dict[str, Any]] = []
        for parent_id, dense_score in ordered:
            chunk = chunk_by_id.get(parent_id)
            if chunk is None:
                continue
            metadata = dict(
                self._citation_metadata_by_id.get(parent_id, chunk["metadata"])
            )
            candidates.append(
                {
                    "chunk_id": parent_id,
                    "text": chunk["text"],
                    "metadata": metadata,
                    "dense_score": dense_score,
                }
            )
        return candidates

    def retrieve_hybrid(
        self,
        question: str,
        top_k: int = 5,
        *,
        min_score: float = 0.0,
        embed_query_fn: Callable[[str], Sequence[float]] | None = None,
        candidate_depth: int = 14,
        rrf_constant: int = 60,
    ) -> tuple[list[dict[str, Any]], str]:
        """Fuse BM25 and precomputed BGE-M3 dense candidates via RRF, falling back to BM25."""
        bm25_depth = max(top_k, candidate_depth)
        bm25_candidates = self.retrieve(question, top_k=bm25_depth, min_score=min_score)
        if (
            embed_query_fn is None
            or self._dense_embeddings is None
            or not self._dense_parent_ids
        ):
            return bm25_candidates[:top_k], "bm25_fallback"

        try:
            dense_candidates = self._dense_parent_candidates(question, embed_query_fn)
            fused = reciprocal_rank_fusion(
                dense_candidates,
                bm25_candidates,
                candidate_depth=max(len(dense_candidates), len(bm25_candidates), 1),
                rrf_constant=rrf_constant,
                final_k=top_k,
            )
            for result in fused:
                metadata = result.get("metadata")
                if isinstance(metadata, Mapping) and "source_pdf_pages" in metadata:
                    result["source_pdf_pages"] = list(metadata["source_pdf_pages"])
            return fused, "hybrid_rrf"
        except Exception as exc:
            _LOGGER.warning(
                "Hybrid dense retrieval unavailable; falling back to BM25: exception_type=%s",
                type(exc).__name__,
            )
            return bm25_candidates[:top_k], "bm25_fallback"
