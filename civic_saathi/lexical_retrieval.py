"""Dependency-free BM25 lexical retrieval over processed CivicSaathi chunks."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence, TypedDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHUNKS_FILE = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"

_SECTION_REFERENCE_PATTERN = re.compile(
    r"\d+[a-z]?(?:\s*\(\s*[a-z0-9]+\s*\))+",
    re.IGNORECASE,
)
_REFERENCE_PART_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)


class ChunkRecord(TypedDict):
    id: str
    text: str
    metadata: dict[str, str | int | float | bool]


class ChunkLoadError(ValueError):
    """Raised when a processed chunk record is missing or invalid."""


def _validate_bm25_parameters(k1: float, b: float) -> tuple[float, float]:
    if isinstance(k1, bool) or not isinstance(k1, (int, float)):
        raise ValueError("k1 must be a finite number greater than zero.")
    if not math.isfinite(float(k1)) or k1 <= 0:
        raise ValueError("k1 must be a finite number greater than zero.")
    if isinstance(b, bool) or not isinstance(b, (int, float)):
        raise ValueError("b must be a finite number between zero and one.")
    if not math.isfinite(float(b)) or not 0 <= b <= 1:
        raise ValueError("b must be a finite number between zero and one.")
    return float(k1), float(b)


def tokenize(text: str) -> list[str]:
    """Tokenize Unicode words while retaining legal references and numbers.

    A reference such as ``95(1)(a)`` emits both the normalized full reference
    and its components. No stop words or numeric tokens are discarded.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    normalized = text.casefold()
    tokens: list[str] = []
    position = 0
    while position < len(normalized):
        character = normalized[position]
        category = unicodedata.category(character)
        if character.isdigit():
            reference = _SECTION_REFERENCE_PATTERN.match(normalized, position)
            preceding = normalized[position - 1] if position else ""
            preceding_category = unicodedata.category(preceding) if preceding else ""
            if reference is not None and not (
                preceding_category[0:1] in {"L", "N", "M"} or preceding == "_"
            ):
                token = re.sub(r"\s+", "", reference.group())
                tokens.append(token)
                tokens.extend(_REFERENCE_PART_PATTERN.findall(token))
                position = reference.end()
                continue

        if category[0:1] in {"L", "N"}:
            start = position
            position += 1
            while position < len(normalized):
                next_category = unicodedata.category(normalized[position])
                if next_category[0:1] in {"L", "N", "M"}:
                    position += 1
                else:
                    break
            tokens.append(normalized[start:position])
            continue
        position += 1
    return tokens


def _validate_chunk(value: object, location: str) -> ChunkRecord:
    if not isinstance(value, dict):
        raise ChunkLoadError(f"Invalid chunk at {location}: expected a JSON object.")

    chunk_id = value.get("id")
    text = value.get("text")
    metadata = value.get("metadata")
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ChunkLoadError(f"Invalid chunk at {location}: 'id' must be a non-empty string.")
    if not isinstance(text, str) or not text.strip():
        raise ChunkLoadError(f"Invalid chunk at {location}: 'text' must be a non-empty string.")
    if not isinstance(metadata, dict):
        raise ChunkLoadError(f"Invalid chunk at {location}: 'metadata' must be an object.")

    clean_metadata: dict[str, str | int | float | bool] = {}
    for key, item in metadata.items():
        if not isinstance(key, str) or not isinstance(item, (str, int, float, bool)):
            raise ChunkLoadError(
                f"Invalid chunk at {location}: metadata values must be strings, "
                "numbers, or booleans."
            )
        if isinstance(item, float) and not math.isfinite(item):
            raise ChunkLoadError(f"Invalid chunk at {location}: metadata numbers must be finite.")
        clean_metadata[key] = item

    source_file = clean_metadata.get("source_file")
    page_number = clean_metadata.get("page_number")
    if not isinstance(source_file, str) or not source_file.strip():
        raise ChunkLoadError(
            f"Invalid chunk at {location}: metadata needs a non-empty 'source_file'."
        )
    if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 1:
        raise ChunkLoadError(
            f"Invalid chunk at {location}: metadata 'page_number' must be a positive integer."
        )

    return {"id": chunk_id, "text": text, "metadata": clean_metadata}


def load_processed_chunks(
    jsonl_path: str | Path = DEFAULT_CHUNKS_FILE,
) -> list[ChunkRecord]:
    """Load chunk records from the existing processed JSONL file."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise ChunkLoadError(f"Processed chunks file not found: {path}")

    chunks: list[ChunkRecord] = []
    seen_ids: set[str] = set()
    try:
        with path.open("r", encoding="utf-8") as input_file:
            for line_number, line in enumerate(input_file, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ChunkLoadError(
                        f"Invalid JSON in '{path}' on line {line_number}: {exc.msg}."
                    ) from exc
                chunk = _validate_chunk(value, f"'{path}' line {line_number}")
                if chunk["id"] in seen_ids:
                    raise ChunkLoadError(
                        f"Duplicate chunk ID in '{path}' on line {line_number}: {chunk['id']}"
                    )
                seen_ids.add(chunk["id"])
                chunks.append(chunk)
    except OSError as exc:
        raise ChunkLoadError(f"Could not read processed chunks file '{path}': {exc}") from exc
    return chunks


class BM25Index:
    """In-memory Okapi BM25 index with stable source-order tie breaking."""

    def __init__(
        self,
        chunks: Sequence[Mapping[str, Any]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1, self.b = _validate_bm25_parameters(k1, b)
        self._chunks: list[ChunkRecord] = []
        self._term_frequencies: list[Counter[str]] = []
        self._document_lengths: list[int] = []
        seen_ids: set[str] = set()

        for index, value in enumerate(chunks, start=1):
            chunk = _validate_chunk(dict(value), f"item {index}")
            if chunk["id"] in seen_ids:
                raise ChunkLoadError(f"Duplicate chunk ID: {chunk['id']}")
            seen_ids.add(chunk["id"])
            terms = tokenize(chunk["text"])
            self._chunks.append(chunk)
            self._term_frequencies.append(Counter(terms))
            self._document_lengths.append(len(terms))

        document_count = len(self._chunks)
        self._average_document_length = (
            sum(self._document_lengths) / document_count if document_count else 0.0
        )
        document_frequencies: Counter[str] = Counter()
        for frequencies in self._term_frequencies:
            document_frequencies.update(frequencies.keys())

        self._inverse_document_frequencies = {
            term: math.log(
                1.0 + (document_count - frequency + 0.5) / (frequency + 0.5)
            )
            for term, frequency in document_frequencies.items()
        }

    @classmethod
    def from_precomputed_tokens(
        cls,
        chunks: Sequence[Mapping[str, Any]],
        corpus_tokens: Sequence[Sequence[str]],
        document_frequencies: Mapping[str, int],
        *,
        average_document_length: float,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> BM25Index:
        """Load validated token and corpus statistics without re-tokenizing text."""
        if isinstance(corpus_tokens, (str, bytes)) or not isinstance(
            corpus_tokens, Sequence
        ):
            raise TypeError("corpus_tokens must be a sequence of token sequences.")
        if len(chunks) != len(corpus_tokens):
            raise ChunkLoadError("The tokenized corpus does not match the document count.")
        if not isinstance(document_frequencies, Mapping):
            raise TypeError("document_frequencies must be a mapping.")
        if (
            isinstance(average_document_length, bool)
            or not isinstance(average_document_length, (int, float))
            or not math.isfinite(float(average_document_length))
            or average_document_length < 0
        ):
            raise ValueError("average_document_length must be finite and non-negative.")

        validated_k1, validated_b = _validate_bm25_parameters(k1, b)
        index = cls.__new__(cls)
        index.k1 = validated_k1
        index.b = validated_b
        index._chunks = []
        index._term_frequencies = []
        index._document_lengths = []
        seen_ids: set[str] = set()
        computed_document_frequencies: Counter[str] = Counter()

        for item_number, (value, document_tokens) in enumerate(
            zip(chunks, corpus_tokens), start=1
        ):
            chunk = _validate_chunk(dict(value), f"item {item_number}")
            if chunk["id"] in seen_ids:
                raise ChunkLoadError(f"Duplicate chunk ID: {chunk['id']}")
            seen_ids.add(chunk["id"])
            if isinstance(document_tokens, (str, bytes)) or not isinstance(
                document_tokens, Sequence
            ):
                raise ChunkLoadError(
                    f"Invalid token list for document {chunk['id']}: expected a sequence."
                )
            if any(not isinstance(token, str) or not token for token in document_tokens):
                raise ChunkLoadError(
                    f"Invalid token list for document {chunk['id']}: tokens must be non-empty strings."
                )

            frequencies = Counter(document_tokens)
            index._chunks.append(chunk)
            index._term_frequencies.append(frequencies)
            index._document_lengths.append(len(document_tokens))
            computed_document_frequencies.update(frequencies.keys())

        clean_document_frequencies: dict[str, int] = {}
        document_count = len(index._chunks)
        for term, frequency in document_frequencies.items():
            if (
                not isinstance(term, str)
                or not term
                or isinstance(frequency, bool)
                or not isinstance(frequency, int)
                or not 1 <= frequency <= document_count
            ):
                raise ChunkLoadError("Invalid document frequency in the precomputed index.")
            clean_document_frequencies[term] = frequency
        if clean_document_frequencies != dict(computed_document_frequencies):
            raise ChunkLoadError(
                "The precomputed document frequencies do not match the tokenized corpus."
            )

        computed_average_length = (
            sum(index._document_lengths) / document_count if document_count else 0.0
        )
        if not math.isclose(
            float(average_document_length),
            computed_average_length,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ChunkLoadError(
                "The precomputed average document length does not match the tokenized corpus."
            )
        index._average_document_length = float(average_document_length)
        index._inverse_document_frequencies = {
            term: math.log(
                1.0 + (document_count - frequency + 0.5) / (frequency + 0.5)
            )
            for term, frequency in clean_document_frequencies.items()
        }
        return index

    @property
    def is_empty(self) -> bool:
        return not self._chunks

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: str | Path = DEFAULT_CHUNKS_FILE,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> BM25Index:
        """Load and index processed chunks from JSONL."""
        return cls(load_processed_chunks(jsonl_path), k1=k1, b=b)

    def search(self, query: str, *, top_k: int = 5) -> list[dict[str, Any]]:
        """Return the highest-scoring chunks; ties preserve JSONL order."""
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        query_terms = tokenize(query)
        if not query_terms or not self._chunks:
            return []

        scores: list[float] = []
        average_length = self._average_document_length
        for frequencies, document_length in zip(
            self._term_frequencies, self._document_lengths
        ):
            score = 0.0
            for term in query_terms:
                term_frequency = frequencies.get(term, 0)
                inverse_document_frequency = self._inverse_document_frequencies.get(term)
                if not term_frequency or inverse_document_frequency is None:
                    continue
                if average_length == 0:
                    continue
                length_normalization = self.k1 * (
                    1.0 - self.b + self.b * document_length / average_length
                )
                score += inverse_document_frequency * (
                    term_frequency * (self.k1 + 1.0)
                    / (term_frequency + length_normalization)
                )
            scores.append(score)

        ranked_indexes = sorted(
            range(len(self._chunks)),
            key=lambda index: (-scores[index], index),
        )[:top_k]
        results: list[dict[str, Any]] = []
        for rank, index in enumerate(ranked_indexes, start=1):
            chunk = self._chunks[index]
            metadata = dict(chunk["metadata"])
            result: dict[str, Any] = {
                "chunk_id": chunk["id"],
                "text": chunk["text"],
                "metadata": metadata,
                "source_file": metadata["source_file"],
                "page_number": metadata["page_number"],
                "rank": rank,
                "bm25_score": scores[index],
            }
            if isinstance(metadata.get("document_title"), str):
                result["document_title"] = metadata["document_title"]
            results.append(result)
        return results
