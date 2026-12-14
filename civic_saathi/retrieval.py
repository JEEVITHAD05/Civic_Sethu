"""Multilingual PDF-chunk retrieval using FastEmbed and persistent ChromaDB.

Multilingual E5 supports English and Kannada, but romanized Kannada (Kanglish)
is not normalized or guaranteed to retrieve reliably.
"""

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence, TypedDict

import chromadb
from fastembed import TextEmbedding

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHUNKS_FILE = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
DEFAULT_EMBEDDINGS_FILE = (
    PROJECT_ROOT / "data" / "processed" / "civic_saathi_embeddings.jsonl"
)
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"
DEFAULT_COLLECTION_NAME = "civic_saathi_laws"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"

MetadataValue = str | int | float | bool


class ChunkRecord(TypedDict):
    id: str
    text: str
    metadata: dict[str, MetadataValue]


class RetrievalError(Exception):
    """Raised when embedding, indexing, or retrieval cannot be completed."""


class ChunkLoadError(RetrievalError):
    """Raised when processed chunk data is missing or invalid."""


class EmbeddingError(RetrievalError):
    """Raised when FastEmbed cannot load a model or generate embeddings."""


class VectorStoreError(RetrievalError):
    """Raised when ChromaDB cannot access or update its persistent store."""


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

    clean_metadata: dict[str, MetadataValue] = {}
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
    title = clean_metadata.get("document_title")
    if title is not None and not isinstance(title, str):
        raise ChunkLoadError(
            f"Invalid chunk at {location}: metadata 'document_title' must be a string."
        )

    return {"id": chunk_id, "text": text, "metadata": clean_metadata}


def load_processed_chunks(
    jsonl_path: str | Path = DEFAULT_CHUNKS_FILE,
) -> list[ChunkRecord]:
    """Load and validate the JSONL records written by the PDF ingestion module."""
    path = Path(jsonl_path)
    if not path.is_file():
        raise ChunkLoadError(f"Processed chunks file not found: {path}")

    chunks: list[ChunkRecord] = []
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
                chunks.append(_validate_chunk(value, f"'{path}' line {line_number}"))
    except OSError as exc:
        raise ChunkLoadError(f"Could not read processed chunks file '{path}': {exc}") from exc
    return chunks


@lru_cache(maxsize=2)
def _load_embedding_model(model_name: str) -> TextEmbedding:
    """Load a cached model only after confirming FastEmbed supports its name."""
    try:
        supported_models = TextEmbedding.list_supported_models()
        if not any(model.get("model") == model_name for model in supported_models):
            raise EmbeddingError(
                f"Model '{model_name}' is not listed as supported by this FastEmbed version."
            )
        return TextEmbedding(model_name=model_name)
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingError(
            f"Could not load embedding model '{model_name}'. Check model availability "
            f"and download access: {exc}"
        ) from exc


def generate_embeddings(
    texts: Sequence[str],
    *,
    is_query: bool = False,
    model_name: str = EMBEDDING_MODEL,
    embedder: Any = None,
) -> list[list[float]]:
    """Generate E5 query or passage vectors; an embedder can be injected for tests."""
    if not texts:
        return []
    prefix = "query: " if is_query else "passage: "
    prefixed_texts = [f"{prefix}{text}" for text in texts]
    try:
        model = embedder if embedder is not None else _load_embedding_model(model_name)
        embeddings = [
            [float(value) for value in vector]
            for vector in model.embed(prefixed_texts)
        ]
    except Exception as exc:
        if isinstance(exc, EmbeddingError):
            raise
        raise EmbeddingError(
            f"Could not generate embeddings with '{model_name}': {exc}"
        ) from exc

    if len(embeddings) != len(texts) or any(not vector for vector in embeddings):
        raise EmbeddingError("The embedding model returned an empty or incomplete result.")
    dimensions = len(embeddings[0])
    if any(len(vector) != dimensions for vector in embeddings):
        raise EmbeddingError("The embedding model returned vectors with inconsistent sizes.")
    if any(not math.isfinite(value) for vector in embeddings for value in vector):
        raise EmbeddingError("The embedding model returned a non-finite value.")
    return embeddings


def get_collection(
    db_path: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Any:
    """Open or create the persistent cosine-distance collection."""
    try:
        client = chromadb.PersistentClient(path=str(db_path))
        return client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception as exc:
        raise VectorStoreError(f"Could not open ChromaDB collection '{collection_name}': {exc}") from exc


def index_chunks(
    chunks: Sequence[object],
    *,
    db_path: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL,
    embedder: Any = None,
) -> int:
    """Upsert chunks by stable ID, updating existing records rather than duplicating them."""
    chunks_by_id: dict[str, ChunkRecord] = {}
    for index, chunk in enumerate(chunks, start=1):
        record = _validate_chunk(chunk, f"item {index}")
        chunks_by_id[record["id"]] = record

    records = list(chunks_by_id.values())
    if not records:
        return 0

    embeddings = generate_embeddings(
        [record["text"] for record in records],
        model_name=model_name,
        embedder=embedder,
    )
    collection = get_collection(db_path, collection_name)
    try:
        collection.upsert(
            ids=[record["id"] for record in records],
            documents=[record["text"] for record in records],
            metadatas=[record["metadata"] for record in records],
            embeddings=embeddings,
        )
    except Exception as exc:
        raise VectorStoreError(f"Could not index chunks in '{collection_name}': {exc}") from exc
    return len(records)


def index_processed_chunks(
    jsonl_path: str | Path = DEFAULT_CHUNKS_FILE,
    *,
    db_path: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL,
    embedder: Any = None,
) -> int:
    """Load the ingestion JSONL file and add or update all its chunks."""
    chunks = load_processed_chunks(jsonl_path)
    return index_chunks(
        chunks,
        db_path=db_path,
        collection_name=collection_name,
        model_name=model_name,
        embedder=embedder,
    )


def search(
    question: str,
    *,
    db_path: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = 5,
    model_name: str = EMBEDDING_MODEL,
    embedder: Any = None,
) -> list[dict[str, str | int | float]]:
    """Return matching passages and their source details, ordered by distance."""
    if not question.strip():
        raise ValueError("question must not be empty.")
    if top_k < 1:
        raise ValueError("top_k must be at least one.")

    collection = get_collection(db_path, collection_name)
    try:
        count = collection.count()
    except Exception as exc:
        raise VectorStoreError(f"Could not count chunks in '{collection_name}': {exc}") from exc
    if count == 0:
        return []

    query_embedding = generate_embeddings(
        [question],
        is_query=True,
        model_name=model_name,
        embedder=embedder,
    )[0]
    try:
        result = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        raise VectorStoreError(f"Could not search ChromaDB collection '{collection_name}': {exc}") from exc

    ids = result["ids"][0]
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]
    passages: list[dict[str, str | int | float]] = []
    for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
        if text is None or metadata is None or distance is None:
            continue
        passage: dict[str, str | int | float] = {
            "chunk_id": chunk_id,
            "text": text,
            "source_file": str(metadata["source_file"]),
            "page_number": int(metadata["page_number"]),
            "distance": float(distance),
        }
        title = metadata.get("document_title")
        if isinstance(title, str):
            passage["document_title"] = title
        passages.append(passage)
    return passages

def import_precomputed_embeddings(
    embeddings_path: str | Path = DEFAULT_EMBEDDINGS_FILE,
    *,
    db_path: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    expected_dimensions: int = 1024,
    batch_size: int = 100,
) -> int:
    """
    Import externally generated embeddings into persistent ChromaDB.

    Does not load FastEmbed or generate any new embeddings.
    Validates records before inserting them using stable chunk IDs.
    """

    path = Path(embeddings_path)

    if not path.is_file():
        raise ChunkLoadError(
            f"Precomputed embeddings file not found: {path}"
        )

    if (
        isinstance(expected_dimensions, bool)
        or not isinstance(expected_dimensions, int)
        or expected_dimensions < 1
    ):
        raise ValueError("expected_dimensions must be positive.")

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be positive.")

    records = []
    seen_ids = set()

    # --------------------------------------------------------
    # 1. READ AND VALIDATE JSONL
    # --------------------------------------------------------

    try:
        with path.open("r", encoding="utf-8") as input_file:

            for line_number, line in enumerate(input_file, start=1):

                if not line.strip():
                    continue

                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ChunkLoadError(
                        f"Invalid JSON in '{path}' on line "
                        f"{line_number}: {exc.msg}."
                    ) from exc

                if not isinstance(value, dict):
                    raise ChunkLoadError(
                        f"Invalid record on line {line_number}."
                    )

                # Reuse the existing chunk validation.
                chunk = _validate_chunk(
                    {
                        "id": value.get("id"),
                        "text": value.get("text"),
                        "metadata": value.get("metadata"),
                    },
                    f"'{path}' line {line_number}",
                )

                chunk_id = chunk["id"]

                if chunk_id in seen_ids:
                    raise ChunkLoadError(
                        f"Duplicate chunk ID on line {line_number}: "
                        f"{chunk_id}"
                    )

                seen_ids.add(chunk_id)

                # Validate embedding.
                raw_embedding = value.get("embedding")

                if not isinstance(raw_embedding, list):
                    raise EmbeddingError(
                        f"Missing or invalid embedding on line "
                        f"{line_number}."
                    )

                if len(raw_embedding) != expected_dimensions:
                    raise EmbeddingError(
                        f"Expected {expected_dimensions} dimensions "
                        f"on line {line_number}, got "
                        f"{len(raw_embedding)}."
                    )

                vector = []

                for item in raw_embedding:

                    if isinstance(item, bool) or not isinstance(
                        item, (int, float)
                    ):
                        raise EmbeddingError(
                            f"Non-numeric embedding value on "
                            f"line {line_number}."
                        )

                    try:
                        number = float(item)
                    except (OverflowError, ValueError) as exc:
                        raise EmbeddingError(
                            f"Invalid embedding value on line {line_number}."
                        ) from exc

                    if not math.isfinite(number):
                        raise EmbeddingError(
                            f"Non-finite embedding value on "
                            f"line {line_number}."
                        )

                    vector.append(number)

                records.append({
                    "id": chunk["id"],
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    "embedding": vector,
                })

    except OSError as exc:
        raise ChunkLoadError(
            f"Could not read embeddings file '{path}': {exc}"
        ) from exc

    if not records:
        return 0

    # --------------------------------------------------------
    # 2. OPEN EXISTING CHROMADB COLLECTION
    # --------------------------------------------------------

    collection = get_collection(db_path, collection_name)

    # --------------------------------------------------------
    # 3. UPSERT IN BATCHES
    # --------------------------------------------------------

    imported = 0

    try:
        for start in range(0, len(records), batch_size):

            batch = records[start:start + batch_size]

            collection.upsert(
                ids=[record["id"] for record in batch],
                documents=[record["text"] for record in batch],
                metadatas=[record["metadata"] for record in batch],
                embeddings=[
                    record["embedding"] for record in batch
                ],
            )

            imported += len(batch)

    except Exception as exc:
        raise VectorStoreError(
            f"Could not import precomputed embeddings "
            f"into '{collection_name}': {exc}"
        ) from exc

    return imported
