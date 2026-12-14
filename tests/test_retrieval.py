import json

import chromadb
import pytest

from civic_saathi.retrieval import (
    ChunkLoadError,
    EmbeddingError,
    import_precomputed_embeddings,
    index_chunks,
    load_processed_chunks,
    search,
)


class KeywordEmbedder:
    def __init__(self):
        self.inputs = []

    def embed(self, texts):
        for text in texts:
            self.inputs.append(text)
            content = text.split(": ", 1)[1].lower()
            if "water" in content or "ನೀರು" in content:
                yield [1.0, 0.0]
            else:
                yield [0.0, 1.0]


class BrokenEmbedder:
    def embed(self, texts):
        raise RuntimeError("model failed")


def make_chunk(chunk_id, text, source_file="law.pdf", page_number=3, title="Water Act"):
    return {
        "id": chunk_id,
        "text": text,
        "metadata": {
            "source_file": source_file,
            "page_number": page_number,
            "document_title": title,
            "chunk_number": 1,
        },
    }


def make_embedding_record(chunk_id, text, embedding, **chunk_options):
    return {
        **make_chunk(chunk_id, text, **chunk_options),
        "embedding": embedding,
    }


def write_embedding_records(path, records):
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def test_loads_processed_jsonl_and_preserves_metadata(tmp_path):
    chunk = make_chunk("law.pdf:page-3:chunk-1", "Water connection details.")
    jsonl_path = tmp_path / "chunks.jsonl"
    jsonl_path.write_text(json.dumps(chunk) + "\n", encoding="utf-8")

    assert load_processed_chunks(jsonl_path) == [chunk]


def test_missing_or_invalid_jsonl_has_clear_errors(tmp_path):
    with pytest.raises(ChunkLoadError, match="not found"):
        load_processed_chunks(tmp_path / "missing.jsonl")

    invalid_path = tmp_path / "invalid.jsonl"
    invalid_path.write_text(
        '{"id": "missing fields", "text": "a passage", "metadata": {}}\n',
        encoding="utf-8",
    )
    with pytest.raises(ChunkLoadError, match="source_file"):
        load_processed_chunks(invalid_path)


def test_upsert_prevents_duplicates_and_updates_existing_chunk(tmp_path):
    embedder = KeywordEmbedder()
    original = make_chunk("law.pdf:page-3:chunk-1", "Water connection details.")
    updated = make_chunk(
        "law.pdf:page-3:chunk-1",
        "Water permit application instructions.",
        page_number=4,
        title="Updated Water Act",
    )

    assert index_chunks([original], db_path=tmp_path, embedder=embedder) == 1
    assert index_chunks([updated], db_path=tmp_path, embedder=embedder) == 1
    client = chromadb.PersistentClient(path=str(tmp_path))
    collection = client.get_collection("civic_saathi_laws")

    assert collection.count() == 1
    stored = collection.get(include=["documents", "metadatas"])
    assert stored["documents"] == ["Water permit application instructions."]
    assert stored["metadatas"][0]["page_number"] == 4
    assert stored["metadatas"][0]["document_title"] == "Updated Water Act"


def test_search_returns_matching_passage_and_source_metadata(tmp_path):
    embedder = KeywordEmbedder()
    chunks = [
        make_chunk("law.pdf:page-3:chunk-1", "Water connection details."),
        make_chunk(
            "rules.pdf:page-8:chunk-1",
            "Pension eligibility rules.",
            source_file="rules.pdf",
            page_number=8,
            title="Pension Rules",
        ),
    ]
    index_chunks(chunks, db_path=tmp_path, embedder=embedder)

    results = search("water bill", db_path=tmp_path, top_k=1, embedder=embedder)

    assert results == [
        {
            "chunk_id": "law.pdf:page-3:chunk-1",
            "text": "Water connection details.",
            "source_file": "law.pdf",
            "page_number": 3,
            "distance": 0.0,
            "document_title": "Water Act",
        }
    ]
    assert embedder.inputs[0].startswith("passage: ")
    assert embedder.inputs[-1] == "query: water bill"


def test_empty_collection_returns_no_results_without_embedding(tmp_path):
    embedder = BrokenEmbedder()

    assert search("a question", db_path=tmp_path, embedder=embedder) == []


def test_embedding_failures_are_reported(tmp_path):
    chunk = make_chunk("law.pdf:page-3:chunk-1", "Water connection details.")

    with pytest.raises(EmbeddingError, match="Could not generate embeddings"):
        index_chunks([chunk], db_path=tmp_path, embedder=BrokenEmbedder())


def test_imports_precomputed_embeddings_and_preserves_vectors_and_metadata(tmp_path):
    records = [
        make_embedding_record("law:1", "First passage.", [0.5, 0.75]),
        make_embedding_record(
            "law:2",
            "Second passage.",
            [0.0, 1.0],
            source_file="rules.pdf",
            page_number=8,
            title="Rules",
        ),
    ]
    embeddings_path = tmp_path / "embeddings.jsonl"
    write_embedding_records(embeddings_path, records)

    assert import_precomputed_embeddings(
        embeddings_path,
        db_path=tmp_path / "chroma",
        expected_dimensions=2,
        batch_size=1,
    ) == 2

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    collection = client.get_collection("civic_saathi_laws")
    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    by_id = {
        chunk_id: (document, metadata, embedding.tolist())
        for chunk_id, document, metadata, embedding in zip(
            stored["ids"],
            stored["documents"],
            stored["metadatas"],
            stored["embeddings"],
        )
    }
    assert collection.count() == 2
    assert by_id["law:1"] == (
        "First passage.",
        records[0]["metadata"],
        [0.5, 0.75],
    )
    assert by_id["law:2"] == (
        "Second passage.",
        records[1]["metadata"],
        [0.0, 1.0],
    )


def test_import_uses_default_1024_embedding_dimensions(tmp_path):
    embeddings_path = tmp_path / "embeddings.jsonl"
    write_embedding_records(
        embeddings_path,
        [make_embedding_record("law:1", "Passage.", [0.0] * 1024)],
    )

    assert import_precomputed_embeddings(
        embeddings_path,
        db_path=tmp_path / "chroma",
    ) == 1
    collection = chromadb.PersistentClient(
        path=str(tmp_path / "chroma")
    ).get_collection("civic_saathi_laws")
    stored = collection.get(include=["embeddings"])
    assert len(stored["embeddings"][0]) == 1024


def test_import_rejects_duplicate_ids_before_upserting(tmp_path):
    embeddings_path = tmp_path / "embeddings.jsonl"
    write_embedding_records(
        embeddings_path,
        [
            make_embedding_record("law:1", "First passage.", [0.6, 0.8]),
            make_embedding_record("law:1", "Duplicate passage.", [0.0, 1.0]),
        ],
    )

    with pytest.raises(ChunkLoadError, match="Duplicate chunk ID"):
        import_precomputed_embeddings(
            embeddings_path,
            db_path=tmp_path / "chroma",
            expected_dimensions=2,
        )

    assert not (tmp_path / "chroma").exists()


@pytest.mark.parametrize(
    "record, error_match",
    [
        (
            {"id": "law:1", "text": "Passage.", "metadata": make_chunk("x", "y")["metadata"]},
            "Missing or invalid embedding",
        ),
        (
            make_embedding_record("law:1", "Passage.", [0.6]),
            "Expected 2 dimensions",
        ),
        (
            make_embedding_record("law:1", "Passage.", [0.6, "invalid"]),
            "Non-numeric embedding value",
        ),
    ],
)
def test_import_rejects_missing_or_invalid_embeddings(tmp_path, record, error_match):
    embeddings_path = tmp_path / "embeddings.jsonl"
    write_embedding_records(embeddings_path, [record])

    with pytest.raises(EmbeddingError, match=error_match):
        import_precomputed_embeddings(
            embeddings_path,
            db_path=tmp_path / "chroma",
            expected_dimensions=2,
        )


@pytest.mark.parametrize("non_finite", [float("nan"), float("inf"), float("-inf")])
def test_import_rejects_non_finite_embedding_values(tmp_path, non_finite):
    embeddings_path = tmp_path / "embeddings.jsonl"
    write_embedding_records(
        embeddings_path,
        [make_embedding_record("law:1", "Passage.", [non_finite, 0.8])],
    )

    with pytest.raises(EmbeddingError, match="Non-finite embedding value"):
        import_precomputed_embeddings(
            embeddings_path,
            db_path=tmp_path / "chroma",
            expected_dimensions=2,
        )


def test_repeated_import_upserts_existing_ids(tmp_path):
    embeddings_path = tmp_path / "embeddings.jsonl"
    db_path = tmp_path / "chroma"
    write_embedding_records(
        embeddings_path,
        [make_embedding_record("law:1", "Original passage.", [0.6, 0.8])],
    )
    assert import_precomputed_embeddings(
        embeddings_path,
        db_path=db_path,
        expected_dimensions=2,
    ) == 1

    updated = make_embedding_record(
        "law:1",
        "Updated passage.",
        [0.0, 1.0],
        page_number=4,
        title="Updated Act",
    )
    write_embedding_records(embeddings_path, [updated])
    assert import_precomputed_embeddings(
        embeddings_path,
        db_path=db_path,
        expected_dimensions=2,
    ) == 1

    collection = chromadb.PersistentClient(path=str(db_path)).get_collection(
        "civic_saathi_laws"
    )
    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    assert collection.count() == 1
    assert stored["ids"] == ["law:1"]
    assert stored["documents"] == ["Updated passage."]
    assert stored["metadatas"] == [updated["metadata"]]
    assert stored["embeddings"][0].tolist() == [0.0, 1.0]


def test_import_empty_file_returns_zero_without_creating_collection(tmp_path):
    embeddings_path = tmp_path / "empty.jsonl"
    embeddings_path.write_text("", encoding="utf-8")
    db_path = tmp_path / "chroma"

    assert import_precomputed_embeddings(
        embeddings_path,
        db_path=db_path,
        expected_dimensions=2,
    ) == 0
    assert not db_path.exists()
