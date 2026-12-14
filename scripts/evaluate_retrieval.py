"""Run the frozen CivicSaathi retrieval benchmark against the existing ChromaDB."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import chromadb

from civic_saathi.retrieval import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_CHUNKS_FILE,
    DEFAULT_COLLECTION_NAME,
    EMBEDDING_MODEL,
    ChunkRecord,
    load_processed_chunks,
    search,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK = PROJECT_ROOT / "docs" / "retrieval_benchmark.md"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports"
TOP_K = 5
EXPECTED_DIMENSIONS = 1024
CHUNK_ID_PATTERN = re.compile(r"KAR-ACT-1964-12\.pdf:page-\d+:chunk-\d+")
QUESTION_HEADING = re.compile(r"^### (Q\d{2}) — (.+)$", re.MULTILINE)


def _field(section: str, label: str) -> str:
    match = re.search(
        rf"^- \*\*{re.escape(label)}:\*\* (.*)$",
        section,
        re.MULTILINE,
    )
    if match is None:
        raise ValueError(f"Benchmark question is missing the '{label}' field.")
    return match.group(1).strip()


def _ids_field(section: str, label: str) -> list[str]:
    return CHUNK_ID_PATTERN.findall(_field(section, label))


def parse_benchmark(benchmark_path: str | Path = DEFAULT_BENCHMARK) -> list[dict[str, Any]]:
    """Parse the frozen Markdown benchmark without duplicating its questions."""
    path = Path(benchmark_path)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {path}")

    text = path.read_text(encoding="utf-8")
    headings = list(QUESTION_HEADING.finditer(text))
    questions: list[dict[str, Any]] = []
    for index, heading in enumerate(headings):
        start = heading.end()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        section = text[start:end]
        question_match = re.search(r"^- \*\*Question:\*\* (.*)$", section, re.MULTILINE)
        if question_match is None:
            raise ValueError(f"{heading.group(1)} is missing its question text.")

        answerability = _field(section, "Answerability").strip("`")
        if answerability not in {"answerable", "unanswerable"}:
            raise ValueError(
                f"{heading.group(1)} has invalid answerability: {answerability!r}"
            )

        questions.append(
            {
                "question_id": heading.group(1),
                "title": heading.group(2).strip(),
                "question": question_match.group(1).strip(),
                "category": _field(section, "Category").strip("`"),
                "answerability": answerability,
                "expected_section": _field(section, "Expected section/subsection"),
                "required_gold_ids": _ids_field(section, "Required gold chunk IDs"),
                "alternative_gold_ids": _ids_field(
                    section, "Alternative acceptable gold chunk IDs"
                )
                if re.search(
                    r"^- \*\*Alternative acceptable gold chunk IDs:\*\*",
                    section,
                    re.MULTILINE,
                )
                else [],
                "context_ids": _ids_field(section, "Additional context chunk IDs"),
            }
        )

    expected_ids = [f"Q{number:02d}" for number in range(1, 31)]
    actual_ids = [question["question_id"] for question in questions]
    if actual_ids != expected_ids:
        raise ValueError(
            "Frozen benchmark must contain Q01–Q30 in order; "
            f"found {actual_ids!r}."
        )

    answerable = [q for q in questions if q["answerability"] == "answerable"]
    unanswerable = [q for q in questions if q["answerability"] == "unanswerable"]
    if len(answerable) != 26 or len(unanswerable) != 4:
        raise ValueError(
            "Frozen benchmark composition changed: expected 26 answerable and "
            f"4 unanswerable questions, got {len(answerable)} and {len(unanswerable)}."
        )

    for question in answerable:
        if not question["required_gold_ids"]:
            raise ValueError(
                f"{question['question_id']} is answerable but has no required gold IDs."
            )
        if question["alternative_gold_ids"] and (
            question["question_id"] != "Q26"
            or len(question["required_gold_ids"]) != 1
        ):
            raise ValueError(
                "The frozen benchmark's alternative group must be the single "
                "required ID group in Q26."
            )
    for question in unanswerable:
        if question["required_gold_ids"] or question["alternative_gold_ids"]:
            raise ValueError(
                f"{question['question_id']} is unanswerable but has answer-bearing IDs."
            )

    q26 = questions[25]
    if q26["question_id"] != "Q26" or not q26["alternative_gold_ids"]:
        raise ValueError("Q26's alternative acceptable gold ID is missing.")
    return questions


def score_answerable_question(
    required_gold_ids: Sequence[str],
    alternative_gold_ids: Sequence[str],
    retrieved_ids: Sequence[str],
) -> dict[str, Any]:
    """Score one question using singleton groups plus any declared alternative IDs."""
    required = list(required_gold_ids)
    alternatives = list(alternative_gold_ids)
    if not required:
        raise ValueError("An answerable question must have required gold IDs.")
    if alternatives and len(required) != 1:
        raise ValueError(
            "Alternative IDs are supported only for one required evidence group."
        )
    if len(set(required)) != len(required) or len(set(alternatives)) != len(alternatives):
        raise ValueError("Gold and alternative ID lists must not contain duplicates.")
    if set(required) & set(alternatives):
        raise ValueError("An alternative ID cannot duplicate a required gold ID.")

    groups: list[dict[str, Any]] = [
        {
            "required_ids": [chunk_id],
            "alternative_ids": [],
            "acceptable_ids": [chunk_id],
        }
        for chunk_id in required
    ]
    if alternatives:
        groups[0]["alternative_ids"] = alternatives
        groups[0]["acceptable_ids"].extend(alternatives)

    rank_by_id: dict[str, int] = {}
    for rank, chunk_id in enumerate(retrieved_ids[:TOP_K], start=1):
        rank_by_id.setdefault(chunk_id, rank)

    group_results: list[dict[str, Any]] = []
    for group in groups:
        matched_ids = [
            chunk_id for chunk_id in group["acceptable_ids"] if chunk_id in rank_by_id
        ]
        group_results.append(
            {
                "required_ids": group["required_ids"],
                "alternative_ids": group["alternative_ids"],
                "acceptable_ids": group["acceptable_ids"],
                "retrieved_acceptable_ids": matched_ids,
                "hit": bool(matched_ids),
            }
        )

    retrieved_required = [chunk_id for chunk_id in required if chunk_id in rank_by_id]
    missed_required = [chunk_id for chunk_id in required if chunk_id not in rank_by_id]
    retrieved_alternatives = [
        chunk_id for chunk_id in alternatives if chunk_id in rank_by_id
    ]
    relevant_ranks = [
        rank_by_id[chunk_id]
        for group in groups
        for chunk_id in group["acceptable_ids"]
        if chunk_id in rank_by_id
    ]
    first_relevant_rank = min(relevant_ranks) if relevant_ranks else None
    hit_groups = sum(group["hit"] for group in group_results)

    return {
        "recall_at_5": hit_groups / len(groups),
        "mrr_at_5": 1 / first_relevant_rank if first_relevant_rank else 0.0,
        "complete_evidence_coverage_at_5": hit_groups == len(groups),
        "evidence_groups_hit": hit_groups,
        "evidence_groups_total": len(groups),
        "first_relevant_rank": first_relevant_rank,
        "required_gold_ids_retrieved": retrieved_required,
        "required_gold_ids_missed": missed_required,
        "alternative_gold_ids_retrieved": retrieved_alternatives,
        "evidence_group_results": group_results,
    }


def evaluate_questions(
    questions: Sequence[dict[str, Any]],
    *,
    search_fn: Callable[..., list[dict[str, Any]]] = search,
    db_path: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> list[dict[str, Any]]:
    """Query every benchmark question, preserving explicit per-question errors."""
    results: list[dict[str, Any]] = []
    for question in questions:
        result: dict[str, Any] = {
            **question,
            "retrieval_status": "not_evaluated",
            "ranked_results": [],
        }
        try:
            raw_results = search_fn(
                question["question"],
                db_path=db_path,
                collection_name=collection_name,
                top_k=TOP_K,
            )
            if not isinstance(raw_results, list):
                raise TypeError("search() did not return a list.")
            if len(raw_results) > TOP_K:
                raise ValueError(
                    f"search() returned {len(raw_results)} results for top_k={TOP_K}."
                )
            seen_ids: set[str] = set()
            ranked_results: list[dict[str, Any]] = []
            for rank, item in enumerate(raw_results, start=1):
                chunk_id = item.get("chunk_id")
                if not isinstance(chunk_id, str) or not chunk_id:
                    raise ValueError(f"Search result at rank {rank} has no chunk_id.")
                if chunk_id in seen_ids:
                    raise ValueError(f"Search returned duplicate chunk ID: {chunk_id}")
                seen_ids.add(chunk_id)
                ranked_results.append(
                    {
                        "rank": rank,
                        "chunk_id": chunk_id,
                        "source_file": item.get("source_file"),
                        "page_number": item.get("page_number"),
                        "distance": item.get("distance"),
                    }
                )
            result["ranked_results"] = ranked_results
            result["retrieval_status"] = "ok"
            retrieved_ids = [item["chunk_id"] for item in ranked_results]
            if question["answerability"] == "answerable":
                result.update(
                    score_answerable_question(
                        question["required_gold_ids"],
                        question["alternative_gold_ids"],
                        retrieved_ids,
                    )
                )
            else:
                result["abstention_evaluated"] = False
        except Exception as exc:
            result["retrieval_status"] = "error"
            result["retrieval_error"] = f"{type(exc).__name__}: {exc}"
        results.append(result)
    return results


def calculate_overall_metrics(
    question_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Return benchmark macro metrics only when all 26 answerable queries succeeded."""
    answerable = [
        result
        for result in question_results
        if result["answerability"] == "answerable"
    ]
    evaluated = [result for result in answerable if result["retrieval_status"] == "ok"]
    if len(answerable) != 26:
        raise ValueError(f"Expected 26 answerable questions, got {len(answerable)}.")
    if len(evaluated) != len(answerable):
        return {
            "status": "incomplete",
            "answerable_questions_expected": 26,
            "answerable_questions_evaluated": len(evaluated),
            "recall_at_5_macro": None,
            "mrr_at_5_macro": None,
            "complete_evidence_coverage_at_5_percent": None,
        }
    return {
        "status": "complete",
        "answerable_questions_expected": 26,
        "answerable_questions_evaluated": 26,
        "recall_at_5_macro": sum(r["recall_at_5"] for r in evaluated) / 26,
        "mrr_at_5_macro": sum(r["mrr_at_5"] for r in evaluated) / 26,
        "complete_evidence_coverage_at_5_percent": (
            100
            * sum(bool(r["complete_evidence_coverage_at_5"]) for r in evaluated)
            / 26
        ),
    }


def verify_baseline_database(
    chunks_path: str | Path = DEFAULT_CHUNKS_FILE,
    db_path: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> dict[str, Any]:
    """Read-only preflight: ensure the existing collection exactly matches chunk data."""
    chunks: list[ChunkRecord] = load_processed_chunks(chunks_path)
    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_collection(name=collection_name)
    if collection.metadata != {"hnsw:space": "cosine"}:
        raise ValueError(
            f"Unexpected collection metadata: {collection.metadata!r}; "
            "expected cosine distance."
        )

    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    stored_records = {
        chunk_id: (document, metadata, embedding)
        for chunk_id, document, metadata, embedding in zip(
            stored["ids"],
            stored["documents"],
            stored["metadatas"],
            stored["embeddings"],
        )
    }
    source_by_id = {chunk["id"]: chunk for chunk in chunks}
    if len(source_by_id) != len(chunks):
        raise ValueError("Processed chunks contain duplicate IDs.")
    if set(source_by_id) != set(stored_records):
        missing = sorted(set(source_by_id) - set(stored_records))
        extra = sorted(set(stored_records) - set(source_by_id))
        raise ValueError(
            f"Collection IDs do not match processed chunks; "
            f"missing={missing[:5]!r}, extra={extra[:5]!r}."
        )
    if collection.count() != len(chunks):
        raise ValueError(
            f"Collection count {collection.count()} differs from chunk count "
            f"{len(chunks)}."
        )

    dimensions: set[int] = set()
    norms: list[float] = []
    for chunk_id, chunk in source_by_id.items():
        document, metadata, embedding = stored_records[chunk_id]
        if document != chunk["text"]:
            raise ValueError(f"Stored document differs from chunks.jsonl: {chunk_id}")
        if metadata != chunk["metadata"]:
            raise ValueError(f"Stored metadata differs from chunks.jsonl: {chunk_id}")
        dimensions.add(len(embedding))
        norm = math.sqrt(sum(float(value) * float(value) for value in embedding))
        norms.append(norm)
        if not math.isfinite(norm) or abs(norm - 1.0) > 1e-3:
            raise ValueError(
                f"Stored embedding is not finite and normalized for {chunk_id}: {norm}."
            )
    if dimensions != {EXPECTED_DIMENSIONS}:
        raise ValueError(
            f"Unexpected stored embedding dimensions: {sorted(dimensions)!r}."
        )

    return {
        "collection_name": collection.name,
        "record_count": collection.count(),
        "collection_metadata": collection.metadata,
        "processed_chunk_ids_match": True,
        "documents_and_metadata_match": True,
        "embedding_dimensions": sorted(dimensions),
        "normalized_vector_norm_min": min(norms),
        "normalized_vector_norm_max": max(norms),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _format_results(results: Sequence[dict[str, Any]]) -> str:
    if not results:
        return "—"
    return "<br>".join(
        f"#{item['rank']} `{item['chunk_id']}` "
        f"(p.{item['page_number']}, d={item['distance']:.6f})"
        for item in results
    )


def _format_ids(ids: Sequence[str]) -> str:
    return "<br>".join(f"`{chunk_id}`" for chunk_id in ids) if ids else "—"


def build_markdown_report(payload: dict[str, Any]) -> str:
    """Render a readable report from the machine-readable run payload."""
    metrics = payload["overall_metrics"]
    database = payload["database_validation"]
    dimensions = database.get("embedding_dimensions", [])
    dimension_label = str(dimensions[0]) if dimensions else "unverified"
    database_details = (
        f"`{database['collection_name']}` "
        f"({database['record_count']} records, {dimension_label} dimensions, "
        f"{database.get('collection_metadata', {})})"
        if "error" not in database
        else f"preflight failed: {database['error']}"
    )
    lines = [
        "# CivicSaathi Baseline Retrieval Evaluation",
        "",
        f"- **Run status:** {payload['run_status']}",
        f"- **Run time (UTC):** {payload['run_timestamp_utc']}",
        f"- **Benchmark:** `{payload['benchmark_path']}`",
        f"- **Benchmark SHA-256:** `{payload['benchmark_sha256']}`",
        f"- **Embedding model / query path:** `{payload['embedding_model']}` via unchanged `search()`",
        f"- **Collection:** {database_details}",
        "- **Retrieval depth:** top 5",
        "",
        "## Overall answerable-question metrics",
        "",
    ]
    if metrics["status"] == "complete":
        lines.extend(
            [
                f"- **Recall@5 macro:** {metrics['recall_at_5_macro']:.6f}",
                f"- **MRR@5 macro:** {metrics['mrr_at_5_macro']:.6f}",
                "- **Complete evidence coverage@5:** "
                f"{metrics['complete_evidence_coverage_at_5_percent']:.2f}%",
            ]
        )
    else:
        lines.extend(
            [
                "- **Metrics:** Not calculated for the full benchmark because one or "
                "more answerable questions had retrieval errors.",
                f"- **Successfully evaluated answerable questions:** "
                f"{metrics['answerable_questions_evaluated']}/26",
            ]
        )
    lines.extend(
        [
            "",
            "Scores are macro-averaged over the 26 answerable questions using the "
            "frozen benchmark's required chunk groups. Context chunks are not scored. "
            "Q26's required ID and alternative ID form one evidence group; retrieving "
            "either satisfies it, and retrieving both counts once.",
            "",
            "## Answerable questions",
            "",
            "| ID | Recall@5 | RR@5 | Complete | Evidence groups hit | Required IDs retrieved | Required IDs not retrieved | Top-five results (ranked) |",
            "|---|---:|---:|:---:|---:|---|---|---|",
        ]
    )
    answerable = [
        result for result in payload["questions"]
        if result["answerability"] == "answerable"
    ]
    for result in answerable:
        if result["retrieval_status"] == "ok":
            recall = f"{result['recall_at_5']:.3f}"
            rr = f"{result['mrr_at_5']:.3f}"
            complete = "Yes" if result["complete_evidence_coverage_at_5"] else "No"
            groups = (
                f"{result['evidence_groups_hit']}/"
                f"{result['evidence_groups_total']}"
            )
            retrieved = _format_ids(result["required_gold_ids_retrieved"])
            missed = _format_ids(result["required_gold_ids_missed"])
            top_five = _format_results(result["ranked_results"])
        else:
            recall = rr = complete = groups = "Error"
            retrieved = missed = "Not evaluated"
            top_five = f"ERROR: {result['retrieval_error']}"
        lines.append(
            f"| {result['question_id']} | {recall} | {rr} | {complete} | {groups} | "
            f"{retrieved} | {missed} | {top_five} |"
        )

    lines.extend(
        [
            "",
            "### Q26 alternative-group detail",
            "",
        ]
    )
    q26 = next(result for result in payload["questions"] if result["question_id"] == "Q26")
    if q26["retrieval_status"] == "ok":
        q26_group = q26["evidence_group_results"][0]
        lines.append(
            f"- Required ID retrieved: "
            f"{_format_ids(q26['required_gold_ids_retrieved'])}; "
            f"required ID not retrieved: {_format_ids(q26['required_gold_ids_missed'])}."
        )
        lines.append(
            f"- Alternative ID retrieved: "
            f"{_format_ids(q26['alternative_gold_ids_retrieved'])}; "
            f"evidence group satisfied: **{q26_group['hit']}**."
        )
        lines.append(
            "- The group contributes one of one required evidence groups, regardless "
            "of whether one or both equivalent IDs were returned."
        )
    else:
        lines.append(f"- Q26 retrieval error: {q26['retrieval_error']}")

    lines.extend(
        [
            "",
            "## Unanswerable questions (retrieval only)",
            "",
            "These results are recorded separately. Retrieval alone does not establish "
            "whether answer generation correctly abstains; abstention evaluation is "
            "deferred.",
            "",
            "| ID | Question | Retrieval status | Top-five results (ranked) |",
            "|---|---|---|---|",
        ]
    )
    for result in payload["questions"]:
        if result["answerability"] != "unanswerable":
            continue
        top_five = (
            _format_results(result["ranked_results"])
            if result["retrieval_status"] == "ok"
            else f"ERROR: {result['retrieval_error']}"
        )
        lines.append(
            f"| {result['question_id']} | {result['question']} | "
            f"{result['retrieval_status']} | {top_five} |"
        )

    errors = [
        result for result in payload["questions"]
        if result["retrieval_status"] == "error"
    ]
    lines.extend(["", "## Retrieval errors and limitations", ""])
    if errors:
        lines.extend(
            f"- **{result['question_id']}:** {result['retrieval_error']}"
            for result in errors
        )
    else:
        lines.append("- No retrieval errors; all 30 questions returned successfully.")
    lines.extend(
        [
            "- This is retrieval-only evaluation. Q27–Q30 are not scored for abstention "
            "or answer correctness.",
            "- No indexing, corpus embedding generation, or database writes are part "
            "of this evaluation.",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(payload: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "baseline_retrieval_results.json"
    markdown_path = directory / "baseline_retrieval_report.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(build_markdown_report(payload), encoding="utf-8")
    return json_path, markdown_path


def run_evaluation(
    *,
    benchmark_path: str | Path = DEFAULT_BENCHMARK,
    chunks_path: str | Path = DEFAULT_CHUNKS_FILE,
    db_path: str | Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    output_dir: str | Path = DEFAULT_REPORT_DIR,
    search_fn: Callable[..., list[dict[str, Any]]] = search,
) -> tuple[dict[str, Any], tuple[Path, Path]]:
    questions = parse_benchmark(benchmark_path)
    benchmark = Path(benchmark_path)
    chunks = Path(chunks_path)
    try:
        database_validation = verify_baseline_database(
            chunks_path=chunks_path,
            db_path=db_path,
            collection_name=collection_name,
        )
        question_results = evaluate_questions(
            questions,
            search_fn=search_fn,
            db_path=db_path,
            collection_name=collection_name,
        )
    except Exception as exc:
        database_validation = {
            "error": f"{type(exc).__name__}: {exc}",
            "collection_name": collection_name,
            "record_count": 0,
            "embedding_dimensions": [],
            "collection_metadata": {},
        }
        question_results = [
            {
                **question,
                "retrieval_status": "error",
                "retrieval_error": (
                    "Database preflight failed; search was not run: "
                    f"{type(exc).__name__}: {exc}"
                ),
                "ranked_results": [],
            }
            for question in questions
        ]

    overall_metrics = calculate_overall_metrics(question_results)
    all_questions_succeeded = all(
        result["retrieval_status"] == "ok" for result in question_results
    )
    run_status = (
        "complete"
        if overall_metrics["status"] == "complete" and all_questions_succeeded
        else "incomplete"
    )
    payload: dict[str, Any] = {
        "run_status": run_status,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_path": str(benchmark),
        "benchmark_sha256": _sha256(benchmark),
        "chunks_path": str(chunks),
        "chunks_sha256": _sha256(chunks),
        "evaluation_script_sha256": _sha256(Path(__file__).resolve()),
        "embedding_model": EMBEDDING_MODEL,
        "collection_name": collection_name,
        "top_k": TOP_K,
        "database_validation": database_validation,
        "overall_metrics": overall_metrics,
        "questions": question_results,
        "unanswerable_question_ids": [
            q["question_id"]
            for q in question_results
            if q["answerability"] == "unanswerable"
        ],
        "abstention_evaluated": False,
    }
    paths = write_outputs(payload, output_dir)
    return payload, paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_FILE)
    parser.add_argument("--db", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args(argv)

    try:
        payload, output_paths = run_evaluation(
            benchmark_path=args.benchmark,
            chunks_path=args.chunks,
            db_path=args.db,
            collection_name=args.collection,
            output_dir=args.output_dir,
        )
    except Exception as exc:
        print(f"Evaluation setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"Run status: {payload['run_status']}")
    metrics = payload["overall_metrics"]
    if metrics["status"] == "complete":
        print(
            "Recall@5 macro: "
            f"{metrics['recall_at_5_macro']:.6f}; "
            f"MRR@5 macro: {metrics['mrr_at_5_macro']:.6f}; "
            "complete evidence coverage@5: "
            f"{metrics['complete_evidence_coverage_at_5_percent']:.2f}%"
        )
    else:
        print(
            "Full benchmark metrics unavailable: "
            f"{metrics['answerable_questions_evaluated']}/26 answerable questions "
            "were evaluated."
        )
    print(f"JSON results: {output_paths[0]}")
    print(f"Markdown report: {output_paths[1]}")
    return 0 if payload["run_status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
