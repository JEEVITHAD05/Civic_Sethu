"""Evaluate dependency-free BM25 retrieval against CivicSaathi's frozen benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from civic_saathi.lexical_retrieval import (
    BM25Index,
    DEFAULT_CHUNKS_FILE,
    load_processed_chunks,
    tokenize,
)

DEFAULT_BENCHMARK = PROJECT_ROOT / "docs" / "retrieval_benchmark.md"
DEFAULT_DENSE_RESULTS = PROJECT_ROOT / "reports" / "baseline_retrieval_results.json"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports"
TOP_K = 5
EXPECTED_CHUNK_COUNT = 387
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
    """Parse the frozen benchmark and validate its 30-question composition."""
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
        question_match = re.search(
            r"^- \*\*Question:\*\* (.*)$",
            section,
            re.MULTILINE,
        )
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
                "alternative_gold_ids": (
                    _ids_field(section, "Alternative acceptable gold chunk IDs")
                    if re.search(
                        r"^- \*\*Alternative acceptable gold chunk IDs:\*\*",
                        section,
                        re.MULTILINE,
                    )
                    else []
                ),
                "context_ids": _ids_field(section, "Additional context chunk IDs"),
            }
        )

    expected_ids = [f"Q{number:02d}" for number in range(1, 31)]
    actual_ids = [question["question_id"] for question in questions]
    if actual_ids != expected_ids:
        raise ValueError(
            f"Frozen benchmark must contain Q01-Q30 in order; found {actual_ids!r}."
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
                "Alternative IDs are supported only as one group for Q26."
            )
    for question in unanswerable:
        if question["required_gold_ids"] or question["alternative_gold_ids"]:
            raise ValueError(
                f"{question['question_id']} is unanswerable but has answer-bearing IDs."
            )
    if not questions[25]["alternative_gold_ids"]:
        raise ValueError("Q26's alternative acceptable gold ID is missing.")
    return questions


def _make_evidence_groups(
    required_gold_ids: Sequence[str],
    alternative_gold_ids: Sequence[str],
) -> list[dict[str, Any]]:
    required = list(required_gold_ids)
    alternatives = list(alternative_gold_ids)
    if not required:
        raise ValueError("An answerable question must have required gold IDs.")
    if alternatives and len(required) != 1:
        raise ValueError("Alternatives are supported only for one evidence group.")
    if len(set(required)) != len(required) or len(set(alternatives)) != len(alternatives):
        raise ValueError("Gold and alternative ID lists must not contain duplicates.")
    if set(required) & set(alternatives):
        raise ValueError("An alternative ID cannot duplicate a required gold ID.")

    groups = [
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
    return groups


def score_answerable_question(
    required_gold_ids: Sequence[str],
    alternative_gold_ids: Sequence[str],
    retrieved_ids: Sequence[str],
) -> dict[str, Any]:
    """Apply the frozen benchmark's evidence-group Recall@5/MRR@5 rules."""
    groups = _make_evidence_groups(required_gold_ids, alternative_gold_ids)
    rank_by_id: dict[str, int] = {}
    for rank, chunk_id in enumerate(retrieved_ids[:TOP_K], start=1):
        if chunk_id in rank_by_id:
            raise ValueError(f"Retrieved chunk ID appears more than once: {chunk_id}")
        rank_by_id[chunk_id] = rank

    group_results: list[dict[str, Any]] = []
    for group in groups:
        retrieved_acceptable = [
            chunk_id
            for chunk_id in group["acceptable_ids"]
            if chunk_id in rank_by_id
        ]
        group_results.append(
            {
                **group,
                "retrieved_acceptable_ids": retrieved_acceptable,
                "hit": bool(retrieved_acceptable),
            }
        )

    hit_count = sum(group["hit"] for group in group_results)
    relevant_ranks = [
        rank_by_id[chunk_id]
        for group in groups
        for chunk_id in group["acceptable_ids"]
        if chunk_id in rank_by_id
    ]
    first_relevant_rank = min(relevant_ranks) if relevant_ranks else None
    return {
        "recall_at_5": hit_count / len(groups),
        "mrr_at_5": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
        "complete_evidence_coverage_at_5": hit_count == len(groups),
        "evidence_groups_hit": hit_count,
        "evidence_groups_total": len(groups),
        "first_relevant_rank": first_relevant_rank,
        "evidence_groups": group_results,
        "retrieved_evidence_groups": [
            group for group in group_results if group["hit"]
        ],
        "missed_evidence_groups": [
            group for group in group_results if not group["hit"]
        ],
        "required_gold_ids_retrieved": [
            chunk_id for chunk_id in required_gold_ids if chunk_id in rank_by_id
        ],
        "required_gold_ids_missed": [
            chunk_id for chunk_id in required_gold_ids if chunk_id not in rank_by_id
        ],
        "alternative_gold_ids_retrieved": [
            chunk_id for chunk_id in alternative_gold_ids if chunk_id in rank_by_id
        ],
    }


def calculate_overall_metrics(
    question_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Calculate macro metrics only for a complete set of 26 answerable searches."""
    answerable = [
        result
        for result in question_results
        if result["answerability"] == "answerable"
    ]
    evaluated = [
        result for result in answerable if result["retrieval_status"] == "ok"
    ]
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dense_reference(
    dense_results_path: str | Path,
    benchmark_questions: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Load and verify the saved dense run without querying or opening ChromaDB."""
    path = Path(dense_results_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dense baseline results not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read dense baseline results '{path}': {exc}") from exc

    if payload.get("run_status") != "complete" or payload.get("top_k") != TOP_K:
        raise ValueError("Dense reference must be a complete top-five baseline run.")
    baseline_questions = payload.get("questions")
    if not isinstance(baseline_questions, list) or len(baseline_questions) != 30:
        raise ValueError("Dense reference must contain all 30 benchmark questions.")
    by_id = {question.get("question_id"): question for question in baseline_questions}
    if len(by_id) != 30:
        raise ValueError("Dense reference question IDs are missing or duplicated.")

    for question in benchmark_questions:
        baseline = by_id.get(question["question_id"])
        if baseline is None:
            raise ValueError(f"Dense reference is missing {question['question_id']}.")
        for field in ("question", "category", "answerability"):
            if baseline.get(field) != question[field]:
                raise ValueError(
                    f"Dense reference {field} differs for {question['question_id']}."
                )
        if baseline.get("required_gold_ids") != question["required_gold_ids"]:
            raise ValueError(
                f"Dense reference required evidence differs for {question['question_id']}."
            )
        if baseline.get("alternative_gold_ids") != question["alternative_gold_ids"]:
            raise ValueError(
                f"Dense reference alternatives differ for {question['question_id']}."
            )
        ranked = baseline.get("ranked_results")
        if baseline.get("retrieval_status") != "ok" or not isinstance(ranked, list):
            raise ValueError(
                f"Dense reference retrieval failed for {question['question_id']}."
            )
        if len(ranked) != TOP_K:
            raise ValueError(
                f"Dense reference did not return five results for {question['question_id']}."
            )
    return payload


def _validate_corpus_evidence(
    questions: Sequence[dict[str, Any]],
    chunk_ids: set[str],
) -> None:
    for question in questions:
        referenced_ids = (
            question["required_gold_ids"]
            + question["alternative_gold_ids"]
            + question["context_ids"]
        )
        missing = [chunk_id for chunk_id in referenced_ids if chunk_id not in chunk_ids]
        if missing:
            raise ValueError(
                f"{question['question_id']} references chunk IDs absent from chunks.jsonl: "
                f"{missing!r}"
            )


def _dense_question_map(dense_payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {question["question_id"]: question for question in dense_payload["questions"]}


def evaluate_questions(
    questions: Sequence[dict[str, Any]],
    *,
    index: BM25Index,
    dense_reference: dict[str, Any],
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    """Evaluate every question and retain explicit error records."""
    dense_by_id = _dense_question_map(dense_reference)
    results: list[dict[str, Any]] = []
    for question in questions:
        dense = dense_by_id[question["question_id"]]
        result: dict[str, Any] = {
            **question,
            "retrieval_status": "not_evaluated",
            "ranked_results": [],
            "dense_reference": {
                "ranked_results": dense["ranked_results"],
            },
        }
        if question["answerability"] == "answerable":
            result["dense_reference"].update(
                {
                    "recall_at_5": dense["recall_at_5"],
                    "mrr_at_5": dense["mrr_at_5"],
                    "complete_evidence_coverage_at_5": (
                        dense["complete_evidence_coverage_at_5"]
                    ),
                }
            )
        try:
            ranked_results = index.search(question["question"], top_k=top_k)
            if len(ranked_results) != top_k:
                raise ValueError(
                    f"BM25 returned {len(ranked_results)} results for top_k={top_k}."
                )
            result["ranked_results"] = ranked_results
            result["retrieval_status"] = "ok"
            if question["answerability"] == "answerable":
                result.update(
                    score_answerable_question(
                        question["required_gold_ids"],
                        question["alternative_gold_ids"],
                        [item["chunk_id"] for item in ranked_results],
                    )
                )
                dense_complete = bool(
                    result["dense_reference"]["complete_evidence_coverage_at_5"]
                )
                bm25_complete = bool(result["complete_evidence_coverage_at_5"])
                if bm25_complete and dense_complete:
                    comparison = "both_succeed"
                elif bm25_complete:
                    comparison = "bm25_only"
                elif dense_complete:
                    comparison = "dense_only"
                else:
                    comparison = "both_fail"
                result["comparison_to_dense"] = {
                    "complete_evidence_classification": comparison,
                    "recall_at_5_delta": (
                        result["recall_at_5"]
                        - result["dense_reference"]["recall_at_5"]
                    ),
                    "mrr_at_5_delta": (
                        result["mrr_at_5"] - result["dense_reference"]["mrr_at_5"]
                    ),
                }
            else:
                result["abstention_evaluated"] = False
        except Exception as exc:
            result["retrieval_status"] = "error"
            result["retrieval_error"] = f"{type(exc).__name__}: {exc}"
            if question["answerability"] == "answerable":
                result["recall_at_5"] = None
                result["mrr_at_5"] = None
                result["complete_evidence_coverage_at_5"] = None
                result["comparison_to_dense"] = None
            else:
                result["abstention_evaluated"] = False
        results.append(result)
    return results


def _category_metrics(
    question_results: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    categories = sorted({result["category"] for result in question_results})
    summary: dict[str, dict[str, Any]] = {}
    for category in categories:
        category_results = [
            result
            for result in question_results
            if result["category"] == category
            and result["answerability"] == "answerable"
        ]
        if not category_results:
            continue
        evaluated = [
            result for result in category_results if result["retrieval_status"] == "ok"
        ]
        if len(evaluated) != len(category_results):
            summary[category] = {
                "questions_expected": len(category_results),
                "questions_evaluated": len(evaluated),
                "recall_at_5_macro": None,
                "mrr_at_5_macro": None,
                "complete_evidence_coverage_at_5_percent": None,
            }
            continue
        summary[category] = {
            "questions_expected": len(category_results),
            "questions_evaluated": len(evaluated),
            "recall_at_5_macro": (
                sum(result["recall_at_5"] for result in evaluated) / len(evaluated)
            ),
            "mrr_at_5_macro": (
                sum(result["mrr_at_5"] for result in evaluated) / len(evaluated)
            ),
            "complete_evidence_coverage_at_5_percent": (
                100
                * sum(
                    bool(result["complete_evidence_coverage_at_5"])
                    for result in evaluated
                )
                / len(evaluated)
            ),
        }
    return summary


def _comparison_summary(
    question_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    classes = ("bm25_only", "dense_only", "both_succeed", "both_fail")
    ids_by_class: dict[str, list[str]] = {name: [] for name in classes}
    for result in question_results:
        if result["answerability"] != "answerable":
            continue
        comparison = result.get("comparison_to_dense")
        if comparison is None:
            continue
        ids_by_class[comparison["complete_evidence_classification"]].append(
            result["question_id"]
        )
    return {
        name: {"count": len(ids), "question_ids": ids}
        for name, ids in ids_by_class.items()
    }


def _format_result_items(items: Sequence[dict[str, Any]]) -> str:
    if not items:
        return "—"
    return "<br>".join(
        f"#{item['rank']} `{item['chunk_id']}` "
        f"(BM25={item['bm25_score']:.6f}, p.{item['page_number']})"
        for item in items
    )


def _format_ids(ids: Sequence[str]) -> str:
    return "<br>".join(f"`{chunk_id}`" for chunk_id in ids) if ids else "—"


def build_markdown_report(payload: dict[str, Any]) -> str:
    """Render a readable BM25 report with dense-reference comparisons."""
    metrics = payload["overall_metrics"]
    dense_metrics = payload["dense_reference"]["overall_metrics"]
    comparison = payload["comparison_summary"]
    lines = [
        "# CivicSaathi BM25-Only Retrieval Baseline",
        "",
        f"- **Run status:** {payload['run_status']}",
        f"- **Run time (UTC):** {payload['run_timestamp_utc']}",
        f"- **Benchmark:** `{payload['benchmark_path']}`",
        f"- **Benchmark SHA-256:** `{payload['benchmark_sha256']}`",
        f"- **Chunks:** `{payload['chunks_path']}` ({payload['corpus']['record_count']} records)",
        f"- **Chunks SHA-256:** `{payload['chunks_sha256']}`",
        f"- **Dense reference:** `{payload['dense_reference']['path']}`",
        f"- **BM25 implementation:** dependency-free Okapi BM25",
        f"- **Parameters:** `k1={payload['configuration']['k1']}`, "
        f"`b={payload['configuration']['b']}`, top-k `{payload['top_k']}`",
        "- **Dependency change:** none",
        "",
        "This is a lexical-only experiment over the same frozen page-wise chunks. "
        "It does not query or modify ChromaDB, generate embeddings, or establish "
        "whether a response should abstain. The source PDF is historical and this "
        "evaluation makes no claim about current legal validity.",
        "",
        "## Tokenization and scoring",
        "",
        "Tokens are Unicode case-folded letter/number runs. Punctuation separates "
        "ordinary words; hyphenated terms become separate tokens. A statutory "
        "reference such as `95(1)(a)` is retained as a normalized whole token and "
        "also emits `95`, `1`, and `a`. Numeric identifiers are not discarded; "
        "there is no stemming, stop-word removal, synonym expansion, or language-"
        "specific morphology. The BM25 score uses positive Robertson-style IDF "
        "`ln(1 + (N - df + 0.5)/(df + 0.5))` and the standard `k1`/`b` length "
        "normalization. Equal scores retain source JSONL order.",
        "",
        "## Overall answerable-question metrics",
        "",
    ]
    if metrics["status"] == "complete":
        lines.extend(
            [
                "| Metric | BM25 | Dense E5 reference | Difference (BM25 - E5) |",
                "|---|---:|---:|---:|",
                f"| Recall@5 macro | {metrics['recall_at_5_macro']:.6f} | "
                f"{dense_metrics['recall_at_5_macro']:.6f} | "
                f"{metrics['recall_at_5_macro'] - dense_metrics['recall_at_5_macro']:+.6f} |",
                f"| MRR@5 macro | {metrics['mrr_at_5_macro']:.6f} | "
                f"{dense_metrics['mrr_at_5_macro']:.6f} | "
                f"{metrics['mrr_at_5_macro'] - dense_metrics['mrr_at_5_macro']:+.6f} |",
                f"| Complete evidence coverage@5 | "
                f"{metrics['complete_evidence_coverage_at_5_percent']:.2f}% | "
                f"{dense_metrics['complete_evidence_coverage_at_5_percent']:.2f}% | "
                f"{metrics['complete_evidence_coverage_at_5_percent'] - dense_metrics['complete_evidence_coverage_at_5_percent']:+.2f} pp |",
            ]
        )
    else:
        lines.extend(
            [
                f"- BM25 metrics are incomplete: "
                f"{metrics['answerable_questions_evaluated']}/26 answerable questions succeeded.",
                f"- Dense E5 reference: Recall@5 {dense_metrics['recall_at_5_macro']:.6f}, "
                f"MRR@5 {dense_metrics['mrr_at_5_macro']:.6f}, complete coverage "
                f"{dense_metrics['complete_evidence_coverage_at_5_percent']:.2f}%.",
            ]
        )

    lines.extend(
        [
            "",
            "Metrics are macro-averaged over the 26 answerable questions using "
            "required evidence groups. Additional context does not count. Q26's "
            "primary and alternative chunk IDs are one group: either satisfies the "
            "group, and both together count only once.",
            "",
            "## Category-wise answerable results",
            "",
            "| Category | Questions | BM25 Recall@5 | BM25 MRR@5 | BM25 complete coverage | Dense complete coverage |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for category, values in payload["category_metrics"].items():
        dense_values = payload["dense_category_metrics"].get(category, {})
        recall = (
            f"{values['recall_at_5_macro']:.4f}"
            if values["recall_at_5_macro"] is not None
            else "incomplete"
        )
        mrr = (
            f"{values['mrr_at_5_macro']:.4f}"
            if values["mrr_at_5_macro"] is not None
            else "incomplete"
        )
        coverage = values["complete_evidence_coverage_at_5_percent"]
        dense_coverage = dense_values.get("complete_evidence_coverage_at_5_percent")
        lines.append(
            f"| {category} | {values['questions_expected']} | {recall} | {mrr} | "
            f"{coverage:.2f}% | "
            f"{dense_coverage:.2f}% |"
            if coverage is not None and dense_coverage is not None
            else f"| {category} | {values['questions_expected']} | {recall} | {mrr} | "
            "incomplete | incomplete |"
        )
    category_counts = payload["category_question_counts"]
    lines.extend(
        [
            "",
            "Benchmark category counts (including unanswerable questions): "
            + ", ".join(f"{key}={value}" for key, value in category_counts.items())
            + ".",
            "",
            "## Dense comparison by complete evidence coverage",
            "",
        ]
    )
    comparison_labels = {
        "bm25_only": "BM25 succeeds, E5 fails",
        "dense_only": "E5 succeeds, BM25 fails",
        "both_succeed": "Both succeed",
        "both_fail": "Both fail",
    }
    for class_name, label in comparison_labels.items():
        entry = comparison[class_name]
        lines.append(
            f"- **{label} ({entry['count']}):** "
            f"{', '.join(entry['question_ids']) if entry['question_ids'] else 'None'}"
        )
    lines.extend(
        [
            "",
            "Success/failure here means complete required-evidence coverage@5, not "
            "answer-generation correctness. The four unanswerable questions are not "
            "classified as retrieval successes or failures.",
            "",
            "## Per-question answerable results",
            "",
            "| ID | Category | Query | BM25 Recall@5 | BM25 RR@5 | Complete | Dense complete | BM25 top five (rank, ID, score, page) |",
            "|---|---|---|---:|---:|:---:|:---:|---|",
        ]
    )
    for result in payload["questions"]:
        if result["answerability"] != "answerable":
            continue
        if result["retrieval_status"] == "ok":
            recall = f"{result['recall_at_5']:.3f}"
            rr = f"{result['mrr_at_5']:.3f}"
            complete = "Yes" if result["complete_evidence_coverage_at_5"] else "No"
            top_five = _format_result_items(result["ranked_results"])
        else:
            recall = rr = complete = "Error"
            top_five = f"ERROR: {result['retrieval_error']}"
        dense_complete = result["dense_reference"]["complete_evidence_coverage_at_5"]
        dense_label = "Yes" if dense_complete else "No"
        query = result["question"].replace("|", "\\|")
        lines.append(
            f"| {result['question_id']} | {result['category']} | {query} | "
            f"{recall} | {rr} | {complete} | {dense_label} | {top_five} |"
        )

    lines.extend(
        [
            "",
            "### Q26 alternative group",
            "",
        ]
    )
    q26 = next(item for item in payload["questions"] if item["question_id"] == "Q26")
    if q26["retrieval_status"] == "ok":
        group = q26["evidence_groups"][0]
        lines.append(
            f"- Acceptable IDs: {_format_ids(group['acceptable_ids'])}; "
            f"retrieved acceptable IDs: "
            f"{_format_ids(group['retrieved_acceptable_ids'])}; "
            f"group hit: **{group['hit']}**."
        )
        lines.append("- This contributes exactly one evidence group, regardless of how many alternatives are retrieved.")
    else:
        lines.append(f"- BM25 error: {q26['retrieval_error']}")

    lines.extend(
        [
            "",
            "## Unanswerable questions: retrieval results only",
            "",
            "Q27–Q30 are listed separately. These ranked passages do not demonstrate "
            "abstention; answer generation and abstention evaluation remain out of scope.",
            "",
            "| ID | Query | BM25 retrieval status | Top five (rank, ID, score, page) |",
            "|---|---|---|---|",
        ]
    )
    for result in payload["questions"]:
        if result["answerability"] != "unanswerable":
            continue
        top_five = (
            _format_result_items(result["ranked_results"])
            if result["retrieval_status"] == "ok"
            else f"ERROR: {result['retrieval_error']}"
        )
        query = result["question"].replace("|", "\\|")
        lines.append(
            f"| {result['question_id']} | {query} | "
            f"{result['retrieval_status']} | {top_five} |"
        )

    errors = [
        result for result in payload["questions"]
        if result["retrieval_status"] == "error"
    ]
    lines.extend(["", "## Errors and limitations", ""])
    if errors:
        lines.extend(
            f"- **{result['question_id']}:** {result['retrieval_error']}"
            for result in errors
        )
    else:
        lines.append("- No query-level retrieval errors.")
    lines.extend(
        [
            "- BM25 is lexical: it has no semantic embeddings, multilingual morphology, "
            "synonym expansion, or concept-level matching. Exact terms and numeric "
            "section identifiers can help, but paraphrases may not match.",
            "- All corpus records are retained, including contents and amendment-history "
            "text; this experiment applies no document-part filtering.",
            "- If a query has no token overlap, results may still be returned with "
            "zero scores; source JSONL order breaks those ties deterministically.",
            "- Category and question-level results describe retrieval only. Q27–Q30 "
            "are not evaluated for answer correctness or abstention.",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(
    payload: dict[str, Any],
    output_dir: str | Path = DEFAULT_REPORT_DIR,
) -> tuple[Path, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "bm25_baseline_results.json"
    markdown_path = directory / "bm25_baseline_report.md"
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
    dense_results_path: str | Path = DEFAULT_DENSE_RESULTS,
    output_dir: str | Path = DEFAULT_REPORT_DIR,
    k1: float = 1.5,
    b: float = 0.75,
) -> tuple[dict[str, Any], tuple[Path, Path]]:
    """Run the standalone BM25 baseline and compare it to saved dense results."""
    questions = parse_benchmark(benchmark_path)
    chunks = load_processed_chunks(chunks_path)
    chunk_ids = {chunk["id"] for chunk in chunks}
    _validate_corpus_evidence(questions, chunk_ids)
    if len(chunks) != EXPECTED_CHUNK_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_CHUNK_COUNT} processed chunks, found {len(chunks)}."
        )

    dense_payload = load_dense_reference(dense_results_path, questions)
    benchmark_hash = _sha256(Path(benchmark_path))
    chunks_hash = _sha256(Path(chunks_path))
    if dense_payload.get("benchmark_sha256") != benchmark_hash:
        raise ValueError("Frozen benchmark bytes differ from the dense reference run.")
    if dense_payload.get("chunks_sha256") != chunks_hash:
        raise ValueError("Processed chunk bytes differ from the dense reference run.")

    index = BM25Index(chunks, k1=k1, b=b)
    question_results = evaluate_questions(
        questions,
        index=index,
        dense_reference=dense_payload,
        top_k=TOP_K,
    )
    overall_metrics = calculate_overall_metrics(question_results)
    all_questions_succeeded = all(
        result["retrieval_status"] == "ok" for result in question_results
    )
    run_status = (
        "complete"
        if overall_metrics["status"] == "complete" and all_questions_succeeded
        else "incomplete"
    )
    category_metrics = _category_metrics(question_results)
    dense_categories: dict[str, list[dict[str, Any]]] = {}
    for result in dense_payload["questions"]:
        if result["answerability"] == "answerable":
            dense_categories.setdefault(result["category"], []).append(result)
    dense_category_metrics = {
        category: {
            "questions_expected": len(results),
            "recall_at_5_macro": sum(r["recall_at_5"] for r in results) / len(results),
            "mrr_at_5_macro": sum(r["mrr_at_5"] for r in results) / len(results),
            "complete_evidence_coverage_at_5_percent": (
                100 * sum(bool(r["complete_evidence_coverage_at_5"]) for r in results)
                / len(results)
            ),
        }
        for category, results in dense_categories.items()
    }
    category_question_counts: dict[str, int] = {}
    for question in questions:
        category_question_counts[question["category"]] = (
            category_question_counts.get(question["category"], 0) + 1
        )

    benchmark = Path(benchmark_path)
    chunks_file = Path(chunks_path)
    dense_file = Path(dense_results_path)
    payload: dict[str, Any] = {
        "run_status": run_status,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_path": str(benchmark),
        "benchmark_sha256": benchmark_hash,
        "chunks_path": str(chunks_file),
        "chunks_sha256": chunks_hash,
        "top_k": TOP_K,
        "configuration": {
            "algorithm": "Okapi BM25",
            "k1": float(k1),
            "b": float(b),
            "tokenizer": (
                "Unicode casefolded word/number tokens; full numeric statutory "
                "references and their components are retained."
            ),
            "tokenizer_implementation": "civic_saathi.lexical_retrieval.tokenize",
        },
        "corpus": {
            "record_count": len(chunks),
            "source": "existing processed JSONL chunks; no filtering or rewriting",
            "unique_chunk_ids": len(chunk_ids),
        },
        "overall_metrics": overall_metrics,
        "dense_reference": {
            "path": str(dense_file),
            "sha256": _sha256(dense_file),
            "embedding_model": dense_payload.get("embedding_model"),
            "overall_metrics": dense_payload["overall_metrics"],
        },
        "category_question_counts": category_question_counts,
        "category_metrics": category_metrics,
        "dense_category_metrics": dense_category_metrics,
        "comparison_summary": _comparison_summary(question_results),
        "questions": question_results,
        "abstention_evaluated": False,
        "errors": [
            {
                "question_id": result["question_id"],
                "error": result["retrieval_error"],
            }
            for result in question_results
            if result["retrieval_status"] == "error"
        ],
    }
    output_paths = write_outputs(payload, output_dir)
    return payload, output_paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_FILE)
    parser.add_argument("--dense-results", type=Path, default=DEFAULT_DENSE_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    args = parser.parse_args(argv)

    try:
        payload, output_paths = run_evaluation(
            benchmark_path=args.benchmark,
            chunks_path=args.chunks,
            dense_results_path=args.dense_results,
            output_dir=args.output_dir,
            k1=args.k1,
            b=args.b,
        )
    except Exception as exc:
        print(f"BM25 evaluation setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(f"Run status: {payload['run_status']}")
    metrics = payload["overall_metrics"]
    if metrics["status"] == "complete":
        print(
            f"Recall@5 macro: {metrics['recall_at_5_macro']:.6f}; "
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
