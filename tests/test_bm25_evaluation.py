from scripts.evaluate_bm25 import (
    calculate_overall_metrics,
    score_answerable_question,
)


def test_score_requires_each_chunk_evidence_group():
    scored = score_answerable_question(
        ["required:first", "required:second"],
        [],
        ["unrelated:chunk", "required:second"],
    )

    assert scored["recall_at_5"] == 0.5
    assert scored["mrr_at_5"] == 0.5
    assert scored["complete_evidence_coverage_at_5"] is False
    assert scored["evidence_groups_hit"] == 1
    assert len(scored["retrieved_evidence_groups"]) == 1
    assert len(scored["missed_evidence_groups"]) == 1


def test_alternative_alone_satisfies_one_evidence_group():
    scored = score_answerable_question(
        ["required:primary"],
        ["alternative:equivalent"],
        ["unrelated:chunk", "alternative:equivalent"],
    )

    assert scored["recall_at_5"] == 1.0
    assert scored["mrr_at_5"] == 0.5
    assert scored["complete_evidence_coverage_at_5"] is True
    assert scored["evidence_groups_total"] == 1
    assert scored["evidence_groups_hit"] == 1
    assert scored["required_gold_ids_missed"] == ["required:primary"]
    assert scored["alternative_gold_ids_retrieved"] == ["alternative:equivalent"]
    assert len(scored["retrieved_evidence_groups"]) == 1


def test_retrieving_both_alternatives_counts_as_one_group():
    scored = score_answerable_question(
        ["required:primary"],
        ["alternative:equivalent"],
        ["alternative:equivalent", "required:primary"],
    )

    assert scored["recall_at_5"] == 1.0
    assert scored["evidence_groups_total"] == 1
    assert scored["evidence_groups_hit"] == 1
    assert scored["evidence_groups"][0]["retrieved_acceptable_ids"] == [
        "required:primary",
        "alternative:equivalent",
    ]


def test_overall_metrics_macro_average_answerable_questions():
    results = [
        {
            "answerability": "answerable",
            "retrieval_status": "ok",
            "recall_at_5": 1.0 if index == 0 else 0.5,
            "mrr_at_5": 1.0 if index == 0 else 0.5,
            "complete_evidence_coverage_at_5": index == 0,
        }
        for index in range(26)
    ]
    results.extend(
        {
            "answerability": "unanswerable",
            "retrieval_status": "ok",
        }
        for _ in range(4)
    )

    metrics = calculate_overall_metrics(results)

    assert metrics["status"] == "complete"
    assert metrics["answerable_questions_evaluated"] == 26
    assert metrics["recall_at_5_macro"] == 0.5 + 0.5 / 26
    assert metrics["mrr_at_5_macro"] == 0.5 + 0.5 / 26
    assert metrics["complete_evidence_coverage_at_5_percent"] == 100 / 26


def test_overall_metrics_are_unavailable_when_an_answerable_query_errors():
    results = [
        {
            "answerability": "answerable",
            "retrieval_status": "ok",
            "recall_at_5": 1.0,
            "mrr_at_5": 1.0,
            "complete_evidence_coverage_at_5": True,
        }
        for _ in range(25)
    ]
    results.append(
        {
            "answerability": "answerable",
            "retrieval_status": "error",
        }
    )

    metrics = calculate_overall_metrics(results)

    assert metrics["status"] == "incomplete"
    assert metrics["answerable_questions_evaluated"] == 25
    assert metrics["recall_at_5_macro"] is None
    assert metrics["mrr_at_5_macro"] is None
    assert metrics["complete_evidence_coverage_at_5_percent"] is None
