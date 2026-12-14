from scripts.evaluate_retrieval import (
    calculate_overall_metrics,
    score_answerable_question,
)


def test_score_requires_all_evidence_groups_and_uses_reciprocal_rank():
    scored = score_answerable_question(
        ["required:first", "required:second"],
        [],
        ["unrelated:chunk", "required:second"],
    )

    assert scored["recall_at_5"] == 0.5
    assert scored["mrr_at_5"] == 0.5
    assert scored["complete_evidence_coverage_at_5"] is False
    assert scored["evidence_groups_hit"] == 1
    assert scored["required_gold_ids_retrieved"] == ["required:second"]
    assert scored["required_gold_ids_missed"] == ["required:first"]


def test_alternative_satisfies_one_group_without_double_counting():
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
    assert scored["required_gold_ids_retrieved"] == ["required:primary"]
    assert scored["alternative_gold_ids_retrieved"] == ["alternative:equivalent"]


def test_alternative_alone_completes_group_when_required_id_is_absent():
    scored = score_answerable_question(
        ["required:primary"],
        ["alternative:equivalent"],
        ["unrelated:chunk", "alternative:equivalent"],
    )

    assert scored["recall_at_5"] == 1.0
    assert scored["mrr_at_5"] == 0.5
    assert scored["complete_evidence_coverage_at_5"] is True
    assert scored["required_gold_ids_missed"] == ["required:primary"]
    assert scored["evidence_group_results"][0]["hit"] is True


def test_overall_metrics_are_not_reported_for_incomplete_answerable_set():
    answerable_results = [
        {
            "answerability": "answerable",
            "retrieval_status": "ok",
            "recall_at_5": 1.0,
            "mrr_at_5": 1.0,
            "complete_evidence_coverage_at_5": True,
        }
        for _ in range(25)
    ]
    answerable_results.append(
        {"answerability": "answerable", "retrieval_status": "error"}
    )
    answerable_results.extend(
        {"answerability": "unanswerable", "retrieval_status": "ok"}
        for _ in range(4)
    )

    metrics = calculate_overall_metrics(answerable_results)

    assert metrics["status"] == "incomplete"
    assert metrics["answerable_questions_evaluated"] == 25
    assert metrics["recall_at_5_macro"] is None
    assert metrics["mrr_at_5_macro"] is None
    assert metrics["complete_evidence_coverage_at_5_percent"] is None
