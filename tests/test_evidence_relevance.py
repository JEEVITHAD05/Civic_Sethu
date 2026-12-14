from civic_saathi.demo_retriever import DemoRetriever, load_demo1_evidence_dataset
from civic_saathi.evidence_relevance import is_demo1_evidence_sufficient


RTC_QUESTION = "How can I check the RTC of my agricultural land?"
INHERITANCE_QUESTION = "How is inheritance reflected in an RTC?"


def test_actual_rtc_and_inheritance_bm25_rankings_are_not_changed():
    retriever = DemoRetriever.from_demo1()
    rtc_results = retriever.retrieve(RTC_QUESTION, top_k=5, min_score=0)
    inheritance_results = retriever.retrieve(INHERITANCE_QUESTION, top_k=5, min_score=0)

    assert [item["chunk_id"] for item in rtc_results] == [
        "KLR_ACT_S128",
        "KLR_ACT_S129",
        "KLR_ACT_S132",
        "KLR_ACT_S131",
        "KLR_ACT_S127",
    ]
    assert [item["chunk_id"] for item in inheritance_results] == [
        "KLR_ACT_S128",
        "KLR_ACT_S135",
        "KLR_ACT_S133",
        "KLR_ACT_S132",
        "KLR_ACT_S131",
    ]
    assert not is_demo1_evidence_sufficient(RTC_QUESTION, rtc_results)
    assert is_demo1_evidence_sufficient(INHERITANCE_QUESTION, inheritance_results)


def test_section_129_parent_record_contains_the_patta_book_subsection():
    evidence = load_demo1_evidence_dataset()
    record = next(item for item in evidence if item["chunk_id"] == "KLR_ACT_S129")

    assert record["section_number"] == "129"
    assert "129A. Patta Book" in record["text"]


def test_rtc_acronym_query_matches_record_of_rights_evidence():
    retriever = DemoRetriever.from_demo1()
    query = "What details are recorded in RTC or Pahani?"
    results = retriever.retrieve(query, top_k=5, min_score=1.0)

    assert any(item["chunk_id"] == "KLR_ACT_S127" for item in results)
    assert is_demo1_evidence_sufficient(query, results)
