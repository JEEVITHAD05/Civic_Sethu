from civic_saathi.citation_display import (
    citation_excerpt,
    citation_matches_query,
    scoped_section_passage,
    section_for_excerpt,
    section_title_for_passage,
    select_primary_citations,
)
from civic_saathi.demo_retriever import load_demo1_evidence_dataset


def test_excerpt_is_an_exact_relevant_sentence_including_punctuation():
    passage = (
        "A different provision concerns appeals. "
        "The authority shall record a mutation in the register. "
        "This extracted text is not confirmed as current law."
    )

    excerpt, reliable = citation_excerpt(
        passage,
        "Who registers a mutation?",
        answer="The mutation is recorded by the authority.",
    )

    assert reliable
    assert excerpt == "The authority shall record a mutation in the register."
    assert passage[passage.index(excerpt):passage.index(excerpt) + len(excerpt)] == excerpt


def test_excerpt_falls_back_to_a_short_verbatim_opening():
    passage = "Opening source wording, followed by a very long unbroken passage " + ("law " * 120)

    excerpt, reliable = citation_excerpt(passage, "mutation registration", max_chars=48)

    assert not reliable
    assert 0 < len(excerpt) <= 48
    assert passage.startswith(excerpt)


def test_query_match_excludes_unrelated_retrieved_citations():
    related = {"passage": "The authority shall record a mutation in the register."}
    unrelated = {"passage": "A licence may be renewed by submitting a vehicle form."}

    assert citation_matches_query(related, "Who registers a mutation?")
    assert not citation_matches_query(unrelated, "Who registers a mutation?")
    assert not citation_matches_query(related, "   ")


def test_embedded_patta_book_heading_is_displayed_as_its_exact_subsection():
    record = next(
        item
        for item in load_demo1_evidence_dataset()
        if item["chunk_id"] == "KLR_ACT_S129"
    )
    heading = "129A. Patta Book"
    excerpt = record["text"][record["text"].index(heading):]
    excerpt = excerpt[:len(heading)]

    assert section_for_excerpt(record["text"], excerpt, "129") == "129A"


def test_rtc_information_query_displays_section_127_subsection_1_a_to_d():
    record = next(
        item
        for item in load_demo1_evidence_dataset()
        if item["chunk_id"] == "KLR_ACT_S127"
    )
    query = "What information is recorded in a Record of Rights (RTC)?"

    excerpt, reliable = citation_excerpt(record["text"], query)
    section = section_for_excerpt(record["text"], excerpt, record["section_number"])

    assert reliable
    assert section == "127"
    for clause in ("(1)", "(a)", "(b)", "(c)", "(d)"):
        assert clause in excerpt
    assert "names of persons who are holders" in excerpt
    assert "such other particulars as may be prescribed" in excerpt


def test_section_130_amendment_footnotes_do_not_override_section_number():
    record = next(
        item
        for item in load_demo1_evidence_dataset()
        if item["chunk_id"] == "KLR_ACT_S130"
    )
    marker = "(3) Any person who fails to furnish information"
    excerpt = record["text"][record["text"].index(marker):]
    excerpt = excerpt[:len(marker)]

    assert section_for_excerpt(record["text"], excerpt, record["section_number"]) == "130"


def test_section_129_mutation_query_prefers_section_129_over_129a_patta_book():
    record = next(
        item
        for item in load_demo1_evidence_dataset()
        if item["chunk_id"] == "KLR_ACT_S129"
    )
    query = (
        "My father passed away. How is inheritance of his agricultural land "
        "reported and reflected in the RTC?"
    )

    excerpt, reliable = citation_excerpt(
        record["text"],
        query,
        preferred_section="129",
    )
    section = section_for_excerpt(record["text"], excerpt, record["section_number"])

    assert reliable
    assert section == "129"
    assert "Patta Book" not in excerpt


def test_patta_book_query_still_selects_section_129a():
    record = next(
        item
        for item in load_demo1_evidence_dataset()
        if item["chunk_id"] == "KLR_ACT_S129"
    )
    query = "Who receives a Patta Book under Section 129A?"

    excerpt, reliable = citation_excerpt(
        record["text"],
        query,
        preferred_section="129",
    )
    section = section_for_excerpt(record["text"], excerpt, record["section_number"])

    assert reliable
    assert section == "129A"
    assert "Patta Book" in excerpt


def test_section_title_and_primary_citation_selection_prioritizes_cited_section():
    dataset = {item["chunk_id"]: item for item in load_demo1_evidence_dataset()}
    assert section_title_for_passage(dataset["KLR_ACT_S127"]["text"], "127") == "Record of Rights"
    assert section_title_for_passage(dataset["KLR_ACT_S129"]["text"], "129") == (
        "Registration of mutations and register of disputed cases"
    )
    assert section_title_for_passage(dataset["SAKALA_MUTATION_EXTRACT"]["text"]) == "Mutation Extract"

    citations = [
        {
            "section": "129",
            "title": "THE KARNATAKA LAND REVENUE ACT, 1964",
            "passage": dataset["KLR_ACT_S129"]["text"],
        },
        {
            "section": "130",
            "title": "THE KARNATAKA LAND REVENUE ACT, 1964",
            "passage": dataset["KLR_ACT_S130"]["text"],
        },
        {
            "section": "127",
            "title": "THE KARNATAKA LAND REVENUE ACT, 1964",
            "passage": dataset["KLR_ACT_S127"]["text"],
        },
    ]

    primary = select_primary_citations(
        citations,
        "What information is recorded in an RTC?",
        "Under Section 127(1) of the Karnataka Land Revenue Act, the RTC records holders, rights, and revenue.",
        max_citations=2,
    )
    assert [c["section"] for c in primary] == ["127"]

    two_needed = select_primary_citations(
        citations,
        "inheritance and mutation",
        "Report inheritance under Section 129? Also Section 130 obliges furnishing information.",
        max_citations=2,
    )
    assert [c["section"] for c in two_needed] == ["129", "130"]

    # Section 127 stays primary for RTC contents even if Section 129A/133 appear alongside it.
    s127_only = select_primary_citations(
        [
            {"section": "129", "title": "Act", "passage": dataset["KLR_ACT_S129"]["text"]},
            {"section": "127", "title": "Act", "passage": dataset["KLR_ACT_S127"]["text"]},
        ],
        "What information is recorded in an RTC?",
        "Section 127 covers the Record of Rights, while Section 129A mentions Patta Book.",
        max_citations=2,
    )
    assert [c["section"] for c in s127_only] == ["127"]

    # Section 129 and Section 129A text are cleanly scoped when displayed.
    s129_raw = dataset["KLR_ACT_S129"]["text"]
    assert "129A. Patta Book" not in scoped_section_passage(s129_raw, "129")
    scoped_129a = scoped_section_passage(s129_raw, "129A")
    assert scoped_129a.startswith("1[129A. Patta Book")
    assert "Register of Mutations" not in scoped_129a
