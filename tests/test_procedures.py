import json

from civic_saathi.procedures import (
    load_procedures,
    verified_procedures,
)


def test_unverified_procedure_is_not_promoted():
    procedures = load_procedures()
    assert procedures == []
    assert verified_procedures(procedures) == []


def test_procedure_store_has_no_old_law_specific_entries():
    assert load_procedures() == []


def test_malformed_procedure_json_and_records_are_skipped(tmp_path):
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{", encoding="utf-8")
    assert load_procedures(malformed) == []

    records = tmp_path / "records.json"
    records.write_text(
        json.dumps({"items": [
            {"id": "bad", "status": "verified", "steps": [{"id": "x"}]},
            {"id": "unverified", "status": "unverified"},
        ]}),
        encoding="utf-8",
    )
    assert len(load_procedures(records)) == 1
    assert verified_procedures(load_procedures(records)) == []


def test_verified_procedure_requires_and_preserves_source_attribution(tmp_path):
    procedure = {
        "id": "test-verified-procedure",
        "status": "verified",
        "name": "Test procedure",
        "applicability": "Test applicability",
        "steps": [{"id": "step-1", "text": "Test step"}],
        "source_url": "https://example.gov/procedure",
        "source_organisation": "Test government source",
        "last_verified_date": "2026-01-01",
    }
    store = tmp_path / "procedures.json"
    store.write_text(json.dumps({"items": [procedure]}), encoding="utf-8")

    loaded = verified_procedures(load_procedures(store))

    assert loaded == [procedure]
    assert loaded[0]["source_url"] == "https://example.gov/procedure"
    assert loaded[0]["last_verified_date"] == "2026-01-01"
