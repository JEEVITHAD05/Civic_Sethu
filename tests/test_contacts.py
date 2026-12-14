import json

from civic_saathi.contacts import load_contacts, verified_contacts


def test_no_unverified_contact_is_treated_as_verified():
    contacts = load_contacts()
    assert contacts == []
    assert verified_contacts(contacts) == []


def test_jurisdiction_filter_does_not_expose_unverified_office():
    assert verified_contacts(load_contacts(), jurisdiction="District X") == []


def test_malformed_contact_json_and_incomplete_contacts_are_skipped(tmp_path):
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{", encoding="utf-8")
    assert load_contacts(malformed) == []

    records = tmp_path / "records.json"
    records.write_text(
        json.dumps({"items": [
            {"id": "bad", "verification_status": "verified", "office": "Incomplete"},
            {"id": "unverified", "verification_status": "unverified"},
        ]}),
        encoding="utf-8",
    )
    assert len(load_contacts(records)) == 1
    assert verified_contacts(load_contacts(records)) == []


def test_verified_contacts_are_filtered_by_exact_jurisdiction(tmp_path):
    contact = {
        "id": "test-contact",
        "verification_status": "verified",
        "office": "Test office",
        "contact": "Test phone",
        "jurisdiction": "Test district",
        "source_url": "https://example.gov/directory",
        "source_organisation": "Test government source",
        "last_verified_date": "2026-01-01",
    }
    store = tmp_path / "contacts.json"
    store.write_text(json.dumps({"items": [contact]}), encoding="utf-8")

    loaded = load_contacts(store)

    assert verified_contacts(loaded, "Test district") == [contact]
    assert verified_contacts(loaded, "Other district") == []
