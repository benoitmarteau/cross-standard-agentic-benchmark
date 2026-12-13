"""Cross-format resolvability of patients."""
import duckdb

from core.cohort import _eligible_raw, _omop_subjects, _fhir_subjects

REFERENCE = 10000032
FAKE = 999999999


def test_reference_resolves_in_all_formats():
    con = duckdb.connect()
    assert REFERENCE in _eligible_raw(con)
    assert REFERENCE in _omop_subjects(con)
    assert REFERENCE in _fhir_subjects(con)


def test_fake_subject_absent_everywhere():
    con = duckdb.connect()
    assert FAKE not in _omop_subjects(con)
    assert FAKE not in _fhir_subjects(con)


def test_fhir_subjects_maps_to_uuid():
    con = duckdb.connect()
    fhir = _fhir_subjects(con)
    uuid = fhir[REFERENCE]
    assert isinstance(uuid, str) and len(uuid) >= 32
