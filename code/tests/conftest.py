"""Shared fixtures. CPU-only; no vLLM. Builds cohort-scoped connections ONCE per session.

Integration tests require local MIMIC-IV, OMOP CDM, and MIMIC-IV-on-FHIR source files
configured via CSDB_MIMIC_HOSP_DIR, CSDB_OMOP_DIR, and CSDB_MIMIC_FHIR_DIR. They skip
automatically when those local datasets are not present.
"""
import pytest

from configs.paths import RAW_HOSP, OMOP_DIR, FHIR_DIR
from core import db
from core.cohort import _eligible_raw, _omop_subjects, _fhir_subjects

REFERENCE = 10000032  # Public MIMIC-IV demo reference subject_id


@pytest.fixture(scope="session")
def resolvable_subjects():
    if not (RAW_HOSP.exists() and OMOP_DIR.exists() and FHIR_DIR.exists()):
        pytest.skip("Local MIMIC-IV / OMOP / FHIR datasets not configured (set CSDB_* env vars)")
    import duckdb
    con = duckdb.connect()
    res = sorted(_eligible_raw(con) & _omop_subjects(con) & set(_fhir_subjects(con)))
    assert REFERENCE in res, "reference patient must be cross-format resolvable"
    return res


@pytest.fixture(scope="session")
def fixture_subjects(resolvable_subjects):
    subs = [REFERENCE] + [s for s in resolvable_subjects if s != REFERENCE][:2]
    return sorted(subs)


@pytest.fixture(scope="session")
def conns(fixture_subjects):
    c = {
        "raw": db.raw_conn(fixture_subjects),
        "omop": db.omop_conn(fixture_subjects),
        "fhir": db.fhir_conn(fixture_subjects),
    }
    yield c
    for con in c.values():
        con.close()
