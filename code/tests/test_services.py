"""Integration gate over the REAL stack: each adapter retrieves the correct answer from a live
PostgreSQL (RAW/OMOP) and HAPI FHIR server loaded with a 3-patient cohort. Slow (~90s; HAPI boot).
Skipped automatically if apptainer or the HAPI image is unavailable.
"""
import os
import shutil

import duckdb
import pytest

from core import services, loaders, oracle
from sources.adapters import RawAdapter, OmopAdapter, FhirAdapter
from core.cohort import _eligible_raw, _omop_subjects, _fhir_subjects

REFERENCE = 10000032

pytestmark = pytest.mark.skipif(
    shutil.which("apptainer") is None or not os.path.exists(services.HAPI_SIF),
    reason="needs apptainer + HAPI image (containers/hapi.sif)")


@pytest.fixture(scope="module")
def stack():
    con = duckdb.connect()
    res = sorted(_eligible_raw(con) & _omop_subjects(con) & set(_fhir_subjects(con)))
    cohort = sorted([REFERENCE] + [s for s in res if s != REFERENCE][:2])
    pg = services.PostgresService()
    hapi = None
    try:
        pg.start()
        loaders.load_raw_to_postgres(pg, cohort)
        loaders.load_omop_to_postgres(pg, cohort)
        hapi = services.HapiService(pg)
        hapi.start()
        loaders.load_fhir_to_hapi(hapi.base_url, cohort)
        yield {"pg": pg, "hapi": hapi}
    finally:
        if hapi:
            hapi.stop()
        pg.stop()


def test_raw_adapter_retrieves_gold(stack):
    a = RawAdapter(stack["pg"].connect(loaders.RAW_DB))
    r = a.execute(f"SELECT gender FROM patients WHERE subject_id={REFERENCE}")
    assert r.ok and oracle.norm_gender(r.rows[0]["gender"]) == "F"
    assert not a.execute("DROP TABLE patients").ok  # read-only guard
    a.close()


def test_omop_adapter_retrieves_gold(stack):
    a = OmopAdapter(stack["pg"].connect(loaders.OMOP_DB))
    r = a.execute("SELECT COUNT(DISTINCT co.condition_source_value) n FROM condition_occurrence co "
                  f"JOIN person p ON co.person_id=p.person_id WHERE p.person_source_value='{REFERENCE}'")
    assert r.ok and r.rows[0]["n"] == 21
    a.close()


def test_fhir_adapter_two_step_retrieval(stack):
    a = FhirAdapter(stack["hapi"].base_url)
    pt = a.execute({"resource_type": "Patient", "params": {"identifier": str(REFERENCE)}})
    assert pt.ok and len(pt.rows) == 1 and oracle.norm_gender(pt.rows[0]["gender"]) == "F"
    uuid = pt.rows[0]["id"]
    cond = a.execute({"resource_type": "Condition",
                      "params": {"subject": f"Patient/{uuid}", "_count": "200"}})
    assert cond.ok
    codes = {c["code"]["coding"][0]["code"] for c in cond.rows}
    assert len(codes) == 21
    cnt = a.execute({"resource_type": "Condition",
                     "params": {"subject": f"Patient/{uuid}", "_summary": "count"}})
    assert cnt.ok and cnt.rows[0]["total"] >= 21
    a.close()
