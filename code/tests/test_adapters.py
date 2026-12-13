"""Data-fairness gate (oracle layer over the cohort cache): do the three formats agree on
ground truth, and is cross-format drift correctly detected? Adapter-over-real-servers retrieval
is tested separately in test_services.py (needs Postgres + HAPI)."""
from core import oracle
from gtbuild.ground_truth import pick_lab_itemid

REFERENCE = 10000032
UNIVERSAL = ["patient_gender", "count_distinct_dx", "most_recent_lab_value"]


def _params(raw, sid, template):
    if template == "most_recent_lab_value":
        itemid, label = pick_lab_itemid(raw, sid)
        return {"itemid": itemid, "lab_label": label} if itemid else None
    return {}


def test_reference_exact_agreement(conns):
    """Validates the oracles: the hand-verified reference patient agrees across all 3 formats
    on the universally-answerable templates."""
    raw = conns["raw"]
    for template in UNIVERSAL:
        p = _params(raw, REFERENCE, template)
        gold = oracle.oracle_answer(raw, "raw", template, REFERENCE, p)
        atype = "categorical" if template == "patient_gender" else "numeric"
        tol = 1e-3 if template == "most_recent_lab_value" else 0.0
        for fmt in ("omop", "fhir"):
            got = oracle.oracle_answer(conns[fmt], fmt, template, REFERENCE, p)
            assert oracle.values_equal(got, gold, atype, tol), \
                f"{fmt} disagrees on {template} for {REFERENCE}: {got} != {gold}"


def test_answerability_detects_real_omop_drift(conns):
    """OMOP ETL drops some diagnoses (subject 10000084: 9 distinct ICD in RAW/FHIR, 6 in OMOP).
    The machinery must flag OMOP as NOT reproducing gold here while FHIR does."""
    DRIFT = 10000084
    raw = conns["raw"]
    gold = oracle.oracle_answer(raw, "raw", "count_distinct_dx", DRIFT, {})
    omop = oracle.oracle_answer(conns["omop"], "omop", "count_distinct_dx", DRIFT, {})
    fhir = oracle.oracle_answer(conns["fhir"], "fhir", "count_distinct_dx", DRIFT, {})
    assert gold == 9 and fhir == 9 and omop == 6
    assert oracle.values_equal(fhir, gold, "numeric", 0.0) is True
    assert oracle.values_equal(omop, gold, "numeric", 0.0) is False


def test_answerability_flags_known_gaps(conns):
    """deceased: answerable in RAW/FHIR, NOT OMOP (empty death table)."""
    raw, omop, fhir = conns["raw"], conns["omop"], conns["fhir"]
    assert oracle.oracle_answer(raw, "raw", "patient_deceased", REFERENCE, {}) is True
    assert oracle.oracle_answer(fhir, "fhir", "patient_deceased", REFERENCE, {}) is True
    assert oracle.oracle_answer(omop, "omop", "patient_deceased", REFERENCE, {}) is False
