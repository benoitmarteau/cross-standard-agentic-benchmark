"""Trusted reference queries — the "oracle" — one deterministic answer per (format, template).

RAW oracle == ground truth (canonical). OMOP/FHIR oracles are used to compute, per question,
whether each format's data actually CONTAINS the answer (`answerable`) — i.e. cross-format ETL
fidelity. They are also reused by the adapter tests. These are OUR trusted queries; they are
NOT what the agent runs (the agent writes its own queries via the adapters).

All SQL is written against the cohort-scoped connections from db.py and verified in docs/AUDIT.md.
"""
from __future__ import annotations

import math


# ---------------------------------------------------------- normalization ------
def norm_gender(x):
    """Map any gender encoding to 'M' / 'F' / None. (RAW F/M, OMOP FEMALE/F, FHIR female.)"""
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in ("f", "female"):
        return "F"
    if s in ("m", "male"):
        return "M"
    return None


def norm_icd(code) -> str:
    return str(code).replace(".", "").strip().upper()


def values_equal(a, b, answer_type, tol) -> bool:
    """Type-aware equality used for answerability AND scoring (metrics.py reuses this)."""
    if a is None or b is None:
        return a is None and b is None
    if answer_type == "numeric":
        a, b = float(a), float(b)
        if b == 0:
            return abs(a - b) <= tol
        return abs(a - b) <= tol or abs(a - b) / abs(b) <= tol
    if answer_type == "boolean":
        return bool(a) == bool(b)
    return str(a).strip().lower() == str(b).strip().lower()


# ------------------------------------------------------------------ RAW --------
def raw_gender(con, sid):
    r = con.execute("SELECT gender FROM patients WHERE subject_id=?", [sid]).fetchone()
    return norm_gender(r[0]) if r else None


def raw_deceased(con, sid):
    r = con.execute("SELECT dod FROM patients WHERE subject_id=?", [sid]).fetchone()
    return (r is not None) and (r[0] is not None)


def raw_n_dx(con, sid):
    return con.execute(
        "SELECT COUNT(DISTINCT icd_code) FROM diagnoses_icd WHERE subject_id=?", [sid]
    ).fetchone()[0]


def raw_n_adm(con, sid):
    return con.execute(
        "SELECT COUNT(DISTINCT hadm_id) FROM admissions WHERE subject_id=?", [sid]
    ).fetchone()[0]


def raw_recent_lab(con, sid, itemid):
    r = con.execute(
        "SELECT valuenum FROM labevents WHERE subject_id=? AND itemid=? "
        "AND valuenum IS NOT NULL ORDER BY charttime DESC LIMIT 1", [sid, itemid]
    ).fetchone()
    return r[0] if r else None


# ----------------------------------------------------------------- OMOP --------
def omop_gender(con, sid):
    r = con.execute(
        "SELECT c.concept_name, p.gender_source_value FROM person p "
        "LEFT JOIN concept c ON p.gender_concept_id=c.concept_id "
        "WHERE p.person_source_value=?", [str(sid)]
    ).fetchone()
    if not r:
        return None
    return norm_gender(r[0]) or norm_gender(r[1])


def omop_deceased(con, sid):
    # This OMOP instance's `death` table is sparse (see AUDIT D-note). The trusted OMOP answer is
    # "is there a death record"; for truly-dead patients with no record this differs from RAW,
    # which is exactly the answerability gap we measure.
    r = con.execute(
        "SELECT COUNT(*) FROM death d JOIN person p ON d.person_id=p.person_id "
        "WHERE p.person_source_value=?", [str(sid)]
    ).fetchone()
    return bool(r[0])


def omop_n_dx(con, sid):
    return con.execute(
        "SELECT COUNT(DISTINCT co.condition_source_value) FROM condition_occurrence co "
        "JOIN person p ON co.person_id=p.person_id WHERE p.person_source_value=?", [str(sid)]
    ).fetchone()[0]


def omop_n_adm(con, sid):
    # hadm_id is embedded in visit_source_value as 'subject|<hadm-or-date>'. Recover the
    # 8-digit hadm component; date-keyed visits (~81%) are ignored. (AUDIT D2.)
    return con.execute(
        "SELECT COUNT(DISTINCT split_part(v.visit_source_value,'|',2)) "
        "FROM visit_occurrence v JOIN person p ON v.person_id=p.person_id "
        "WHERE p.person_source_value=? "
        "AND regexp_matches(split_part(v.visit_source_value,'|',2),'^[0-9]{8}$')",
        [str(sid)]
    ).fetchone()[0]


def omop_recent_lab(con, sid, itemid):
    r = con.execute(
        "SELECT m.value_as_number FROM measurement m JOIN person p ON m.person_id=p.person_id "
        "WHERE p.person_source_value=? AND m.measurement_source_value=? "
        "AND m.value_as_number IS NOT NULL ORDER BY m.measurement_datetime DESC LIMIT 1",
        [str(sid), str(itemid)]
    ).fetchone()
    return r[0] if r else None


# ----------------------------------------------------------------- FHIR --------
def fhir_gender(con, sid):
    r = con.execute("SELECT gender FROM Patient WHERE subject_id=?", [str(sid)]).fetchone()
    return norm_gender(r[0]) if r else None


def fhir_deceased(con, sid):
    r = con.execute(
        "SELECT deceasedDateTime FROM Patient WHERE subject_id=?", [str(sid)]
    ).fetchone()
    return (r is not None) and (r[0] is not None)


def fhir_n_dx(con, sid):
    return con.execute(
        "SELECT COUNT(DISTINCT c.code.coding[1].code) FROM Condition c "
        "JOIN Patient p ON c.subject_ref=p.patient_ref WHERE p.subject_id=?", [str(sid)]
    ).fetchone()[0]


def fhir_n_adm(con, sid):
    return con.execute(
        "SELECT COUNT(DISTINCT idr.value) FROM ("
        "  SELECT UNNEST(e.identifier) idr FROM Encounter e "
        "  JOIN Patient p ON e.subject_ref=p.patient_ref WHERE p.subject_id=?"
        ") WHERE idr.system LIKE '%encounter-hosp%'", [str(sid)]
    ).fetchone()[0]


def fhir_recent_lab(con, sid, itemid):
    r = con.execute(
        "SELECT o.valueQuantity.value FROM Observation o "
        "JOIN Patient p ON o.subject_ref=p.patient_ref "
        "WHERE p.subject_id=? AND o.code.coding[1].code=? "
        "AND o.valueQuantity.value IS NOT NULL "
        "ORDER BY o.effectiveDateTime DESC LIMIT 1", [str(sid), str(itemid)]
    ).fetchone()
    return float(r[0]) if r and r[0] is not None else None


# ------------------------------------------------------------- dispatch --------
# template -> {format -> fn(con, sid, **params)}
_ORACLES = {
    "patient_gender": {"raw": raw_gender, "omop": omop_gender, "fhir": fhir_gender},
    "patient_deceased": {"raw": raw_deceased, "omop": omop_deceased, "fhir": fhir_deceased},
    "count_distinct_dx": {"raw": raw_n_dx, "omop": omop_n_dx, "fhir": fhir_n_dx},
    "count_admissions": {"raw": raw_n_adm, "omop": omop_n_adm, "fhir": fhir_n_adm},
    "most_recent_lab_value": {"raw": raw_recent_lab, "omop": omop_recent_lab, "fhir": fhir_recent_lab},
}


def oracle_answer(con, fmt: str, template: str, subject_id: int, params: dict):
    """Trusted answer for (format, template, patient). params may carry e.g. itemid."""
    fn = _ORACLES[template][fmt]
    if template == "most_recent_lab_value":
        return fn(con, subject_id, params["itemid"])
    return fn(con, subject_id)
