"""Spec-first question templates with per-format reference solvers (the de-circularized GT).

Each template carries: a precise English `spec` (pins down every choice so all three formats answer
the SAME question), the natural-language `text` shown to the agent, and a `solve` function per format
that computes the reference answer FROM THAT FORMAT's own data — returning a SolveResult(value,
evidence_ids, ref_query) or raising Uncomputable when the format genuinely cannot satisfy the spec.
An optional `solve2` gives a second independent in-format method for triangulation.

Solvers run over the trusted DuckDB cohort cache (db.py) — fast, offline, and separate from agent
eval (which hits the live Postgres/HAPI servers). Difficulty tiers L1-L4 (see `tier`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from core.oracle import norm_gender, norm_icd
from gtbuild.ground_truth import pick_lab_itemid


class Uncomputable(Exception):
    """Raised by a solver when the format's data cannot answer the question per the spec."""


@dataclass
class SolveResult:
    value: Any
    evidence_ids: list           # canonical supporting ids (codes / hadm_ids / [iso-time]); [] for scalars
    ref_query: str               # the reference query, for provenance/audit


@dataclass
class Template:
    id: str
    tier: str                    # L1 | L2 | L3 | L4
    answer_type: str             # numeric | categorical | boolean | set
    tolerance: float
    spec: str                    # the precise contract, identical across formats
    text: Callable               # (subject_id, params) -> NL question string
    solve: dict                  # {fmt: fn(con, sid, params) -> SolveResult}  (may raise Uncomputable)
    solve2: dict = field(default_factory=dict)   # optional secondary in-format method (triangulation)
    params_fn: Callable | None = None            # (raw_con, sid) -> dict, computed canonically from RAW


# ----------------------------------------------------------------- helpers -----
def _one(con, sql, args):
    r = con.execute(sql, args).fetchone()
    return r[0] if r else None


def _fhir_longest_hadm_encounter(con, sid, hadm):
    """The FHIR Encounter.reference whose encounter-hosp identifier == hadm (or Uncomputable)."""
    eref = _one(con,
                "SELECT 'Encounter/'||CAST(e.id AS VARCHAR) FROM Encounter e "
                "JOIN Patient p ON e.subject_ref=p.patient_ref "
                "WHERE p.subject_id=? AND list_contains(list_transform(e.identifier, x -> x.value), ?)",
                [str(sid), str(hadm)])
    if eref is None:
        raise Uncomputable(f"FHIR has no encounter for hadm {hadm}")
    return eref


def _omop_visit_for_hadm(con, sid, hadm):
    vid = _one(con,
               "SELECT v.visit_occurrence_id FROM visit_occurrence v JOIN person p ON v.person_id=p.person_id "
               "WHERE p.person_source_value=? AND split_part(v.visit_source_value,'|',2)=?",
               [str(sid), str(hadm)])
    if vid is None:
        raise Uncomputable(f"OMOP has no hadm-keyed visit for {hadm}")
    return vid


# ============================ params (canonical, from RAW) =====================
def _params_lab(raw, sid):
    itemid, label = pick_lab_itemid(raw, sid)
    if itemid is None:
        raise Uncomputable("patient has no numeric lab")
    return {"itemid": itemid, "lab_label": label}


def _params_lab_and_longest_hadm(raw, sid):
    p = _params_lab(raw, sid)
    hadm = _one(raw, "SELECT hadm_id FROM admissions WHERE subject_id=? "
                     "ORDER BY date_diff('second',admittime,dischtime) DESC, hadm_id LIMIT 1", [sid])
    if hadm is None:
        raise Uncomputable("patient has no admission")
    p["hadm"] = int(hadm)
    return p


def _params_longest_hadm(raw, sid):
    hadm = _one(raw, "SELECT hadm_id FROM admissions WHERE subject_id=? "
                     "ORDER BY date_diff('second',admittime,dischtime) DESC, hadm_id LIMIT 1", [sid])
    if hadm is None:
        raise Uncomputable("patient has no admission")
    return {"hadm": int(hadm)}


# ================================ L1: lookups =================================
def _gender_raw(con, sid, p):
    v = _one(con, "SELECT gender FROM patients WHERE subject_id=?", [sid])
    return SolveResult(norm_gender(v), [], "SELECT gender FROM patients WHERE subject_id=:sid")


def _gender_omop(con, sid, p):
    v = _one(con, "SELECT c.concept_name FROM person pe JOIN concept c ON pe.gender_concept_id=c.concept_id "
                  "WHERE pe.person_source_value=?", [str(sid)]) or \
        _one(con, "SELECT gender_source_value FROM person WHERE person_source_value=?", [str(sid)])
    return SolveResult(norm_gender(v), [], "person JOIN concept ON gender_concept_id")


def _gender_fhir(con, sid, p):
    v = _one(con, "SELECT gender FROM Patient WHERE subject_id=?", [str(sid)])
    return SolveResult(norm_gender(v), [], "GET Patient?identifier=:sid -> gender")


def _deceased_raw(con, sid, p):
    v = _one(con, "SELECT dod FROM patients WHERE subject_id=?", [sid])
    return SolveResult(v is not None, [], "patients.dod IS NOT NULL")


def _deceased_omop(con, sid, p):
    n = _one(con, "SELECT COUNT(*) FROM death d JOIN person pe ON d.person_id=pe.person_id "
                  "WHERE pe.person_source_value=?", [str(sid)])
    return SolveResult(bool(n), [], "EXISTS row in death")


def _deceased_fhir(con, sid, p):
    v = _one(con, "SELECT deceasedDateTime FROM Patient WHERE subject_id=?", [str(sid)])
    return SolveResult(v is not None, [], "Patient.deceasedDateTime present")


# ============================ L2: single-table agg ============================
def _ndx_raw(con, sid, p):
    codes = [norm_icd(r[0]) for r in con.execute(
        "SELECT DISTINCT icd_code FROM diagnoses_icd WHERE subject_id=?", [sid]).fetchall()]
    return SolveResult(len(set(codes)), sorted(set(codes)),
                       "COUNT(DISTINCT icd_code) FROM diagnoses_icd")


def _ndx_omop(con, sid, p):
    codes = [norm_icd(r[0]) for r in con.execute(
        "SELECT DISTINCT co.condition_source_value FROM condition_occurrence co "
        "JOIN person pe ON co.person_id=pe.person_id WHERE pe.person_source_value=?", [str(sid)]).fetchall()]
    return SolveResult(len(set(codes)), sorted(set(codes)),
                       "COUNT(DISTINCT condition_source_value)")


def _ndx_fhir(con, sid, p):
    codes = [norm_icd(r[0]) for r in con.execute(
        "SELECT DISTINCT c.code.coding[1].code FROM Condition c JOIN Patient pt ON c.subject_ref=pt.patient_ref "
        "WHERE pt.subject_id=?", [str(sid)]).fetchall()]
    return SolveResult(len(set(codes)), sorted(set(codes)),
                       "distinct Condition.code.coding.code")


def _nadm_raw(con, sid, p):
    hadms = [int(r[0]) for r in con.execute(
        "SELECT DISTINCT hadm_id FROM admissions WHERE subject_id=?", [sid]).fetchall()]
    return SolveResult(len(hadms), sorted(hadms), "COUNT(DISTINCT hadm_id) FROM admissions")


def _nadm_omop(con, sid, p):
    hadms = [int(r[0]) for r in con.execute(
        "SELECT DISTINCT split_part(v.visit_source_value,'|',2) FROM visit_occurrence v "
        "JOIN person pe ON v.person_id=pe.person_id WHERE pe.person_source_value=? "
        "AND regexp_matches(split_part(v.visit_source_value,'|',2),'^[0-9]{8}$')", [str(sid)]).fetchall()]
    return SolveResult(len(hadms), sorted(hadms), "distinct 8-digit hadm in visit_source_value")


def _nadm_fhir(con, sid, p):
    hadms = [int(r[0]) for r in con.execute(
        "SELECT DISTINCT i.value FROM Encounter e JOIN Patient pt ON e.subject_ref=pt.patient_ref, "
        "UNNEST(e.identifier) AS t(i) WHERE pt.subject_id=? AND i.system LIKE '%encounter-hosp%'",
        [str(sid)]).fetchall()]
    return SolveResult(len(hadms), sorted(hadms), "distinct Encounter encounter-hosp identifier")


def _recentlab_raw(con, sid, p):
    r = con.execute("SELECT valuenum FROM labevents WHERE subject_id=? AND itemid=? AND valuenum IS NOT NULL "
                    "ORDER BY charttime DESC LIMIT 1", [sid, p["itemid"]]).fetchone()
    if not r:
        raise Uncomputable("no numeric lab for itemid")
    return SolveResult(float(r[0]), [], "labevents ORDER BY charttime DESC LIMIT 1")


def _recentlab_omop(con, sid, p):
    r = con.execute("SELECT m.value_as_number FROM measurement m JOIN person pe ON m.person_id=pe.person_id "
                    "WHERE pe.person_source_value=? AND m.measurement_source_value=? AND m.value_as_number IS NOT NULL "
                    "ORDER BY m.measurement_datetime DESC LIMIT 1", [str(sid), str(p["itemid"])]).fetchone()
    if not r:
        raise Uncomputable("OMOP has no numeric measurement for itemid")
    return SolveResult(float(r[0]), [], "measurement ORDER BY measurement_datetime DESC LIMIT 1")


def _recentlab_fhir(con, sid, p):
    r = con.execute("SELECT o.valueQuantity.value FROM Observation o JOIN Patient pt ON o.subject_ref=pt.patient_ref "
                    "WHERE pt.subject_id=? AND o.code.coding[1].code=? AND o.valueQuantity.value IS NOT NULL "
                    "ORDER BY o.effectiveDateTime DESC LIMIT 1", [str(sid), str(p["itemid"])]).fetchone()
    if not r:
        raise Uncomputable("FHIR has no numeric observation for itemid")
    return SolveResult(float(r[0]), [], "Observation?code=itemid&_sort=-date -> valueQuantity.value")


# ============================ L3: multi-hop / joins ===========================
def _recentlab_inadm_raw(con, sid, p):
    r = con.execute("SELECT valuenum FROM labevents WHERE subject_id=? AND hadm_id=? AND itemid=? "
                    "AND valuenum IS NOT NULL ORDER BY charttime DESC LIMIT 1",
                    [sid, p["hadm"], p["itemid"]]).fetchone()
    if not r:
        raise Uncomputable("no numeric lab for itemid during that admission")
    return SolveResult(float(r[0]), [], "labevents WHERE hadm_id=:hadm ORDER BY charttime DESC")


def _recentlab_inadm_omop(con, sid, p):
    vid = _omop_visit_for_hadm(con, sid, p["hadm"])
    r = con.execute("SELECT value_as_number FROM measurement WHERE visit_occurrence_id=? "
                    "AND measurement_source_value=? AND value_as_number IS NOT NULL "
                    "ORDER BY measurement_datetime DESC LIMIT 1", [vid, str(p["itemid"])]).fetchone()
    if not r:
        raise Uncomputable("OMOP: no measurement for itemid in that visit")
    return SolveResult(float(r[0]), [], "measurement WHERE visit_occurrence_id (hadm-mapped)")


def _recentlab_inadm_fhir(con, sid, p):
    eref = _fhir_longest_hadm_encounter(con, sid, p["hadm"])
    r = con.execute("SELECT o.valueQuantity.value FROM Observation o JOIN Patient pt ON o.subject_ref=pt.patient_ref "
                    "WHERE pt.subject_id=? AND o.code.coding[1].code=? AND o.valueQuantity.value IS NOT NULL "
                    "AND o.encounter.reference=? ORDER BY o.effectiveDateTime DESC LIMIT 1",
                    [str(sid), str(p["itemid"]), eref]).fetchone()
    if not r:
        raise Uncomputable("FHIR: no observation for itemid in that encounter")
    return SolveResult(float(r[0]), [], "Observation where encounter=hadm-encounter -> valueQuantity")


def _nabnormal_raw(con, sid, p):
    n = _one(con, "SELECT COUNT(*) FROM labevents WHERE subject_id=? AND valuenum IS NOT NULL "
                  "AND ((ref_range_lower IS NOT NULL AND valuenum<ref_range_lower) "
                  "OR (ref_range_upper IS NOT NULL AND valuenum>ref_range_upper))", [sid])
    return SolveResult(int(n), [], "labevents valuenum outside [ref_range_lower,ref_range_upper]")


def _nabnormal_omop(con, sid, p):
    n = _one(con, "SELECT COUNT(*) FROM measurement m JOIN person pe ON m.person_id=pe.person_id "
                  "WHERE pe.person_source_value=? AND m.value_as_number IS NOT NULL "
                  "AND ((m.range_low IS NOT NULL AND m.value_as_number<m.range_low) "
                  "OR (m.range_high IS NOT NULL AND m.value_as_number>m.range_high))", [str(sid)])
    return SolveResult(int(n), [], "measurement value_as_number outside [range_low,range_high]")


def _nabnormal_fhir(con, sid, p):
    # FHIR referenceRange is nested per Observation; low/high under referenceRange[1].low.value
    n = _one(con, "SELECT COUNT(*) FROM Observation o JOIN Patient pt ON o.subject_ref=pt.patient_ref "
                  "WHERE pt.subject_id=? AND o.valueQuantity.value IS NOT NULL AND o.referenceRange IS NOT NULL "
                  "AND ((o.referenceRange[1].low.value IS NOT NULL AND o.valueQuantity.value<o.referenceRange[1].low.value) "
                  "OR (o.referenceRange[1].high.value IS NOT NULL AND o.valueQuantity.value>o.referenceRange[1].high.value))",
                  [str(sid)])
    return SolveResult(int(n), [], "Observation valueQuantity outside referenceRange low/high")


# ================================ L4: temporal ================================
def _los_raw(con, sid, p):
    h = _one(con, "SELECT date_diff('hour',admittime,dischtime) FROM admissions WHERE subject_id=? AND hadm_id=?",
             [sid, p["hadm"]])
    if h is None:
        raise Uncomputable("no admission times")
    return SolveResult(int(h), [], "date_diff('hour',admittime,dischtime) for longest hadm")


def _los_omop(con, sid, p):
    vid = _omop_visit_for_hadm(con, sid, p["hadm"])
    h = _one(con, "SELECT date_diff('hour',visit_start_datetime,visit_end_datetime) FROM visit_occurrence "
                  "WHERE visit_occurrence_id=?", [vid])
    if h is None:
        raise Uncomputable("no visit times")
    return SolveResult(int(h), [], "date_diff hours over visit start/end (hadm-mapped visit)")


def _los_fhir(con, sid, p):
    eref = _fhir_longest_hadm_encounter(con, sid, p["hadm"])
    eid = eref.split("/", 1)[1]
    h = _one(con, "SELECT date_diff('hour',period.start,period.\"end\") FROM Encounter WHERE CAST(id AS VARCHAR)=?",
             [eid])
    if h is None:
        raise Uncomputable("no encounter period")
    return SolveResult(int(h), [], "date_diff hours over Encounter.period start/end")


# =============================== registry =====================================
def _t(sid, p, s):  # tiny text helper
    return s


TEMPLATES = {
    "patient_gender": Template(
        "patient_gender", "L1", "categorical", 0.0,
        spec="The patient's recorded administrative sex, normalized to 'M' or 'F'.",
        text=lambda sid, p: f"What is the recorded sex/gender of the patient with subject_id {sid}? "
                            f"Answer with a single letter: 'M' or 'F'.",
        solve={"raw": _gender_raw, "omop": _gender_omop, "fhir": _gender_fhir}),
    "patient_deceased": Template(
        "patient_deceased", "L1", "boolean", 0.0,
        spec="Whether the patient has any recorded date/record of death (true/false).",
        text=lambda sid, p: f"Is there a recorded date of death for the patient with subject_id {sid}? "
                            f"Answer 'true' or 'false'.",
        solve={"raw": _deceased_raw, "omop": _deceased_omop, "fhir": _deceased_fhir}),
    "count_distinct_dx": Template(
        "count_distinct_dx", "L2", "numeric", 0.0,
        spec="Count of DISTINCT ICD diagnosis code strings (dots stripped, case-insensitive) recorded "
             "for the patient across all admissions; includes codes regardless of standard-concept mapping.",
        text=lambda sid, p: f"How many DISTINCT ICD diagnosis codes are recorded for the patient with "
                            f"subject_id {sid}, across all admissions? Answer with an integer.",
        solve={"raw": _ndx_raw, "omop": _ndx_omop, "fhir": _ndx_fhir}),
    "count_admissions": Template(
        "count_admissions", "L2", "numeric", 0.0,
        spec="Count of DISTINCT hospital admissions (hadm_id) for the patient.",
        text=lambda sid, p: f"How many distinct hospital admissions does the patient with subject_id {sid} "
                            f"have? Answer with an integer.",
        solve={"raw": _nadm_raw, "omop": _nadm_omop, "fhir": _nadm_fhir}),
    "most_recent_lab_value": Template(
        "most_recent_lab_value", "L2", "numeric", 1e-3,
        spec="The numeric value of the most recent (latest timestamp) result for the given lab itemid.",
        text=lambda sid, p: f"What is the most recent recorded value of the lab test '{p['lab_label']}' "
                            f"(itemid {p['itemid']}) for the patient with subject_id {sid}? Numeric value only.",
        solve={"raw": _recentlab_raw, "omop": _recentlab_omop, "fhir": _recentlab_fhir},
        params_fn=_params_lab),
    "recent_lab_in_longest_admission": Template(
        "recent_lab_in_longest_admission", "L3", "numeric", 1e-3,
        spec="The most recent value of the given lab itemid measured DURING the patient's longest "
             "hospital admission (the hadm with the greatest dischtime-admittime).",
        text=lambda sid, p: f"During the LONGEST hospital admission of the patient with subject_id {sid}, "
                            f"what was the most recent value of the lab '{p['lab_label']}' (itemid {p['itemid']})? "
                            f"Numeric value only.",
        solve={"raw": _recentlab_inadm_raw, "omop": _recentlab_inadm_omop, "fhir": _recentlab_inadm_fhir},
        params_fn=_params_lab_and_longest_hadm),
    "count_abnormal_labs": Template(
        "count_abnormal_labs", "L3", "numeric", 0.0,
        spec="Count of the patient's numeric lab results that fall OUTSIDE their recorded reference "
             "range (value < low or value > high), across all labs.",
        text=lambda sid, p: f"How many of the patient's lab results (subject_id {sid}) are outside their "
                            f"recorded reference range (abnormal)? Answer with an integer.",
        solve={"raw": _nabnormal_raw, "omop": _nabnormal_omop, "fhir": _nabnormal_fhir}),
    "longest_admission_los_hours": Template(
        "longest_admission_los_hours", "L4", "numeric", 1.0,
        spec="Length of stay in whole hours (discharge minus admit) of the patient's longest admission.",
        text=lambda sid, p: f"What is the length of stay, in hours, of the LONGEST hospital admission of "
                            f"the patient with subject_id {sid}? Answer with an integer number of hours.",
        solve={"raw": _los_raw, "omop": _los_omop, "fhir": _los_fhir},
        params_fn=_params_longest_hadm),
}

PILOT_TEMPLATES = list(TEMPLATES)   # all tiers authored; gt build validates, pilot reviews L1-L3 first
