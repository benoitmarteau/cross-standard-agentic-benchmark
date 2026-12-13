"""Retrieval tasks: cohort ('all patients with X' -> subject_id set) and per-patient
('patient's conditions/labs matching Y' -> code/itemid set). Set-valued, scored by precision/recall/F1.

Per-format reference solvers return a Python SET of format-agnostic keys (subject_id, ICD code with
dots stripped, or lab itemid), so GT-vs-GT (Jaccard) and agent scoring are well-defined across raw /
OMOP / FHIR. Difficulty tiers L1 (single attribute) -> L3 (conjunction); temporal/cohort-logic (L4/L5)
deferred. Drug-based cohorts deferred (fuzzy drug naming + cache extension needed).

Solvers run over the trusted DuckDB cohort cache (db.py), like the scalar GT (gt.py / specs.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from core.oracle import norm_icd

# ----------------------------------------------------------------- helpers -----
ICD_ANY_FHIR = ("list_contains(list_transform({col}.code.coding, x -> "
                "replace(upper(trim(x.code)),'.','')), ?)")   # scan all coding entries


def _subjects_raw_icd(con, code):
    return {int(r[0]) for r in con.execute(
        "SELECT DISTINCT subject_id FROM diagnoses_icd WHERE replace(upper(trim(icd_code)),'.','')=?",
        [code]).fetchall()}


def _subjects_omop_icd(con, code):
    return {int(r[0]) for r in con.execute(
        "SELECT DISTINCT CAST(p.person_source_value AS BIGINT) FROM condition_occurrence co "
        "JOIN person p ON co.person_id=p.person_id "
        "WHERE replace(upper(trim(co.condition_source_value)),'.','')=?", [code]).fetchall()}


def _subjects_fhir_icd(con, code):
    return {int(r[0]) for r in con.execute(
        "SELECT DISTINCT CAST(p.subject_id AS BIGINT) FROM Condition c "
        "JOIN Patient p ON c.subject_ref=p.patient_ref WHERE " + ICD_ANY_FHIR.format(col="c"),
        [code]).fetchall()}


def _subjects_raw_lab_above(con, itemid, thr):
    return {int(r[0]) for r in con.execute(
        "SELECT DISTINCT subject_id FROM labevents WHERE itemid=? AND valuenum>?",
        [itemid, thr]).fetchall()}


def _subjects_omop_lab_above(con, itemid, thr):
    return {int(r[0]) for r in con.execute(
        "SELECT DISTINCT CAST(p.person_source_value AS BIGINT) FROM measurement m "
        "JOIN person p ON m.person_id=p.person_id WHERE m.measurement_source_value=? "
        "AND m.value_as_number>?", [str(itemid), thr]).fetchall()}


def _subjects_fhir_lab_above(con, itemid, thr):
    return {int(r[0]) for r in con.execute(
        "SELECT DISTINCT CAST(p.subject_id AS BIGINT) FROM Observation o "
        "JOIN Patient p ON o.subject_ref=p.patient_ref WHERE o.code.coding[1].code=? "
        "AND o.valueQuantity.value>?", [str(itemid), thr]).fetchall()}


# ============================ cohort solvers ==================================
def cohort_gender(fmt):
    def raw(con, ids, p):
        return {int(r[0]) for r in con.execute(
            "SELECT subject_id FROM patients WHERE upper(substr(gender,1,1))=?", [p["gender"]]).fetchall()}, \
            "patients WHERE gender"

    def omop(con, ids, p):
        g = 8507 if p["gender"] == "M" else 8532
        return {int(r[0]) for r in con.execute(
            "SELECT CAST(person_source_value AS BIGINT) FROM person WHERE gender_concept_id=?", [g]).fetchall()}, \
            "person WHERE gender_concept_id"

    def fhir(con, ids, p):
        word = "male" if p["gender"] == "M" else "female"
        return {int(r[0]) for r in con.execute(
            "SELECT CAST(subject_id AS BIGINT) FROM Patient WHERE lower(gender)=?", [word]).fetchall()}, \
            "Patient WHERE gender"
    return {"raw": raw, "omop": omop, "fhir": fhir}[fmt]


def cohort_icd(fmt):
    fns = {"raw": _subjects_raw_icd, "omop": _subjects_omop_icd, "fhir": _subjects_fhir_icd}

    def solve(con, ids, p):
        return fns[fmt](con, p["icd"]), f"{fmt}: subjects with ICD {p['icd']}"
    return solve


def cohort_lab_above(fmt):
    fns = {"raw": _subjects_raw_lab_above, "omop": _subjects_omop_lab_above, "fhir": _subjects_fhir_lab_above}

    def solve(con, ids, p):
        return fns[fmt](con, p["itemid"], p["threshold"]), f"{fmt}: subjects with lab {p['itemid']}>{p['threshold']}"
    return solve


def cohort_icd_and_lab(fmt):
    icd, lab = cohort_icd(fmt), cohort_lab_above(fmt)

    def solve(con, ids, p):
        a, _ = icd(con, ids, p)
        b, _ = lab(con, ids, p)
        return a & b, f"{fmt}: ICD {p['icd']} AND lab {p['itemid']}>{p['threshold']}"
    return solve


# ============================ per-patient solvers =============================
def patient_dx_codes(fmt):
    def raw(con, sid, p):
        return {norm_icd(r[0]) for r in con.execute(
            "SELECT DISTINCT icd_code FROM diagnoses_icd WHERE subject_id=?", [sid]).fetchall()}, "distinct icd_code"

    def omop(con, sid, p):
        return {norm_icd(r[0]) for r in con.execute(
            "SELECT DISTINCT co.condition_source_value FROM condition_occurrence co "
            "JOIN person pe ON co.person_id=pe.person_id WHERE pe.person_source_value=?", [str(sid)]).fetchall()}, \
            "distinct condition_source_value"

    def fhir(con, sid, p):
        return {norm_icd(r[0]) for r in con.execute(
            "SELECT DISTINCT c.code.coding[1].code FROM Condition c JOIN Patient pt ON c.subject_ref=pt.patient_ref "
            "WHERE pt.subject_id=?", [str(sid)]).fetchall()}, "distinct Condition.code"
    return {"raw": raw, "omop": omop, "fhir": fhir}[fmt]


def patient_lab_itemids(fmt):
    def raw(con, sid, p):
        return {int(r[0]) for r in con.execute(
            "SELECT DISTINCT itemid FROM labevents WHERE subject_id=? AND valuenum IS NOT NULL", [sid]).fetchall()}, "distinct itemid"

    def omop(con, sid, p):
        return {int(r[0]) for r in con.execute(
            "SELECT DISTINCT CAST(m.measurement_source_value AS BIGINT) FROM measurement m "
            "JOIN person pe ON m.person_id=pe.person_id WHERE pe.person_source_value=? AND m.value_as_number IS NOT NULL", [str(sid)]).fetchall()}, "distinct measurement_source_value"

    def fhir(con, sid, p):
        return {int(r[0]) for r in con.execute(
            "SELECT DISTINCT CAST(o.code.coding[1].code AS BIGINT) FROM Observation o JOIN Patient pt ON o.subject_ref=pt.patient_ref "
            "WHERE pt.subject_id=? AND o.valueQuantity.value IS NOT NULL", [str(sid)]).fetchall()}, "distinct Observation.code"
    return {"raw": raw, "omop": omop, "fhir": fhir}[fmt]


# =============================== registry =====================================
@dataclass
class RetrievalTemplate:
    id: str
    tier: str
    scope: str          # 'cohort' | 'patient'
    key: str            # 'subject_id' | 'icd' | 'itemid'
    spec: str
    text: Callable      # (params) -> question string
    solve: dict         # {fmt: solver}
    params_fn: Callable  # (raw_con, cohort_ids) -> list[dict]  (one per generated question)


def _p_gender(raw, ids):
    return [{"gender": "M"}, {"gender": "F"}]


def _p_top_icd(raw, ids, k=10):
    # high-prevalence ICD codes (>=3 patients) -> meaningful cohort sets; more criteria for power
    rows = raw.execute("SELECT replace(upper(trim(icd_code)),'.','') c, COUNT(DISTINCT subject_id) n "
                       "FROM diagnoses_icd GROUP BY c HAVING n>=3 ORDER BY n DESC, c LIMIT ?", [k]).fetchall()
    return [{"icd": r[0]} for r in rows]


def _p_lab_above(raw, ids):
    # common creatinine (50912) over 1.2; common potassium (50971) over 4.5 — high-prevalence labs
    out = []
    for itemid, thr, label in [(50912, 1.2, "Creatinine"), (50971, 4.5, "Potassium")]:
        n = raw.execute("SELECT COUNT(DISTINCT subject_id) FROM labevents WHERE itemid=? AND valuenum>?",
                        [itemid, thr]).fetchone()[0]
        if n:
            out.append({"itemid": itemid, "threshold": thr, "lab_label": label})
    return out


def _p_icd_and_lab(raw, ids):
    icd = _p_top_icd(raw, ids, 1)[0]["icd"]
    lab = _p_lab_above(raw, ids)[0]
    return [{**lab, "icd": icd}]


def _p_per_patient(raw, ids):
    from core.cohort import question_subjects
    return [{"subject_id": s} for s in question_subjects()]   # capped patient sample


TEMPLATES = {
    "cohort_by_gender": RetrievalTemplate(
        "cohort_by_gender", "L1", "cohort", "subject_id",
        "All cohort patients whose recorded sex is the given value.",
        lambda p: f"Return the subject_id of every patient in the database whose sex is "
                  f"'{p['gender']}'. Give the list of subject_ids.",
        {f: cohort_gender(f) for f in ("raw", "omop", "fhir")}, _p_gender),
    "cohort_by_icd": RetrievalTemplate(
        "cohort_by_icd", "L1", "cohort", "subject_id",
        "All cohort patients who have the given ICD diagnosis code (dots ignored).",
        lambda p: f"Return the subject_id of every patient who has a diagnosis with ICD code "
                  f"'{p['icd']}'. Give the list of subject_ids.",
        {f: cohort_icd(f) for f in ("raw", "omop", "fhir")}, _p_top_icd),
    "cohort_lab_above": RetrievalTemplate(
        "cohort_lab_above", "L2", "cohort", "subject_id",
        "All cohort patients with at least one result of the given lab itemid above the threshold.",
        lambda p: f"Return the subject_id of every patient who has at least one '{p['lab_label']}' "
                  f"(itemid {p['itemid']}) lab result greater than {p['threshold']}. List subject_ids.",
        {f: cohort_lab_above(f) for f in ("raw", "omop", "fhir")}, _p_lab_above),
    "cohort_icd_and_lab": RetrievalTemplate(
        "cohort_icd_and_lab", "L3", "cohort", "subject_id",
        "Cohort patients with BOTH the given ICD code AND a lab itemid result above threshold.",
        lambda p: f"Return the subject_id of every patient who has BOTH a diagnosis with ICD code "
                  f"'{p['icd']}' AND at least one '{p['lab_label']}' (itemid {p['itemid']}) result "
                  f"above {p['threshold']}. List subject_ids.",
        {f: cohort_icd_and_lab(f) for f in ("raw", "omop", "fhir")}, _p_icd_and_lab),
    "patient_dx_codes": RetrievalTemplate(
        "patient_dx_codes", "L1", "patient", "icd",
        "The set of DISTINCT ICD diagnosis codes (dots stripped) recorded for the patient.",
        lambda p: f"Return the complete set of DISTINCT ICD diagnosis codes recorded for the patient "
                  f"with subject_id {p['subject_id']}. List the codes.",
        {f: patient_dx_codes(f) for f in ("raw", "omop", "fhir")}, _p_per_patient),
    "patient_lab_itemids": RetrievalTemplate(
        "patient_lab_itemids", "L2", "patient", "itemid",
        "The set of DISTINCT lab itemids with a numeric result for the patient.",
        lambda p: f"Return the set of DISTINCT lab test itemids that have a numeric result for the "
                  f"patient with subject_id {p['subject_id']}. List the itemids.",
        {f: patient_lab_itemids(f) for f in ("raw", "omop", "fhir")}, _p_per_patient),
}

PILOT_TEMPLATES = list(TEMPLATES)
