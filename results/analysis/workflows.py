"""v2 — agentic EHR *research workflows* across standards: (1) cohort definition (criteria -> patient
set) and (2) cohort extraction (cohort + domain -> record set), the two-stage workflow a researcher
runs (trial recruitment / dataset construction). The reference is EXPERT manual extraction with proper,
idiomatic code per format; the agent is graded against it (set P/R/F1 + reliability taxonomy).

Concepts are resolved the OHDSI way so all three standards reference the SAME clinical concept:
  SNOMED root concept_id  --(concept_ancestor)-->  descendant standard concept set   (idiomatic OMOP)
                          --(concept_relationship 'Maps to')-->  mapped ICD9/10 code set (raw / FHIR)
This makes OMOP's standardization an ASSET (concept_id captures all ICD variants) instead of forcing
OMOP to reproduce raw's source codes. Pilot domains: conditions + labs (procedures/meds in phase 2).
"""
from __future__ import annotations

import json

import duckdb

from configs.paths import omop as omop_path, RESULTS
from core.oracle import norm_icd

# clinical concept -> standard SNOMED root concept_id (resolved/verified from the OMOP vocabulary)
CONCEPTS = {
    "hypertension": 320128,      # Essential hypertension
    "diabetes": 201826,          # Type 2 diabetes mellitus
    "ckd": 46271022,             # Chronic kidney disease
    "afib": 313217,              # Atrial fibrillation
    "heart_failure": 316139,     # Heart failure
}
# lab name -> MIMIC itemid (shared verbatim across raw/OMOP/FHIR)
LABS = {
    "creatinine": 50912, "glucose": 50931, "potassium": 50971, "sodium": 50983, "hemoglobin": 51222,
}

DEFS_PATH = RESULTS.parent / "workflows" / "concept_defs.json"


# --------------------------------------------------------- concept resolution --
def resolve_concepts(force=False) -> dict:
    """For each concept: {snomed: [standard concept_ids], icd: [normalized ICD codes]}. Cached to json
    (the vocabulary joins scan large parquet, so compute once)."""
    if DEFS_PATH.exists() and not force:
        return json.loads(DEFS_PATH.read_text())
    con = duckdb.connect()
    con.execute("SET memory_limit='32GB'")
    out = {}
    for name, root in CONCEPTS.items():
        snomed = [r[0] for r in con.execute(
            f"SELECT DISTINCT descendant_concept_id FROM read_parquet('{omop_path('concept_ancestor')}') "
            f"WHERE ancestor_concept_id = {root}").fetchall()]
        snomed = sorted(set(snomed) | {root})
        ids = ",".join(str(i) for i in snomed)
        icd_raw = [r[0] for r in con.execute(
            f"SELECT DISTINCT c.concept_code FROM read_parquet('{omop_path('concept')}') c "
            f"JOIN read_parquet('{omop_path('concept_relationship')}') cr "
            f"  ON cr.concept_id_1 = c.concept_id AND cr.relationship_id = 'Maps to' "
            f"WHERE c.vocabulary_id IN ('ICD9CM','ICD10CM') AND cr.concept_id_2 IN ({ids})").fetchall()]
        icd = sorted({norm_icd(x) for x in icd_raw if x})
        out[name] = {"snomed": snomed, "icd": icd, "root": root}
        print(f"  {name:14s}: {len(snomed)} SNOMED concepts, {len(icd)} ICD codes")
    DEFS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFS_PATH.write_text(json.dumps(out, indent=2))
    return out


# ----------------------------------------------------- expert predicates -------
# Each predicate returns the SET of cohort subject_ids satisfying it, computed with proper idiomatic
# code per format: raw/FHIR match the mapped ICD set; OMOP matches the standard concept_id set.
def _ids(rows):
    return {int(r[0]) for r in rows}


def has_condition(con, fmt, defn):
    icd = "', '".join(defn["icd"])
    sno = ",".join(str(i) for i in defn["snomed"])
    if fmt == "raw":
        return _ids(con.execute(f"SELECT DISTINCT subject_id FROM diagnoses_icd "
                                f"WHERE upper(replace(icd_code,'.','')) IN ('{icd}')").fetchall())
    if fmt == "omop":
        return _ids(con.execute(f"SELECT DISTINCT p.person_source_value FROM condition_occurrence co "
                                f"JOIN person p ON co.person_id=p.person_id "
                                f"WHERE co.condition_concept_id IN ({sno})").fetchall())
    return _ids(con.execute(
        f"SELECT DISTINCT pt.subject_id FROM Condition c JOIN Patient pt ON c.subject_ref=pt.patient_ref "
        f"WHERE len(list_intersect(list_transform(c.code.coding, x->replace(upper(x.code),'.','')), "
        f"['{icd}'])) > 0").fetchall())


def has_lab_above(con, fmt, itemid, thr):
    if fmt == "raw":
        return _ids(con.execute("SELECT DISTINCT subject_id FROM labevents WHERE itemid=? AND valuenum>?",
                                [itemid, thr]).fetchall())
    if fmt == "omop":
        return _ids(con.execute("SELECT DISTINCT p.person_source_value FROM measurement m "
                                "JOIN person p ON m.person_id=p.person_id "
                                "WHERE m.measurement_source_value=? AND m.value_as_number>?",
                                [str(itemid), thr]).fetchall())
    return _ids(con.execute("SELECT DISTINCT pt.subject_id FROM Observation o "
                            "JOIN Patient pt ON o.subject_ref=pt.patient_ref "
                            "WHERE o.code.coding[1].code=? AND o.valueQuantity.value>?",
                            [str(itemid), thr]).fetchall())


def has_lab_measured(con, fmt, itemid):
    if fmt == "raw":
        return _ids(con.execute("SELECT DISTINCT subject_id FROM labevents WHERE itemid=? AND valuenum IS NOT NULL",
                                [itemid]).fetchall())
    if fmt == "omop":
        return _ids(con.execute("SELECT DISTINCT p.person_source_value FROM measurement m "
                                "JOIN person p ON m.person_id=p.person_id "
                                "WHERE m.measurement_source_value=? AND m.value_as_number IS NOT NULL",
                                [str(itemid)]).fetchall())
    return _ids(con.execute("SELECT DISTINCT pt.subject_id FROM Observation o "
                            "JOIN Patient pt ON o.subject_ref=pt.patient_ref "
                            "WHERE o.code.coding[1].code=? AND o.valueQuantity.value IS NOT NULL",
                            [str(itemid)]).fetchall())


def is_female(con, fmt):
    if fmt == "raw":
        return _ids(con.execute("SELECT subject_id FROM patients WHERE gender='F'").fetchall())
    if fmt == "omop":
        return _ids(con.execute("SELECT person_source_value FROM person WHERE gender_source_value='F'").fetchall())
    return _ids(con.execute("SELECT subject_id FROM Patient WHERE gender='female'").fetchall())


def min_admissions(con, fmt, k):
    if fmt == "raw":
        return _ids(con.execute("SELECT subject_id FROM admissions GROUP BY subject_id "
                                "HAVING COUNT(DISTINCT hadm_id)>=?", [k]).fetchall())
    if fmt == "omop":
        return _ids(con.execute("SELECT p.person_source_value FROM visit_occurrence v "
                                "JOIN person p ON v.person_id=p.person_id "
                                "WHERE regexp_matches(split_part(v.visit_source_value,'|',2),'^[0-9]{8}$') "
                                "GROUP BY p.person_source_value "
                                "HAVING COUNT(DISTINCT split_part(v.visit_source_value,'|',2))>=?", [k]).fetchall())
    return _ids(con.execute(
        "SELECT pt.subject_id FROM Encounter e JOIN Patient pt ON e.subject_ref=pt.patient_ref, "
        "UNNEST(e.identifier) AS t(i) WHERE i.system LIKE '%encounter-hosp%' "
        "GROUP BY pt.subject_id HAVING COUNT(DISTINCT i.value)>=?", [k]).fetchall())


# ----------------------------------------------------- cohort task specs -------
# Each spec: (id, tier, NL description, solver(con,fmt,defs)->set). Stratified L1-L5.
COHORTS = {
    "L1_hypertension": ("L1", "all patients who have a diagnosis of hypertension",
        lambda c, f, D: has_condition(c, f, D["hypertension"])),
    "L1_diabetes": ("L1", "all patients who have a diagnosis of type 2 diabetes",
        lambda c, f, D: has_condition(c, f, D["diabetes"])),
    "L2_female_diabetes": ("L2", "all FEMALE patients who have type 2 diabetes",
        lambda c, f, D: has_condition(c, f, D["diabetes"]) & is_female(c, f)),
    "L2_high_creatinine": ("L2", "all patients with at least one creatinine (itemid 50912) result above 1.5",
        lambda c, f, D: has_lab_above(c, f, 50912, 1.5)),
    "L3_diabetes_and_ckd": ("L3", "all patients who have BOTH type 2 diabetes AND chronic kidney disease",
        lambda c, f, D: has_condition(c, f, D["diabetes"]) & has_condition(c, f, D["ckd"])),
    "L3_htn_high_potassium": ("L3", "all patients with hypertension AND a potassium (itemid 50971) result above 5.0",
        lambda c, f, D: has_condition(c, f, D["hypertension"]) & has_lab_above(c, f, 50971, 5.0)),
    "L4_multi_admission": ("L4", "all patients with at least 2 distinct hospital admissions",
        lambda c, f, D: min_admissions(c, f, 2)),
    "L5_eligibility": ("L5", "all patients who have type 2 diabetes AND chronic kidney disease AND at "
                             "least one creatinine measured AND at least 2 hospital admissions",
        lambda c, f, D: has_condition(c, f, D["diabetes"]) & has_condition(c, f, D["ckd"])
                        & has_lab_measured(c, f, 50912) & min_admissions(c, f, 2)),
}


def _conns(subject_ids):
    from core import db
    return {"raw": db.raw_conn(subject_ids), "omop": db.omop_conn(subject_ids),
            "fhir": db.fhir_conn(subject_ids)}


def expert_cohorts(subject_ids=None):
    """Compute every cohort's expert patient-set in each format. Returns {cohort_id: {fmt: set}}."""
    from core.cohort import load_cohort
    if subject_ids is None:
        subject_ids = [int(s) for s in load_cohort()["subject_id"]]
    D = resolve_concepts()
    conns = _conns(subject_ids)
    out = {}
    for cid, (tier, desc, solve) in COHORTS.items():
        out[cid] = {f: solve(conns[f], f, D) for f in ("raw", "omop", "fhir")}
    return out


def _jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 1.0


def cohort_fidelity():
    """Expert-vs-expert agreement: do the three formats' expert cohorts match? (standard fidelity)."""
    ec = expert_cohorts()
    rows = []
    for cid, (tier, desc, _) in COHORTS.items():
        s = ec[cid]
        rows.append({"cohort": cid, "tier": tier, "n_raw": len(s["raw"]), "n_omop": len(s["omop"]),
                     "n_fhir": len(s["fhir"]),
                     "J(raw,omop)": round(_jaccard(s["raw"], s["omop"]), 3),
                     "J(raw,fhir)": round(_jaccard(s["raw"], s["fhir"]), 3),
                     "J(omop,fhir)": round(_jaccard(s["omop"], s["fhir"]), 3)})
    return rows


# ----------------------------------------------------- expert extraction -------
# Given a cohort (subject set), the expert extracts the record set per domain. Cross-format identity:
#   conditions -> (subject_id, normalized ICD code) ; labs -> (subject_id, itemid).
# (Standard-concept-level extraction is the phase-2 idiomatic refinement.)
def _idset(subject_ids):
    return ", ".join(str(int(s)) for s in subject_ids)          # bare ints (raw/fhir subject_id)


def _strset(subject_ids):
    return "'" + "', '".join(str(int(s)) for s in subject_ids) + "'"   # quoted (omop person_source_value)


def extract_conditions(con, fmt, subject_ids):
    if fmt == "raw":
        rows = con.execute(f"SELECT DISTINCT subject_id, upper(replace(icd_code,'.','')) FROM diagnoses_icd "
                           f"WHERE subject_id IN ({_idset(subject_ids)})").fetchall()
    elif fmt == "omop":
        rows = con.execute(f"SELECT DISTINCT p.person_source_value, upper(replace(co.condition_source_value,'.','')) "
                           f"FROM condition_occurrence co JOIN person p ON co.person_id=p.person_id "
                           f"WHERE p.person_source_value IN ({_strset(subject_ids)})").fetchall()
    else:
        rows = con.execute(
            f"SELECT DISTINCT pt.subject_id, upper(replace(cc.code,'.','')) "
            f"FROM Condition c JOIN Patient pt ON c.subject_ref=pt.patient_ref, UNNEST(c.code.coding) AS t(cc) "
            f"WHERE pt.subject_id IN ({_idset(subject_ids)})").fetchall()
    return {(int(r[0]), str(r[1])) for r in rows if r[1]}


def extract_labs(con, fmt, subject_ids):
    if fmt == "raw":
        rows = con.execute(f"SELECT DISTINCT subject_id, itemid FROM labevents "
                           f"WHERE subject_id IN ({_idset(subject_ids)}) AND valuenum IS NOT NULL").fetchall()
    elif fmt == "omop":
        # OMOP `measurement` conflates labs + ICU chartevents/vitals; restrict to the MIMIC hosp lab
        # itemid range so "labs" means labs in every format (raw labevents / FHIR labevents-only).
        # MIMIC hosp lab itemids run 50801-53190; ICU chartevents itemids are 220000+ -> the band
        # 50000-59999 cleanly captures every hosp lab and excludes ICU vitals. (Earlier 50000-51999
        # wrongly dropped 560 lab itemids in 52000-53190 that raw/FHIR GT kept -> format-divergent GT.)
        rows = con.execute(f"SELECT DISTINCT p.person_source_value, m.measurement_source_value "
                           f"FROM measurement m JOIN person p ON m.person_id=p.person_id "
                           f"WHERE p.person_source_value IN ({_strset(subject_ids)}) "
                           f"AND m.value_as_number IS NOT NULL "
                           f"AND TRY_CAST(m.measurement_source_value AS INTEGER) BETWEEN 50000 AND 59999").fetchall()
    else:
        rows = con.execute(f"SELECT DISTINCT pt.subject_id, o.code.coding[1].code FROM Observation o "
                           f"JOIN Patient pt ON o.subject_ref=pt.patient_ref "
                           f"WHERE pt.subject_id IN ({_idset(subject_ids)}) AND o.valueQuantity.value IS NOT NULL").fetchall()
    out = set()
    for r in rows:
        try:
            out.add((int(r[0]), int(r[1])))
        except (TypeError, ValueError):
            pass
    return out


def extract_procedures(con, fmt, subject_ids):
    if fmt == "raw":
        rows = con.execute(f"SELECT DISTINCT subject_id, upper(replace(icd_code,'.','')) FROM procedures_icd "
                           f"WHERE subject_id IN ({_idset(subject_ids)})").fetchall()
    elif fmt == "omop":
        # OMOP procedure_occurrence mixes ICD-proc codes with ICU procedureevent itemids (numeric
        # >=200000); keep ICD-proc only (ICD-9-proc are short numerics, ICD-10-PCS are alphanumeric).
        rows = con.execute(f"SELECT DISTINCT p.person_source_value, upper(replace(po.procedure_source_value,'.','')) "
                           f"FROM procedure_occurrence po JOIN person p ON po.person_id=p.person_id "
                           f"WHERE p.person_source_value IN ({_strset(subject_ids)}) "
                           f"AND COALESCE(TRY_CAST(po.procedure_source_value AS INTEGER), 0) < 200000").fetchall()
    else:
        rows = con.execute(
            f"SELECT DISTINCT pt.subject_id, upper(replace(cc.code,'.','')) "
            f"FROM Procedure pr JOIN Patient pt ON pr.subject_ref=pt.patient_ref, UNNEST(pr.code.coding) AS t(cc) "
            f"WHERE pt.subject_id IN ({_idset(subject_ids)})").fetchall()
    return {(int(r[0]), str(r[1])) for r in rows if r[1]}


def extract_encounters(con, fmt, subject_ids):
    if fmt == "raw":
        rows = con.execute(f"SELECT DISTINCT subject_id, hadm_id FROM admissions "
                           f"WHERE subject_id IN ({_idset(subject_ids)})").fetchall()
    elif fmt == "omop":
        rows = con.execute(f"SELECT DISTINCT p.person_source_value, split_part(v.visit_source_value,'|',2) "
                           f"FROM visit_occurrence v JOIN person p ON v.person_id=p.person_id "
                           f"WHERE p.person_source_value IN ({_strset(subject_ids)}) "
                           f"AND regexp_matches(split_part(v.visit_source_value,'|',2),'^[0-9]{{8}}$')").fetchall()
    else:
        rows = con.execute(
            f"SELECT DISTINCT pt.subject_id, i.value FROM Encounter e JOIN Patient pt ON e.subject_ref=pt.patient_ref, "
            f"UNNEST(e.identifier) AS t(i) WHERE pt.subject_id IN ({_idset(subject_ids)}) "
            f"AND i.system LIKE '%encounter-hosp%'").fetchall()
    out = set()
    for r in rows:
        try:
            out.add((int(r[0]), int(r[1])))
        except (TypeError, ValueError):
            pass
    return out


def extract_demographics(con, fmt, subject_ids):
    """Patient demographics. gender is the clean cross-format demographic (Jaccard ~1.0). Age is
    deid-shifted DIFFERENTLY per MIMIC format (raw anchor_age vs OMOP/FHIR shifted birth) so it is not
    cross-comparable here -> gender only (age is comparable in the Synthea track)."""
    if fmt == "raw":
        rows = con.execute(f"SELECT subject_id, gender FROM patients "
                           f"WHERE subject_id IN ({_idset(subject_ids)})").fetchall()
    elif fmt == "omop":
        rows = con.execute(f"SELECT person_source_value, gender_source_value FROM person "
                           f"WHERE person_source_value IN ({_strset(subject_ids)})").fetchall()
    else:
        rows = con.execute(f"SELECT subject_id, gender FROM Patient "
                           f"WHERE subject_id IN ({_idset(subject_ids)})").fetchall()
    out = set()
    for r in rows:
        g = (str(r[1]).strip().upper()[:1] if r[1] is not None else "")   # 'female'/'F' -> 'F'
        if g in ("F", "M"):
            out.add((int(r[0]), f"gender:{g}"))
    return out


EXTRACTORS = {"demographics": extract_demographics, "conditions": extract_conditions,
              "labs": extract_labs, "procedures": extract_procedures, "encounters": extract_encounters}


# ----------------------------------------------------- GT builder --------------
WF_DIR = RESULTS.parent / "workflows"


def build_gt(subject_ids=None):
    """Compute + persist expert GT for every cohort (patient sets) and every (cohort, domain)
    extraction (record sets), per format, plus expert-vs-expert fidelity. Agent runs score against this."""
    from core.cohort import load_cohort
    if subject_ids is None:
        subject_ids = [int(s) for s in load_cohort()["subject_id"]]
    D = resolve_concepts()
    conns = _conns(subject_ids)
    WF_DIR.mkdir(parents=True, exist_ok=True)
    cohort_cells, extract_cells, fidelity = [], [], []

    for cid, (tier, desc, solve) in COHORTS.items():
        sets = {f: solve(conns[f], f, D) for f in ("raw", "omop", "fhir")}
        for f in ("raw", "omop", "fhir"):
            cohort_cells.append({"task": "cohort", "cohort": cid, "tier": tier, "fmt": f,
                                 "description": desc, "key": "subject_id",
                                 "gt_set": sorted(sets[f]), "n": len(sets[f])})
        fidelity.append({"task": "cohort", "cohort": cid, "tier": tier,
                         "n": {f: len(sets[f]) for f in sets},
                         "jaccard": {"raw_omop": round(_jaccard(sets["raw"], sets["omop"]), 3),
                                     "raw_fhir": round(_jaccard(sets["raw"], sets["fhir"]), 3),
                                     "omop_fhir": round(_jaccard(sets["omop"], sets["fhir"]), 3)}})
        # extraction uses the RAW expert cohort as the fixed patient set (so stage-2 errors don't
        # compound stage-1); each format extracts that same patient set's records in its own data.
        cohort_patients = sorted(sets["raw"])
        for domain, fn in EXTRACTORS.items():
            recs = {f: fn(conns[f], f, cohort_patients) for f in ("raw", "omop", "fhir")}
            # conditions/procedures use string codes (ICD/ICD-PCS); labs/encounters use numeric ids.
            dkey = "itemid" if domain in ("labs", "encounters") else "icd"
            for f in ("raw", "omop", "fhir"):
                extract_cells.append({"task": "extract", "cohort": cid, "tier": tier, "domain": domain,
                                      "fmt": f, "key": dkey,
                                      "n_patients": len(cohort_patients),
                                      "gt_set": [list(x) for x in sorted(recs[f])], "n": len(recs[f])})
            fidelity.append({"task": "extract", "cohort": cid, "domain": domain, "tier": tier,
                             "n": {f: len(recs[f]) for f in recs},
                             "jaccard": {"raw_omop": round(_jaccard(recs["raw"], recs["omop"]), 3),
                                         "raw_fhir": round(_jaccard(recs["raw"], recs["fhir"]), 3),
                                         "omop_fhir": round(_jaccard(recs["omop"], recs["fhir"]), 3)}})

    (WF_DIR / "cohort_gt.jsonl").write_text("\n".join(json.dumps(c) for c in cohort_cells))
    (WF_DIR / "extract_gt.jsonl").write_text("\n".join(json.dumps(c) for c in extract_cells))
    (WF_DIR / "fidelity.json").write_text(json.dumps(fidelity, indent=2))
    print(f"wrote {len(cohort_cells)} cohort cells, {len(extract_cells)} extract cells -> {WF_DIR}")
    return fidelity


if __name__ == "__main__":
    resolve_concepts(force=True)
    build_gt()
