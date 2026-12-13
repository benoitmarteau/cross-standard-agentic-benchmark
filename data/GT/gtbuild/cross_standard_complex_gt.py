"""Cross-standard GT — COMPLEX, expert-grounded families (stays in the comparable substrate: dx + labs +
admissions, so each standard keeps an idiomatic reference and the cross-standard comparison stays fair).

Adds, on top of the phenotype families in cross_standard_cohort_gt:
  * cohort_select (REBUILT)  — common, clinician-phrased single concepts (dx / proc), >= MIN patients,
                               each mapping to one exact ICD code set (replaces the verbatim-code-label,
                               1-patient rows the GT-quality audit flagged).
  * cohort_threshold         — lab-VALUE-threshold cohorts (numeric thresholds + units). Real reference
                               ranges: KDIGO creatinine, hyper/hypo-kalemia & -natremia, anemia, lactate
                               (Sepsis-3), HbA1c (ADA), troponin.
  * cohort_multi             — MULTI-criterion phenotypes (AND/OR/NOT over dx + lab), eMERGE/OHDSI rule
                               style: CKD = CKD dx AND creatinine high; diabetes confirmed = dx AND HbA1c;
                               WHO anemia (sex-specific); acute hyperkalemia (K high AND NOT CKD dx).
  * cohort_sequence          — TEMPORAL sequencing: KDIGO AKI (creatinine rise >=0.3 mg/dL within 48h);
                               30-day readmission. Relative-time -> date-shift invariant -> cross-standard clean.
  * cohort_aggregate         — AGGREGATION-with-condition (GROUP BY ... HAVING): >=3 admissions; >=2 high
                               creatinines; >=10 distinct labs.

Citations: KDIGO / SA-AKI (Tandfonline 10.1080/0886022X.2024.2441393); Sepsis-3 / MIMIC-Sepsis (arXiv
2510.24500); eMERGE (emerge-network.org); OHDSI phenotype validation (JAMIA 27(6):877). Population: the
1000-patient cohort (configs.paths.COHORT_PARQUET). FHIR data via SQL-on-FHIR (proven == live HAPI REST).
"""
from __future__ import annotations

import json
from pathlib import Path

import core.db as db
import gtbuild.cross_standard_omop_cdm as ocdm
from gtbuild.cross_standard_cohort_gt import (cohort_sids, _load_substrate_dicts, _ids, _scalar, _jac, _q, FMTS)
from configs.paths import CROSS_STANDARD_GT_DIR

OUT = CROSS_STANDARD_GT_DIR
REC = OUT / "records"
INLINE_MAX = 200
MIN = 30            # min cohort size (well-powered, not a 1-element brittle set)
MAXFRAC = 0.60      # max cohort fraction of the population (above = non-discriminating, ~"everyone")
JFLOOR = 0.70       # min raw<->OMOP Jaccard to be cross-standard COMPARABLE (below = OMOP coverage gap,
                    # e.g. OMOP nulls value_as_number for troponin/HbA1c entirely and abnormal K/lactate
                    # partially -> threshold cohorts on those are not comparable; dropped + LOGGED here)


# ---------------------------------------------------------------- code/SQL helpers ----
def _rx(prefixes):
    return "^(" + "|".join(prefixes) + ")"


DX_COHORT = {
    "raw": "SELECT DISTINCT subject_id FROM diagnoses_icd WHERE regexp_matches(upper(replace(icd_code,'.','')), '{rx}')",
    "omop": "SELECT DISTINCT p.person_source_value FROM person p WHERE p.person_id IN ("
            "SELECT person_id FROM condition_occurrence WHERE regexp_matches(upper(replace(condition_source_value,'.','')), '{rx}') "
            "UNION SELECT person_id FROM observation WHERE regexp_matches(upper(replace(observation_source_value,'.','')), '{rx}') "
            "AND regexp_matches(upper(replace(observation_source_value,'.','')), '^[EVWXYZ][0-9]'))",
    "fhir": "SELECT DISTINCT pt.subject_id FROM Condition c JOIN Patient pt ON c.subject_ref=pt.patient_ref, "
            "UNNEST(c.code.coding) AS t(x) WHERE regexp_matches(upper(replace(x.code,'.','')), '{rx}')",
}
PROC_COHORT = {
    "raw": "SELECT DISTINCT subject_id FROM procedures_icd WHERE regexp_matches(upper(replace(icd_code,'.','')), '{rx}')",
    "omop": "SELECT DISTINCT p.person_source_value FROM procedure_occurrence po JOIN person p ON po.person_id=p.person_id "
            "WHERE regexp_matches(upper(replace(po.procedure_source_value,'.','')), '{rx}')",
    "fhir": "SELECT DISTINCT pt.subject_id FROM Procedure pr JOIN Patient pt ON pr.subject_ref=pt.patient_ref, "
            "UNNEST(pr.code.coding) AS t(x) WHERE regexp_matches(upper(replace(x.code,'.','')), '{rx}')",
}
# lab value-threshold cohort (the value/threshold queries proven raw==omop==fhir on creatinine>1.5)
THRESH = {
    "raw": "SELECT DISTINCT subject_id FROM labevents WHERE itemid={item} AND valuenum {op} {thr}",
    "omop": "SELECT DISTINCT p.person_source_value FROM measurement m JOIN person p ON m.person_id=p.person_id "
            "WHERE m.measurement_source_value='{item}' AND m.value_as_number {op} {thr}",
    "fhir": "SELECT DISTINCT pt.subject_id FROM Observation o JOIN Patient pt ON o.subject_ref=pt.patient_ref "
            "WHERE o.code.coding[1].code='{item}' AND o.valueQuantity.value {op} {thr}",
}
_FHIROP = {">": "gt", ">=": "ge", "<": "lt", "<=": "le"}


def _thr_rest(item, op, thr):
    return f"GET /Observation?code={item}&value-quantity={_FHIROP[op]}{thr}&_elements=subject (resolve Patient.identifier)"


# ---------------------------------------------------------------- specs (expert-grounded) ----
# cohort_select: common, naturally-phrased single concepts -> one exact ICD prefix set (standard groupings).
SELECT_CONCEPTS = [
    ("atrial_fibrillation", "atrial fibrillation", "dx", ["42731", "I48"]),
    ("acute_myocardial_infarction", "an acute myocardial infarction", "dx", ["410", "I21", "I22"]),
    ("heart_failure", "heart failure", "dx", ["428", "I50"]),
    ("pneumonia", "pneumonia", "dx", ["480", "481", "482", "483", "485", "486", "J12", "J13", "J14", "J15", "J16", "J18"]),
    ("copd", "chronic obstructive pulmonary disease", "dx", ["491", "492", "496", "J44"]),
    ("acute_kidney_injury", "acute kidney injury", "dx", ["5845", "5846", "5847", "5848", "5849", "N17"]),
    ("urinary_tract_infection", "a urinary tract infection", "dx", ["5990", "N390"]),
    ("sepsis", "sepsis", "dx", ["0380", "0381", "0382", "0383", "0384", "0388", "0389", "99591", "99592", "A40", "A41", "R652"]),
    # ICD-9 433/434 require the 5th-digit '1' (WITH cerebral infarction) to be an actual ischemic stroke;
    # bare 433/434 (.x0 = without infarction) is asymptomatic precerebral stenosis/occlusion, NOT a stroke
    # (Stroke 1998, PMID 9707200). ICD-10 I63 is already infarction-specific.
    ("ischemic_stroke", "an ischemic stroke", "dx",
     ["43301", "43311", "43321", "43331", "43381", "43391", "43401", "43411", "43491", "I63"]),
    ("gi_hemorrhage", "a gastrointestinal hemorrhage", "dx", ["5780", "5781", "5789", "K920", "K921", "K922"]),
    ("mechanical_ventilation", "mechanical ventilation", "proc", ["9670", "9671", "9672", "5A19"]),
    ("hemodialysis", "hemodialysis", "proc", ["3995", "5A1D"]),
    ("central_venous_catheter", "central venous catheter placement", "proc", ["3893", "02HV", "05H"]),
    ("blood_transfusion", "a blood transfusion", "proc", ["9903", "9904", "30233"]),
    # ICD-10-PCS coronary angiography is B210 (single vessel) OR B211 (multiple vessels); real angiograms are
    # usually multi-vessel, so B211 is essential (B210 alone matched 0 MIMIC patients; B211 matched 28).
    ("coronary_angiography", "coronary angiography", "proc", ["8855", "8856", "8857", "B210", "B211"]),
]

# cohort_threshold: (key, nl, itemid, op, threshold, unit, source)
THRESHOLDS = [
    ("hyperkalemia", "an elevated serum potassium (hyperkalemia, K >5.5 mmol/L)", 50971, ">", 5.5, "mmol/L", "clinical (mild-hyperkalemia cutoff; not a KDIGO-specified number)"),
    ("hyponatremia", "a low serum sodium (hyponatremia, Na <135 mmol/L)", 50983, "<", 135, "mmol/L", "clinical"),
    ("hypernatremia", "a high serum sodium (hypernatremia, Na >145 mmol/L)", 50983, ">", 145, "mmol/L", "clinical"),
    ("renal_impairment", "an elevated serum creatinine (>=2.0 mg/dL)", 50912, ">=", 2.0, "mg/dL", "clinical static-creatinine marker (NOT a KDIGO criterion; KDIGO AKI is change-based)"),
    ("severe_anemia", "severe anemia (hemoglobin <7 g/dL, the transfusion threshold)", 51222, "<", 7, "g/dL", "AABB transfusion threshold"),
    ("elevated_lactate", "an elevated lactate (>2 mmol/L, tissue hypoperfusion)", 50813, ">", 2.0, "mmol/L", "Sepsis-3"),
    ("severe_lactate", "a severely elevated lactate (>4 mmol/L)", 50813, ">", 4.0, "mmol/L", "Sepsis-3"),
    ("elevated_troponin", "an elevated troponin T (>0.01 ng/mL, myocardial injury)", 51003, ">", 0.01, "ng/mL", "approx 99th-percentile URL for the MIMIC conventional TnT assay (4th UDMI defines injury as >99th-pct URL but specifies no universal number)"),
    ("diabetes_hba1c", "an HbA1c in the diabetic range (>=6.5%)", 50852, ">=", 6.5, "%", "ADA diagnostic threshold"),
]

# cohort_multi: (key, nl, builder) where builder returns per-format SQL dict. dx prefixes + lab threshold.
CKD_DX = ["585", "N18"]
DIAB_DX = ["250", "E10", "E11", "E13"]


def _intersect_dx_thresh(con, prefixes, item, op, thr, negate_dx=False):
    """4-arm AND/NOT cohort (a lab-value threshold intersected with a diagnosis set). The omop_cdm arm uses
    the lab's LOINC measurement_concept_id and the diagnosis's STANDARD condition_concept_id set (vs the
    omop_source arm's measurement_source_value / condition_source_value string match)."""
    rx = _rx(prefixes); inn = "NOT IN" if negate_dx else "IN"
    return {
        "raw": f"SELECT DISTINCT subject_id FROM labevents WHERE itemid={item} AND valuenum {op} {thr} "
               f"AND subject_id {inn} (SELECT subject_id FROM diagnoses_icd WHERE regexp_matches(upper(replace(icd_code,'.','')), '{rx}'))",
        "omop_source": f"SELECT DISTINCT p.person_source_value FROM measurement m JOIN person p ON m.person_id=p.person_id "
                f"WHERE m.measurement_source_value='{item}' AND m.value_as_number {op} {thr} "
                f"AND p.person_id {inn} (SELECT person_id FROM condition_occurrence WHERE regexp_matches(upper(replace(condition_source_value,'.','')), '{rx}'))",
        "omop_cdm": f"SELECT DISTINCT p.person_source_value FROM measurement m JOIN person p ON m.person_id=p.person_id "
                f"WHERE m.{_cdm_meas_pred(con, item)} AND m.value_as_number {op} {thr} "
                f"AND p.person_id {inn} ({_cdm_dx_subq(con, prefixes)})",
        "fhir": f"SELECT DISTINCT pt.subject_id FROM Observation o JOIN Patient pt ON o.subject_ref=pt.patient_ref "
                f"WHERE o.code.coding[1].code='{item}' AND o.valueQuantity.value {op} {thr} "
                f"AND pt.subject_id {inn} (SELECT pt2.subject_id FROM Condition c JOIN Patient pt2 ON c.subject_ref=pt2.patient_ref, "
                f"UNNEST(c.code.coding) AS t(x) WHERE regexp_matches(upper(replace(x.code,'.','')), '{rx}'))",
    }


def _who_anemia(con):   # sex-specific: Hgb < 13 (men) / < 12 (women)  [WHO]
    mp = _cdm_meas_pred(con, 51222)
    return {
        "raw": "SELECT DISTINCT le.subject_id FROM labevents le JOIN patients pt ON le.subject_id=pt.subject_id "
               "WHERE le.itemid=51222 AND ((upper(substr(pt.gender,1,1))='M' AND le.valuenum<13) OR (upper(substr(pt.gender,1,1))='F' AND le.valuenum<12))",
        "omop_source": "SELECT DISTINCT p.person_source_value FROM measurement m JOIN person p ON m.person_id=p.person_id "
                "WHERE m.measurement_source_value='51222' AND ((upper(substr(p.gender_source_value,1,1))='M' AND m.value_as_number<13) "
                "OR (upper(substr(p.gender_source_value,1,1))='F' AND m.value_as_number<12))",
        "omop_cdm": "SELECT DISTINCT p.person_source_value FROM measurement m JOIN person p ON m.person_id=p.person_id "
                f"WHERE m.{mp} AND ((upper(substr(p.gender_source_value,1,1))='M' AND m.value_as_number<13) "
                "OR (upper(substr(p.gender_source_value,1,1))='F' AND m.value_as_number<12))",
        "fhir": "SELECT DISTINCT pt.subject_id FROM Observation o JOIN Patient pt ON o.subject_ref=pt.patient_ref "
                "WHERE o.code.coding[1].code='51222' AND ((upper(substr(pt.gender,1,1))='M' AND o.valueQuantity.value<13) "
                "OR (upper(substr(pt.gender,1,1))='F' AND o.valueQuantity.value<12))",
    }


HF_DX = ["428", "I50"]
# builder(con) -> 4-arm cohort SQL dict
MULTI = [
    ("ckd_confirmed", "chronic kidney disease confirmed by both a CKD diagnosis AND a serum creatinine >=1.5 mg/dL",
     lambda con: _intersect_dx_thresh(con, CKD_DX, 50912, ">=", 1.5)),
    ("hf_with_renal_impairment", "heart failure together with renal impairment (a heart-failure diagnosis AND a serum creatinine >=1.5 mg/dL)",
     lambda con: _intersect_dx_thresh(con, HF_DX, 50912, ">=", 1.5)),
    ("ckd_with_anemia", "chronic kidney disease with anemia (a CKD diagnosis AND a hemoglobin <10 g/dL)",
     lambda con: _intersect_dx_thresh(con, CKD_DX, 51222, "<", 10)),
    ("who_anemia", "anemia by the WHO definition (hemoglobin <13 g/dL in men, <12 g/dL in women)", _who_anemia),
    # documented to fail the comparability floor (OMOP nulls HbA1c values) -> auto-dropped + logged:
    ("diabetes_confirmed", "diabetes confirmed by both a diabetes diagnosis AND an HbA1c >=6.5%",
     lambda con: _intersect_dx_thresh(con, DIAB_DX, 50852, ">=", 6.5)),
]

# cohort_sequence: temporal (relative-time -> date-shift invariant)
KDIGO_AKI = {
    "raw": "SELECT DISTINCT a.subject_id FROM labevents a JOIN labevents b ON a.subject_id=b.subject_id "
           "WHERE a.itemid=50912 AND b.itemid=50912 AND a.valuenum IS NOT NULL AND b.valuenum IS NOT NULL "
           "AND b.charttime > a.charttime AND b.charttime <= a.charttime + INTERVAL 48 HOUR AND b.valuenum - a.valuenum >= 0.3",
    "omop": "SELECT DISTINCT p.person_source_value FROM measurement a JOIN measurement b ON a.person_id=b.person_id "
            "JOIN person p ON a.person_id=p.person_id WHERE a.measurement_source_value='50912' AND b.measurement_source_value='50912' "
            "AND a.value_as_number IS NOT NULL AND b.value_as_number IS NOT NULL AND b.measurement_datetime > a.measurement_datetime "
            "AND b.measurement_datetime <= a.measurement_datetime + INTERVAL 48 HOUR AND b.value_as_number - a.value_as_number >= 0.3",
    "fhir": "SELECT DISTINCT pt.subject_id FROM Observation a JOIN Observation b ON a.subject_ref=b.subject_ref "
            "JOIN Patient pt ON a.subject_ref=pt.patient_ref WHERE a.code.coding[1].code='50912' AND b.code.coding[1].code='50912' "
            "AND a.valueQuantity.value IS NOT NULL AND b.valueQuantity.value IS NOT NULL "
            "AND CAST(b.effectiveDateTime AS TIMESTAMP) > CAST(a.effectiveDateTime AS TIMESTAMP) "
            "AND CAST(b.effectiveDateTime AS TIMESTAMP) <= CAST(a.effectiveDateTime AS TIMESTAMP) + INTERVAL 48 HOUR "
            "AND b.valueQuantity.value - a.valueQuantity.value >= 0.3",
}
# `nxt > dischtime` (strict) is required: per CMS/AHRQ a 30-day readmission is a *subsequent* admission
# AFTER discharge. Without the lower bound, overlapping/transfer admissions (next admittime <= this
# dischtime) are miscounted. Verified: drops 4 transfer cases (226 -> 222) on the 1000-cohort.
READMIT_30 = {
    "raw": "SELECT DISTINCT subject_id FROM (SELECT subject_id, dischtime, lead(admittime) OVER (PARTITION BY subject_id ORDER BY admittime) nxt "
           "FROM admissions) WHERE nxt IS NOT NULL AND nxt > dischtime AND nxt <= dischtime + INTERVAL 30 DAY",
    "omop": "SELECT DISTINCT p.person_source_value FROM (SELECT person_id, visit_end_datetime e, lead(visit_start_datetime) OVER "
            "(PARTITION BY person_id ORDER BY visit_start_datetime) nxt FROM visit_occurrence WHERE regexp_matches(visit_source_value,'^[0-9]+\\|[0-9]+$')) q "
            "JOIN person p ON q.person_id=p.person_id WHERE q.nxt IS NOT NULL AND q.nxt > q.e AND q.nxt <= q.e + INTERVAL 30 DAY",
    "fhir": "SELECT DISTINCT pt.subject_id FROM (SELECT subject_ref, CAST(period.\"end\" AS TIMESTAMP) e, "
            "lead(CAST(period.start AS TIMESTAMP)) OVER (PARTITION BY subject_ref ORDER BY CAST(period.start AS TIMESTAMP)) nxt FROM Encounter) q "
            "JOIN Patient pt ON q.subject_ref=pt.patient_ref WHERE q.nxt IS NOT NULL AND q.nxt > q.e AND q.nxt <= q.e + INTERVAL 30 DAY",
}
SEQUENCE = [
    ("kdigo_aki", "acute kidney injury by the KDIGO creatinine criterion (a rise in serum creatinine of >=0.3 mg/dL within any 48-hour window)", KDIGO_AKI),
    ("readmission_30d", "readmitted to the hospital within 30 days of a previous discharge", READMIT_30),
]

# cohort_aggregate: GROUP BY ... HAVING
ADM3 = {
    "raw": "SELECT subject_id FROM (SELECT subject_id, count(DISTINCT hadm_id) c FROM admissions GROUP BY subject_id) WHERE c>=3",
    "omop": "SELECT p.person_source_value FROM (SELECT person_id, count(DISTINCT visit_source_value) c FROM visit_occurrence "
            "WHERE regexp_matches(visit_source_value,'^[0-9]+\\|[0-9]+$') GROUP BY person_id) q JOIN person p ON q.person_id=p.person_id WHERE q.c>=3",
    "fhir": "SELECT pt.subject_id FROM (SELECT subject_ref, count(DISTINCT id) c FROM Encounter GROUP BY subject_ref) q "
            "JOIN Patient pt ON q.subject_ref=pt.patient_ref WHERE q.c>=3",
}
CREAT2 = {
    "raw": "SELECT subject_id FROM (SELECT subject_id, count(*) c FROM labevents WHERE itemid=50912 AND valuenum>1.5 GROUP BY subject_id) WHERE c>=2",
    "omop": "SELECT p.person_source_value FROM (SELECT person_id, count(*) c FROM measurement WHERE measurement_source_value='50912' AND value_as_number>1.5 GROUP BY person_id) q "
            "JOIN person p ON q.person_id=p.person_id WHERE q.c>=2",
    "fhir": "SELECT pt.subject_id FROM (SELECT subject_ref, count(*) c FROM Observation WHERE code.coding[1].code='50912' AND valueQuantity.value>1.5 GROUP BY subject_ref) q "
            "JOIN Patient pt ON q.subject_ref=pt.patient_ref WHERE q.c>=2",
}
LABS30 = {
    "raw": "SELECT subject_id FROM (SELECT subject_id, count(DISTINCT itemid) c FROM labevents WHERE valuenum IS NOT NULL GROUP BY subject_id) WHERE c>=50",
    "omop": "SELECT p.person_source_value FROM (SELECT person_id, count(DISTINCT measurement_source_value) c FROM measurement WHERE value_as_number IS NOT NULL GROUP BY person_id) q "
            "JOIN person p ON q.person_id=p.person_id WHERE q.c>=50",
    "fhir": "SELECT pt.subject_id FROM (SELECT subject_ref, count(DISTINCT code.coding[1].code) c FROM Observation WHERE valueQuantity.value IS NOT NULL GROUP BY subject_ref) q "
            "JOIN Patient pt ON q.subject_ref=pt.patient_ref WHERE q.c>=50",
}
AGGREGATE = [
    ("admissions_ge3", "had 3 or more hospital admissions", ADM3),
    ("creatinine_ge2_high", "had at least two serum creatinine results above 1.5 mg/dL", CREAT2),
    ("labs_ge50_distinct", "had 50 or more distinct laboratory tests measured (high lab utilization)", LABS30),
]


# ---------------------------------------------------------------- omop_cdm (concept arm) helpers ----
# The two OMOP arms differ only in HOW the cohort is selected: omop_source queries condition_source_value /
# measurement_source_value strings; omop_cdm queries the STANDARD concept_id (idiomatic OHDSI/ATLAS). For
# diagnosis/procedure concepts the cdm set is resolved+gated by cross_standard_omop_cdm; for labs the lab is
# identified by its LOINC measurement_concept_id. Visit-based cohorts (readmission, admission count) have no
# concept step, so omop_cdm == omop_source there.
def _cdm_dx_subq(con, prefixes):
    """A `person_id` subquery body: persons with an ICD-sourced condition whose STANDARD concept is in the
    phenotype's gated concept set (the cdm cohort-membership predicate, reusable inside AND/NOT-IN)."""
    cids, _ = ocdm.dx_concept_set(con, _rx(prefixes), "^$")
    cin = ", ".join(str(c) for c in cids) or "NULL"
    return ("SELECT co.person_id FROM condition_occurrence co "
            f"JOIN concept sv ON co.condition_source_concept_id=sv.concept_id AND sv.vocabulary_id IN {ocdm.ICD_DX} "
            f"WHERE co.condition_concept_id IN ({cin})")


def _cdm_meas_pred(con, item):
    """The idiomatic 'this lab' predicate for the cdm arm: measurement_concept_id IN (its LOINC concepts)."""
    loinc = ", ".join(str(c) for c in ocdm.lab_concepts(con, item)) or "NULL"
    return f"measurement_concept_id IN ({loinc})"


ARMS = ("raw", "omop_cdm", "omop_source", "fhir")
_ARM_CONN = {"raw": "raw", "omop_cdm": "omop", "omop_source": "omop", "fhir": "fhir"}


def _emit(rows, qid, family, nl, refs, data, fid, answer_type="set_subjects", extra=None):
    n = {a: len(data[a]) for a in ARMS}
    big = max(n.values()) > INLINE_MAX
    if big:
        REC.mkdir(parents=True, exist_ok=True)
        (REC / f"{qid}.json").write_text(json.dumps(data)); df, dp = None, f"records/{qid}.json"
    else:
        df, dp = data, None
    r = {"qid": qid, "family": family, "qtype": family, "nl_p3": nl, "answer_type": answer_type,
         "reference": refs, "n_records": n, "jaccard": fid,
         "substrate": "comparable (MIMIC dx/lab/admissions)", "data": df, "data_path": dp,
         "fhir_source": "sqlonfhir(=REST proven)", "answerable": True}
    if extra:
        r.update(extra)
    rows.append(r)


def _run_cohort(conns, sqlmap):
    """Execute a 4-arm set-of-subjects cohort query map {raw,omop_cdm,omop_source,fhir} -> {arm: sorted ids}, jaccard."""
    data = {a: sorted(_ids(conns[_ARM_CONN[a]], sqlmap[a]), key=lambda x: int(x)) for a in ARMS}
    fid = {"raw_omop_cdm": _jac(data["raw"], data["omop_cdm"]),
           "raw_omop_source": _jac(data["raw"], data["omop_source"]), "raw_fhir": _jac(data["raw"], data["fhir"])}
    return data, fid


def _ref(cmap, rest):
    """Stored reference: the per-arm cohort SQL + the FHIR REST procedure."""
    return {"raw": cmap["raw"], "omop_cdm": cmap["omop_cdm"], "omop_source": cmap["omop_source"],
            "fhir_sql": cmap["fhir"], "fhir_rest": rest}


def _seq_agg_cdm(con, key, omop_sql):
    """omop_cdm variant of a sequence/aggregate cohort. Visit-based cohorts (30-day readmission, >=3
    admissions) have no concept step, so cdm == source. Lab-based ones swap the source-value lab predicate
    for the LOINC measurement_concept_id idiom."""
    if key in ("readmission_30d", "admissions_ge3"):
        return omop_sql
    if key in ("kdigo_aki", "creatinine_ge2_high"):
        return omop_sql.replace("measurement_source_value='50912'", _cdm_meas_pred(con, 50912))
    if key == "labs_ge50_distinct":   # 'distinct labs' counted by standard concept rather than source itemid
        return (omop_sql.replace("count(DISTINCT measurement_source_value)", "count(DISTINCT measurement_concept_id)")
                        .replace("WHERE value_as_number IS NOT NULL",
                                 "WHERE value_as_number IS NOT NULL AND measurement_concept_id<>0"))
    return omop_sql


def build():
    sids = cohort_sids()
    pop = len(sids)
    conns = {f: getattr(db, f"{f}_conn")(sids) for f in FMTS}
    _load_substrate_dicts(conns["omop"])
    rows, dropped = [], []

    def keep(key, data, fid):
        n = len(data["raw"])
        if n < MIN:
            return False, f"n={n} < {MIN} (underpowered)"
        if n > MAXFRAC * pop:
            return False, f"n={n} > {int(MAXFRAC*pop)} (non-discriminating, ~everyone)"
        if fid["raw_omop_source"] < JFLOOR:    # the source arm is the OMOP value-coverage probe (HbA1c/troponin nulls)
            return False, f"raw-OMOP J={fid['raw_omop_source']} < {JFLOOR} (OMOP value-coverage gap)"
        return True, "ok"

    def consider(family, key, nl, refs, data, fid, extra):
        ok, why = keep(key, data, fid)
        if not ok:
            dropped.append((f"{family}__{key}", why)); print(f"  DROP {family}__{key}: {why}"); return
        _emit(rows, f"{family}__{key}", family, nl, refs, data, fid, extra=extra)

    # ---- cohort_select (rebuilt) ----   omop_cdm = ATLAS concept set (dx: condition_concept_id; proc: procedure_concept_id)
    for key, nl, kind, prefixes in SELECT_CONCEPTS:
        base = DX_COHORT if kind == "dx" else PROC_COHORT
        if kind == "dx":
            cids, _ = ocdm.dx_concept_set(conns["omop"], _rx(prefixes), "^$"); cdm_sql = ocdm.dx_cdm_sql(cids)
        else:
            cids, _ = ocdm.proc_concept_set(conns["omop"], _rx(prefixes)); cdm_sql = ocdm.proc_cdm_sql(cids)
        cmap = {"raw": base["raw"].format(rx=_rx(prefixes)), "omop_source": base["omop"].format(rx=_rx(prefixes)),
                "omop_cdm": cdm_sql, "fhir": base["fhir"].format(rx=_rx(prefixes))}
        data, fid = _run_cohort(conns, cmap)
        rest = f"GET /{'Condition' if kind=='dx' else 'Procedure'}?code=<{key} codes>&_elements=subject"
        consider("cohort_select", key,
                 f"Which patients have a diagnosis of {nl}?" if kind == "dx" else f"Which patients underwent {nl}?",
                 _ref(cmap, rest), data, fid,
                 {"concept": {"key": key, "prefixes": prefixes, "source": "standard ICD grouping",
                              "omop_cdm_concept_set": cids}})

    # ---- cohort_threshold ----   omop_cdm = lab identified by its LOINC measurement_concept_id
    for key, nl, item, op, thr, unit, src in THRESHOLDS:
        cmap = {"raw": THRESH["raw"].format(item=item, op=op, thr=thr),
                "omop_source": THRESH["omop"].format(item=item, op=op, thr=thr),
                "omop_cdm": ocdm.lab_threshold_cdm_sql(ocdm.lab_concepts(conns["omop"], item), op, thr),
                "fhir": THRESH["fhir"].format(item=item, op=op, thr=thr)}
        data, fid = _run_cohort(conns, cmap)
        consider("cohort_threshold", key, f"Which patients have {nl}?",
                 _ref(cmap, _thr_rest(item, op, thr)),
                 data, fid, {"criterion": {"itemid": item, "op": op, "threshold": thr, "unit": unit, "source": src}})

    # ---- cohort_multi ----   builder(con) already emits the 4-arm dict (dx concept set + LOINC lab)
    for key, nl, builder in MULTI:
        cmap = builder(conns["omop"])
        data, fid = _run_cohort(conns, cmap)
        consider("cohort_multi", key, f"Which patients have {nl}?",
                 _ref(cmap, "intersect the per-criterion FHIR searches client-side"),
                 data, fid, {"criteria_source": "eMERGE/OHDSI rule-based (dx + lab)"})

    # ---- cohort_sequence ----   omop_cdm: lab-based -> LOINC concept; visit-based -> identical to source
    for key, nl, cmap0 in SEQUENCE:
        cmap = {"raw": cmap0["raw"], "omop_source": cmap0["omop"],
                "omop_cdm": _seq_agg_cdm(conns["omop"], key, cmap0["omop"]), "fhir": cmap0["fhir"]}
        data, fid = _run_cohort(conns, cmap)
        consider("cohort_sequence", key,
                 f"Which patients were {nl}?" if key == "readmission_30d" else f"Which patients had {nl}?",
                 _ref(cmap, "client-side: order each patient's timestamped resources and apply the relative-time rule"),
                 data, fid, {"temporal": "relative-time (date-shift invariant)", "source": "KDIGO/CMS readmission"})

    # ---- cohort_aggregate ----
    for key, nl, cmap0 in AGGREGATE:
        cmap = {"raw": cmap0["raw"], "omop_source": cmap0["omop"],
                "omop_cdm": _seq_agg_cdm(conns["omop"], key, cmap0["omop"]), "fhir": cmap0["fhir"]}
        data, fid = _run_cohort(conns, cmap)
        consider("cohort_aggregate", key, f"Which patients {nl}?",
                 _ref(cmap, "client-side: group the patient's resources and apply the count threshold"),
                 data, fid, {"aggregation": "GROUP BY subject HAVING count"})

    (OUT / "_build").mkdir(parents=True, exist_ok=True)
    (OUT / "_build" / "complex.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    print(f"\nwrote {len(rows)} complex questions -> _build/complex.jsonl  (population N={pop}; {len(dropped)} dropped)")
    print(f"{'qid':46s} {'raw/cdm/src/fhir':>20s}  J(r-cdm, r-src, r-f)")
    for r in rows:
        n = r["n_records"]; j = r["jaccard"]
        print(f"  {r['qid']:44s} {n['raw']:>4}/{n['omop_cdm']:<4}/{n['omop_source']:<4}/{n['fhir']:<4}  "
              f"{j['raw_omop_cdm']}, {j['raw_omop_source']}, {j['raw_fhir']}")
    if dropped:
        print("\nDROPPED (logged, not silent):")
        for q, why in dropped:
            print(f"  {q:40s} {why}")
    return rows


if __name__ == "__main__":
    build()
