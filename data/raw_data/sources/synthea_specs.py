"""Synthea per-format reference solvers + GT/questions builder — the synthetic-track analogue of
specs.py + gt.py + questions.py, over the three Synthea standards (synthea.raw_conn/omop_conn/
fhir_conn). Same scalar templates as MIMIC where they map, but Synthea-native coding (conditions=
SNOMED, labs=LOINC, key=patient UUID). Emits synthea_gt.jsonl + synthea_questions.jsonl in the SAME
schema as the MIMIC files, so analysis.metrics scoring + scripts/aggregate work unchanged.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict

from configs.paths import SYNTHEA_RESULTS
from sources import synthea


class Uncomputable(Exception):
    pass


def _norm_gender(v):
    if v is None:
        return None
    s = str(v).strip().lower()
    return "M" if s in ("m", "male") else "F" if s in ("f", "female") else s


def _one(con, sql, args=None):
    r = con.execute(sql, args or []).fetchone()
    return r[0] if r else None


# ---- canonical param: the patient's most-measured numeric LOINC lab (chosen from RAW) ----
def _pick_loinc(raw, uid):
    r = raw.execute("SELECT CODE, DESCRIPTION FROM observations WHERE PATIENT=? AND TYPE='numeric' "
                    "AND CATEGORY='laboratory' GROUP BY CODE, DESCRIPTION ORDER BY COUNT(*) DESC, CODE LIMIT 1",
                    [uid]).fetchone()
    if not r:
        raise Uncomputable("patient has no numeric laboratory observation")
    return {"loinc": r[0], "lab_label": r[1]}


# ================= solvers: each returns a scalar value or raises Uncomputable =================
def g_gender(c, uid, p, fmt):
    if fmt == "raw":
        return _norm_gender(_one(c, "SELECT GENDER FROM patients WHERE Id=?", [uid]))
    if fmt == "omop":
        v = _one(c, "SELECT cc.concept_name FROM person pe JOIN concept cc ON pe.gender_concept_id=cc.concept_id "
                    "WHERE pe.person_source_value=?", [uid]) or \
            _one(c, "SELECT gender_source_value FROM person WHERE person_source_value=?", [uid])
        return _norm_gender(v)
    return _norm_gender(_one(c, "SELECT gender FROM patient WHERE subject_uuid=?", [uid]))


def g_deceased(c, uid, p, fmt):
    if fmt == "raw":
        return _one(c, "SELECT DEATHDATE FROM patients WHERE Id=?", [uid]) not in (None, "")
    if fmt == "omop":
        return bool(_one(c, "SELECT COUNT(*) FROM death d JOIN person pe ON d.person_id=pe.person_id "
                           "WHERE pe.person_source_value=?", [uid]))
    return bool(_one(c, "SELECT deceased FROM patient WHERE subject_uuid=?", [uid]))


def g_count_conditions(c, uid, p, fmt):
    if fmt == "raw":
        return int(_one(c, "SELECT COUNT(DISTINCT CODE) FROM conditions WHERE PATIENT=?", [uid]))
    if fmt == "omop":
        return int(_one(c, "SELECT COUNT(DISTINCT co.condition_source_value) FROM condition_occurrence co "
                          "JOIN person pe ON co.person_id=pe.person_id WHERE pe.person_source_value=?", [uid]))
    return int(_one(c, "SELECT COUNT(DISTINCT snomed_code) FROM condition WHERE subject_uuid=?", [uid]))


def g_count_encounters(c, uid, p, fmt):
    if fmt == "raw":
        return int(_one(c, "SELECT COUNT(DISTINCT Id) FROM encounters WHERE PATIENT=?", [uid]))
    if fmt == "omop":
        return int(_one(c, "SELECT COUNT(DISTINCT v.visit_occurrence_id) FROM visit_occurrence v "
                          "JOIN person pe ON v.person_id=pe.person_id WHERE pe.person_source_value=?", [uid]))
    return int(_one(c, "SELECT COUNT(DISTINCT encounter_uuid) FROM encounter WHERE subject_uuid=?", [uid]))


def g_recent_lab(c, uid, p, fmt):
    loinc = p["loinc"]
    if fmt == "raw":
        r = c.execute("SELECT CAST(VALUE AS DOUBLE) FROM observations WHERE PATIENT=? AND CODE=? "
                      "AND TYPE='numeric' ORDER BY DATE DESC LIMIT 1", [uid, loinc]).fetchone()
    elif fmt == "omop":
        r = c.execute("SELECT m.value_as_number FROM measurement m JOIN person pe ON m.person_id=pe.person_id "
                      "WHERE pe.person_source_value=? AND m.measurement_source_value=? AND m.value_as_number IS NOT NULL "
                      "ORDER BY m.measurement_datetime DESC LIMIT 1", [uid, loinc]).fetchone()
    else:
        r = c.execute("SELECT value_num FROM observation WHERE subject_uuid=? AND loinc_code=? "
                      "AND value_num IS NOT NULL ORDER BY effective DESC LIMIT 1", [uid, loinc]).fetchone()
    if not r or r[0] is None:
        raise Uncomputable(f"{fmt}: no numeric value for LOINC {loinc}")
    return float(r[0])


@dataclass
class STemplate:
    id: str
    tier: str
    answer_type: str
    tolerance: float
    text: object        # (uid, params) -> str
    solve: object       # (con, uid, params, fmt) -> value
    params_fn: object = None


TEMPLATES = {
    "s_gender": STemplate("s_gender", "L1", "categorical", 0.0,
        lambda u, p: f"What is the recorded sex/gender of the patient with id {u}? Answer 'M' or 'F'.", g_gender),
    "s_deceased": STemplate("s_deceased", "L1", "boolean", 0.0,
        lambda u, p: f"Is there a recorded death for the patient with id {u}? Answer 'true' or 'false'.", g_deceased),
    "s_count_conditions": STemplate("s_count_conditions", "L2", "numeric", 0.0,
        lambda u, p: f"How many DISTINCT condition codes (SNOMED) are recorded for the patient with id {u}? Integer.",
        g_count_conditions),
    "s_count_encounters": STemplate("s_count_encounters", "L2", "numeric", 0.0,
        lambda u, p: f"How many distinct encounters does the patient with id {u} have? Integer.", g_count_encounters),
    "s_recent_lab": STemplate("s_recent_lab", "L2", "numeric", 1e-3,
        lambda u, p: f"What is the most recent value of the lab '{p['lab_label']}' (LOINC {p['loinc']}) for the "
                     f"patient with id {u}? Numeric value only.", g_recent_lab, params_fn=_pick_loinc),
}

CONF = "clean"
GT_JSONL = SYNTHEA_RESULTS / "synthea_gt.jsonl"
Q_JSONL = SYNTHEA_RESULTS / "synthea_questions.jsonl"
FID_JSON = SYNTHEA_RESULTS / "synthea_gt_fidelity.json"


def build():
    uuids = synthea.question_uuids()
    conns = {"raw": synthea.raw_conn(uuids), "omop": synthea.omop_conn(uuids), "fhir": synthea.fhir_conn(uuids)}
    gt_cells, questions = [], []
    fid = {}
    for tname, tmpl in TEMPLATES.items():
        agree = n = 0
        for uid in uuids:
            try:
                params = tmpl.params_fn(conns["raw"], uid) if tmpl.params_fn else {}
            except Uncomputable:
                continue
            qid = f"{tname}__{uid}"
            vals = {}
            for fmt in ("raw", "omop", "fhir"):
                try:
                    v = tmpl.solve(conns[fmt], uid, params, fmt)
                    comp, val, err = True, v, None
                except Uncomputable as e:
                    comp, val, err = False, None, str(e)
                except Exception as e:
                    comp, val, err = False, None, f"{type(e).__name__}: {e}"
                vals[fmt] = val if comp else None
                gt_cells.append({"qid": qid, "template": tname, "tier": tmpl.tier, "subject_id": uid,
                                 "fmt": fmt, "answer_type": tmpl.answer_type, "tolerance": tmpl.tolerance,
                                 "computable": comp, "value": val, "evidence_ids": [], "ref_query": "",
                                 "confidence": CONF if comp else "uncomputable", "error": err})
            questions.append({"qid": qid, "template": tname, "tier": tmpl.tier, "subject_id": uid,
                              "params": params, "question_text": tmpl.text(uid, params),
                              "answer_type": tmpl.answer_type, "tolerance": tmpl.tolerance})
            comps = [vals[f] for f in ("raw", "omop", "fhir")]
            if all(c is not None for c in comps):
                n += 1
                key = lambda x: round(x, 3) if isinstance(x, float) else x
                if key(comps[0]) == key(comps[1]) == key(comps[2]):
                    agree += 1
        fid[tname] = {"tier": tmpl.tier, "n_all_computable": n,
                      "agree_pct": round(100 * agree / n, 1) if n else None}

    SYNTHEA_RESULTS.mkdir(parents=True, exist_ok=True)
    with open(GT_JSONL, "w") as fh:
        for c in gt_cells:
            fh.write(json.dumps(c) + "\n")
    with open(Q_JSONL, "w") as fh:
        for q in questions:
            fh.write(json.dumps(q) + "\n")
    FID_JSON.write_text(json.dumps(fid, indent=2))
    print(json.dumps(fid, indent=2))
    print(f"wrote {len(gt_cells)} gt cells, {len(questions)} questions -> {SYNTHEA_RESULTS}")


if __name__ == "__main__":
    build()
