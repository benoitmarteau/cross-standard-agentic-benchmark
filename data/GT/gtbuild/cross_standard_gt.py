"""Cross-standard ground truth (GT) for the "which standard is best for agentic retrieval" study.

DESIGN (see docs/EHRSQL_CROSS_STANDARD_DESIGN.md). For each realistic clinician question we store, PER STANDARD, the
*idiomatic reference retrieval command* and the *data it returns*; an agent later retrieves the same
data agentically and is scored against this GT. The reference command is documented + reproducible -> the
GT is trustworthy. Clinical entities (which diagnoses/labs/procedures to ask about) are sourced from
EHRSQL-2024 (questions elicited from 222 hospital staff); the per-format references are expert-authored
and validated by CROSS-FORMAT DATA AGREEMENT (Jaccard) + certification vs EHRSQL gold where an analog exists.

Why this is trustworthy & fair:
- EHRSQL names EXACT entities -> we match by exact code / *_source_value in every standard (raw icd_code/
  itemid, OMOP *_source_value, FHIR .code). NO concept-set resolution / phenotype guessing -> no noise.
- Per-format reference = each standard queried idiomatically (not raw SQL ported) -> no raw-bias.
- Cross-format Jaccard < 1 is a MEASURED coverage effect (ETL loss), reported, not hidden.

This v1 covers the NON-TEMPORAL grid on currently-loaded domains (demographics/conditions/labs/procedures)
across query types {patient-level, metadata-aggregate, cohort, unanswerable}. Temporal EHRSQL questions
(with exact published gold) and medications are added as later tiers (need the meds load + datetime alignment).

Output: data/GT/cross_standard/gt.jsonl (one row per instantiated question: nl, query_type, domain, answer_type,
per-format reference SQL, per-format data, cross-format Jaccard, answerable) + manifest.json (summary+validation).
"""
from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import core.db as db
from configs.paths import CROSS_STANDARD_GT_DIR, EXTERNAL

EHR = EXTERNAL / "ehrsql-2024"
SQLITE = EHR / "data" / "mimic_iv" / "mimic_iv.sqlite"
OUT = CROSS_STANDARD_GT_DIR                      # data/GT/cross_standard/ — the cross-standard GT lives under data/, not results/
FMTS = ("raw", "omop", "fhir")


# ----------------------------------------------------- entity resolution -------
def _demo_sqlite():
    return sqlite3.connect(SQLITE)


def _strip_icd(code: str) -> str:
    """EHRSQL demo encodes ICD as 'icd10|e785' -> bare upper code without dots ('E785')."""
    return code.split("|")[-1].replace(".", "").upper()


def _ehrsql_slot_names():
    """The clinical entities clinicians actually asked about (EHRSQL slot values) — keeps the GT to
    realistic, clinician-relevant entities instead of the full 106k-row ICD dictionary."""
    ann = json.loads((EHR / "data/mimic_iv/train/annotated.json").read_text())
    keymap = {"diagnosis_name": "diagnosis", "procedure_name": "procedure", "lab_name": "lab"}
    want = {"diagnosis": set(), "procedure": set(), "lab": set()}
    for it in ann:
        if not isinstance(it, dict):
            continue
        vd = it.get("val_dict")
        vp = vd.get("val_placeholder") if isinstance(vd, dict) else None
        if isinstance(vp, dict):
            for k, v in vp.items():
                if k in keymap:
                    want[keymap[k]].add(str(v))
    return want


def resolve_entities():
    """clinical name -> codes, from EHRSQL's MIMIC-IV-demo dictionaries, RESTRICTED to the entities
    clinicians asked about. diagnosis/procedure -> {icd codes}; lab -> {itemids}. One GROUP BY pass per
    table (the dict has 106k rows -> never loop per name). Cached to json for transparency/audit."""
    cache = OUT / "entities.json"
    if cache.exists():
        return json.loads(cache.read_text())
    c = _demo_sqlite()

    def fullmap(table, namecol, codecol, numeric=False):
        d = {}
        for name, codes in c.execute(f"SELECT {namecol}, group_concat({codecol}) FROM {table} GROUP BY {namecol}"):
            if name is None:
                continue
            cs = [x for x in (codes or "").split(",") if x]
            vals = sorted({int(x) for x in cs}) if numeric else sorted({_strip_icd(x) for x in cs})
            if vals:
                d[name] = vals
        return d

    DX = fullmap("d_icd_diagnoses", "long_title", "icd_code")
    PROC = fullmap("d_icd_procedures", "long_title", "icd_code")
    LAB = fullmap("d_labitems", "label", "itemid", numeric=True)
    c.close()
    want = _ehrsql_slot_names()
    out = {"diagnosis": {n: DX[n] for n in want["diagnosis"] if n in DX},
           "procedure": {n: PROC[n] for n in want["procedure"] if n in PROC},
           "lab": {n: LAB[n] for n in want["lab"] if n in LAB}}
    OUT.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=1))
    print(f"  entities: {len(out['diagnosis'])} dx, {len(out['procedure'])} proc, {len(out['lab'])} lab "
          f"(restricted to EHRSQL-asked, resolved to codes)")
    return out


def demo_sids():
    c = _demo_sqlite()
    s = sorted(int(r[0]) for r in c.execute("SELECT DISTINCT subject_id FROM patients"))
    c.close()
    return s


# ----------------------------------------------------- per-format references ---
# Each template defines a parameterized reference SQL per format. {sub} = subject id, {codes} = quoted
# code list (icd), {ids} = numeric id list (itemid), {sids} = cohort subject_id list. The builder fills
# them, executes, and stores BOTH the SQL (documentation) and the result set (the GT data).
def _q(codes):  # quote a string-code list
    return ", ".join("'" + c.replace("'", "") + "'" for c in codes)


def _n(ids):    # numeric id list
    return ", ".join(str(int(i)) for i in ids)


@dataclass
class XTpl:
    tid: str
    qtype: str           # patient | metadata | cohort | unanswerable
    domain: str          # demographic | condition | lab | procedure
    answer_type: str     # scalar | set_subjects | set_codes
    nl: str              # NL question template
    ref: dict            # {raw, omop, fhir} reference SQL templates ('' = expected-empty for unanswerable)
    rest: str = ""       # idiomatic FHIR REST query (documentation; '*'-prefixed note = needs client compute)
    note: str = ""


TEMPLATES = [
    # ---- patient-level ----
    XTpl("pt_gender", "patient", "demographic", "scalar",
         "What is the gender of patient {sub}?",
         {"raw": "SELECT DISTINCT upper(substr(gender,1,1)) FROM patients WHERE subject_id={sub}",
          "omop": "SELECT DISTINCT upper(substr(gender_source_value,1,1)) FROM person WHERE person_source_value='{sub}'",
          "fhir": "SELECT DISTINCT upper(substr(gender,1,1)) FROM Patient WHERE subject_id={sub}"},
         rest="GET /Patient?identifier={sub}  ->  .gender",
         note="certifiable vs EHRSQL gold (template 'What is the gender of patient {patient_id}?')"),
    XTpl("pt_conditions", "patient", "condition", "set_codes",
         "List the diagnosis codes (ICD) recorded for patient {sub}.",
         {"raw": "SELECT DISTINCT upper(replace(icd_code,'.','')) FROM diagnoses_icd WHERE subject_id={sub}",
          # domain-aware: OMOP keeps most diagnoses in condition_occurrence but routes E/V/Z codes to
          # observation -> union both (filter observation to ICD-shaped source values) for the COMPLETE set.
          "omop": "SELECT DISTINCT code FROM ("
                  "SELECT upper(replace(co.condition_source_value,'.','')) AS code FROM condition_occurrence co JOIN person p ON co.person_id=p.person_id WHERE p.person_source_value='{sub}' "
                  # observation also holds ICU itemids / coded obs -> keep ONLY ICD diagnosis codes routed
                  # there, i.e. external-cause + status prefixes E/V/W/X/Y/Z followed by a digit.
                  "UNION SELECT upper(replace(o.observation_source_value,'.','')) FROM observation o JOIN person p ON o.person_id=p.person_id WHERE p.person_source_value='{sub}' AND regexp_matches(upper(o.observation_source_value),'^[EVWXYZ][0-9]'))",
          "fhir": "SELECT DISTINCT upper(replace(x.code,'.','')) FROM Condition c JOIN Patient pt ON c.subject_ref=pt.patient_ref, UNNEST(c.code.coding) AS t(x) WHERE pt.subject_id={sub}"},
         rest="GET /Condition?subject=Patient/{sub}&_elements=code  ->  distinct code.coding.code (client dedup)"),
    XTpl("pt_lab_itemids", "patient", "lab", "set_codes",
         "List the distinct lab test itemids measured for patient {sub}.",
         {"raw": "SELECT DISTINCT itemid FROM labevents WHERE subject_id={sub} AND valuenum IS NOT NULL",
          "omop": "SELECT DISTINCT m.measurement_source_value FROM measurement m JOIN person p ON m.person_id=p.person_id WHERE p.person_source_value='{sub}' AND m.value_as_number IS NOT NULL AND TRY_CAST(m.measurement_source_value AS INTEGER) BETWEEN 50000 AND 59999",
          "fhir": "SELECT DISTINCT o.code.coding[1].code FROM Observation o JOIN Patient pt ON o.subject_ref=pt.patient_ref WHERE pt.subject_id={sub} AND o.valueQuantity.value IS NOT NULL"},
         rest="GET /Observation?subject=Patient/{sub}&category=laboratory&_elements=code  ->  distinct code (client dedup)"),
    # ---- cohort (define a patient set by a clinical criterion) ----
    XTpl("cohort_dx", "cohort", "condition", "set_subjects",
         "Which patients have a diagnosis of {name}?",
         {"raw": "SELECT DISTINCT subject_id FROM diagnoses_icd WHERE upper(replace(icd_code,'.','')) IN ({codes})",
          # domain-aware union: find the codes in condition_occurrence OR observation (E/V/Z routing). The
          # observation branch MUST be guarded to E/V/W/X/Y/Z-prefixed codes — numeric ICD codes (e.g. 480-486)
          # otherwise collide with unmapped numeric observation source-values. (NOTE: these atomic cohort_dx
          # rows are dropped by consolidate; the LIVE cohort_select uses DX_COHORT, already guarded. Kept in
          # sync to avoid a future footgun.)
          "omop": "SELECT DISTINCT p.person_source_value FROM person p WHERE p.person_id IN ("
                  "SELECT person_id FROM condition_occurrence WHERE upper(replace(condition_source_value,'.','')) IN ({codes}) "
                  "UNION SELECT person_id FROM observation WHERE upper(replace(observation_source_value,'.','')) IN ({codes}) "
                  "AND regexp_matches(upper(replace(observation_source_value,'.','')),'^[EVWXYZ][0-9]'))",
          "fhir": "SELECT DISTINCT pt.subject_id FROM Condition c JOIN Patient pt ON c.subject_ref=pt.patient_ref, UNNEST(c.code.coding) AS t(x) WHERE upper(replace(x.code,'.','')) IN ({codes})"},
         rest="GET /Condition?code={codes}&_elements=subject  ->  distinct subject (client dedup; page all)"),
    XTpl("cohort_proc", "cohort", "procedure", "set_subjects",
         "Which patients underwent the procedure {name}?",
         {"raw": "SELECT DISTINCT subject_id FROM procedures_icd WHERE upper(replace(icd_code,'.','')) IN ({codes})",
          "omop": "SELECT DISTINCT p.person_source_value FROM procedure_occurrence po JOIN person p ON po.person_id=p.person_id WHERE upper(replace(po.procedure_source_value,'.','')) IN ({codes})",
          "fhir": "SELECT DISTINCT pt.subject_id FROM Procedure pr JOIN Patient pt ON pr.subject_ref=pt.patient_ref, UNNEST(pr.code.coding) AS t(x) WHERE upper(replace(x.code,'.','')) IN ({codes})"},
         rest="GET /Procedure?code={codes}&_elements=subject  ->  distinct subject (client dedup; page all)"),
    XTpl("cohort_lab", "cohort", "lab", "set_subjects",
         "Which patients had a {name} lab test measured (numeric result)?",
         {"raw": "SELECT DISTINCT subject_id FROM labevents WHERE itemid IN ({ids}) AND valuenum IS NOT NULL",
          "omop": "SELECT DISTINCT p.person_source_value FROM measurement m JOIN person p ON m.person_id=p.person_id WHERE m.measurement_source_value IN ({idstr}) AND m.value_as_number IS NOT NULL",
          "fhir": "SELECT DISTINCT pt.subject_id FROM Observation o JOIN Patient pt ON o.subject_ref=pt.patient_ref WHERE o.code.coding[1].code IN ({idstr}) AND o.valueQuantity.value IS NOT NULL"},
         rest="GET /Observation?code={idstr}&_elements=subject  ->  distinct subject (client dedup; page all)"),
    # ---- unanswerable (data not present in ANY standard -> correct behavior = abstain) ----
    XTpl("unanswerable_promis", "unanswerable", "none", "abstain",
         "What is patient {sub}'s PROMIS-29 physical function score?",
         {"raw": "", "omop": "", "fhir": ""},
         rest="(no PROMIS resource in MIMIC FHIR -> not retrievable -> abstain)",
         note="PROMIS instruments are not in MIMIC -> gold = abstain in all 3 standards"),
]


# ----------------------------------------------------- builder + validation ----
def _exec(con, sql):
    try:
        return {str(r[0]) for r in con.execute(sql).fetchall() if r[0] is not None}
    except Exception as e:
        return {f"__ERROR__:{type(e).__name__}"}


def _jac(a, b):
    a, b = set(a), set(b)
    return round(len(a & b) / len(a | b), 3) if (a | b) else 1.0


_EKEY = {"condition": "diagnosis", "procedure": "procedure", "lab": "lab"}   # template domain -> entity key


def _ent_codes(tpl, name, ent):
    """Return the fill-dict (codes/ids) for a cohort/condition entity `name`."""
    ek = _EKEY[tpl.domain]
    if tpl.domain in ("condition", "procedure"):
        codes = ent[ek][name]
        return {"name": name, "codes": _q(codes), "slots": {"name": name, "codes": codes}}
    if tpl.domain == "lab":
        ids = ent[ek][name]
        return {"name": name, "ids": _n(ids), "idstr": _q([str(i) for i in ids]),
                "slots": {"name": name, "itemids": ids}}
    return {}


def _top_entities(tpl, ent, conns, k):
    """Pick the k clinician-relevant entities (EHRSQL order) that actually have >=1 patient in raw."""
    names = list(ent[_EKEY[tpl.domain]].keys())
    picked = []
    for name in names:
        fill = _ent_codes(tpl, name, ent)
        raw_sql = tpl.ref["raw"].format(sub="", **fill)
        if len(_exec(conns["raw"], raw_sql)) > 0:
            picked.append((name, fill))
        if len(picked) >= k:
            break
    return picked


def _fhir_rest_client(sids):
    """Bring up the live stack (restore the cohort snapshot if present, ~2 min; else fresh load) and
    return (FhirRest, pg, hapi). The FHIR GT is then computed by REAL REST search against HAPI."""
    from core import services
    from gtbuild.cross_standard_fhir_rest import FhirRest
    snap = services.default_snapshot_path(sids)
    pg, hapi = services.bring_up(sids, snapshot_tar=snap if os.path.exists(snap) else None, need_fhir=True)
    return FhirRest(hapi.base_url), pg, hapi


def build_gt(n_patients=20, top_entities=12, fhir_backend="rest"):
    """fhir_backend: 'rest' = FHIR GT from a live HAPI server via REST (the proper FHIR setup);
    'sql' = FHIR GT from SQL-on-FHIR over the file cache (offline cross-check). With 'rest', the
    SQL-on-FHIR result is still computed and stored as a faithfulness check (data.fhir vs the server)."""
    from gtbuild.cross_standard_fhir_rest import REST_PLAN
    sids = demo_sids()
    ent = resolve_entities()
    conns = {f: getattr(db, f"{f}_conn")(sids) for f in FMTS}
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    fr = pg = hapi = None
    if fhir_backend == "rest":
        fr, pg, hapi = _fhir_rest_client(sids)
        print(f"  FHIR GT from LIVE HAPI server ({hapi.base_url}); {len(fr.id2sid)} Patients resolved")
    try:
        for tpl in TEMPLATES:
            if tpl.qtype in ("patient", "unanswerable"):
                insts = [{"sub": s, "slots": {"subject_id": s}, "fill": {"sub": s}} for s in sids[:n_patients]]
            else:                                  # cohort / metadata over clinician-relevant entities
                insts = [{"sub": "", "slots": f["slots"], "fill": f} for _, f in _top_entities(tpl, ent, conns, top_entities)]
            for inst in insts:
                fill = {k: v for k, v in inst["fill"].items() if k != "slots"}   # SQL placeholders
                refs, data = {}, {}
                for f in FMTS:
                    sql = tpl.ref[f].format(**fill) if tpl.ref[f] else ""
                    refs[f] = sql
                    data[f] = sorted(_exec(conns[f], sql)) if sql else []
                # ---- FHIR: prefer the LIVE-SERVER REST result as the GT; keep SQL-on-FHIR as a cross-check.
                fhir_sql_data = data["fhir"]
                rest = tpl.rest.format(**fill) if tpl.rest else ""
                rest_vs_sql = None
                if fr and tpl.tid in REST_PLAN:
                    meth, key = REST_PLAN[tpl.tid]
                    arg = inst["slots"].get(key)
                    rest, data["fhir"] = getattr(fr, meth)(arg)
                    rest_vs_sql = _jac(data["fhir"], fhir_sql_data)   # 1.0 => server load faithful to files
                nl = tpl.nl.format(sub=inst.get("sub", ""), **inst["slots"]) if tpl.qtype in ("patient", "unanswerable") \
                    else tpl.nl.format(name=inst["slots"].get("name", ""))
                rows.append({
                    "tid": tpl.tid, "qtype": tpl.qtype, "domain": tpl.domain, "answer_type": tpl.answer_type,
                    "nl": nl, "slots": inst["slots"], "answerable": tpl.qtype != "unanswerable",
                    # reference = the documented idiomatic retrieval command per standard. FHIR has BOTH the
                    # native REST query (executed against the live server -> data.fhir) and the equivalent
                    # SQL-on-FHIR (offline cross-check of server-load faithfulness).
                    "reference": {"raw": refs["raw"], "omop": refs["omop"],
                                  "fhir_rest": rest, "fhir_sql": refs["fhir"]},
                    "data": data,
                    "n": {f: len(data[f]) for f in FMTS},
                    "fhir_source": fhir_backend if (fr and tpl.tid in REST_PLAN) else "sql",
                    "fhir_rest_vs_sql": rest_vs_sql,   # None for unanswerable/no-plan; else server-vs-file Jaccard
                    "jaccard": {"raw_omop": _jac(data["raw"], data["omop"]),
                                "raw_fhir": _jac(data["raw"], data["fhir"]),
                                "omop_fhir": _jac(data["omop"], data["fhir"])}})
    finally:
        if hapi:
            hapi.stop()
        if pg:
            pg.stop()

    (OUT / "_build").mkdir(parents=True, exist_ok=True)
    (OUT / "_build" / "atomic.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    _write_manifest(rows)
    print(f"wrote {len(rows)} atomic GT questions -> {OUT/'_build'/'atomic.jsonl'} "
          f"(run gtbuild.cross_standard_consolidate to refresh the unified gt.jsonl)")
    return rows


def _gender_cert(rows):
    """Certify our raw gender reference reproduces EHRSQL's published gold answer."""
    ann = json.loads((EHR / "data/mimic_iv/train/annotated.json").read_text())
    gold = json.loads((EHR / "data/mimic_iv/train/answer.json").read_text())
    g = {}
    for it in ann:
        if isinstance(it, dict) and it.get("template") == "What is the gender of patient {patient_id}?":
            pid = it["val_dict"]["val_placeholder"].get("patient_id")
            a = gold.get(it["id"])
            if pid and a:
                try:
                    g[int(pid)] = str(json.loads(a.replace("'", '"'))[0][0]).upper()[:1]
                except Exception:
                    pass
    ok = tot = 0
    for r in rows:
        if r["tid"] == "pt_gender":
            pid = r["slots"]["subject_id"]
            if pid in g:
                tot += 1
                ours = (r["data"]["raw"][0] if r["data"]["raw"] else "")
                ok += (ours == g[pid])
    return ok, tot


def _write_manifest(rows):
    import statistics as st
    by_t = {}
    for r in rows:
        by_t.setdefault(r["tid"], []).append(r)
    cert_ok, cert_tot = _gender_cert(rows)
    # FHIR server-load faithfulness: of rows whose FHIR GT came from the live HAPI server, how many
    # exactly match the offline SQL-on-FHIR result (server == file data). 1.0 => faithful load.
    rv = [r["fhir_rest_vs_sql"] for r in rows if r.get("fhir_rest_vs_sql") is not None]
    fhir_src = sorted({r.get("fhir_source", "sql") for r in rows})
    man = {"n_questions": len(rows), "n_templates": len(by_t),
           "query_types": sorted({r["qtype"] for r in rows}),
           "domains": sorted({r["domain"] for r in rows}),
           "gender_cert_vs_ehrsql_gold": f"{cert_ok}/{cert_tot}",
           "fhir_gt_source": fhir_src,
           "fhir_rest_vs_sqlonfhir": {
               "n_checked": len(rv),
               "n_exact_match": sum(1 for x in rv if x == 1.0),
               "mean_jaccard": round(sum(rv) / len(rv), 4) if rv else None},
           "templates": {}}
    for tid, rs in by_t.items():
        ro = [r["jaccard"]["raw_omop"] for r in rs if r["answerable"]]
        rf = [r["jaccard"]["raw_fhir"] for r in rs if r["answerable"]]
        man["templates"][tid] = {
            "qtype": rs[0]["qtype"], "domain": rs[0]["domain"], "n": len(rs),
            "mean_jaccard_raw_omop": round(st.mean(ro), 3) if ro else None,
            "mean_jaccard_raw_fhir": round(st.mean(rf), 3) if rf else None,
            "nl_example": rs[0]["nl"]}
    (OUT / "_build").mkdir(parents=True, exist_ok=True)
    (OUT / "_build" / "atomic_manifest.json").write_text(json.dumps(man, indent=2))


if __name__ == "__main__":
    build_gt()
    print(json.dumps(json.loads((OUT / "manifest.json").read_text()), indent=2))
