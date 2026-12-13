"""Cross-standard GT — research use-case family (ATLAS-style cohort + multi-domain extraction).

This is the "realistic research query" GT that complements the atomic GT in `cross_standard_gt.py`. A question
has the shape the user asked for:

    "Provide {conditions, procedures, labs, demographics} for <cohort> [between <window>] [+ params]"

modeled on an OHDSI ATLAS cohort definition (index event + concept set + inclusion rules + temporal
windows; see docs/EHRSQL_CROSS_STANDARD_DESIGN.md and the Book of OHDSI ch.10). Built incrementally:

  Family C (THIS FILE, step 1): multi-domain EXTRACTION for a phenotype cohort, NO temporal constraint.
  Family D (next): + event-anchored temporality (first admission, within-N-h-of-admit, ...).
  Family E (next): + parameters (sex, age band [raw-only], abnormal-only, numeric threshold, top-N).

Trustworthiness (same principles as the atomic GT):
  - Phenotype = a CONCEPT SET resolved transparently from the ICD dictionary by a documented title rule
    (ATLAS-style: concepts + a rule), tier-1 "phenotype given" -> agent retrieves, no concept guessing.
  - PER-FORMAT references: each standard is queried idiomatically; each format's GT = (its own cohort) x
    (its own records). Cross-format Jaccard per (cohort x domain) is the reported fidelity descriptor.
  - Domain-aware OMOP (condition_occurrence U observation for E/V/W/X/Y/Z) reused from the atomic GT.

Population: the 1000-patient cohort (configs.paths.COHORT_PARQUET). FHIR data here is computed via
SQL-on-FHIR over the cohort cache (proven identical to live-HAPI REST at Jaccard 1.0 in the atomic GT);
the REST reference command is stored, and the FHIR data is regenerated from the live server in the
final pass (cross_standard_fhir_rest). Output: data/GT/cross_standard/cohort_extract_gt.jsonl (+ per-question record sets
under data/GT/cross_standard/records/ when large).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb

import core.db as db
import gtbuild.cross_standard_omop_cdm as omop_cdm
from configs.paths import COHORT_PARQUET, CROSS_STANDARD_GT_DIR

OUT = CROSS_STANDARD_GT_DIR
EXTRACT_DIR = OUT / "records"
FMTS = ("raw", "omop", "fhir")
# The four GT ARMS the benchmark scores. The two OMOP arms differ only in HOW the cohort is queried
# (the standard-specificity variable): `omop_cdm` = idiomatic OHDSI/ATLAS query by STANDARD concept_id
# (cross_standard_omop_cdm), `omop_source` = query by condition_source_value ICD string. Both run on the
# SAME OMOP connection and use the SAME OMOP extraction SQL once a cohort is fixed — only the cohort differs.
ARMS = ("raw", "omop_cdm", "omop_source", "fhir")
ARM_CONN = {"raw": "raw", "omop_cdm": "omop", "omop_source": "omop", "fhir": "fhir"}   # db connection per arm
ARM_SQL = {"raw": "raw", "omop_cdm": "omop", "omop_source": "omop", "fhir": "fhir"}    # EXTRACT_SQL key per arm
INLINE_MAX = 200          # store record sets inline if <= this many (sid,value) pairs; else sidecar file


def cohort_jaccard(coh):
    """Cross-arm fidelity descriptors: each OMOP arm + FHIR vs the raw reference cohort."""
    return {"raw_omop_cdm": _jac(coh["raw"], coh["omop_cdm"]),
            "raw_omop_source": _jac(coh["raw"], coh["omop_source"]),
            "raw_fhir": _jac(coh["raw"], coh["fhir"])}


def phenotype_cohorts(conns, ph):
    """The 4-arm cohort for a Quan phenotype: raw/FHIR by ICD string, omop_source by source_value string,
    omop_cdm by ATLAS-style standard concept set. Returns ({arm: sorted subject-id list}, provenance)."""
    rx = pheno_regex(ph); excl = pheno_exclude(ph, conns["raw"])
    cdm_ids, cset, used = omop_cdm.dx_cdm_cohort(conns["omop"], rx, excl)
    coh = {
        "raw": sorted(_ids(conns["raw"], COHORT_SQL["raw"].format(rx=rx, excl=excl)), key=int),
        "omop_source": sorted(_ids(conns["omop"], COHORT_SQL["omop"].format(rx=rx, excl=excl)), key=int),
        "omop_cdm": cdm_ids,
        "fhir": sorted(_ids(conns["fhir"], COHORT_SQL["fhir"].format(rx=rx, excl=excl)), key=int),
    }
    return coh, {"concept_set": cset, "used_descendants": used,
                 "cohort_sql_omop_cdm": omop_cdm.dx_cdm_sql(cset)}


# ---------------------------------------------------------------- phenotypes ----
# Phenotypes = the EXPERT-VALIDATED Quan (2005, Med Care) Elixhauser comorbidities (validated ICD-9-CM +
# ICD-10 code groups), loaded from data/GT/cross_standard/phenotypes_quan.json (parsed from the peer-reviewed
# `comorbidity` R package). Cohort membership = any diagnosis whose dot-stripped code matches the
# comorbidity's ICD PREFIX set (prefix match, with a version-aware exclusion of ICD-9 codes that
# collide with ICD-10 endocrine E-prefixes; see pheno_exclude). Only comorbidities with >= MIN_COHORT
# patients in the 1000-cohort are kept (well-powered cohorts).
PHENO_JSON = OUT / "phenotypes_quan.json"
MIN_COHORT = 30


def load_phenotypes():
    d = json.loads(PHENO_JSON.read_text())["elixhauser"]
    return [{"key": k, "name": v["label"], "prefixes": v["prefixes"]} for k, v in d.items()]


def pheno_regex(ph):       # ^(prefix1|prefix2|...) over a comorbidity's validated ICD code groups
    return "^(" + "|".join(ph["prefixes"]) + ")"


def pheno_exclude(ph, raw_conn):
    """Anchored regex of ICD-9-only codes that wrongly match this comorbidity's ICD-10 prefixes.
    Quan's algorithm is version-specific (separate ICD-9 / ICD-10 columns), but dot-stripped prefix
    matching merges them, so an ICD-10 letter prefix can catch an ICD-9 code that shares the string. The
    only real collision in MIMIC is the endocrine E-prefixes (E00-E03 hypothyroidism, E86/E87 fluid &
    electrolyte) catching ICD-9 external-cause / activity E-codes (e.g. E8780 'surgical misadventure',
    E0009 'external cause status'). OMOP lost the source vocabulary (condition_source_concept_id is NULL),
    so we cannot gate on version there; instead we exclude the exact ICD-9-only contaminant strings, which
    are verified to never appear as ICD-10 codes in MIMIC, so the exclusion is safe and identical across
    raw / OMOP / FHIR. Returns '^$' (matches nothing) for the clean comorbidities."""
    bad = pheno_exclude_codes(ph, raw_conn)
    return "^(" + "|".join(re.escape(c) for c in bad) + ")$" if bad else "^$"


def pheno_exclude_codes(ph, raw_conn):
    """The exact ICD-9-only contaminant code strings for this comorbidity (list form of pheno_exclude),
    used by the client-side FHIR cohort match so it mirrors the SQL references."""
    d = json.loads(PHENO_JSON.read_text())["elixhauser"][ph["key"]]
    i10 = d.get("icd10", [])
    if not i10:
        return []
    rx10 = "^(" + "|".join(i10) + ")"
    rx9 = "^(" + "|".join(d.get("icd9", [])) + ")" if d.get("icd9") else "^$"
    return sorted(r[0] for r in raw_conn.execute(
        "SELECT DISTINCT upper(replace(icd_code,'.','')) FROM diagnoses_icd WHERE icd_version=9 "
        f"AND regexp_matches(upper(replace(icd_code,'.','')), '{rx10}') "
        f"AND NOT regexp_matches(upper(replace(icd_code,'.','')), '{rx9}')").fetchall())


DOMAINS = ("conditions", "procedures", "labs", "demographics")


def cohort_sids():
    return [int(r[0]) for r in duckdb.sql(
        f"SELECT subject_id FROM read_parquet('{COHORT_PARQUET}')").fetchall()]


def _q(codes):
    return ", ".join("'" + c.replace("'", "") + "'" for c in codes)


# ----------------------------------------------------- per-format reference SQL --
# {rx} = the phenotype's ICD-prefix regex; {sids} = quoted cohort subject_id list. Each returns a set of
# 'subject_id|value' strings (or just subject_id for the cohort), so domains are scored as record sets.
# {excl} excludes ICD-9-only contaminant codes (see pheno_exclude); '^$' for clean comorbidities is a no-op.
COHORT_SQL = {
    "raw": "SELECT DISTINCT subject_id FROM diagnoses_icd WHERE regexp_matches(upper(replace(icd_code,'.','')), '{rx}') "
           "AND NOT regexp_matches(upper(replace(icd_code,'.','')), '{excl}')",
    # observation branch is restricted to E/V/W/X/Y/Z codes — the ONLY ICD diagnoses OMOP routes to
    # `observation` (external-cause/status); without this, short numeric ICD prefixes (e.g. cancer 140-199)
    # spuriously match non-diagnosis chart observations coded as small integers.
    "omop": "SELECT DISTINCT p.person_source_value FROM person p WHERE p.person_id IN ("
            "SELECT person_id FROM condition_occurrence WHERE regexp_matches(upper(replace(condition_source_value,'.','')), '{rx}') "
            "AND NOT regexp_matches(upper(replace(condition_source_value,'.','')), '{excl}') "
            "UNION SELECT person_id FROM observation WHERE regexp_matches(upper(replace(observation_source_value,'.','')), '{rx}') "
            "AND NOT regexp_matches(upper(replace(observation_source_value,'.','')), '{excl}') "
            "AND regexp_matches(upper(replace(observation_source_value,'.','')), '^[EVWXYZ][0-9]'))",
    "fhir": "SELECT DISTINCT pt.subject_id FROM Condition c JOIN Patient pt ON c.subject_ref=pt.patient_ref, "
            "UNNEST(c.code.coding) AS t(x) WHERE regexp_matches(upper(replace(x.code,'.','')), '{rx}') "
            "AND NOT regexp_matches(upper(replace(x.code,'.','')), '{excl}')",
}
COHORT_REST = "GET /Condition?code=<icd prefixes>&_elements=subject  ->  distinct subject (resolve Patient.identifier)"

# domain extraction over the cohort (subject_id IN ({sids})). value column listed second.
EXTRACT_SQL = {
    # COMPARABLE SUBSTRATE (core): each domain scoped to the common MIMIC ICD/lab dictionaries
    # (valid_dx/valid_proc/valid_lab, created in the OMOP conn from raw d_icd_*/d_labitems). Raw & FHIR
    # already contain only these; OMOP is filtered to them too -> ICU itemid-derived rows drop out of the
    # core and are reported separately as a native-superset descriptor.
    "conditions": {
        "raw": "SELECT DISTINCT subject_id, upper(replace(icd_code,'.','')) FROM diagnoses_icd WHERE subject_id IN ({sids})",
        "omop": "SELECT DISTINCT p.person_source_value, code FROM ("
                "SELECT co.person_id, upper(replace(co.condition_source_value,'.','')) AS code FROM condition_occurrence co "
                # observation branch limited to E/V/W/X/Y/Z (external-cause/status) — the only ICD diagnoses
                # OMOP routes to observation; avoids numeric chart codes colliding with short ICD prefixes.
                "UNION SELECT o.person_id, upper(replace(o.observation_source_value,'.','')) FROM observation o "
                "WHERE regexp_matches(upper(replace(o.observation_source_value,'.','')), '^[EVWXYZ][0-9]')) q "
                "JOIN person p ON q.person_id=p.person_id "
                "WHERE p.person_source_value IN ({sids}) AND q.code IN (SELECT code FROM valid_dx)",
        "fhir": "SELECT DISTINCT pt.subject_id, upper(replace(x.code,'.','')) FROM Condition c "
                "JOIN Patient pt ON c.subject_ref=pt.patient_ref, UNNEST(c.code.coding) AS t(x) WHERE pt.subject_id IN ({sids})",
        "rest": "GET /Condition?subject=Patient/<uuid>&_elements=code  (per cohort patient; distinct code.coding.code)",
        "omop_native": "SELECT DISTINCT p.person_source_value, upper(replace(co.condition_source_value,'.','')) "
                       "FROM condition_occurrence co JOIN person p ON co.person_id=p.person_id WHERE p.person_source_value IN ({sids})",
    },
    "procedures": {
        "raw": "SELECT DISTINCT subject_id, upper(replace(icd_code,'.','')) FROM procedures_icd WHERE subject_id IN ({sids})",
        "omop": "SELECT DISTINCT p.person_source_value, upper(replace(po.procedure_source_value,'.','')) "
                "FROM procedure_occurrence po JOIN person p ON po.person_id=p.person_id WHERE p.person_source_value IN ({sids}) "
                "AND upper(replace(po.procedure_source_value,'.','')) IN (SELECT code FROM valid_proc)",
        "fhir": "SELECT DISTINCT pt.subject_id, upper(replace(x.code,'.','')) FROM Procedure pr "
                "JOIN Patient pt ON pr.subject_ref=pt.patient_ref, UNNEST(pr.code.coding) AS t(x) WHERE pt.subject_id IN ({sids})",
        "rest": "GET /Procedure?subject=Patient/<uuid>&_elements=code  (per cohort patient)",
        "omop_native": "SELECT DISTINCT p.person_source_value, upper(replace(po.procedure_source_value,'.','')) "
                       "FROM procedure_occurrence po JOIN person p ON po.person_id=p.person_id WHERE p.person_source_value IN ({sids})",
    },
    "labs": {
        "raw": "SELECT DISTINCT subject_id, CAST(itemid AS VARCHAR) FROM labevents WHERE subject_id IN ({sids}) AND valuenum IS NOT NULL",
        "omop": "SELECT DISTINCT p.person_source_value, m.measurement_source_value FROM measurement m "
                "JOIN person p ON m.person_id=p.person_id WHERE p.person_source_value IN ({sids}) "
                "AND m.value_as_number IS NOT NULL AND m.measurement_source_value IN (SELECT itemid FROM valid_lab)",
        "fhir": "SELECT DISTINCT pt.subject_id, o.code.coding[1].code FROM Observation o "
                "JOIN Patient pt ON o.subject_ref=pt.patient_ref WHERE pt.subject_id IN ({sids}) AND o.valueQuantity.value IS NOT NULL",
        "rest": "GET /Observation?subject=Patient/<uuid>&category=laboratory&_elements=code,value  (numeric only)",
        "omop_native": "SELECT DISTINCT p.person_source_value, m.measurement_source_value FROM measurement m "
                       "JOIN person p ON m.person_id=p.person_id WHERE p.person_source_value IN ({sids}) AND m.value_as_number IS NOT NULL",
    },
    "demographics": {   # gender is clean across formats; age is raw-canonical (OMOP/FHIR date-shifted) -> see note
        "raw": "SELECT subject_id, upper(substr(gender,1,1)) FROM patients WHERE subject_id IN ({sids})",
        "omop": "SELECT person_source_value, upper(substr(gender_source_value,1,1)) FROM person WHERE person_source_value IN ({sids})",
        "fhir": "SELECT subject_id, upper(substr(gender,1,1)) FROM Patient WHERE subject_id IN ({sids})",
        "rest": "GET /Patient?identifier=<sid>  ->  .gender  (per cohort patient)",
    },
}


def _pairs(con, sql) -> set[str]:
    """Run a 2-col (subject, value) query -> set of 'subject|value' strings."""
    out = set()
    for r in con.execute(sql).fetchall():
        if r[0] is not None and r[1] is not None:
            out.add(f"{r[0]}|{r[1]}")
    return out


def _ids(con, sql) -> set[str]:
    return {str(r[0]) for r in con.execute(sql).fetchall() if r[0] is not None}


def _jac(a, b):
    a, b = set(a), set(b)
    return round(len(a & b) / len(a | b), 3) if (a | b) else 1.0


def _load_substrate_dicts(omopcon):
    """Create the comparable-substrate dictionaries in the OMOP connection from the raw MIMIC ICD/lab
    dictionaries, so OMOP extraction can be scoped to the SAME valid codes raw/FHIR contain."""
    from configs.paths import raw as raw_path
    omopcon.execute(f"CREATE OR REPLACE TABLE valid_dx AS SELECT DISTINCT upper(replace(icd_code,'.','')) AS code "
                    f"FROM read_csv_auto('{raw_path('d_icd_diagnoses')}')")
    omopcon.execute(f"CREATE OR REPLACE TABLE valid_proc AS SELECT DISTINCT upper(replace(icd_code,'.','')) AS code "
                    f"FROM read_csv_auto('{raw_path('d_icd_procedures')}')")
    omopcon.execute(f"CREATE OR REPLACE TABLE valid_lab AS SELECT DISTINCT CAST(itemid AS VARCHAR) AS itemid "
                    f"FROM read_csv_auto('{raw_path('d_labitems')}')")


def build_family_c():
    sids = cohort_sids()
    conns = {f: getattr(db, f"{f}_conn")(sids) for f in FMTS}
    _load_substrate_dicts(conns["omop"])
    OUT.mkdir(parents=True, exist_ok=True)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for ph in load_phenotypes():
        # per-arm cohort: raw/FHIR (ICD string), omop_source (source_value string), omop_cdm (concept set)
        cohort, cdm_prov = phenotype_cohorts(conns, ph)
        if len(cohort["raw"]) < MIN_COHORT:        # keep only well-powered validated cohorts
            continue
        cohort_jac = cohort_jaccard(cohort)

        for dom in DOMAINS:
            qid = f"cohort_extract__{ph['key']}__{dom}"
            data, refs = {}, {}
            for a in ARMS:
                sids_a = _q(cohort[a])
                sql = EXTRACT_SQL[dom][ARM_SQL[a]].format(sids=sids_a or "''")
                refs[a] = sql
                data[a] = sorted(_pairs(conns[ARM_CONN[a]], sql)) if cohort[a] else []
            jac = {"raw_omop_cdm": _jac(data["raw"], data["omop_cdm"]),
                   "raw_omop_source": _jac(data["raw"], data["omop_source"]),
                   "raw_fhir": _jac(data["raw"], data["fhir"])}
            n = {a: len(data[a]) for a in ARMS}
            # descriptor (secondary, not the main GT): what the OMOP canonical DOMAIN TABLE alone yields,
            # unharmonized. delta_vs_core > 0 = OMOP-native EXTRAS (ICU itemid-derived procedures/measurements);
            # delta < 0 = OMOP DOMAIN-SPLITTING (e.g. external-cause E/V/Z ICD codes routed to `observation`,
            # so `condition_occurrence` alone has fewer ICD diagnoses than the cross-domain comparable core).
            omop_domain_only = None
            if "omop_native" in EXTRACT_SQL[dom] and cohort["omop_source"]:
                nat = _pairs(conns["omop"], EXTRACT_SQL[dom]["omop_native"].format(sids=_q(cohort["omop_source"])))
                omop_domain_only = {"n": len(nat), "delta_vs_core": len(nat) - n["omop_source"]}

            # store record sets inline if small, else sidecar (keep gt.jsonl readable)
            big = max(n.values()) > INLINE_MAX
            if big:
                (EXTRACT_DIR / f"{qid}.json").write_text(json.dumps(data))
                data_field, data_ptr = None, f"records/{qid}.json"
            else:
                data_field, data_ptr = data, None

            rows.append({
                "qid": qid, "family": "cohort_extract", "qtype": "cohort_extract",
                "phenotype": {"key": ph["key"], "name": ph["name"], "source": "Quan-Elixhauser (validated)",
                              "n_icd_prefixes": len(ph["prefixes"])},
                "extract_domain": dom,
                "cohort_definition": {  # ATLAS-style (no temporal in family C)
                    "index_event": {"domain": "condition_occurrence", "concept_set": ph["key"]},
                    "omop_cdm_concept_set": cdm_prov["concept_set"], "omop_cdm_used_descendants": cdm_prov["used_descendants"],
                    "inclusion_rules": [], "temporal": None},
                # P3 (precise) phrasing; P1/P2 added for a subset in a later pass
                "nl_p3": f"For the cohort of patients with {ph['name']} (Elixhauser comorbidity), "
                         f"list the distinct {dom} for each patient.",
                "reference": {"raw": refs["raw"], "omop_cdm": refs["omop_cdm"], "omop_source": refs["omop_source"],
                              "fhir_rest": EXTRACT_SQL[dom]["rest"], "fhir_sql": refs["fhir"]},
                "cohort_n": {a: len(cohort[a]) for a in ARMS}, "cohort_jaccard": cohort_jac,
                "n_records": n, "jaccard": jac, "omop_domain_only": omop_domain_only,
                "substrate": "comparable (MIMIC ICD/lab dictionaries)",
                "data": data_field, "data_path": data_ptr,
                "fhir_source": "sqlonfhir(=REST proven)", "answerable": True})

    (OUT / "_build").mkdir(parents=True, exist_ok=True)
    (OUT / "_build" / "extract.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    print(f"wrote {len(rows)} family-C questions -> {OUT/'_build'/'extract.jsonl'}")
    return rows


# =====================================================================================
# Family D — EVENT-ANCHORED temporality on top of the phenotype cohort.
# OMOP is anchored on the hadm-type visits (visit_source_value = 'subject|<hadm>'), which recovers
# the cohort + first-admission identity raw==omop exactly (validated 122/122); the per-day 'subject|date'
# 38004207 visits are excluded as the anchor. Two temporal flavors (per the measured "temporal tax"):
#   linkage  "during the first hospital admission"  (uses the shared admission identity; higher fidelity ~0.81)
#   window   "within the first {24h | 7d} of the first admission" (timestamp window; lower fidelity ~0.74)
# Each format applies the window WITHIN ITS OWN timeline (per-patient date-shift differs across formats).
# =====================================================================================
# A unique secondary key (hadm_id / visit_occurrence_id / encounter id) breaks ties when several
# admissions share the same timestamp, so "first/last admission" is deterministic and reproducible
# under cache rebuilds (OMOP visit_start_datetime is date-granular and frequently tied).
_RAW_FA = ("WITH fa AS (SELECT subject_id, hadm_id, admittime AS t0 FROM (SELECT subject_id, hadm_id, admittime, "
           "row_number() OVER (PARTITION BY subject_id ORDER BY admittime, hadm_id) rn FROM admissions "
           "WHERE subject_id IN ({sids})) WHERE rn=1) ")
_OMOP_FA = ("WITH fv AS (SELECT person_id, split_part(visit_source_value,'|',2) AS hadm, visit_start_datetime AS t0 "
            "FROM (SELECT person_id, visit_source_value, visit_start_datetime, row_number() OVER "
            "(PARTITION BY person_id ORDER BY visit_start_datetime, visit_occurrence_id) rn FROM visit_occurrence "
            "WHERE regexp_matches(visit_source_value,'^[0-9]+\\|[0-9]+$')) WHERE rn=1), "
            "vids AS (SELECT v.visit_occurrence_id, fv.person_id, fv.t0 FROM visit_occurrence v "
            "JOIN fv ON v.person_id=fv.person_id AND split_part(v.visit_source_value,'|',2)=fv.hadm) ")
_FHIR_FE = ("WITH fe AS (SELECT subject_ref, id, CAST(period.start AS TIMESTAMP) AS t0 FROM "
            "(SELECT subject_ref, id, period, row_number() OVER (PARTITION BY subject_ref "
            "ORDER BY CAST(period.start AS TIMESTAMP), id) rn FROM Encounter) WHERE rn=1) ")

# linkage: records of the first admission (raw hadm_id / omop first-hadm visit ids / fhir first encounter ref)
TEMPORAL_LINKAGE = {
    "conditions": {
        "raw": _RAW_FA + "SELECT DISTINCT d.subject_id, upper(replace(d.icd_code,'.','')) FROM diagnoses_icd d "
               "JOIN fa ON d.subject_id=fa.subject_id AND d.hadm_id=fa.hadm_id WHERE d.subject_id IN ({sids})",
        "omop": _OMOP_FA + "SELECT DISTINCT p.person_source_value, code FROM (SELECT co.person_id, co.visit_occurrence_id, "
                "upper(replace(co.condition_source_value,'.','')) code FROM condition_occurrence co UNION SELECT o.person_id, "
                "o.visit_occurrence_id, upper(replace(o.observation_source_value,'.','')) FROM observation o) q "
                "JOIN vids ON q.visit_occurrence_id=vids.visit_occurrence_id JOIN person p ON q.person_id=p.person_id "
                "WHERE p.person_source_value IN ({sids}) AND q.code IN (SELECT code FROM valid_dx)",
        "fhir": _FHIR_FE + "SELECT DISTINCT pt.subject_id, upper(replace(x.code,'.','')) FROM Condition c "
                "JOIN Patient pt ON c.subject_ref=pt.patient_ref JOIN fe ON c.subject_ref=fe.subject_ref, "
                "UNNEST(c.code.coding) AS t(x) WHERE pt.subject_id IN ({sids}) AND c.encounter.reference = 'Encounter/' || fe.id",
        "rest": "GET /Encounter?identifier=<first hadm> then GET /Condition?encounter=Encounter/<id>&_elements=code",
    },
    "procedures": {
        "raw": _RAW_FA + "SELECT DISTINCT pr.subject_id, upper(replace(pr.icd_code,'.','')) FROM procedures_icd pr "
               "JOIN fa ON pr.subject_id=fa.subject_id AND pr.hadm_id=fa.hadm_id WHERE pr.subject_id IN ({sids})",
        "omop": _OMOP_FA + "SELECT DISTINCT p.person_source_value, upper(replace(po.procedure_source_value,'.','')) "
                "FROM procedure_occurrence po JOIN vids ON po.visit_occurrence_id=vids.visit_occurrence_id "
                "JOIN person p ON po.person_id=p.person_id WHERE p.person_source_value IN ({sids}) "
                "AND upper(replace(po.procedure_source_value,'.','')) IN (SELECT code FROM valid_proc)",
        "fhir": _FHIR_FE + "SELECT DISTINCT pt.subject_id, upper(replace(x.code,'.','')) FROM Procedure pr "
                "JOIN Patient pt ON pr.subject_ref=pt.patient_ref JOIN fe ON pr.subject_ref=fe.subject_ref, "
                "UNNEST(pr.code.coding) AS t(x) WHERE pt.subject_id IN ({sids}) AND pr.encounter.reference = 'Encounter/' || fe.id",
        "rest": "GET /Procedure?encounter=Encounter/<first-encounter id>&_elements=code",
    },
    "labs": {
        "raw": _RAW_FA + "SELECT DISTINCT le.subject_id, CAST(le.itemid AS VARCHAR) FROM labevents le "
               "JOIN fa ON le.subject_id=fa.subject_id AND le.hadm_id=fa.hadm_id WHERE le.subject_id IN ({sids}) AND le.valuenum IS NOT NULL",
        "omop": _OMOP_FA + "SELECT DISTINCT p.person_source_value, m.measurement_source_value FROM measurement m "
                "JOIN vids ON m.visit_occurrence_id=vids.visit_occurrence_id JOIN person p ON m.person_id=p.person_id "
                "WHERE p.person_source_value IN ({sids}) AND m.value_as_number IS NOT NULL AND m.measurement_source_value IN (SELECT itemid FROM valid_lab)",
        "fhir": _FHIR_FE + "SELECT DISTINCT pt.subject_id, o.code.coding[1].code FROM Observation o "
                "JOIN Patient pt ON o.subject_ref=pt.patient_ref JOIN fe ON o.subject_ref=fe.subject_ref "
                "WHERE pt.subject_id IN ({sids}) AND o.valueQuantity.value IS NOT NULL AND o.encounter.reference = 'Encounter/' || fe.id",
        "rest": "GET /Observation?encounter=Encounter/<first-encounter id>&category=laboratory&_elements=code,value",
    },
}
# window: labs whose timestamp falls within {hours} of the first-admission start, applied per-format timeline.
def _window_sql(hours):
    return {"labs": {
        "raw": _RAW_FA + "SELECT DISTINCT le.subject_id, CAST(le.itemid AS VARCHAR) FROM labevents le "
               "JOIN fa ON le.subject_id=fa.subject_id WHERE le.subject_id IN ({sids}) AND le.valuenum IS NOT NULL "
               f"AND le.charttime >= fa.t0 AND le.charttime < fa.t0 + INTERVAL {hours} HOUR",
        "omop": _OMOP_FA + "SELECT DISTINCT p.person_source_value, m.measurement_source_value FROM measurement m "
                "JOIN (SELECT DISTINCT person_id, t0 FROM vids) f ON m.person_id=f.person_id JOIN person p ON m.person_id=p.person_id "
                "WHERE p.person_source_value IN ({sids}) AND m.value_as_number IS NOT NULL AND m.measurement_source_value IN (SELECT itemid FROM valid_lab) "
                f"AND m.measurement_datetime >= f.t0 AND m.measurement_datetime < f.t0 + INTERVAL {hours} HOUR",
        "fhir": _FHIR_FE + "SELECT DISTINCT pt.subject_id, o.code.coding[1].code FROM Observation o "
                "JOIN Patient pt ON o.subject_ref=pt.patient_ref JOIN fe ON o.subject_ref=fe.subject_ref "
                "WHERE pt.subject_id IN ({sids}) AND o.valueQuantity.value IS NOT NULL "
                f"AND CAST(o.effectiveDateTime AS TIMESTAMP) >= fe.t0 AND CAST(o.effectiveDateTime AS TIMESTAMP) < fe.t0 + INTERVAL {hours} HOUR",
        "rest": f"per-patient: resolve first encounter start t0; GET /Observation?subject=...&date=ge{{t0}}&date=lt{{t0+{hours}h}}&category=laboratory",
    }}


def _to_last(sqlmap):
    """Derive the 'most recent admission' linkage from the first-admission map by reversing the per-patient
    ordering (rn=1 picks the LATEST admission/visit/encounter instead of the earliest)."""
    reps = [("ORDER BY admittime, hadm_id) rn", "ORDER BY admittime DESC, hadm_id DESC) rn"),
            ("ORDER BY visit_start_datetime, visit_occurrence_id) rn", "ORDER BY visit_start_datetime DESC, visit_occurrence_id DESC) rn"),
            ("ORDER BY CAST(period.start AS TIMESTAMP), id) rn", "ORDER BY CAST(period.start AS TIMESTAMP) DESC, id DESC) rn")]
    out = {}
    for dom, d in sqlmap.items():
        nd = {}
        for f, sql in d.items():
            for a, b in reps:
                sql = sql.replace(a, b)
            nd[f] = sql
        out[dom] = nd
    return out


TEMPORAL_LINKAGE_LAST = _to_last(TEMPORAL_LINKAGE)


def build_family_d():
    sids = cohort_sids()
    conns = {f: getattr(db, f"{f}_conn")(sids) for f in FMTS}
    _load_substrate_dicts(conns["omop"])
    OUT.mkdir(parents=True, exist_ok=True)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    # temporal specs: (mode_key, nl_scope, sql_map, domains)
    specs = [("first_admission", "during their first hospital admission", TEMPORAL_LINKAGE, DOMAINS_D_LINK),
             ("last_admission", "during their most recent hospital admission", TEMPORAL_LINKAGE_LAST, DOMAINS_D_LINK)]
    specs += [(f"first_{h}h", f"within the first {h} hours of their first hospital admission", _window_sql(h), ("labs",))
              for h in (24, 48, 168, 720)]

    for ph in load_phenotypes():
        cohort, cdm_prov = phenotype_cohorts(conns, ph)
        if len(cohort["raw"]) < MIN_COHORT:
            continue
        for mode, scope, sqlmap, doms in specs:
            for dom in doms:
                qid = f"cohort_temporal__{ph['key']}__{dom}__{mode}"
                data, refs = {}, {}
                for a in ARMS:
                    sidset = _q(cohort[a])
                    sql = sqlmap[dom][ARM_SQL[a]].format(sids=sidset or "''")
                    refs[a] = sql
                    data[a] = sorted(_pairs(conns[ARM_CONN[a]], sql)) if cohort[a] else []
                jac = {"raw_omop_cdm": _jac(data["raw"], data["omop_cdm"]),
                       "raw_omop_source": _jac(data["raw"], data["omop_source"]),
                       "raw_fhir": _jac(data["raw"], data["fhir"])}
                n = {a: len(data[a]) for a in ARMS}
                big = max(n.values()) > INLINE_MAX
                if big:
                    (EXTRACT_DIR / f"{qid}.json").write_text(json.dumps(data))
                    data_field, data_ptr = None, f"records/{qid}.json"
                else:
                    data_field, data_ptr = data, None
                rows.append({
                    "qid": qid, "family": "cohort_temporal", "qtype": "cohort_extract_temporal",
                    "phenotype": {"key": ph["key"], "name": ph["name"], "source": "Quan-Elixhauser (validated)"},
                    "extract_domain": dom, "temporal_mode": mode, "temporal_fidelity_class": "linkage" if mode == "first_admission" else "window",
                    "cohort_definition": {"index_event": {"domain": "condition_occurrence", "concept_set": ph["key"]},
                                          "omop_cdm_concept_set": cdm_prov["concept_set"], "omop_cdm_used_descendants": cdm_prov["used_descendants"],
                                          "inclusion_rules": ["first_hospital_admission"],
                                          "temporal": {"mode": mode, "anchor": "first hospital admission (OMOP: hadm-type visit)"}},
                    "nl_p3": f"For patients with {ph['name']} (Elixhauser comorbidity), "
                             f"list the distinct {dom} recorded {scope}.",
                    "reference": {"raw": refs["raw"], "omop_cdm": refs["omop_cdm"], "omop_source": refs["omop_source"],
                                  "fhir_rest": sqlmap[dom]["rest"], "fhir_sql": refs["fhir"]},
                    "cohort_n": {a: len(cohort[a]) for a in ARMS}, "n_records": n, "jaccard": jac,
                    "substrate": "comparable (MIMIC ICD/lab dictionaries)",
                    "data": data_field, "data_path": data_ptr,
                    "fhir_source": "sqlonfhir(=REST proven)", "answerable": True})

    (OUT / "_build").mkdir(parents=True, exist_ok=True)
    (OUT / "_build" / "temporal.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    print(f"wrote {len(rows)} family-D questions -> {OUT/'_build'/'temporal.jsonl'}")
    return rows


DOMAINS_D_LINK = ("conditions", "procedures", "labs")


# =====================================================================================
# Family E — PARAMETERS / requirements on top of the phenotype cohort.
#   robust (cross-format-comparable): sex filter, count/aggregate, top-N frequent.
#   divergent (documented as a parameter-reproducibility finding): abnormal-lab flag — defined
#     differently per standard (raw flag='abnormal' / OMOP value vs range_low/high / FHIR has no
#     interpretation field), so cross-format agreement is expected to be low. (age omitted: anchor_age
#     is raw-canonical and not cleanly recoverable cross-format under date-shift.)
# =====================================================================================
SEX_COHORT_SQL = {
    "raw": "SELECT DISTINCT d.subject_id FROM diagnoses_icd d JOIN patients pt ON d.subject_id=pt.subject_id "
           "WHERE regexp_matches(upper(replace(d.icd_code,'.','')), '{rx}') "
           "AND NOT regexp_matches(upper(replace(d.icd_code,'.','')), '{excl}') AND upper(substr(pt.gender,1,1))='{sex}'",
    "omop": "SELECT DISTINCT p.person_source_value FROM person p WHERE upper(substr(p.gender_source_value,1,1))='{sex}' "
            "AND p.person_id IN (SELECT person_id FROM condition_occurrence WHERE regexp_matches(upper(replace(condition_source_value,'.','')), '{rx}') "
            "AND NOT regexp_matches(upper(replace(condition_source_value,'.','')), '{excl}') "
            "UNION SELECT person_id FROM observation WHERE regexp_matches(upper(replace(observation_source_value,'.','')), '{rx}') "
            "AND NOT regexp_matches(upper(replace(observation_source_value,'.','')), '{excl}') "
            "AND regexp_matches(upper(replace(observation_source_value,'.','')), '^[EVWXYZ][0-9]'))",
    "fhir": "SELECT DISTINCT pt.subject_id FROM Condition c JOIN Patient pt ON c.subject_ref=pt.patient_ref, "
            "UNNEST(c.code.coding) AS t(x) WHERE regexp_matches(upper(replace(x.code,'.','')), '{rx}') "
            "AND NOT regexp_matches(upper(replace(x.code,'.','')), '{excl}') AND upper(substr(pt.gender,1,1))='{sex}'",
}
ABNORMAL_SQL = {  # patients in the cohort with >=1 ABNORMAL lab result.
    # Definition is single-sourced as "numeric lab value outside its reference range". raw keeps its native
    # `flag` checkbox (empirically == out-of-range at 99.8%, 0 in-range false positives); omop and fhir compute
    # value-vs-range directly. MIMIC-FHIR omits Observation.interpretation but DOES carry referenceRange, so the
    # fhir arm is fully retrievable the same way omop is (mirrors the omop predicate). The ~3% categorical-only
    # abnormal flags (non-numeric labs, no range) are out of scope for the portable definition (see memory).
    "raw": "SELECT DISTINCT subject_id FROM labevents WHERE subject_id IN ({sids}) AND flag='abnormal'",
    "omop": "SELECT DISTINCT p.person_source_value FROM measurement m JOIN person p ON m.person_id=p.person_id "
            "WHERE p.person_source_value IN ({sids}) AND m.value_as_number IS NOT NULL AND m.range_low IS NOT NULL "
            "AND (m.value_as_number < m.range_low OR m.value_as_number > m.range_high)",
    "fhir": "SELECT DISTINCT pt.subject_id FROM Observation o JOIN Patient pt ON o.subject_ref=pt.patient_ref "
            "WHERE pt.subject_id IN ({sids}) AND o.valueQuantity.value IS NOT NULL "
            "AND len(o.referenceRange) >= 1 AND o.referenceRange[1].low.value IS NOT NULL "
            "AND (o.valueQuantity.value < o.referenceRange[1].low.value "
            "OR o.valueQuantity.value > o.referenceRange[1].high.value)",
}


def _scalar(con, sql):
    try:
        v = con.execute(sql).fetchone()
        return v[0] if v else None
    except Exception:
        return None


def build_family_e():
    sids = cohort_sids()
    conns = {f: getattr(db, f"{f}_conn")(sids) for f in FMTS}
    _load_substrate_dicts(conns["omop"])
    OUT.mkdir(parents=True, exist_ok=True); EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    def _ref(refs):
        """Map a {arm: sql} dict (+ a fhir_rest hint) into the stored 5-key reference."""
        return {"raw": refs["raw"], "omop_cdm": refs["omop_cdm"], "omop_source": refs["omop_source"],
                "fhir_sql": refs["fhir"], "fhir_rest": refs["fhir_rest"]}

    def _fid(data):
        return {"raw_omop_cdm": _jac(data["raw"], data["omop_cdm"]),
                "raw_omop_source": _jac(data["raw"], data["omop_source"]), "raw_fhir": _jac(data["raw"], data["fhir"])}

    def emit(qid, ptype, nl, refs, data, answer_type, fidelity, extra=None):
        n = {a: (len(data[a]) if isinstance(data[a], list) else data[a]) for a in ARMS}
        big = answer_type == "set" and max(len(data[a]) for a in ARMS) > INLINE_MAX
        if big:
            (EXTRACT_DIR / f"{qid}.json").write_text(json.dumps(data)); df, dp = None, f"records/{qid}.json"
        else:
            df, dp = data, None
        r = {"qid": qid, "family": "cohort_param", "qtype": "cohort_param", "param_type": ptype,
             "nl_p3": nl, "answer_type": answer_type, "reference": refs,
             "n_records": n, "fidelity": fidelity, "substrate": "comparable (MIMIC ICD/lab dictionaries)",
             "data": df, "data_path": dp, "fhir_source": "sqlonfhir(=REST proven)", "answerable": True}
        if extra:
            r.update(extra)
        rows.append(r)

    for ph in load_phenotypes():
        rx = pheno_regex(ph)
        excl = pheno_exclude(ph, conns["raw"])
        cohort, cdm_prov = phenotype_cohorts(conns, ph)
        if len(cohort["raw"]) < MIN_COHORT:
            continue
        cset = cdm_prov["concept_set"]

        # --- E-sex: female / male restricted cohort -> distinct conditions ---
        for sex, label in (("F", "female"), ("M", "male")):
            scoh = {a: None for a in ARMS}
            scoh["raw"] = sorted(_ids(conns["raw"], SEX_COHORT_SQL["raw"].format(rx=rx, excl=excl, sex=sex)), key=int)
            scoh["omop_source"] = sorted(_ids(conns["omop"], SEX_COHORT_SQL["omop"].format(rx=rx, excl=excl, sex=sex)), key=int)
            scoh["omop_cdm"] = sorted(_ids(conns["omop"], omop_cdm.dx_cdm_sql(cset, sex=sex)), key=int)
            scoh["fhir"] = sorted(_ids(conns["fhir"], SEX_COHORT_SQL["fhir"].format(rx=rx, excl=excl, sex=sex)), key=int)
            refs, data = {}, {}
            for a in ARMS:
                sql = EXTRACT_SQL["conditions"][ARM_SQL[a]].format(sids=_q(scoh[a]) or "''")
                refs[a] = sql
                data[a] = sorted(_pairs(conns[ARM_CONN[a]], sql)) if scoh[a] else []
            refs["fhir_rest"] = (f"GET /Patient?gender={label} (intersect cohort) -> per-patient "
                                 "GET /Condition?subject=...&_elements=code")
            emit(f"cohort_param__{ph['key']}__sex_{label}__conditions", "sex_filter",
                 f"For {label} patients with any diagnosis in the {ph['name']} code set, "
                 f"list the distinct conditions recorded for each patient.",
                 _ref(refs), data, "set", _fid(data), extra={"cohort_n": {a: len(scoh[a]) for a in ARMS}})

        # --- E-count: scalar aggregates over the cohort ---
        # n_patients_in_cohort: count(*) over each arm's cohort-selection query
        npat = {"raw": f"SELECT count(*) FROM ({COHORT_SQL['raw'].format(rx=rx, excl=excl)})",
                "omop_source": f"SELECT count(*) FROM ({COHORT_SQL['omop'].format(rx=rx, excl=excl)})",
                "omop_cdm": f"SELECT count(*) FROM ({omop_cdm.dx_cdm_sql(cset)})",
                "fhir": f"SELECT count(*) FROM ({COHORT_SQL['fhir'].format(rx=rx, excl=excl)})",
                "fhir_rest": "count distinct subjects of GET /Condition?code=<prefixes> (client dedup)"}
        data = {a: _scalar(conns[ARM_CONN[a]], npat[a]) for a in ARMS}
        vals = [data[a] for a in ARMS if data[a] is not None]
        emit(f"cohort_param__{ph['key']}__count__n_patients_in_cohort", "count",
             f"How many patients are in the {ph['name']} cohort (any diagnosis in its code set)?",
             _ref(npat), data, "scalar", {"agree": len(set(vals)) == 1, "spread": (max(vals) - min(vals)) if vals else None})

        # n_distinct_conditions / n_distinct_labs over the cohort (count(DISTINCT value) of the extraction)
        for dom in ("conditions", "procedures", "labs"):
            refs = {a: f"SELECT count(DISTINCT value) FROM "
                       f"({EXTRACT_SQL[dom][ARM_SQL[a]].format(sids=_q(cohort[a]) or chr(39)*2)}) t(subject, value)"
                    for a in ARMS}
            refs["fhir_rest"] = f"client-side: count distinct {dom} codes over the cohort's FHIR resources"
            data = {a: (_scalar(conns[ARM_CONN[a]], refs[a]) or 0) for a in ARMS}
            vals = [data[a] for a in ARMS]
            emit(f"cohort_param__{ph['key']}__count__n_distinct_{dom}", "count",
                 f"How many distinct {dom} (codes) are recorded across the {ph['name']} cohort?",
                 _ref(refs), data, "scalar", {"agree": len(set(vals)) == 1, "spread": max(vals) - min(vals)})

        # --- E-topN: 10 most frequent conditions / procedures / labs in the cohort (by patient count) ---
        for tdom in ("conditions", "procedures", "labs"):
            topn, refs = {}, {}
            for a in ARMS:
                base = EXTRACT_SQL[tdom][ARM_SQL[a]].format(sids=_q(cohort[a]) or "''")
                sql = (f"SELECT value, count(DISTINCT subject) c FROM "
                       f"({base.replace('SELECT DISTINCT', 'SELECT', 1)}) t(subject,value) "
                       f"GROUP BY value ORDER BY c DESC, value LIMIT 10")
                refs[a] = sql
                try:
                    topn[a] = [r[0] for r in conns[ARM_CONN[a]].execute(sql).fetchall()]
                except Exception:
                    topn[a] = []
            refs["fhir_rest"] = f"client-side: tally {tdom} codes across the cohort, take top 10"
            emit(f"cohort_param__{ph['key']}__topN__{tdom}", "top_n",
                 f"What are the 10 most frequent {tdom} codes in the {ph['name']} cohort (by number of patients)?",
                 _ref(refs), {a: topn[a] for a in ARMS}, "ranked_set", _fid(topn))

        # --- E-abnormal: patients with >=1 abnormal lab. Single definition (numeric value outside reference
        # range); raw uses its native flag (==out-of-range 99.8%), omop/fhir compute value-vs-range. FHIR is
        # retrievable via referenceRange (interpretation is absent but the range is present). ---
        data, refs = {}, {}
        for a in ARMS:
            sqlkey = ARM_SQL[a]
            refs[a] = ABNORMAL_SQL[sqlkey].format(sids=_q(cohort[a]) or "''")
            data[a] = sorted(_ids(conns[ARM_CONN[a]], refs[a])) if cohort[a] else []
        refs["fhir_rest"] = ("GET /Observation?category=laboratory&subject=<cohort> with _elements="
                             "subject,valueQuantity,referenceRange; client-side: flag value outside "
                             "referenceRange.low/high, take distinct subjects")
        emit(f"cohort_param__{ph['key']}__abnormal_labs__patients", "abnormal_flag",
             f"Which patients in the {ph['name']} cohort have at least one ABNORMAL lab result?",
             _ref(refs), data, "set", _fid(data),
             extra={"param_fidelity_class": "out-of-reference-range (raw native flag; omop/fhir value-vs-range)"})

    (OUT / "_build").mkdir(parents=True, exist_ok=True)
    (OUT / "_build" / "param.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    print(f"wrote {len(rows)} family-E questions -> {OUT/'_build'/'param.jsonl'}")
    return rows


if __name__ == "__main__":
    import sys
    if "--e" in sys.argv:
        rs = build_family_e()
        print("\n=== Family E fidelity (J vs raw: cdm / src) ===")
        for r in rs:
            fid = r["fidelity"]; n = r["n_records"]
            if r["answer_type"] == "scalar":
                print(f"  {r['qid']:46s} [{r['param_type']:12s}] r/cdm/src/f="
                      f"{n['raw']}/{n['omop_cdm']}/{n['omop_source']}/{n['fhir']} agree={fid.get('agree')}")
            else:
                print(f"  {r['qid']:46s} [{r['param_type']:12s}] J r-cdm={fid.get('raw_omop_cdm')} "
                      f"r-src={fid.get('raw_omop_source')} r-f={fid.get('raw_fhir')}")
        sys.exit(0)
    if "--d" in sys.argv:
        rs = build_family_d()
        print("\n=== Family D fidelity (temporal tax; rec raw/cdm/src/f) ===")
        print(f"{'phenotype':10s} {'domain':11s} {'mode':16s} {'rec r/cdm/src/f':22s} {'J r-cdm':8s} {'J r-src':8s} {'J r-f':6s}")
        for r in rs:
            n = r["n_records"]; j = r["jaccard"]
            print(f"{r['phenotype']['key']:10s} {r['extract_domain']:11s} {r['temporal_mode']:16s} "
                  f"{n['raw']:>4}/{n['omop_cdm']:<4}/{n['omop_source']:<4}/{n['fhir']:<4}  "
                  f"{j['raw_omop_cdm']:<8} {j['raw_omop_source']:<8} {j['raw_fhir']:<6}")
        sys.exit(0)
    rs = build_family_c()
    # fidelity summary
    print("\n=== Family C fidelity (cross-arm Jaccard; cohort raw/cdm/src/fhir) ===")
    print(f"{'phenotype':10s} {'domain':12s} {'cohort r/cdm/src/f':20s} {'J r-cdm':8s} {'J r-src':8s} {'J r-f':6s}")
    for r in rs:
        c = r["cohort_n"]; j = r["jaccard"]
        print(f"{r['phenotype']['key']:10s} {r['extract_domain']:12s} "
              f"{c['raw']:>4}/{c['omop_cdm']:<4}/{c['omop_source']:<4}/{c['fhir']:<4}  "
              f"{j['raw_omop_cdm']:<8} {j['raw_omop_source']:<8} {j['raw_fhir']:<6}")
