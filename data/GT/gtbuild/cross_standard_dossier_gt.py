"""Compound 'patient dossier' GT family (cohort_dossier) — the richest, most realistic research query.

A dossier = a phenotype cohort refined by INCLUSION / EXCLUSION procedures (had / did-NOT-have), optionally
restricted to the first hospital admission, with a MULTI-DOMAIN extract (demographics + conditions +
procedures + labs). The answer is a tagged record set: 'cond|sid|code', 'proc|sid|code', 'lab|sid|itemid',
'demo|sid|gender'. Graded difficulty:
  L1 — phenotype + 1 inclusion procedure -> 2 domains (conditions + procedures)
  L2 — phenotype + 1 inclusion procedure -> full dossier (4 domains)
  L3 — phenotype + inclusion AND exclusion procedure -> full dossier, during the first admission (temporal)

This contrasts the standards sharply: raw/OMOP are one cohort-CTE + UNION; FHIR REST is several searches +
client-side set algebra + per-patient multi-domain fetches (sourced by gtbuild.cross_standard_fhir_source in the REST regen).
Expert-grounded cohorts (Quan phenotypes + standard procedure code groups). raw/OMOP built here; FHIR filled by
scripts/cross_standard_fhir_rest_regen.py. Output: _build/dossier.jsonl.
"""
from __future__ import annotations

import json
from pathlib import Path

import core.db as db
import gtbuild.cross_standard_omop_cdm as ocdm
from gtbuild.cross_standard_cohort_gt import (cohort_sids, _load_substrate_dicts, FMTS, EXTRACT_SQL, TEMPORAL_LINKAGE)
from configs.paths import CROSS_STANDARD_GT_DIR

OUT = CROSS_STANDARD_GT_DIR
REC = OUT / "records"
INLINE_MAX = 200
MIN = 12


def _rx(prefixes):
    return "^(" + "|".join(prefixes) + ")"


PHENO = {k: v["prefixes"] for k, v in json.loads((OUT / "phenotypes_quan.json").read_text())["elixhauser"].items()}
PHENO_NAME = {k: v["label"] for k, v in json.loads((OUT / "phenotypes_quan.json").read_text())["elixhauser"].items()}
PROCS = {
    "mechanical ventilation": ["9670", "9671", "9672", "5A19"],
    "coronary angiography": ["8855", "8856", "8857"],
    "hemodialysis": ["3995", "5A1D"],
}

# (pheno_key, inclusion_proc, exclusion_proc|None, level, domains, temporal)
SPECS = [
    ("chf", "coronary angiography", None, 1, ["conditions", "procedures"], False),
    ("cpd", "mechanical ventilation", None, 1, ["conditions", "procedures"], False),
    ("chf", "coronary angiography", None, 2, ["demographics", "conditions", "procedures", "labs"], False),
    ("rf", "hemodialysis", None, 2, ["demographics", "conditions", "procedures", "labs"], False),
    ("chf", "coronary angiography", "mechanical ventilation", 3,
     ["demographics", "conditions", "procedures", "labs"], True),
    ("rf", "hemodialysis", "mechanical ventilation", 3,
     ["demographics", "conditions", "procedures", "labs"], True),
]


# ---- per-format cohort CTE (phenotype dx ∩ inclusion proc [− exclusion proc]) ----
def _coh_cte(fmt, prx, irx, erx):
    if fmt == "raw":
        s = (f"SELECT subject_id FROM diagnoses_icd WHERE regexp_matches(upper(replace(icd_code,'.','')),'{prx}') "
             f"INTERSECT SELECT subject_id FROM procedures_icd WHERE regexp_matches(upper(replace(icd_code,'.','')),'{irx}')")
        if erx:
            s += f" EXCEPT SELECT subject_id FROM procedures_icd WHERE regexp_matches(upper(replace(icd_code,'.','')),'{erx}')"
        return s
    # omop
    s = (f"SELECT p.person_source_value FROM person p JOIN condition_occurrence co ON p.person_id=co.person_id "
         f"WHERE regexp_matches(upper(replace(co.condition_source_value,'.','')),'{prx}') "
         f"INTERSECT SELECT p.person_source_value FROM person p JOIN procedure_occurrence po ON p.person_id=po.person_id "
         f"WHERE regexp_matches(upper(replace(po.procedure_source_value,'.','')),'{irx}')")
    if erx:
        s += (f" EXCEPT SELECT p.person_source_value FROM person p JOIN procedure_occurrence po ON p.person_id=po.person_id "
              f"WHERE regexp_matches(upper(replace(po.procedure_source_value,'.','')),'{erx}')")
    return s


# ---- omop_cdm cohort CTE: the ATLAS-style concept arm (dx via STANDARD condition_concept_id, proc via
# procedure_concept_id; gated concept sets resolved by cross_standard_omop_cdm; ICD-source domain filter). ----
def _coh_cte_cdm(con, pheno_pref, incl_pref, excl_pref):
    dx_cids, _ = ocdm.dx_concept_set(con, _rx(pheno_pref), "^$")
    incl_cids, _ = ocdm.proc_concept_set(con, _rx(incl_pref))
    dxin = ", ".join(map(str, dx_cids)) or "NULL"
    iin = ", ".join(map(str, incl_cids)) or "NULL"
    s = (f"SELECT p.person_source_value FROM person p JOIN condition_occurrence co ON p.person_id=co.person_id "
         f"JOIN concept sv ON co.condition_source_concept_id=sv.concept_id AND sv.vocabulary_id IN {ocdm.ICD_DX} "
         f"WHERE co.condition_concept_id IN ({dxin}) "
         f"INTERSECT SELECT p.person_source_value FROM person p JOIN procedure_occurrence po ON p.person_id=po.person_id "
         f"JOIN concept pv ON po.procedure_source_concept_id=pv.concept_id AND pv.vocabulary_id IN {ocdm.ICD_PROC} "
         f"WHERE po.procedure_concept_id IN ({iin})")
    if excl_pref:
        excl_cids, _ = ocdm.proc_concept_set(con, _rx(excl_pref))
        ein = ", ".join(map(str, excl_cids)) or "NULL"
        s += (f" EXCEPT SELECT p.person_source_value FROM person p JOIN procedure_occurrence po ON p.person_id=po.person_id "
              f"JOIN concept pv ON po.procedure_source_concept_id=pv.concept_id AND pv.vocabulary_id IN {ocdm.ICD_PROC} "
              f"WHERE po.procedure_concept_id IN ({ein})")
    return s


def _union(fmt, domains, temporal):
    """Tagged multi-domain extract over the `coh` CTE — REUSES the validated, substrate-scoped EXTRACT_SQL /
    TEMPORAL_LINKAGE templates. `fmt` selects the extraction templates + id column; both OMOP arms extract with
    the 'omop' templates (only the cohort CTE differs between omop_cdm and omop_source)."""
    extract_fmt = "omop" if fmt in ("omop", "omop_cdm", "omop_source") else fmt
    idcol = "subject_id" if fmt == "raw" else "person_source_value"
    coh_sub = f"SELECT {idcol} FROM coh"
    tag = {"conditions": "cond", "procedures": "proc", "labs": "lab", "demographics": "demo"}
    parts = []
    for dom in domains:
        tmpl = EXTRACT_SQL[dom][extract_fmt] if (dom == "demographics" or not temporal) else TEMPORAL_LINKAGE[dom][extract_fmt]
        parts.append(f"SELECT '{tag[dom]}' d, t.s, t.v FROM ({tmpl.format(sids=coh_sub)}) t(s,v)")
    return "\nUNION ALL ".join(parts)


def _ref(fmt, coh_cte, domains, temporal):
    return "WITH coh AS (" + coh_cte + ")\n" + _union(fmt, domains, temporal)


def _triples(con, sql):
    out = set()
    for r in con.execute(sql).fetchall():
        if all(x is not None for x in r):
            out.add(f"{r[0]}|{r[1]}|{r[2]}")
    return out


def _jac(a, b):
    a, b = set(a), set(b)
    return round(len(a & b) / len(a | b), 3) if (a | b) else 1.0


def build():
    sids = cohort_sids()
    conns = {f: getattr(db, f"{f}_conn")(sids) for f in FMTS}
    _load_substrate_dicts(conns["omop"])
    rows = []
    for pheno, incl, excl, level, domains, temporal in SPECS:
        prx, irx = _rx(PHENO[pheno]), _rx(PROCS[incl])
        erx = _rx(PROCS[excl]) if excl else None
        # per-arm cohort CTE: raw (ICD string), omop_source (source_value string), omop_cdm (concept sets)
        cte = {"raw": _coh_cte("raw", prx, irx, erx),
               "omop_source": _coh_cte("omop", prx, irx, erx),
               "omop_cdm": _coh_cte_cdm(conns["omop"], PHENO[pheno], PROCS[incl], PROCS[excl] if excl else None)}
        refs, data = {}, {}
        for f in ("raw", "omop_source", "omop_cdm"):
            refs[f] = _ref(f, cte[f], domains, temporal)
            data[f] = sorted(_triples(conns["omop" if f.startswith("omop") else "raw"], refs[f]))
        n_pat = len({x.split("|")[1] for x in data["raw"]})
        if n_pat < MIN:
            print(f"  skip dossier L{level} {pheno}+{incl}: only {n_pat} patients"); continue
        # FHIR reference = realistic REST procedure (data filled by the REST regen via FhirSource.dossier)
        excl_txt = f" but did NOT undergo {excl}" if excl else ""
        temp_txt = " recorded during their first hospital admission" if temporal else ""
        domlist = ", ".join(d if d != "demographics" else "demographics" for d in domains)
        nl = (f"For patients with {PHENO_NAME[pheno]} who underwent {incl}{excl_txt}, provide their "
              f"{domlist}{temp_txt}.")
        rest = (f"Condition?code=<{pheno} dx> → subjects; Procedure?code=<{incl}> → subjects"
                + (f"; Procedure?code=<{excl}> → subjects" if excl else "")
                + f"; client-side cohort = dx ∩ incl{' − excl' if excl else ''}; then per cohort patient "
                + ("(first Encounter) " if temporal else "")
                + f"GET {{Patient, Condition, Procedure, Observation}} for: {domlist}")
        qid = f"cohort_dossier__L{level}__{pheno}__{incl.replace(' ','_')}" + (f"__not_{excl.replace(' ','_')}" if excl else "")
        n = {f: len(data[f]) for f in ("raw", "omop_cdm", "omop_source")}
        n["fhir"] = 0
        fid = {"raw_omop_cdm": _jac(data["raw"], data["omop_cdm"]),
               "raw_omop_source": _jac(data["raw"], data["omop_source"]), "raw_fhir": 0.0}
        big = max(n["raw"], n["omop_cdm"], n["omop_source"]) > INLINE_MAX
        full = {"raw": data["raw"], "omop_cdm": data["omop_cdm"], "omop_source": data["omop_source"], "fhir": []}
        if big:
            REC.mkdir(parents=True, exist_ok=True)
            (REC / f"{qid}.json").write_text(json.dumps(full)); df, dp = None, f"records/{qid}.json"
        else:
            df, dp = full, None
        rows.append({
            "qid": qid, "family": "cohort_dossier", "qtype": "cohort_dossier", "answer_type": "dossier",
            "nl_p3": nl, "reference": {"raw": refs["raw"], "omop_cdm": refs["omop_cdm"],
                                       "omop_source": refs["omop_source"], "fhir_rest": rest},
            "n_records": n, "jaccard": fid, "substrate": "comparable (MIMIC dx/proc/lab/admissions)",
            "data": df, "data_path": dp, "fhir_source": "pending_rest", "answerable": True,
            "cohort_n": {"raw": n_pat},
            "dossier": {"level": level, "pheno": pheno, "pheno_pref": PHENO[pheno],
                        "incl": incl, "incl_pref": PROCS[incl],
                        "excl": excl, "excl_pref": PROCS[excl] if excl else None,
                        "domains": domains, "temporal": temporal}})
        print(f"  L{level} {qid:54s} patients={n_pat:3d}  records r/cdm/src={n['raw']}/{n['omop_cdm']}/{n['omop_source']}  "
              f"J(r-cdm)={fid['raw_omop_cdm']} J(r-src)={fid['raw_omop_source']}")
    (OUT / "_build").mkdir(parents=True, exist_ok=True)
    (OUT / "_build" / "dossier.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    print(f"\nwrote {len(rows)} dossier questions -> _build/dossier.jsonl")
    return rows


if __name__ == "__main__":
    build()
