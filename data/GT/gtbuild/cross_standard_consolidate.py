"""Consolidate the per-family GT builds into ONE canonical, uniformly-schema'd file.

Inputs  (build intermediates in data/GT/cross_standard/_build/, produced by the family builders):
    _build/atomic.jsonl     (gtbuild.cross_standard_gt           -> families A,B)
    _build/extract.jsonl    (gtbuild.cross_standard_cohort_gt    -> family C)
    _build/temporal.jsonl   (gtbuild.cross_standard_cohort_gt --d -> family D)
    _build/param.jsonl      (gtbuild.cross_standard_cohort_gt --e -> family E)
Output (THE ground truth — one row per question, one schema):
    data/GT/cross_standard/gt.jsonl        (the GT; large record sets pointer to records/<qid>.json)
    data/GT/cross_standard/gt_index.csv    (human-readable: one line per question, no big data -> browse all)
    data/GT/cross_standard/manifest.json   (family counts + fidelity summary + provenance)

Unified row schema (see data/GT/cross_standard/README.md):
    qid, family (A..E), family_name, qtype, nl, answer_type,
    spec (what it's about), cohort_definition (ATLAS-style | null),
    reference {raw, omop, fhir_rest, fhir_sql},
    data {raw, omop, fhir} | null,  data_path (sidecar when large),
    n {raw, omop, fhir},  fidelity {raw_omop, raw_fhir, ...},
    answerable, substrate, fhir_source, notes {family-specific extras}
"""
from __future__ import annotations

import json
import re
import statistics as st

from configs.paths import CROSS_STANDARD_GT_DIR

OUT = CROSS_STANDARD_GT_DIR
FAM = OUT / "_build"
# Four scored GT arms (the two OMOP arms are the standard-specificity split): raw, omop_cdm (idiomatic
# OHDSI/ATLAS query by STANDARD concept_id), omop_source (query by ICD source_value string), fhir. The
# stored reference also carries the FHIR REST procedure + the SQL-on-FHIR cross-check.
REF_KEYS = ("raw", "omop_cdm", "omop_source", "fhir_rest", "fhir_sql")
# family code (used as the qid prefix) -> one-line description. Logical order, not alphabetical.
FAMILY_ORDER = ["patient_lookup", "cohort_select", "cohort_extract", "cohort_temporal", "cohort_param",
                "cohort_threshold", "cohort_multi", "cohort_sequence", "cohort_aggregate", "cohort_dossier"]
FAMILY_NAME = {
    "patient_lookup":  "single-fact lookup about one named patient (+ unanswerable)",
    "cohort_select":   "find the patients meeting one clinical criterion",
    "cohort_extract":  "extract multi-domain data for a phenotype cohort",
    "cohort_temporal": "cohort extraction within an event-anchored time window",
    "cohort_param":    "cohort extraction with a parameter / requirement filter",
    "cohort_threshold": "find patients meeting a numeric lab-value criterion",
    "cohort_multi":    "find patients meeting a multi-criterion (AND/OR/NOT) phenotype",
    "cohort_sequence": "find patients meeting a temporal-sequence criterion (KDIGO AKI, 30-day readmission)",
    "cohort_aggregate": "find patients meeting an aggregation/count criterion",
    "cohort_dossier":  "compound multi-domain dossier for a cohort + inclusion/exclusion procedures (+temporal)",
}


# --------------------------------------------------------------------------------------------------
# QUERYABLE METADATA TAXONOMY  (attached to every row as row["meta"]; see README "Row metadata" section)
# Three orthogonal axes + capability flags so any future analysis can group/compare without re-parsing qids:
#   difficulty       1..4 ordinal cognitive/query complexity (assigned by family; see rubric below)
#   query_class      WHAT kind of task: lookup | cohort_selection | cohort_extraction | compound
#   domains          which clinical data domains the question touches: demographic/condition/procedure/lab/admission
#   answer_cardinality  scalar | set | ranked_set | dossier | abstain  (coarse grouping of answer_type)
#   operations       boolean capability tags (temporal_window, value_threshold, ...) for fine re-binning
#   cohort_size_raw  size of the patient cohort the question concerns (raw standard); null for single-patient
#   dossier_level    1/2/3 sub-level for compound dossiers, else null
#   clinical_source  provenance of the clinical criterion (Quan-Elixhauser / KDIGO / Sepsis-3 / ...)
# DIFFICULTY RUBRIC (by family): L1 = single fact or single-criterion cohort; L2 = multi-domain or
# parameterized extraction over a cohort; L3 = event-anchored temporal window / lab-value threshold /
# multi-criterion AND-OR-NOT; L4 = temporal sequencing / aggregation-with-condition / compound dossier.
DIFFICULTY = {"patient_lookup": 1, "cohort_select": 1, "cohort_extract": 2, "cohort_param": 2,
              "cohort_temporal": 3, "cohort_threshold": 3, "cohort_multi": 3,
              "cohort_sequence": 4, "cohort_aggregate": 4, "cohort_dossier": 4}
DIFFICULTY_LABEL = {1: "L1_basic", 2: "L2_intermediate", 3: "L3_advanced", 4: "L4_expert"}
QUERY_CLASS = {"patient_lookup": "lookup",
               "cohort_select": "cohort_selection", "cohort_threshold": "cohort_selection",
               "cohort_multi": "cohort_selection", "cohort_sequence": "cohort_selection",
               "cohort_aggregate": "cohort_selection",
               "cohort_extract": "cohort_extraction", "cohort_temporal": "cohort_extraction",
               "cohort_param": "cohort_extraction", "cohort_dossier": "compound"}
_CARD = {"scalar": "scalar", "abstain": "abstain", "ranked_set": "ranked_set", "dossier": "dossier",
         "set": "set", "set_subjects": "set", "set_codes": "set", "set_pairs": "set"}
_DOMAIN_WORD = {"conditions": "condition", "condition": "condition", "procedures": "procedure",
                "procedure": "procedure", "labs": "lab", "lab": "lab",
                "demographics": "demographic", "demographic": "demographic"}


def derive_meta(r):
    """Compute the queryable metadata block from a consolidated row (deterministic, additive)."""
    fam, qid, at = r["family"], r["qid"], r["answer_type"]
    tok = qid.split("__")
    notes = r.get("notes") or {}
    ref_raw = (r.get("reference") or {}).get("raw") or ""
    doss = notes.get("dossier") or {}

    # --- domains the question touches ---
    domains = []
    if fam == "patient_lookup":
        d = notes.get("domain")
        domains = [d] if d in ("demographic", "condition", "procedure", "lab") else []
        if r.get("qtype") == "unanswerable" or at == "abstain":
            domains = []
    elif fam == "cohort_select":
        domains = ["procedure"] if ("procedures_icd" in ref_raw or "procedure_occurrence" in ref_raw) else ["condition"]
    elif fam in ("cohort_extract", "cohort_temporal"):
        domains = [_DOMAIN_WORD.get(tok[2], tok[2])]
    elif fam == "cohort_param":
        pt = tok[2]
        if pt.startswith("sex"):
            domains = ["condition", "demographic"]
        elif pt == "abnormal_labs":
            domains = ["lab"]
        elif pt == "topN":
            domains = [_DOMAIN_WORD.get(tok[3], tok[3])] if len(tok) > 3 else []
        elif pt == "count":
            sub = tok[3] if len(tok) > 3 else ""
            domains = [_DOMAIN_WORD[sub.replace("n_distinct_", "")]] if "n_distinct" in sub else []
    elif fam == "cohort_threshold":
        domains = ["lab"]
    elif fam == "cohort_multi":
        domains = ["condition", "lab"]
    elif fam == "cohort_sequence":
        domains = ["lab"] if "kdigo" in qid else ["admission"]
    elif fam == "cohort_aggregate":
        domains = ["admission"] if "admissions" in qid else ["lab"]
    elif fam == "cohort_dossier":
        dd = doss.get("domains") or []
        domains = [_DOMAIN_WORD.get(x, x) for x in dd] or ["condition", "procedure", "lab", "demographic"]

    ops = {
        "temporal_window":   fam == "cohort_temporal" or (fam == "cohort_dossier" and bool(doss.get("temporal"))),
        "temporal_sequence": fam == "cohort_sequence",
        "value_threshold":   fam in ("cohort_threshold", "cohort_multi")
                             or (fam == "cohort_param" and tok[2] == "abnormal_labs")
                             or (fam == "cohort_aggregate" and "creat" in qid),
        "multi_criterion":   fam in ("cohort_multi", "cohort_dossier"),
        "negation":          fam == "cohort_dossier" and "not_" in qid,
        "aggregation":       fam == "cohort_aggregate" or (fam == "cohort_param" and tok[2] in ("count", "topN")),
        "ranking":           at == "ranked_set",
        "sex_stratified":    fam == "cohort_param" and tok[2].startswith("sex"),
        "multi_domain":      fam == "cohort_dossier",
    }

    # --- cohort size (the patient set the question concerns) ---
    cn = notes.get("cohort_n")
    cohort_size = cn.get("raw") if isinstance(cn, dict) else None
    if cohort_size is None and QUERY_CLASS[fam] == "cohort_selection":
        cohort_size = (r.get("n") or {}).get("raw")          # answer set IS the cohort

    src = ((notes.get("concept") or {}).get("source") or (notes.get("criterion") or {}).get("source")
           or notes.get("criteria_source") or notes.get("source")
           or ((r.get("spec") or {}).get("phenotype") or {}).get("source"))

    return {
        "difficulty": DIFFICULTY[fam],
        "difficulty_label": DIFFICULTY_LABEL[DIFFICULTY[fam]],
        "query_class": QUERY_CLASS[fam],
        "domains": domains,
        "answer_cardinality": _CARD.get(at, at),
        "cohort_size_raw": cohort_size,
        "operations": ops,
        "dossier_level": doss.get("level"),
        "clinical_source": src,
    }


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")[:40]


def _norm_ref(ref):
    return {k: ref.get(k) for k in REF_KEYS}


def _split_omop(d, omop_keys=("omop",), out=("omop_cdm", "omop_source")):
    """Backfill a dict that still carries a single 'omop' value into the two-arm schema by duplicating it.
    Used for families with NO cohort concept-selection step (patient_lookup is a per-patient retrieval, so
    the OMOP-CDM-concept and OMOP-source queries return the same records -> omop_cdm == omop_source)."""
    if not isinstance(d, dict):
        return d
    out_d = dict(d)
    for k in omop_keys:
        if k in d and d[k] is not None:
            for o in out:
                out_d.setdefault(o, d[k])
    return out_d


def _from_atomic(r):
    fam = "patient_lookup" if r["qtype"] in ("patient", "unanswerable") else "cohort_select"
    key = r["slots"].get("subject_id") if fam == "patient_lookup" else _slug(r["slots"].get("name", ""))
    # patient_lookup has no cohort concept step -> omop_cdm == omop_source (duplicate the single 'omop' arm).
    ref = _split_omop(r["reference"])
    data = _split_omop(r.get("data"))
    n = _split_omop(r["n"])
    fid = _split_omop(r["jaccard"], omop_keys=("raw_omop",), out=("raw_omop_cdm", "raw_omop_source"))
    return {
        "qid": f"{fam}__{r['tid']}__{key}", "family": fam, "family_name": FAMILY_NAME[fam],
        "qtype": r["qtype"], "nl": r["nl"], "answer_type": r["answer_type"],
        "spec": r["slots"], "cohort_definition": None,
        "reference": _norm_ref(ref),
        "data": data, "data_path": None,
        "n": n, "fidelity": fid, "answerable": r["answerable"],
        "substrate": "exact-code (EHRSQL-anchored)", "fhir_source": r.get("fhir_source", "rest"),
        "notes": {"domain": r.get("domain"), "fhir_rest_vs_sql": r.get("fhir_rest_vs_sql")},
    }


def _from_cohort(r):
    """Family C/D/E rows already carry qid/family; normalize field names to the unified schema."""
    fam = r["family"]
    answer_type = r.get("answer_type") or "set_pairs"   # C/D extraction = (subject,value) pairs
    notes = {k: r[k] for k in ("omop_domain_only", "temporal_mode", "temporal_fidelity_class",
                               "param_type", "param_fidelity_class", "cohort_n",
                               "concept", "criterion", "criteria_source", "temporal", "aggregation",
                               "source", "dossier") if k in r}
    return {
        "qid": r["qid"], "family": fam, "family_name": FAMILY_NAME[fam],
        "qtype": r["qtype"], "nl": r.get("nl_p3") or r.get("nl"), "answer_type": answer_type,
        "spec": {k: r[k] for k in ("phenotype", "extract_domain") if k in r},
        "cohort_definition": r.get("cohort_definition"),
        "reference": _norm_ref(r["reference"]),
        "data": r.get("data"), "data_path": r.get("data_path"),
        "n": r.get("n_records") or r.get("n"),
        "fidelity": r.get("jaccard") or r.get("fidelity"),
        "answerable": r.get("answerable", True),
        "substrate": r.get("substrate"), "fhir_source": r.get("fhir_source"),
        "notes": notes,
    }


def _load(name):
    p = FAM / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def consolidate():
    rows = []
    # atomic.jsonl yields patient_lookup + the OLD verbatim-code-label cohort_select. Keep only
    # patient_lookup; cohort_select is REBUILT (natural, adequately-sized) in complex.jsonl.
    rows += [r for r in (_from_atomic(a) for a in _load("atomic.jsonl")) if r["family"] == "patient_lookup"]
    for nm in ("extract.jsonl", "temporal.jsonl", "param.jsonl", "complex.jsonl", "dossier.jsonl"):
        rows += [_from_cohort(r) for r in _load(nm)]

    # attach the queryable metadata block to every row (difficulty / query_class / domains / ...)
    for r in rows:
        r["meta"] = derive_meta(r)

    # unique-qid guard
    seen = {}
    for r in rows:
        seen[r["qid"]] = seen.get(r["qid"], 0) + 1
    dups = {q: c for q, c in seen.items() if c > 1}
    if dups:
        raise SystemExit(f"duplicate qids: {dups}")

    (OUT / "gt.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    # manifest: per-family counts + mean raw-vs-omop / raw-vs-fhir fidelity
    by_fam = {}
    for r in rows:
        by_fam.setdefault(r["family"], []).append(r)

    def _mean(rs, key):
        vals = [x["fidelity"].get(key) for x in rs
                if isinstance(x.get("fidelity"), dict) and isinstance(x["fidelity"].get(key), (int, float))]
        return round(st.mean(vals), 3) if vals else None

    atomic_man = json.loads((FAM / "atomic_manifest.json").read_text()) if (FAM / "atomic_manifest.json").exists() else {}
    man = {
        "n_questions": len(rows),
        "families": {f: {"name": FAMILY_NAME[f], "n": len(by_fam[f]),
                         "mean_fidelity_raw_omop_cdm": _mean(by_fam[f], "raw_omop_cdm"),
                         "mean_fidelity_raw_omop_source": _mean(by_fam[f], "raw_omop_source"),
                         "mean_fidelity_raw_fhir": _mean(by_fam[f], "raw_fhir")}
                     for f in FAMILY_ORDER if f in by_fam},
        "answer_types": sorted({r["answer_type"] for r in rows}),
        "metadata_axes": {
            "difficulty": {str(k): sum(1 for r in rows if r["meta"]["difficulty"] == k) for k in (1, 2, 3, 4)},
            "difficulty_labels": {"1": "L1_basic", "2": "L2_intermediate", "3": "L3_advanced", "4": "L4_expert"},
            "query_class": {c: sum(1 for r in rows if r["meta"]["query_class"] == c)
                            for c in ("lookup", "cohort_selection", "cohort_extraction", "compound")},
            "answer_cardinality": {c: sum(1 for r in rows if r["meta"]["answer_cardinality"] == c)
                                   for c in sorted({r["meta"]["answer_cardinality"] for r in rows})},
            "note": "per-row metadata is row['meta'] (difficulty/query_class/domains/operations/...); see README.",
        },
        "gender_cert_vs_ehrsql_gold": atomic_man.get("gender_cert_vs_ehrsql_gold"),
        "fhir_rest_vs_sqlonfhir": atomic_man.get("fhir_rest_vs_sqlonfhir"),
        "provenance": {"builders": ["gtbuild.cross_standard_gt (A/B)", "gtbuild.cross_standard_cohort_gt (C/D/E)"],
                       "intermediates": "data/GT/cross_standard/_build/", "record_sidecars": "data/GT/cross_standard/records/"},
        "fhir_source_note": "ALL FHIR data is live-server sourced: patient_lookup/cohort_select via HAPI REST; "
                            "cohort_extract/temporal/param via HAPI REST bulk-export -> SQL-on-FHIR (390 rows, "
                            "verified identical to file cache, 0 diffs); abnormal_labs + PROMIS = abstain (not retrievable).",
    }
    (OUT / "manifest.json").write_text(json.dumps(man, indent=2))

    # human-readable index: one line per question (no big data arrays) so the whole GT can be browsed
    import csv
    with open(OUT / "gt_index.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["qid", "family", "difficulty", "difficulty_label", "query_class", "domains",
                    "answer_type", "answer_cardinality", "cohort_size_raw", "dossier_level",
                    "n_raw", "n_omop_cdm", "n_omop_source", "n_fhir",
                    "fid_raw_omop_cdm", "fid_raw_omop_source", "fid_raw_fhir", "clinical_source", "question"])
        for r in rows:
            fid = r.get("fidelity") or {}
            n = r.get("n") or {}
            m = r.get("meta") or {}
            w.writerow([r["qid"], r["family"], m.get("difficulty"), m.get("difficulty_label"),
                        m.get("query_class"), "|".join(m.get("domains") or []), r["answer_type"],
                        m.get("answer_cardinality"), m.get("cohort_size_raw"), m.get("dossier_level"),
                        n.get("raw"), n.get("omop_cdm"), n.get("omop_source"), n.get("fhir"),
                        fid.get("raw_omop_cdm"), fid.get("raw_omop_source"), fid.get("raw_fhir"),
                        m.get("clinical_source"), r["nl"]])

    print(f"consolidated {len(rows)} questions -> {OUT/'gt.jsonl'}  (+ gt_index.csv, manifest.json)")
    for f, m in man["families"].items():
        print(f"  {f} {m['name']:16s} n={m['n']:3d}  mean J raw-cdm={m['mean_fidelity_raw_omop_cdm']}  "
              f"raw-src={m['mean_fidelity_raw_omop_source']}  raw-fhir={m['mean_fidelity_raw_fhir']}")
    return rows


if __name__ == "__main__":
    consolidate()
