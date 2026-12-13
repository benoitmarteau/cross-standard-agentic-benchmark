"""OMOP CDM (concept) arm — idiomatic OHDSI/ATLAS cohorts via the STANDARD concept_id.

This is the SECOND OMOP arm of the cross-standard GT. The two OMOP arms differ only in HOW the cohort is
expressed, which is exactly the standard-specificity variable the benchmark probes:

  * OMOP CDM source query  (cross_standard_cohort_gt.COHORT_SQL['omop'])  — string-matches
        condition_source_value against the ICD prefix set (faithful to the ICD definition; J~1.0 vs raw).
  * OMOP CDM concept        (THIS module)                                 — builds an ATLAS-style concept
        set (the SNOMED/standard concepts the phenotype's ICD codes map to, + gated descendants) and queries
        condition_concept_id, the way a real OHDSI ATLAS cohort definition does.

Concept-set derivation (validated in data/GT/_build/probe_omop_cdm.py; mean J(raw)=0.876, see the
omop-cdm-concept-arm design memo):
  1. SEED = the standard concepts the phenotype's genuine ICD-diagnosis rows map to (taken in-data:
     DISTINCT condition_concept_id over condition_occurrence rows whose source vocabulary is ICD9CM/ICD10CM).
     The ICD-source filter drops the MIMIC-ETL DOMAIN VIOLATIONS — charted measurements (e.g. itemid 225106
     'ETOH', monitor 'Sinus Rhythm') the ETL mis-filed into condition_occurrence via locally-minted
     2-billion concepts. That is an ETL artifact specific to this conversion, not OMOP-CDM behaviour, so it
     is controlled; the INTRINSIC SNOMED many-to-one collapse (e.g. complicated+uncomplicated diabetes ->
     one standard cohort) survives the filter and is reported via per-format Jaccard.
  2. DESCENDANTS via concept_ancestor ('include descendants', the ATLAS idiom), but GATED: a leaf-level ICD
     phenotype already enumerates specific codes, so blanket descendant inclusion over-captures (it would
     make 'alcohol abuse' 65% of the cohort). If descendants grow the cohort beyond DESC_RATIO x the
     seed cohort, we revert to seed-only for that concept and record it.
  3. CONDITION DOMAIN ONLY: the source arm's observation branch (ICD V/Z status & E external-cause codes) is
     dropped here, because in the STANDARD vocabulary those status/history codes collapse to non-specific
     generic concepts ('History of event'), the shared map target of hundreds of unrelated history codes.

Procedures use procedure_concept_id (source vocab ICD9Proc/ICD10PCS/CPT4/HCPCS; J=1.0 vs source) and labs
use measurement_concept_id (LOINC) — same recipe, validated in the probe.
"""
from __future__ import annotations

ICD_DX = "('ICD9CM', 'ICD10CM')"
ICD_PROC = "('ICD9Proc', 'ICD10PCS', 'CPT4', 'HCPCS')"
DESC_RATIO = 1.3          # descendant cohort may not exceed this x the seed cohort, else revert to seed-only


def _ids_set(con, sql) -> set[int]:
    return {r[0] for r in con.execute(sql).fetchall() if r[0] is not None}


def _n_cohort(con, sql) -> int:
    return con.execute(f"SELECT count(*) FROM ({sql}) t").fetchone()[0]


# ---------------------------------------------------------------- cohort SQL (parameterized by concept set) --
def dx_cdm_sql(cids, sex=None) -> str:
    """OMOP-CDM concept cohort over the Condition domain: persons with a condition whose STANDARD concept is
    in the set AND whose source is a genuine ICD diagnosis (domain filter against the ETL chartevents rows).
    Optional `sex` ('M'/'F') adds the idiomatic person.gender_source_value restriction."""
    cin = ", ".join(str(c) for c in cids) or "NULL"
    sexf = f" AND upper(substr(p.gender_source_value,1,1))='{sex}'" if sex else ""
    return ("SELECT DISTINCT p.person_source_value FROM person p "
            "JOIN condition_occurrence co ON p.person_id=co.person_id "
            f"JOIN concept sv ON co.condition_source_concept_id=sv.concept_id AND sv.vocabulary_id IN {ICD_DX} "
            f"WHERE co.condition_concept_id IN ({cin}){sexf}")


def proc_cdm_sql(cids) -> str:
    cin = ", ".join(str(c) for c in cids) or "NULL"
    return ("SELECT DISTINCT p.person_source_value FROM person p "
            "JOIN procedure_occurrence po ON p.person_id=po.person_id "
            f"JOIN concept sv ON po.procedure_source_concept_id=sv.concept_id AND sv.vocabulary_id IN {ICD_PROC} "
            f"WHERE po.procedure_concept_id IN ({cin})")


def lab_threshold_cdm_sql(loinc_cids, op, thr) -> str:
    """Lab-VALUE threshold cohort, lab identified idiomatically by its LOINC measurement_concept_id."""
    cin = ", ".join(str(c) for c in loinc_cids) or "NULL"
    return ("SELECT DISTINCT p.person_source_value FROM person p JOIN measurement m ON p.person_id=m.person_id "
            f"WHERE m.measurement_concept_id IN ({cin}) AND m.value_as_number {op} {thr}")


# ---------------------------------------------------------------- concept-set derivation (build time) --------
def _dx_seed(con, rx, excl) -> set[int]:
    return _ids_set(con,
        "SELECT DISTINCT co.condition_concept_id FROM condition_occurrence co "
        f"JOIN concept sv ON co.condition_source_concept_id=sv.concept_id AND sv.vocabulary_id IN {ICD_DX} "
        f"WHERE regexp_matches(upper(replace(co.condition_source_value,'.','')), '{rx}') "
        f"AND NOT regexp_matches(upper(replace(co.condition_source_value,'.','')), '{excl}') "
        "AND co.condition_concept_id<>0")


def _proc_seed(con, rx) -> set[int]:
    return _ids_set(con,
        "SELECT DISTINCT po.procedure_concept_id FROM procedure_occurrence po "
        f"JOIN concept sv ON po.procedure_source_concept_id=sv.concept_id AND sv.vocabulary_id IN {ICD_PROC} "
        f"WHERE regexp_matches(upper(replace(po.procedure_source_value,'.','')), '{rx}') "
        "AND po.procedure_concept_id<>0")


def _descendants(con, seed) -> set[int]:
    if not seed:
        return set()
    sin = ", ".join(str(c) for c in seed)
    return _ids_set(con, f"SELECT DISTINCT descendant_concept_id FROM concept_ancestor "
                         f"WHERE ancestor_concept_id IN ({sin})")


def _gate_descendants(con, seed, sql_fn):
    """Return (final_concept_ids_sorted, used_descendants). Include concept_ancestor descendants unless they
    grow the cohort > DESC_RATIO x the seed-only cohort (descendant over-expansion of a leaf-level code set)."""
    if not seed:
        return [], False
    n_seed = _n_cohort(con, sql_fn(seed))
    full = seed | _descendants(con, seed)
    if full == seed:
        return sorted(seed), False
    n_full = _n_cohort(con, sql_fn(full))
    if n_seed and n_full <= DESC_RATIO * n_seed:
        return sorted(full), True
    return sorted(seed), False


def dx_concept_set(con, rx, excl):
    """Resolve a diagnosis phenotype (ICD prefix regex rx, exclusion regex excl) to its OMOP-CDM concept set.
    Returns (concept_ids sorted, used_descendants)."""
    return _gate_descendants(con, _dx_seed(con, rx, excl), lambda s: dx_cdm_sql(s))


def proc_concept_set(con, rx):
    """Resolve a procedure concept (ICD-PCS/CPT prefix regex) to its OMOP-CDM concept set. Unlike diagnoses,
    procedures do NOT expand descendants: procedure code sets are already leaf-level and specific, and the
    PCS/SNOMED procedure hierarchy mixes clinical intent (e.g. coronary angiography, a diagnostic image, is an
    ancestor of percutaneous coronary intervention, a therapy). We therefore match the directly-mapped
    standard concepts only."""
    return sorted(_proc_seed(con, rx)), False


def lab_concepts(con, itemid) -> list[int]:
    """The standard (LOINC) measurement concept(s) a MIMIC lab itemid maps to."""
    return sorted(_ids_set(con,
        f"SELECT DISTINCT measurement_concept_id FROM measurement "
        f"WHERE measurement_source_value='{itemid}' AND measurement_concept_id<>0"))


# convenience: resolve + execute, for builders that want the cohort directly
def dx_cdm_cohort(con, rx, excl):
    """Resolve the concept set and return (cohort person_source_value list, concept_ids, used_descendants)."""
    cids, used = dx_concept_set(con, rx, excl)
    cohort = sorted((str(r[0]) for r in con.execute(dx_cdm_sql(cids)).fetchall() if r[0] is not None),
                    key=int)
    return cohort, cids, used
