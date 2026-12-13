"""Cohort-scoped DuckDB connections, one per data standard, with a cohort-keyed parquet cache.

Both the trusted oracles (`oracle.py`) and the agent-facing adapters (`adapters/`) run on these
connections. Scoping every backend to the same cohort patients (a) makes queries fast, (b)
equalizes DB size across formats so latency is not a confound, and (c) is a safety boundary.

Building a scoped connection scans the large source files (OMOP measurement = 500 parquet parts,
FHIR labevents = 3.8 GB), which is slow (~1 min/format). So the first build for a given cohort is
materialized to small parquet under results/pilot/cache/<fmt>_<cohort-hash>/, and subsequent
builds (other formats, other models, reruns, tests) load that cache in ~1 s. The cache key is a
hash of the subject_id set, so different cohorts never collide.

All schema facts here are verified in docs/AUDIT.md.
"""
from __future__ import annotations

import hashlib
import os

import duckdb

from configs.paths import raw as raw_path, omop as omop_path, fhir as fhir_path, RESULTS

CACHE_DIR = RESULTS / "cache"


def _new_con():
    """A DuckDB connection with bounded memory + on-disk spill (the FHIR obs ndjson is ~8.6 GB)."""
    con = duckdb.connect()
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "duckdb_spill")
    os.makedirs(tmp, exist_ok=True)
    con.execute(f"SET temp_directory='{tmp}'")
    con.execute("SET memory_limit='48GB'")
    con.execute("SET preserve_insertion_order=false")
    return con


def _int_list(ids) -> str:
    return ", ".join(str(int(x)) for x in ids)


def _cache_key(subject_ids) -> str:
    return hashlib.md5(",".join(str(int(x)) for x in sorted(subject_ids)).encode()).hexdigest()[:12]


def _connect_cached(fmt, subject_ids, tables, build_fn, use_cache) -> duckdb.DuckDBPyConnection:
    con = _new_con()
    cdir = (CACHE_DIR / f"{fmt}_{_cache_key(subject_ids)}") if use_cache else None
    # self-heal: only use the cache if it has EVERY expected table (a stale cache built before a table
    # was added — e.g. the OMOP vocabulary tables — is incomplete and must be rebuilt).
    if cdir and cdir.exists() and all((cdir / (t + ".parquet")).exists() for t in tables):
        for t in tables:
            con.execute(f"CREATE TABLE {t} AS SELECT * FROM read_parquet('{cdir / (t + '.parquet')}')")
        return con
    build_fn(con, subject_ids)
    if cdir:
        cdir.mkdir(parents=True, exist_ok=True)
        for t in tables:
            con.execute(f"COPY {t} TO '{cdir / (t + '.parquet')}' (FORMAT parquet)")
    return con


# ---------------------------------------------------------------- RAW ----------
RAW_TABLES = {  # table : (csv_name, filter_by_subject?)
    "patients": ("patients", True),
    "admissions": ("admissions", True),
    "diagnoses_icd": ("diagnoses_icd", True),
    "labevents": ("labevents", True),
    "procedures_icd": ("procedures_icd", True),
    "d_icd_diagnoses": ("d_icd_diagnoses", False),
    "d_labitems": ("d_labitems", False),
    "d_icd_procedures": ("d_icd_procedures", False),
}


def _build_raw(con, subject_ids):
    ids = _int_list(subject_ids)
    for tbl, (csv, by_subject) in RAW_TABLES.items():
        where = f"WHERE subject_id IN ({ids})" if by_subject else ""
        con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM read_csv_auto('{raw_path(csv)}') {where}")


def raw_conn(subject_ids, use_cache=True) -> duckdb.DuckDBPyConnection:
    return _connect_cached("raw", subject_ids, list(RAW_TABLES), _build_raw, use_cache)


# --------------------------------------------------------------- OMOP ----------
OMOP_TABLES = ["person", "visit_occurrence", "condition_occurrence", "procedure_occurrence",
               "measurement", "drug_exposure", "observation", "death", "concept",
               "concept_ancestor", "concept_relationship"]


def _build_omop(con, subject_ids):
    ids = "', '".join(str(int(x)) for x in subject_ids)
    con.execute(f"CREATE TABLE person AS SELECT * FROM read_parquet('{omop_path('person')}') "
                f"WHERE person_source_value IN ('{ids}')")
    for tbl in ["visit_occurrence", "condition_occurrence", "procedure_occurrence",
                "measurement", "drug_exposure", "observation", "death"]:
        con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM read_parquet('{omop_path(tbl)}') "
                    f"WHERE person_id IN (SELECT person_id FROM person)")
    # ---- vocabulary hierarchy (the OMOP idiom): slimmed so the concept-set pattern works on this
    # cohort's data without loading the full 85M-row concept_ancestor. ----
    # `_present` = every concept the cohort's records reference, STANDARD and SOURCE. The source_concept_id
    # columns (ICD9CM/ICD10CM/ICD9Proc/ICD10PCS/CPT4/LOINC source concepts) are loaded too so the OMOP-CDM
    # concept arm can apply its source-vocabulary domain filter (require a genuine ICD diagnosis, excluding
    # the MIMIC-ETL chartevents-as-condition domain violations) ON THE COHORT CACHE — see cross_standard_omop_cdm.
    con.execute("CREATE TEMP TABLE _present AS "
                "SELECT condition_concept_id AS cid FROM condition_occurrence "
                "UNION SELECT condition_source_concept_id FROM condition_occurrence "
                "UNION SELECT measurement_concept_id FROM measurement "
                "UNION SELECT measurement_source_concept_id FROM measurement "
                "UNION SELECT procedure_concept_id FROM procedure_occurrence "
                "UNION SELECT procedure_source_concept_id FROM procedure_occurrence "
                "UNION SELECT observation_concept_id FROM observation "
                "UNION SELECT observation_source_concept_id FROM observation "
                "UNION SELECT drug_concept_id FROM drug_exposure")
    # concept_ancestor: every (ancestor -> PRESENT descendant) pair -> "all descendants of X" queries
    con.execute(f"CREATE TABLE concept_ancestor AS SELECT * FROM read_parquet('{omop_path('concept_ancestor')}') "
                "WHERE descendant_concept_id IN (SELECT cid FROM _present WHERE cid IS NOT NULL)")
    # concept_relationship 'Maps to' touching present concepts (source-code <-> standard bridge)
    con.execute("CREATE TABLE concept_relationship AS SELECT concept_id_1, concept_id_2, relationship_id "
                f"FROM read_parquet('{omop_path('concept_relationship')}') WHERE relationship_id = 'Maps to' "
                "AND (concept_id_1 IN (SELECT cid FROM _present WHERE cid IS NOT NULL) "
                "     OR concept_id_2 IN (SELECT cid FROM _present WHERE cid IS NOT NULL))")
    # concept: present concepts + their ANCESTORS (so a term like 'diabetes' resolves to its high-level
    # standard concept) + gender; keep standard_concept + concept_class_id for idiomatic filtering.
    con.execute("CREATE TABLE concept AS SELECT concept_id, concept_name, domain_id, vocabulary_id, "
                "concept_class_id, standard_concept, concept_code "
                f"FROM read_parquet('{omop_path('concept')}') WHERE concept_id IN ("
                "  SELECT cid FROM _present WHERE cid IS NOT NULL "
                "  UNION SELECT ancestor_concept_id FROM concept_ancestor "
                "  UNION SELECT 8507 UNION SELECT 8532)")
    con.execute("DROP TABLE _present")


def omop_conn(subject_ids, use_cache=True) -> duckdb.DuckDBPyConnection:
    return _connect_cached("omop", subject_ids, OMOP_TABLES, _build_omop, use_cache)


# --------------------------------------------------------------- FHIR ----------
FHIR_RESOURCES = {  # resourceType -> source file
    "Patient": "MimicPatient",
    "Encounter": "MimicEncounter",
    "Condition": "MimicCondition",
    "Observation": "MimicObservationLabevents",   # lab observations
    "Procedure": "MimicProcedure",
}


def _build_fhir(con, subject_ids):
    ids = "', '".join(str(int(x)) for x in subject_ids)
    con.execute(f"CREATE TABLE Patient AS SELECT *, identifier[1].value AS subject_id, "
                f"'Patient/' || CAST(id AS VARCHAR) AS patient_ref "
                f"FROM read_json_auto('{fhir_path('MimicPatient')}', sample_size=500000, maximum_object_size=33554432) "
                f"WHERE identifier[1].value IN ('{ids}')")
    for rtype, fname in FHIR_RESOURCES.items():
        if rtype == "Patient":
            continue
        con.execute(f"CREATE TABLE {rtype} AS SELECT *, subject.reference AS subject_ref "
                    f"FROM read_json_auto('{fhir_path(fname)}', sample_size=500000, maximum_object_size=33554432) "
                    f"WHERE subject.reference IN (SELECT patient_ref FROM Patient)")


def fhir_conn(subject_ids, use_cache=True) -> duckdb.DuckDBPyConnection:
    return _connect_cached("fhir", subject_ids, list(FHIR_RESOURCES), _build_fhir, use_cache)


def warm_cache(subject_ids) -> None:
    """Pre-build the parquet cache for all three formats (called in prep)."""
    for fn in (raw_conn, omop_conn, fhir_conn):
        fn(subject_ids).close()
