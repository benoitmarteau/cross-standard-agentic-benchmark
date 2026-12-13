"""Synthea synthetic track — cohort + three per-standard DuckDB connections + cross-format GT
fidelity, mirroring the MIMIC csdb (cohort.py + db.py + gt.py) but for Synthea's native standards.

Same scientific object as MIMIC: the SAME synthetic patient in three representations —
  raw  = Synthea native CSV  (patients/conditions/observations/encounters)
  omop = OMOP CDM parquet    (scripts/synthea_to_omop.py, OMOP standard vocabulary)
  fhir = flattened FHIR      (scripts/synthea_extract_fhir.py, from transaction bundles)
Cross-format key = patient UUID. Codes are standard vocabularies natively: conditions=SNOMED,
labs=LOINC (so the cross-format identity is cleaner than MIMIC's ICD/itemid bridge).

`fidelity()` recomputes, per format independently, a few scalar/set answers per patient and reports
how often the three formats agree — the synthetic-track analogue of the MIMIC standard-fidelity
analysis. (Agent query-ability runs are a separate step that loads these into the live PG/HAPI stack.)
"""
from __future__ import annotations

import json
import os

import duckdb
import pandas as pd

from configs.paths import (synthea_csv, synthea_omop, synthea_fhir_flat,
                           SYNTHEA_RESULTS)
from configs.experiment import N_PATIENTS, SEED, PER_PATIENT_SAMPLE

COHORT = SYNTHEA_RESULTS / "cohort.parquet"


def _con():
    con = duckdb.connect()
    tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "duckdb_synthea_q")
    os.makedirs(tmp, exist_ok=True)
    con.execute(f"SET temp_directory='{tmp}'")
    con.execute("SET memory_limit='32GB'")
    con.execute("SET preserve_insertion_order=false")
    return con


def _uuids(con, sql) -> set[str]:
    return {r[0] for r in con.execute(sql).fetchall() if r[0] is not None}


# ----------------------------------------------------------------- cohort ------
def build_cohort(n: int = N_PATIENTS, seed: int = SEED) -> pd.DataFrame:
    """Synthea patient UUIDs resolvable in all three standards with >=1 condition and >=1 lab."""
    con = _con()
    raw_pat = _uuids(con, f"SELECT DISTINCT Id FROM read_csv_auto('{synthea_csv('patients')}')")
    raw_cond = _uuids(con, f"SELECT DISTINCT PATIENT FROM read_csv_auto('{synthea_csv('conditions')}')")
    raw_lab = _uuids(con, f"SELECT DISTINCT PATIENT FROM read_csv_auto('{synthea_csv('observations')}', "
                          f"types={{'CODE':'VARCHAR','VALUE':'VARCHAR'}}) WHERE TYPE='numeric'")
    omop = _uuids(con, f"SELECT DISTINCT person_source_value FROM read_parquet('{synthea_omop('person')}')")
    fhir = _uuids(con, f"SELECT DISTINCT CAST(subject_uuid AS VARCHAR) "
                       f"FROM read_json_auto('{synthea_fhir_flat('patient')}')")

    resolvable = sorted(raw_pat & raw_cond & raw_lab & omop & fhir)
    import random
    rng = random.Random(seed)
    k = min(n, len(resolvable))
    chosen = sorted(rng.sample(resolvable, k))

    df = pd.DataFrame({"subject_uuid": chosen, "in_omop": True, "in_fhir": True})
    SYNTHEA_RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(COHORT, index=False)
    log = {"seed": seed, "n_requested": n, "n_raw_patients": len(raw_pat),
           "n_with_cond": len(raw_pat & raw_cond), "n_with_lab": len(raw_pat & raw_cond & raw_lab),
           "n_in_omop": len(omop), "n_in_fhir": len(fhir), "n_resolvable": len(resolvable),
           "n_chosen": len(chosen)}
    (SYNTHEA_RESULTS / "cohort_build.log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    return df


def load_cohort() -> pd.DataFrame:
    return pd.read_parquet(COHORT)


def question_uuids() -> list[str]:
    return sorted(load_cohort()["subject_uuid"])[:PER_PATIENT_SAMPLE]


# ----------------------------------------------------- per-format connections --
def _ids_sql(uuids) -> str:
    return "'" + "', '".join(uuids) + "'"


def raw_conn(uuids):
    """Synthea native CSV scoped to the cohort (the 'raw' arm)."""
    con = _con()
    ids = _ids_sql(uuids)
    con.execute(f"CREATE TABLE patients AS SELECT * FROM read_csv_auto('{synthea_csv('patients')}') "
                f"WHERE Id IN ({ids})")
    for t, key in [("conditions", "PATIENT"), ("encounters", "PATIENT"), ("observations", "PATIENT")]:
        types = "types={'CODE':'VARCHAR','VALUE':'VARCHAR'}" if t == "observations" else \
                ("types={'CODE':'VARCHAR'}" if t == "conditions" else "")
        extra = (", " + types) if types else ""
        con.execute(f"CREATE TABLE {t} AS SELECT * FROM read_csv_auto('{synthea_csv(t)}'{extra}) "
                    f"WHERE {key} IN ({ids})")
    return con


def omop_conn(uuids):
    con = _con()
    ids = _ids_sql(uuids)
    con.execute(f"CREATE TABLE person AS SELECT * FROM read_parquet('{synthea_omop('person')}') "
                f"WHERE person_source_value IN ({ids})")
    for t in ["visit_occurrence", "condition_occurrence", "measurement", "drug_exposure", "death"]:
        con.execute(f"CREATE TABLE {t} AS SELECT * FROM read_parquet('{synthea_omop(t)}') "
                    f"WHERE person_id IN (SELECT person_id FROM person)")
    con.execute(f"CREATE TABLE concept AS SELECT * FROM read_parquet('{synthea_omop('concept')}')")
    return con


def fhir_conn(uuids):
    # read_json_auto infers UUID-looking columns as DuckDB UUID type; normalize the *_uuid columns
    # to VARCHAR so they compare/join with the (string) cohort keys and the other formats.
    con = _con()
    ids = _ids_sql(uuids)
    con.execute(f"CREATE TABLE patient AS SELECT * REPLACE (CAST(subject_uuid AS VARCHAR) AS subject_uuid) "
                f"FROM read_json_auto('{synthea_fhir_flat('patient')}') "
                f"WHERE CAST(subject_uuid AS VARCHAR) IN ({ids})")
    for t in ["condition", "observation", "encounter"]:
        repl = ("CAST(subject_uuid AS VARCHAR) AS subject_uuid, "
                "CAST(encounter_uuid AS VARCHAR) AS encounter_uuid")
        con.execute(f"CREATE TABLE {t} AS SELECT * REPLACE ({repl}) "
                    f"FROM read_json_auto('{synthea_fhir_flat(t)}') "
                    f"WHERE CAST(subject_uuid AS VARCHAR) IN ({ids})")
    return con


if __name__ == "__main__":
    build_cohort()
