"""Build a deterministic, cross-format-resolvable patient cohort.

Selects subject_ids that (a) have ≥1 admission and ≥1 diagnosis in RAW, and (b) resolve in
both OMOP (person_source_value) and FHIR (Patient.identifier). Drops are logged. The cohort
is patient-scoped (AUDIT D2: OMOP admission grain is unreliable).
"""
from __future__ import annotations

import json
import random

import duckdb
import pandas as pd

from configs.paths import raw as raw_path, omop as omop_path, fhir as fhir_path
from configs.paths import COHORT_PARQUET, RESULTS
from configs.experiment import N_PATIENTS, SEED


def _eligible_raw(con) -> set[int]:
    """subject_ids with at least one admission AND one diagnosis (cheap; no labevents scan)."""
    rows = con.execute(
        f"SELECT DISTINCT a.subject_id "
        f"FROM read_csv_auto('{raw_path('admissions')}') a "
        f"WHERE a.subject_id IN (SELECT subject_id FROM read_csv_auto('{raw_path('diagnoses_icd')}'))"
    ).fetchall()
    return {int(r[0]) for r in rows}


def _omop_subjects(con) -> set[int]:
    rows = con.execute(
        f"SELECT DISTINCT TRY_CAST(person_source_value AS BIGINT) sid "
        f"FROM read_parquet('{omop_path('person')}') WHERE sid IS NOT NULL"
    ).fetchall()
    return {int(r[0]) for r in rows}


def _fhir_subjects(con) -> dict[int, str]:
    rows = con.execute(
        f"SELECT TRY_CAST(identifier[1].value AS BIGINT) sid, CAST(id AS VARCHAR) uuid "
        f"FROM read_json_auto('{fhir_path('MimicPatient')}') "
        f"WHERE TRY_CAST(identifier[1].value AS BIGINT) IS NOT NULL"
    ).fetchall()
    return {int(r[0]): r[1] for r in rows}


def build_cohort(n: int = N_PATIENTS, seed: int = SEED) -> pd.DataFrame:
    """Select n cross-format-resolvable subject_ids, persist cohort.parquet, log drops."""
    con = duckdb.connect()
    eligible = _eligible_raw(con)
    omop = _omop_subjects(con)
    fhir = _fhir_subjects(con)

    resolvable = sorted(eligible & omop & set(fhir))
    dropped = sorted(eligible - (omop & set(fhir)))

    rng = random.Random(seed)
    if len(resolvable) < n:
        raise RuntimeError(f"Only {len(resolvable)} resolvable subjects; need {n}")
    chosen = sorted(rng.sample(resolvable, n))

    df = pd.DataFrame({
        "subject_id": chosen,
        "fhir_uuid": [fhir[s] for s in chosen],
        "in_omop": True,
        "in_fhir": True,
    })
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(COHORT_PARQUET, index=False)

    log = {
        "seed": seed, "n_requested": n,
        "n_eligible_raw": len(eligible), "n_in_omop": len(omop), "n_in_fhir": len(fhir),
        "n_resolvable": len(resolvable), "n_chosen": len(chosen),
        "n_dropped_unresolvable": len(dropped),
        "dropped_sample": dropped[:20],
    }
    (RESULTS / "cohort_build.log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    return df


def load_cohort() -> pd.DataFrame:
    return pd.read_parquet(COHORT_PARQUET)


def question_subjects() -> list[int]:
    """Deterministic subset of the cohort used for PATIENT-scoped questions (capped for tractability).
    Cohort-scoped retrieval still uses the full population."""
    from configs.experiment import PER_PATIENT_SAMPLE
    return sorted(int(s) for s in load_cohort()["subject_id"])[:PER_PATIENT_SAMPLE]


if __name__ == "__main__":
    build_cohort()
