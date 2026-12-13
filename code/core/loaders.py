"""Load the cohort into the real servers (Postgres for RAW+OMOP, HAPI for FHIR).

The single scoped source is the cohort cache built by db.py (DuckDB over the source files). Loaders
push that small, cohort-scoped data into the production-style servers:
  - RAW  -> Postgres db `mimic_raw`   (flat MIMIC hosp tables)
  - OMOP -> Postgres db `mimic_omop`  (OMOP CDM tables; `concept` slimmed to referenced ids)
  - FHIR -> HAPI via REST transaction bundles (resources reconstructed from the FHIR parquet columns,
            which already are the native FHIR fields; PUT preserves resource ids/UUIDs)
"""
from __future__ import annotations

import datetime as _dt
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
import sqlalchemy

from core import db

# FHIR ingest is REST-bound: a single sequential PUT stream tops out ~hundreds of resources/sec, so a
# from-scratch load of tens of thousands of patients takes hours. HAPI handles concurrent writers
# fine (and referential integrity is disabled at write time in services.py, so bundle order does not
# matter), so we post bundles from a pool of worker threads. Tunable via env for big-cohort builds.
FHIR_PUT_WORKERS = int(os.environ.get("CSDB_FHIR_PUT_WORKERS", "8"))
FHIR_BUNDLE_SIZE = int(os.environ.get("CSDB_FHIR_BUNDLE_SIZE", "100"))
FHIR_PUT_RETRIES = int(os.environ.get("CSDB_FHIR_PUT_RETRIES", "4"))

RAW_DB = "mimic_raw"
OMOP_DB = "mimic_omop"


def _engine(pg, dbname):
    return sqlalchemy.create_engine(
        f"postgresql+psycopg2://{db_user()}@127.0.0.1:{pg.port}/{dbname}")


def db_user():
    import os
    return os.environ.get("USER", "postgres")


# ------------------------------------------------------------------ RAW --------
def load_raw_to_postgres(pg, subject_ids):
    pg.createdb(RAW_DB)
    con = db.raw_conn(subject_ids)
    eng = _engine(pg, RAW_DB)
    counts = {}
    for tbl in db.RAW_TABLES:
        df = con.execute(f"SELECT * FROM {tbl}").df()
        df.to_sql(tbl, eng, if_exists="replace", index=False)
        counts[tbl] = len(df)
    con.close()
    eng.dispose()
    return counts


# ----------------------------------------------------------------- OMOP --------
# columns that reference concept_id (to slim the concept vocabulary to what the cohort uses).
# CRITICAL: include the *_source_concept_id columns too. The idiomatic OMOP-CDM cohort query restricts to
# genuine ICD diagnoses via a source-domain filter (JOIN concept ON condition_source_concept_id ...
# vocabulary_id IN ('ICD9CM','ICD10CM')); if the source concepts are slimmed away, that join returns 0 and
# the WHOLE omop_cdm arm silently scores ~0 (bug found 2026-06-26). Keep both standard AND source concepts.
_CONCEPT_REF_COLS = {
    "person": ["gender_concept_id", "race_concept_id", "ethnicity_concept_id",
               "gender_source_concept_id", "race_source_concept_id", "ethnicity_source_concept_id"],
    "visit_occurrence": ["visit_concept_id", "visit_type_concept_id", "visit_source_concept_id"],
    "condition_occurrence": ["condition_concept_id", "condition_type_concept_id", "condition_source_concept_id"],
    "measurement": ["measurement_concept_id", "unit_concept_id", "measurement_source_concept_id"],
    "procedure_occurrence": ["procedure_concept_id", "procedure_source_concept_id"],
    "drug_exposure": ["drug_concept_id", "drug_source_concept_id"],
    "observation": ["observation_concept_id", "observation_source_concept_id"],
    "death": ["cause_concept_id", "cause_source_concept_id"],
}


def load_omop_to_postgres(pg, subject_ids):
    pg.createdb(OMOP_DB)
    con = db.omop_conn(subject_ids)
    eng = _engine(pg, OMOP_DB)
    counts = {}
    referenced = set()
    # clinical + vocabulary-hierarchy tables (db.OMOP_TABLES minus `concept`). concept_ancestor /
    # concept_relationship are already slimmed-to-this-cohort in the cache -> copy verbatim so the
    # agent can use the OMOP concept-set idiom (resolve -> expand via concept_ancestor -> query by id).
    for tbl in [t for t in db.OMOP_TABLES if t != "concept"]:
        df = con.execute(f"SELECT * FROM {tbl}").df()
        df.to_sql(tbl, eng, if_exists="replace", index=False)
        counts[tbl] = len(df)
        for col in _CONCEPT_REF_COLS.get(tbl, []):
            if col in df.columns:
                referenced.update(int(x) for x in df[col].dropna().unique())
    referenced.discard(0)
    referenced.update([8507, 8532])
    # the concept-set idiom also needs the ANCESTOR concepts (so a high-level term like 'diabetes'
    # resolves to its standard concept) — those don't appear as event concept_ids, so add them.
    anc = con.execute("SELECT DISTINCT ancestor_concept_id FROM concept_ancestor").df()["ancestor_concept_id"]
    referenced.update(int(x) for x in anc.dropna().unique())
    ids = ",".join(str(i) for i in referenced) or "0"
    # read concept from the full vocabulary parquet (the cache's concept is itself slimmed); keep
    # standard_concept + concept_class_id for idiomatic 'resolve to a STANDARD concept' filtering.
    cdf = con.execute(f"SELECT concept_id, concept_name, domain_id, vocabulary_id, concept_class_id, "
                      f"standard_concept, concept_code FROM read_parquet('{db.omop_path('concept')}') "
                      f"WHERE concept_id IN ({ids})").df()
    cdf.to_sql("concept", eng, if_exists="replace", index=False)
    counts["concept"] = len(cdf)
    # GUARDRAIL (2026-06-26): the omop_cdm idiom + GT restrict to genuine ICD diagnoses via a join on
    # condition_source_concept_id -> concept(vocabulary_id IN 'ICD9CM'/'ICD10CM'). If the slimmed concept
    # table dropped those source concepts, the join returns 0 and the ENTIRE omop_cdm arm silently scores ~0.
    # Assert the join resolves; FAIL LOUD otherwise so a broken snapshot can never be served again.
    import pandas as pd
    chk = pd.read_sql("SELECT count(*) FILTER (WHERE c.concept_id IS NULL) AS unresolved, count(*) AS total "
                      "FROM condition_occurrence co LEFT JOIN concept c ON co.condition_source_concept_id=c.concept_id "
                      "WHERE co.condition_source_concept_id IS NOT NULL AND co.condition_source_concept_id<>0", eng)
    unresolved, total = int(chk["unresolved"][0]), int(chk["total"][0])
    counts["concept_source_unresolved"] = f"{unresolved}/{total}"
    if total and unresolved / total > 0.01:
        raise RuntimeError(
            f"OMOP snapshot BROKEN: {unresolved}/{total} condition_source_concept_id do NOT resolve in the "
            f"slimmed concept table -> the source-domain filter returns 0 and omop_cdm silently scores ~0. "
            f"Ensure _CONCEPT_REF_COLS keeps the *_source_concept_id columns.")
    con.close()
    eng.dispose()
    return counts


# ----------------------------------------------------------------- FHIR --------
_HELPER_COLS = {"subject_id", "subject_ref", "patient_ref"}


def _empty(x):
    return x is None or (isinstance(x, (list, dict)) and len(x) == 0)


def _clean(obj):
    """Recursively drop None/NaN/NaT and JSON-ify dates so HAPI accepts the resource.
    Robust to numpy arrays/scalars and pandas NaT coming from the parquet columns."""
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()
    if isinstance(obj, dict):
        return {k: cv for k, v in obj.items() if not _empty(cv := _clean(v))}
    if isinstance(obj, (list, tuple)):
        return [cv for v in obj if not _empty(cv := _clean(v))]
    # scalar NaN / NaT FIRST: pd.NaT is a datetime subclass whose .isoformat() is the string "NaT".
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(obj, (_dt.datetime, _dt.date)):
        return obj.isoformat()
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):  # numpy scalar
        try:
            return obj.item()
        except Exception:
            return obj
    return obj


def _row_to_resource(row: dict) -> dict:
    res = {k: v for k, v in row.items() if k not in _HELPER_COLS}
    res["id"] = str(res["id"])
    return _clean(res)


_thread_local = threading.local()


def _session() -> requests.Session:
    """One pooled requests.Session per worker thread (connection reuse, no cross-thread sharing)."""
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4)
        s.mount("http://", adapter)
        _thread_local.session = s
    return s


def load_fhir_to_hapi(base_url, subject_ids, bundle_size=None, timeout=120,
                      workers=None, progress=True):
    """Reconstruct cohort FHIR resources from the parquet cache and PUT them into HAPI.

    Bundles are posted concurrently from a worker pool (HAPI tolerates concurrent writers; referential
    integrity is off at write time so order is irrelevant). Defaults come from the CSDB_FHIR_* env."""
    bundle_size = bundle_size or FHIR_BUNDLE_SIZE
    workers = workers or FHIR_PUT_WORKERS
    con = db.fhir_conn(subject_ids)
    counts = {}
    for rtype in db.FHIR_RESOURCES:        # Patient first, then children
        rows = con.execute(f"SELECT * FROM {rtype}").df().to_dict("records")
        resources = [_row_to_resource(r) for r in rows]
        counts[rtype] = _put_bundles(base_url, resources, bundle_size, timeout, workers,
                                     label=rtype if progress else None)
    con.close()
    return counts


def _put_one_bundle(base_url, chunk, timeout):
    """Post a single transaction bundle, with bounded retry on transient HAPI/network errors.
    Returns the number of entries HAPI accepted (2xx)."""
    bundle = {
        "resourceType": "Bundle", "type": "transaction",
        "entry": [{"fullUrl": f"{r['resourceType']}/{r['id']}",
                   "resource": r,
                   "request": {"method": "PUT", "url": f"{r['resourceType']}/{r['id']}"}}
                  for r in chunk],
    }
    last = None
    for attempt in range(FHIR_PUT_RETRIES):
        try:
            resp = _session().post(base_url, json=bundle,
                                   headers={"Content-Type": "application/fhir+json"}, timeout=timeout)
            if resp.status_code >= 500:        # transient server-side: back off and retry
                raise requests.HTTPError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            return sum(1 for e in resp.json().get("entry", [])
                       if str(e.get("response", {}).get("status", "")).startswith(("200", "201")))
        except Exception as e:                 # noqa: BLE001 (retry any transient failure)
            last = e
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"bundle failed after {FHIR_PUT_RETRIES} attempts: {last}")


def _put_bundles(base_url, resources, bundle_size, timeout, workers=1, label=None):
    chunks = [resources[i:i + bundle_size] for i in range(0, len(resources), bundle_size)]
    if not chunks:
        return 0
    ok = 0
    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_put_one_bundle, base_url, c, timeout) for c in chunks]
        for f in as_completed(futs):
            ok += f.result()
            done += 1
            if label and (done % 50 == 0 or done == len(chunks)):
                rate = ok / max(time.time() - t0, 1e-6)
                print(f"  [fhir-load {label}] {done}/{len(chunks)} bundles, "
                      f"{ok} resources, {rate:.0f}/s", flush=True)
    return ok


def load_all(pg, hapi, subject_ids):
    return {
        "raw": load_raw_to_postgres(pg, subject_ids),
        "omop": load_omop_to_postgres(pg, subject_ids),
        "fhir": load_fhir_to_hapi(hapi.base_url, subject_ids),
    }
