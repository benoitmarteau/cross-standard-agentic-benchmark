"""Single source of truth for benchmark paths. Override any path via CSDB_* environment variables.

Layout convention:
  data/GT/        = generated ground-truth artifacts (not distributed; built locally from credentialed data)
  data/raw_data/  = standard-specific adapters and local MIMIC-IV / OMOP / FHIR / Synthea inputs
  results/        = per-track evaluation traces and aggregate summaries
"""
from __future__ import annotations

import os
from pathlib import Path

# ---- Project Root ----
PROJECT = Path(os.environ.get("CSDB_PROJECT_ROOT", Path(__file__).resolve().parents[2]))

# ---- Curated Ground Truth (generated locally; never committed) ----
DATA = PROJECT / "data"
GT_DIR = DATA / "GT"
CROSS_STANDARD_GT_DIR = GT_DIR / "cross_standard"
CROSS_STANDARD_GT_JSONL = CROSS_STANDARD_GT_DIR / "gt.jsonl"

# ---- Source Data Directories ----
RAW_DATA = DATA / "raw_data"
COHORT_PARQUET = RAW_DATA / "cohort.parquet"
EXTERNAL = RAW_DATA / "external"

# ---- Experiment Output Root ----
RESULTS = PROJECT / "results" / "pilot"
TRACES = RESULTS
AGG = RESULTS / "agg"
QUESTIONS_JSONL = RESULTS / "questions.jsonl"
GT_JSONL = RESULTS / "gt.jsonl"
GT_FIDELITY = RESULTS / "gt_fidelity.json"

# ---- RAW MIMIC-IV (v3.1 gzip CSV; PhysioNet credentialed access) ----
RAW_HOSP = Path(os.environ.get("CSDB_MIMIC_HOSP_DIR", RAW_DATA / "mimiciv" / "3.1" / "hosp"))
RAW_ICU = Path(os.environ.get("CSDB_MIMIC_ICU_DIR", RAW_DATA / "mimiciv" / "3.1" / "icu"))

# ---- OMOP CDM (multi-part Parquet, glob per table) ----
OMOP_DIR = Path(os.environ.get("CSDB_OMOP_DIR", RAW_DATA / "mimic_omop"))

# ---- FHIR R4 (NDJSON / Parquet per resource; MIMIC-IV-on-FHIR) ----
FHIR_DIR = Path(os.environ.get("CSDB_MIMIC_FHIR_DIR", RAW_DATA / "mimic-iv-fhir" / "2.1" / "fhir"))

# ---- Synthea Synthetic Track (open synthetic cohorts: CSV, FHIR, OMOP) ----
SYNTHEA_ROOT = Path(os.environ.get("CSDB_SYNTHEA_ROOT", RAW_DATA / "synthea" / "output"))
SYNTHEA_CSV = SYNTHEA_ROOT / "csv"
SYNTHEA_FHIR = SYNTHEA_ROOT / "fhir"
SYNTHEA_FHIR_FLAT = SYNTHEA_ROOT / "fhir_flat"
SYNTHEA_OMOP = Path(os.environ.get("CSDB_SYNTHEA_OMOP_DIR", RAW_DATA / "synthea" / "omop"))
SYNTHEA_RESULTS = PROJECT / "results" / "synthea"

# ---- Local Model Weights Store ----
MODELS_DIR = Path(os.environ.get("CSDB_MODELS_DIR", PROJECT / "models"))


def synthea_csv(table: str) -> str:
    """Path to a Synthea native CSV table (e.g. 'patients', 'conditions', 'observations')."""
    return str(SYNTHEA_CSV / f"{table}.csv")


def synthea_omop(table: str) -> str:
    """Glob for a Synthea OMOP table Parquet file."""
    return str(SYNTHEA_OMOP / f"{table}.parquet")


def synthea_fhir_flat(resource: str) -> str:
    """Path to a flattened Synthea FHIR resource NDJSON ('patient','condition','observation','encounter')."""
    return str(SYNTHEA_FHIR_FLAT / f"{resource}.ndjson")


def raw(table: str) -> str:
    """Path to a RAW MIMIC-IV hosp table CSV (gzip)."""
    return str(RAW_HOSP / f"{table}.csv.gz")


def omop(table: str) -> str:
    """Glob for a multi-part OMOP table, usable directly in DuckDB read_parquet()."""
    return str(OMOP_DIR / f"{table}-*.parquet")


def fhir(resource: str) -> str:
    """Path to a FHIR resource NDJSON source file (e.g. 'MimicPatient')."""
    return str(FHIR_DIR / f"{resource}.ndjson.gz")
