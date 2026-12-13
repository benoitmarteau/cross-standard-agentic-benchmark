"""RAW MIMIC-IV adapter: agent writes SQL over the flat hosp tables (PostgreSQL)."""
from __future__ import annotations

from sources.adapters.sql_base import SqlAdapter

RAW_SCHEMA = """\
You are querying RAW MIMIC-IV (flat relational tables) in a PostgreSQL database.
The patient is identified by `subject_id`. Tables are already scoped to the cohort.

Tables and key columns:
- patients(subject_id, gender ['F'/'M'], anchor_age, anchor_year, dod [date of death, NULL if alive])
- admissions(subject_id, hadm_id, admittime, dischtime, admission_type, hospital_expire_flag)
- diagnoses_icd(subject_id, hadm_id, seq_num, icd_code [string, no dots], icd_version [9 or 10])
- d_icd_diagnoses(icd_code, icd_version, long_title)
- labevents(subject_id, hadm_id, itemid, charttime, value, valuenum [numeric value], valueuom)
- procedures_icd(subject_id, hadm_id, icd_code [procedure ICD, no dots], icd_version)
- d_labitems(itemid, label, fluid, category)
- d_icd_procedures(icd_code, icd_version, long_title)

Notes:
- One row in `admissions` per hospital admission (count distinct hadm_id for admissions).
- `valuenum` is NULL for non-numeric labs; filter it out for numeric questions.
- Use ORDER BY charttime DESC LIMIT 1 for the most-recent lab value.
Example: SELECT gender FROM patients WHERE subject_id = 10000032;"""


class RawAdapter(SqlAdapter):
    name = "raw"

    def schema_prompt(self) -> str:
        return RAW_SCHEMA
