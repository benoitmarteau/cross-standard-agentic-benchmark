"""OMOP CDM (source) adapter — the OMOP database queried the NON-idiomatic way, by string-matching the
original code preserved in the *_source_value columns (no concept resolution). This is the attribution
ablation: same OMOP schema as omop_cdm, but the cohort is defined by source codes, so it isolates the
concept-query burden from the schema. Paired with the omop_source ground truth (source-value cohorts).

Fairness note (docs/FAIRNESS.md): this prompt deliberately withholds the concept idiom and teaches only the
source-value path, because that is exactly the arm it defines. Logged for review; do not tune to results.
"""
from __future__ import annotations

from sources.adapters.sql_base import SqlAdapter

OMOP_SOURCE_SCHEMA = """\
MIMIC-IV in the OMOP CDM (PostgreSQL), scoped to the cohort, queried by the ORIGINAL source codes (not standard
concepts). Patient MIMIC id = person.person_source_value (string subject_id); internal key person.person_id.
Each clinical row keeps its original MIMIC code in a *_source_value column.

Tables:
- person(person_id, person_source_value [=subject_id], gender_source_value ['F'/'M'], year_of_birth)
- condition_occurrence(person_id, condition_source_value [ICD code, no dots; diagnoses only], condition_start_datetime, visit_occurrence_id)
- measurement(person_id, measurement_source_value [MIMIC itemid], value_as_number, measurement_datetime)
- procedure_occurrence(person_id, procedure_source_value [ICD procedure code], procedure_date)
- visit_occurrence(person_id, visit_source_value, visit_start_datetime); death(person_id, death_date)

Match cohorts and extract records by string-matching these *_source_value columns against ICD codes / itemids,
exactly as you would the raw MIMIC tables. Do NOT use concept_id or the concept tables.
Facts: gender_source_value 'F'/'M'. condition_source_value is the dot-stripped ICD code. Labs are itemids
50000-59999 (filter value_as_number IS NOT NULL). hadm_id = split_part(visit_source_value,'|',2) where it
matches '^[0-9]{8}$'.
Example (heart-failure cohort): SELECT DISTINCT p.person_source_value FROM person p
JOIN condition_occurrence c ON p.person_id=c.person_id
WHERE upper(replace(c.condition_source_value,'.','')) LIKE '428%' OR upper(replace(c.condition_source_value,'.','')) LIKE 'I50%';"""


class OmopSourceAdapter(SqlAdapter):
    name = "omop_source"

    def schema_prompt(self) -> str:
        return OMOP_SOURCE_SCHEMA
