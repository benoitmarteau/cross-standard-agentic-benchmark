"""Agent-facing adapters for the Synthea live stack: raw/omop = SQL over Postgres (reuse SqlAdapter),
fhir = REST over HAPI (reuse FhirAdapter) — same interfaces as the MIMIC arm, Synthea-native schemas.
"""
from __future__ import annotations

from sources.adapters.sql_base import SqlAdapter
from sources.adapters.fhir_adapter import FhirAdapter

SYN_RAW_SCHEMA = """\
You are querying a synthetic EHR (Synthea) as flat relational tables in PostgreSQL. The patient is
identified by a UUID string `id`. Tables are scoped to the cohort. Codes are standard vocabularies.

Tables and key columns:
- patients(id [uuid], gender ['M'/'F'], birthdate, deathdate [NULL/'' if alive])
- conditions(patient [-> patients.id], code [SNOMED code, text], description, start, stop)
- encounters(id, patient, encounterclass ['inpatient'/'ambulatory'/'emergency'/...], code, description, start, stop)
- observations(patient, encounter, code [LOINC code, text], description, value [text], units,
               type ['numeric'/'text'], category ['laboratory'/'vital-signs'/...], date)
Notes:
- Distinct conditions = COUNT(DISTINCT code) in `conditions`. Distinct encounters = COUNT(DISTINCT id).
- Lab values are in `observations` with type='numeric' and category='laboratory'; cast value to numeric.
- Most recent value: ORDER BY date DESC LIMIT 1.
Example: SELECT gender FROM patients WHERE id = '...';"""

SYN_OMOP_SCHEMA = """\
You are querying a synthetic EHR (Synthea) in the OMOP CDM (PostgreSQL). The patient's source id (a
UUID) is `person.person_source_value`; the internal key is `person.person_id`. Cohort-scoped.

Tables and key columns:
- person(person_id, person_source_value [= patient UUID], gender_concept_id, gender_source_value ['M'/'F'], year_of_birth)
- concept(concept_id, concept_name, vocabulary_id, concept_code)
- condition_occurrence(person_id, condition_concept_id, condition_source_value [SNOMED code], condition_start_date)
- measurement(person_id, measurement_concept_id, measurement_source_value [LOINC code], value_as_number,
              measurement_datetime, category)
- visit_occurrence(person_id, visit_occurrence_id, visit_concept_id, visit_start_datetime)
- death(person_id, death_date)
Notes:
- Resolve the patient: SELECT person_id FROM person WHERE person_source_value = '<uuid>'.
- gender_concept_id 8507=MALE, 8532=FEMALE (or read gender_source_value).
- Distinct conditions = COUNT(DISTINCT condition_source_value); distinct visits = COUNT(DISTINCT visit_occurrence_id).
- Labs: measurement where category='laboratory'; value_as_number is the numeric result; ORDER BY measurement_datetime DESC.
Example: SELECT gender_source_value FROM person WHERE person_source_value = '...';"""

SYN_FHIR_SCHEMA = """\
You are querying a live HAPI FHIR (R4) server holding synthetic (Synthea) patients. Provide each
"query" as a FHIR search STRING  ResourceType?param=value&param=value.

Resource types: Patient, Encounter, Condition, Observation. Patient.identifier[].value is the
patient UUID; child resources reference the patient via subject.
Key fields: Patient.gender, Patient.deceasedDateTime; Condition.code.coding[].code (SNOMED);
Observation.code.coding[].code (LOINC), Observation.valueQuantity.value, Observation.category,
Observation.effectiveDateTime; Encounter.class.
Standard search works:
1. Find the patient:   Patient?identifier=<uuid>            -> read Patient.id (server id).
2. Their records:      Condition?subject=Patient/<id>
   Observation?subject=Patient/<id>&code=<loinc>&_sort=-date&_count=1
Use &_summary=count for counts; &_count/&_offset to page; &_sort=-date for most-recent first."""


class SyntheaRawAdapter(SqlAdapter):
    name = "raw"
    def schema_prompt(self):
        return SYN_RAW_SCHEMA


class SyntheaOmopAdapter(SqlAdapter):
    name = "omop"
    def schema_prompt(self):
        return SYN_OMOP_SCHEMA


class SyntheaFhirAdapter(FhirAdapter):
    name = "fhir"
    def schema_prompt(self):
        return SYN_FHIR_SCHEMA
