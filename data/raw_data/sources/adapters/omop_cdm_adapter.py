"""OMOP CDM (concept) adapter — the OMOP standard queried the idiomatic OHDSI/ATLAS way: cohorts are
defined by STANDARD concept_id (resolve the clinical term -> a standard concept -> expand descendants via
concept_ancestor -> match the *_concept_id column). This is the headline OMOP arm; it is paired with the
omop_cdm ground truth, which is concept-defined.

Design principle (2026-06-25, updated): the GT for each standard must reflect the SAME idiomatic query the
agent is taught, so the score isolates "can the agent write+run the standard's competent query" rather than
"did it guess undocumented logic". The omop_cdm GT (cross_standard_omop_cdm.dx_cdm_sql) restricts to genuine
ICD diagnoses via a condition_source_concept_id -> ICD9CM/ICD10CM source filter (MIMIC's ETL writes non-ICD
chart rows into condition_occurrence) and matches a curated concept set without blanket descendant expansion.
This idiom text now TEACHES that same competent query (source filter + match mapped concepts, no over-expand),
so a competent agent can reproduce the GT. (Earlier this arm taught the pure-naive ATLAS idiom and measured the
gap to the cleaned gold; that is a different question than "which standard best supports agentic retrieval",
so the idiom was aligned to the GT.) Help level varies by config (baseline=description ... oracle=exact codes).
"""
from __future__ import annotations

from sources.adapters.sql_base import SqlAdapter

OMOP_CDM_SCHEMA = """\
MIMIC-IV in the OMOP CDM (PostgreSQL), scoped to the cohort. Patient MIMIC id = person.person_source_value
(string subject_id); internal key person.person_id. In OMOP every clinical row carries a STANDARD *_concept_id
(SNOMED for conditions, LOINC for labs); query by these standard concepts, the way the OHDSI ATLAS tool does.

Tables:
- person(person_id, person_source_value [=subject_id], gender_concept_id, gender_source_value ['F'/'M'], year_of_birth)
- condition_occurrence(person_id, condition_concept_id [standard SNOMED], condition_source_value [ICD], condition_start_datetime, visit_occurrence_id)
- measurement(person_id, measurement_concept_id [standard LOINC], measurement_source_value [MIMIC itemid], value_as_number, measurement_datetime)
- procedure_occurrence(person_id, procedure_concept_id [standard], procedure_source_value, procedure_date)
- visit_occurrence(person_id, visit_occurrence_id, visit_source_value, visit_start_datetime); death(person_id, death_date)
- concept(concept_id, concept_name, domain_id, vocabulary_id, standard_concept ['S'=standard], concept_code)
- concept_ancestor(ancestor_concept_id, descendant_concept_id); concept_relationship(concept_id_1, concept_id_2, relationship_id)

THE OMOP CDM CONCEPT IDIOM — use for every cohort / "which patients have condition/lab X" question:
1. Resolve the term to the STANDARD concept(s) for the phenotype (the standard concepts its ICD codes map to,
   or by name): SELECT concept_id FROM concept WHERE standard_concept='S' AND domain_id='Condition' AND lower(concept_name) LIKE '%heart failure%';
2. Match condition_concept_id to those standard concepts. They are already at the phenotype's grain, so do NOT
   blanket-expand concept_ancestor descendants (that over-captures unrelated subtypes); expand only for a
   deliberately broad category.
3. SOURCE-DOMAIN FILTER (required for correct counts): MIMIC's ETL also writes non-ICD (e.g. chart-derived) rows
   into condition_occurrence, so restrict to genuine ICD diagnoses by joining the SOURCE concept:
   JOIN concept sv ON co.condition_source_concept_id=sv.concept_id AND sv.vocabulary_id IN ('ICD9CM','ICD10CM').
4. Labs: filter measurement_concept_id to the standard LOINC concept and threshold value_as_number.
   Procedures: match procedure_concept_id with the source filter vocabulary_id IN ('ICD9Proc','ICD10PCS').

For EXTRACTION ("LIST the conditions/labs/procedures/codes FOR these patients") return the *_source_value
column directly (it holds the original MIMIC code) — concept resolution is for cohort selection, not listing.

Facts: gender 8507=M, 8532=F. condition_source_value = ICD (no dots). Labs are hospital itemids 50000-59999.
hadm_id = split_part(visit_source_value,'|',2) where it matches '^[0-9]{8}$'.
Example (heart-failure cohort): SELECT DISTINCT p.person_source_value FROM person p
JOIN condition_occurrence co ON p.person_id=co.person_id
JOIN concept sv ON co.condition_source_concept_id=sv.concept_id AND sv.vocabulary_id IN ('ICD9CM','ICD10CM')
WHERE co.condition_concept_id IN
  (SELECT concept_id FROM concept WHERE standard_concept='S' AND domain_id='Condition' AND lower(concept_name) LIKE '%heart failure%');"""


class OmopCdmAdapter(SqlAdapter):
    name = "omop_cdm"

    def schema_prompt(self) -> str:
        return OMOP_CDM_SCHEMA
