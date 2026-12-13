"""OMOP CDM adapter: agent writes SQL over the OMOP tables (same SQL engine as RAW,
different schema — this isolates the schema/representation variable while holding the
query language constant)."""
from __future__ import annotations

from sources.adapters.sql_base import SqlAdapter

# FROZEN 2026-06-11 (fairness system card, see docs/FAIRNESS.md): documents the OMOP-idiomatic concept-set
# retrieval pattern (OHDSI/ATLAS) AND the source-value fallback, giving the agent parity of OMOP
# expertise. Do NOT tune further to results.
OMOP_SCHEMA = """\
MIMIC-IV in the OMOP CDM (PostgreSQL), scoped to the cohort. Patient MIMIC id = person.person_source_value
(string subject_id); internal key person.person_id. Each clinical row has a standardized *_concept_id (query
by this) and a *_source_value (original MIMIC code).

Tables:
- person(person_id, person_source_value [=subject_id], gender_concept_id, gender_source_value ['F'/'M'], year_of_birth)
- condition_occurrence(person_id, condition_concept_id [SNOMED], condition_source_value [ICD], condition_start_datetime, visit_occurrence_id)
- measurement(person_id, measurement_concept_id [LOINC], measurement_source_value [MIMIC itemid], value_as_number, measurement_datetime)
- procedure_occurrence(person_id, procedure_concept_id, procedure_source_value, procedure_date)
- drug_exposure(person_id, drug_concept_id [RxNorm], drug_source_value, drug_exposure_start_datetime)
- visit_occurrence(person_id, visit_occurrence_id, visit_source_value, visit_start_datetime); death(person_id, death_date)
- concept(concept_id, concept_name, domain_id, standard_concept ['S'=standard], concept_code)
- concept_ancestor(ancestor_concept_id, descendant_concept_id); concept_relationship(concept_id_1, concept_id_2, relationship_id)

CHOOSE THE KEY BY TASK:
- COHORT / criteria ("which patients HAVE condition/lab X"): use CONCEPT SETS — (1) resolve X to a
  standard concept [SELECT concept_id FROM concept WHERE standard_concept='S' AND domain_id='Condition'
  AND lower(concept_name) LIKE '%diabetes%']; (2) expand [... WHERE condition_concept_id IN (SELECT
  descendant_concept_id FROM concept_ancestor WHERE ancestor_concept_id=<id>)]; (3) join + filter
  person_id. One concept covers every subtype/code — no need to enumerate ICD codes by hand.
- EXTRACTION ("LIST the conditions/labs/procedures/codes FOR these patients"): query the *_source_value
  column DIRECTLY (it already holds the original MIMIC code) — do NOT resolve concepts for this.
  e.g. SELECT DISTINCT p.person_source_value, c.condition_source_value FROM person p JOIN
  condition_occurrence c ON p.person_id=c.person_id WHERE p.person_source_value IN (...).

Source-value facts (used for extraction, and as the codes themselves):
- gender 8507=M, 8532=F. condition_source_value = ICD (no dots); condition_occurrence is diagnoses-only.
- Labs: measurement mixes hospital labs (itemid 50000-59999, non-null value_as_number) and ICU vitals (itemid>=220000) -> filter to 50000-59999.
- Procedures: procedure_source_value = ICD codes; integers >=200000 are ICU itemids, not procedures.
- hadm_id = split_part(visit_source_value,'|',2) where it matches '^[0-9]{8}$'.
Example: SELECT DISTINCT p.person_source_value FROM person p JOIN condition_occurrence c ON p.person_id=c.person_id
WHERE c.condition_concept_id IN (SELECT descendant_concept_id FROM concept_ancestor WHERE ancestor_concept_id=201826);"""


class OmopAdapter(SqlAdapter):
    name = "omop"

    def schema_prompt(self) -> str:
        return OMOP_SCHEMA
