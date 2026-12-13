"""T2 = interface / usage-doc RAG for the cross-standard benchmark (the "standard_docs" arm).

A small, FROZEN corpus of *usage* documentation per surface: how to express the idiom beyond the bare
schema. Per question we retrieve the snippets whose trigger keywords appear in the question and inject them.
This is the lightweight, lexical form of schema/usage RAG (RASL / SchemaRAG); it adds incremental how-to
guidance, not a re-statement of the schema. The corpus is logged and NOT tuned to results.

Design goal (2026-06-26): the documentation must be COMPARABLE across all five standards -- each surface gets
usage docs of matching depth covering (1) the core retrieval idiom, (2) how that standard does a JOIN /
cross-resource ASSEMBLY (the crux that separates SQL from REST), and (3) a short resource/table reference.
For FHIR-REST this now includes the server-side join mechanisms a real engineer uses instead of pulling
everything client-side: _has (reverse chaining), _revinclude / _include, and chained search params -- the
exact knowledge whose absence makes a naive REST agent fall back to slow, error-prone client assembly. This
lets the benchmark separate FHIR's *interface* limits from a mere *documentation* gap.

Surface classes (each snippet lists the classes it applies to):
  sql       -> raw, omop_source            (plain relational SQL)
  omop_cdm  -> omop_cdm                     (OMOP standard-concept SQL workflow)
  fhir_sql  -> fhir_sql                     (SQL over FHIR-derived relational VIEWS -- NOT REST)
  fhir      -> fhir                         (FHIR REST search)
  anysql    -> raw, omop_source, omop_cdm, fhir_sql   (idioms common to every SQL surface)

retrieve(surface, question) -> str | None  (the doc block to append, or None if nothing matches).
"""
from __future__ import annotations

import re

# (trigger keywords, applicable surface-classes, doc snippet). A snippet fires if any trigger word is in the
# question (case-insensitive). Snippets are short; retrieve() caps how many are injected (bloat is a measured
# risk -- vocabulary-RAG over-injection previously HURT omop_cdm/fhir_sql).
_DOCS = [
    # ---------------------------------------------------------------- FHIR REST: core search idioms
    (["diagnos", "condition", "have", "cohort", "with"], ["fhir"],
     "FHIR usage (find cohort by diagnosis): GET /Condition?code=<code> (repeat code comma-OR for a value "
     "set); page with _count and follow Bundle.link[relation=next]; collect Condition.subject and resolve to "
     "Patient.identifier (the MIMIC subject_id). Token search is EXACT/dot-stripped (99591, not 995.91)."),
    (["lab", "measurement", "value", "result", "abnormal", ">", "<", "above", "below", "threshold"], ["fhir"],
     "FHIR usage (labs): labs are Observation (category=laboratory); code = Observation.code.coding.code "
     "(MIMIC itemid). Numeric filter: GET /Observation?code=<itemid>&value-quantity=gt<thr> (gt/lt/ge/le). "
     "MIMIC-FHIR has no Observation.interpretation, so for 'abnormal' fetch referenceRange and compare "
     "valueQuantity.value to referenceRange.low/high client-side."),
    (["recent", "latest", "most recent", "last"], ["fhir"],
     "FHIR usage: _sort=-date returns most-recent first; add _count=1 for just the latest value."),
    (["within", "hours", "days", "window", "during", "admission", "first", "encounter"], ["fhir"],
     "FHIR usage (time/encounter scope): date=ge<t0>&date=lt<t1> on effectiveDateTime; scope to a visit with "
     "&encounter=Encounter/<id>; the first/most-recent Encounter is by Encounter.period.start."),
    # ---------------------------------------------------------------- FHIR REST: SERVER-SIDE JOIN mechanisms
    # (the knowledge gap -- these collapse multi-hop client assembly into one server-side call)
    (["have", "cohort", "with", "diagnos", "condition", "and", "both", "who"], ["fhir"],
     "FHIR JOIN via _has (reverse chaining): instead of fetching Conditions then re-querying per patient, "
     "filter patients server-side by a property of a resource that REFERENCES them: "
     "GET /Patient?_has:Condition:subject:code=99591 returns exactly the patients who have that condition. "
     "Chain a second criterion by adding another _has, e.g. "
     "&_has:Observation:subject:code=50912 -- the server intersects them, no client join needed."),
    (["extract", "all", "their", "records", "report", "dossier", "list", "and", "demographic", "procedure"],
     ["fhir"],
     "FHIR JOIN via _revinclude/_include: pull a resource together with the related resources in ONE response. "
     "GET /Patient?_id=<uuid>&_revinclude=Condition:subject&_revinclude=Observation:subject returns the Patient "
     "AND its Conditions/Observations in one Bundle. _include pulls the referenced resource the other way "
     "(e.g. /Observation?...&_include=Observation:subject adds each Patient)."),
    (["for patient", "this patient", "subject", "their", "value", "lab"], ["fhir"],
     "FHIR chained search: filter a child by a parent's field in one call -- "
     "GET /Observation?subject:Patient.identifier=<subject_id>&code=<itemid> finds that patient's labs without "
     "first resolving the Patient UUID. Use _elements=subject,code,valueQuantity to trim the payload."),
    # ---------------------------------------------------------------- FHIR REST: resource reference
    (["resource", "patient", "condition", "observation", "encounter", "procedure", "fhir"], ["fhir"],
     "FHIR resources (MIMIC profile): Patient(identifier[].value=subject_id), "
     "Condition(code=ICD dot-stripped, subject->Patient), Observation(code=itemid, valueQuantity.value, "
     "referenceRange[].low/high, effectiveDateTime, subject->Patient), Encounter(period.start/end, "
     "identifier=hadm_id), Procedure(code=ICD-proc, subject->Patient). Children reference Patient/<uuid>; map "
     "uuid back via Patient.identifier."),
    # ---------------------------------------------------------------- SQL-on-FHIR (relational VIEWS, not REST)
    (["diagnos", "condition", "have", "cohort", "with", "lab", "measurement", "value"], ["fhir_sql"],
     "SQL-on-FHIR usage: the FHIR data is exposed as flat relational views (one row per resource, code columns "
     "dot-stripped). Join across views on the subject_id column with ordinary SQL -- no REST, no pagination. "
     "E.g. join the condition view to the observation view on subject_id and filter both code columns."),
    # ---------------------------------------------------------------- OMOP standard-concept workflow
    (["have", "diagnos", "condition", "cohort", "with"], ["omop_cdm"],
     "OMOP concept-set workflow: (1) SELECT concept_id FROM concept WHERE standard_concept='S' AND "
     "domain_id='Condition' AND lower(concept_name) LIKE '%<term>%'; (2) match condition_concept_id to the "
     "curated concept set (descendants via concept_ancestor only when the phenotype needs them); (3) restrict "
     "to ICD-sourced rows: JOIN concept sv ON condition_source_concept_id=sv.concept_id AND "
     "sv.vocabulary_id IN ('ICD9CM','ICD10CM'); (4) join person to get person_source_value."),
    (["lab", "measurement", "creatinine", "potassium", "sodium", "hemoglobin", "lactate", "troponin", "hba1c",
      "value", "abnormal"], ["omop_cdm"],
     "OMOP labs: resolve the LOINC standard measurement concept (domain_id='Measurement') the same way; filter "
     "measurement_concept_id IN (<ids>) AND value_as_number <op> <thr>; 'abnormal' = value_as_number < range_low "
     "OR > range_high."),
    # ---------------------------------------------------------------- generic SQL idioms (every SQL surface)
    (["how many", "number of", "count", "distinct"], ["anysql"],
     "SQL usage: counts use COUNT(*) / COUNT(DISTINCT col); 'distinct conditions across the cohort' is "
     "COUNT(DISTINCT code) over the cohort's rows."),
    (["most frequent", "top", "ranked", "common"], ["anysql"],
     "SQL usage: top-N by patient count = SELECT code, COUNT(DISTINCT subject) c ... GROUP BY code ORDER BY "
     "c DESC, code LIMIT 10 (row order is the ranking)."),
    (["within", "hours", "rise", "increase", "48", "sequence", "readmit", "readmission"], ["anysql"],
     "SQL usage: temporal/sequence criteria use a self-join on the timestamp (b.time > a.time AND "
     "b.time <= a.time + INTERVAL '48 hour') or LEAD() OVER (PARTITION BY subject ORDER BY time)."),
    (["3 or more", "at least", ">=", "admissions", "high utilization"], ["anysql"],
     "SQL usage: aggregation-with-condition = GROUP BY subject HAVING COUNT(...) >= k. Join cohort criteria as "
     "separate sub-selects intersected on subject_id."),
]

# surface -> the classes whose snippets it may receive
_CLASSES = {
    "raw":         {"sql", "anysql"},
    "omop_source": {"sql", "anysql"},
    "omop_cdm":    {"omop_cdm", "anysql"},
    "fhir_sql":    {"fhir_sql", "anysql"},
    "fhir":        {"fhir"},
}


def retrieve(surface, question, max_snippets=3):
    q = question.lower()
    classes = _CLASSES.get(surface, {"anysql"})
    hits = []
    for triggers, surfaces, doc in _DOCS:
        if not (classes & set(surfaces)):
            continue
        if any(re.search(re.escape(t), q) for t in triggers):
            hits.append(doc)
    if not hits:
        return None
    seen, out = set(), []
    for d in hits:
        if d not in seen:
            seen.add(d); out.append(d)
        if len(out) >= max_snippets:
            break
    return "Relevant usage documentation:\n- " + "\n- ".join(out)
