"""Technique C: retrieval-augmented few-shot (DAIL-SQL style, Gao et al. 2023).

A HELD-OUT example bank, retrieved by the question's STRUCTURAL family (DAIL selects examples by query-shape
similarity; here the family IS the shape, so retrieval is deterministic and leakage-free). All phenotypes/labs
are confirmed NOT in the 50 benchmark cohorts (appendicitis; glucose itemid 50931), so a shown example never
reveals a test cohort's codes. The cohort-shape example reuses B's appendicitis worked query; the threshold
shape adds a held-out lab example. retrieve(surface, family) returns the most structurally-similar example.
"""
from analysis.xstd_agent import FEWSHOT_DOCS   # appendicitis cohort-shape examples (held-out)

# held-out THRESHOLD-shape worked example (glucose itemid 50931, value >= 200; NOT a benchmark threshold cohort)
_THRESHOLD = {
    "raw": ("SELECT DISTINCT subject_id FROM labevents WHERE itemid=50931 AND valuenum>=200"),
    "omop_source": ("SELECT DISTINCT p.person_source_value FROM person p JOIN measurement m ON m.person_id=p.person_id "
                    "WHERE m.measurement_source_value='50931' AND m.value_as_number>=200"),
    "omop_cdm": ("SELECT DISTINCT p.person_source_value FROM person p JOIN measurement m ON m.person_id=p.person_id "
                 "WHERE m.measurement_source_value='50931' AND m.value_as_number>=200"),
    "fhir": ("GET Observation?code=50931  -> for each entry read Observation.valueQuantity.value and keep "
             "subjects whose value >= 200 (filter client-side)."),
    "fhir_sql": ("SELECT DISTINCT subject_id FROM observation WHERE code='50931' AND value>=200"),
}

# map each benchmark family to a structural shape present in the bank
_SHAPE = {
    "cohort_threshold": "threshold",
    # everything else is a cohort build/extract -> the cohort-shape example
}


def retrieve(surface, family):
    """Return the held-out worked example whose shape best matches the question's family (DAIL structural
    retrieval). Header marks it as a retrieved example for format only."""
    shape = _SHAPE.get(family, "cohort")
    if shape == "threshold":
        body = _THRESHOLD.get(surface)
        tag = "held-out lab 'glucose value >= 200'"
    else:
        body = FEWSHOT_DOCS.get(surface)
        tag = "held-out phenotype 'appendicitis'"
    if not body:
        return None
    # FEWSHOT_DOCS already carries its own header; the threshold body does not -> add one.
    if shape == "threshold":
        body = f"WORKED EXAMPLE ({tag}; format only, NOT an answer):\n{body}"
    return "RETRIEVED EXAMPLE (most structurally-similar held-out case):\n" + body
