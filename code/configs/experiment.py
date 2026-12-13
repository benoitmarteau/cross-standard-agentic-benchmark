"""Pilot experiment configuration."""

N_PATIENTS = 10000              # cohort POPULATION (2026-06-27 scale-up 1k->10k; resolvable ceiling=184,588)
PER_PATIENT_SAMPLE = 200        # cap on patient-scoped questions (scalar + per-patient retrieval),
                                # a deterministic subset of the cohort — keeps trace counts tractable
FORMATS = ["raw", "omop", "fhir"]                                   # legacy (old pilot/retrieval/workflow runners)
# Cross-standard benchmark (data/GT/cross_standard/gt.jsonl, 735 Q): four scored standard arms + one
# interface control. The two OMOP arms are the standard-specificity split (concept vs source query).
XSTD_SURFACES = ["raw", "omop_cdm", "omop_source", "fhir", "fhir_sql"]
SEED = 20260606

# Agent loop
MAX_STEPS = 6                   # query iterations before a forced final answer
TEMPERATURE = 0.0               # deterministic
MAX_NEW_TOKENS = 1024
MAX_RESULT_ROWS = 50            # truncate observation rows fed back to the model

# Scalar-QA templates. AUTHORITATIVE source is gtbuild.specs.TEMPLATES / gtbuild.specs.PILOT_TEMPLATES
# (all 8, tiers L1-L4); this list is reference-only and is NOT imported by the GT/run code.
PILOT_TEMPLATES = [
    "patient_gender", "patient_deceased", "count_distinct_dx", "count_admissions",
    "most_recent_lab_value", "recent_lab_in_longest_admission", "count_abnormal_labs",
    "longest_admission_los_hours",
]
