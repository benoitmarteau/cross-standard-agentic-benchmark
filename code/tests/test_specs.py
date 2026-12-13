"""Spec solvers: per-format reference answers agree on the hand-verified reference patient
(3-way cross-format agreement is the triangulation that validates GT correctness)."""
from gtbuild import specs
from core.oracle import values_equal

REF = 10000032
# templates expected to AGREE across all 3 formats for this patient (hand-verified in AUDIT).
# patient_deceased is intentionally excluded: it's a known divergence (OMOP death table empty) —
# asserted separately below.
CLEAN = ["patient_gender", "count_distinct_dx", "count_admissions",
         "most_recent_lab_value", "recent_lab_in_longest_admission", "longest_admission_los_hours"]


def test_reference_solver_cross_format_agreement(conns):
    raw = conns["raw"]
    for tname in CLEAN:
        tmpl = specs.TEMPLATES[tname]
        params = tmpl.params_fn(raw, REF) if tmpl.params_fn else {}
        vals = {}
        for f in ("raw", "omop", "fhir"):
            try:
                vals[f] = tmpl.solve[f](conns[f], REF, params).value
            except specs.Uncomputable:
                pass
        assert len(vals) >= 2, f"{tname}: <2 formats computable for reference patient: {vals}"
        ref = next(iter(vals.values()))
        assert all(values_equal(v, ref, tmpl.answer_type, tmpl.tolerance) for v in vals.values()), \
            f"{tname}: formats disagree on reference patient: {vals}"


def test_deceased_known_divergence(conns):
    # 10000032 died; RAW & FHIR record it, OMOP death table does not -> a real GT divergence.
    s = specs.TEMPLATES["patient_deceased"].solve
    assert s["raw"](conns["raw"], REF, {}).value is True
    assert s["fhir"](conns["fhir"], REF, {}).value is True
    assert s["omop"](conns["omop"], REF, {}).value is False


def test_reference_known_values(conns):
    raw = conns["raw"]
    g = specs.TEMPLATES["patient_gender"].solve["raw"](raw, REF, {})
    assert g.value == "F"
    dx = specs.TEMPLATES["count_distinct_dx"].solve["raw"](raw, REF, {})
    assert dx.value == 21 and len(dx.evidence_ids) == 21
    p = specs.TEMPLATES["recent_lab_in_longest_admission"].params_fn(raw, REF)
    lab = specs.TEMPLATES["recent_lab_in_longest_admission"].solve["raw"](raw, REF, p)
    assert abs(lab.value - 0.4) < 1e-6   # creatinine during longest admission (verified)
