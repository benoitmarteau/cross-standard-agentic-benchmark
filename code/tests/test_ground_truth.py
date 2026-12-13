"""Ground-truth values (RAW oracle) for the hand-verified reference patient."""
from gtbuild.ground_truth import canonical_answer, pick_lab_itemid

REFERENCE = 10000032


def test_reference_gold_values(conns):
    raw = conns["raw"]
    assert canonical_answer(raw, "patient_gender", REFERENCE, {}) == "F"
    assert canonical_answer(raw, "patient_deceased", REFERENCE, {}) is True
    assert canonical_answer(raw, "count_distinct_dx", REFERENCE, {}) == 21
    assert canonical_answer(raw, "count_admissions", REFERENCE, {}) == 4


def test_pick_lab_and_value(conns):
    raw = conns["raw"]
    itemid, label = pick_lab_itemid(raw, REFERENCE)
    assert itemid == 50912 and label == "Creatinine"
    val = canonical_answer(raw, "most_recent_lab_value", REFERENCE,
                           {"itemid": itemid, "lab_label": label})
    assert abs(float(val) - 0.8) < 1e-6
