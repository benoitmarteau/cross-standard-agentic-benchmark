"""Does the cross-standard scorer do what the paper says it does?

Every expectation below is taken from the Methods of the manuscript, not from
reading xstd_score.py, so a mismatch between prose and code shows up as a
failing test rather than as agreement by construction.

The quoted sentences are from Sec. III-B-3 ("Models and scoring") and the
failure-mode paragraph that follows it.
"""
from analysis.xstd_score import _prf, agent_set, score_trace, gt_value


def tr(**kw):
    base = dict(abstained=False, final_answer=None, is_grounded=True, steps=[])
    base.update(kw)
    return base


def row(answer_type, data, qid="q", family="f"):
    return {"qid": qid, "family": family, "answer_type": answer_type, "data": data}


# --- "We compute precision, recall, and F1 per set-answer question" ---------
def test_prf_exact_match():
    assert _prf({"a", "b"}, {"a", "b"}) == (1.0, 1.0, 1.0)


def test_prf_partial():
    p, r, f1 = _prf({"a", "x"}, {"a", "b"})      # 1 hit, 1 spurious, 1 missed
    assert (round(p, 3), round(r, 3), round(f1, 3)) == (0.5, 0.5, 0.5)


# --- "When the reference and the prediction are both empty the score is 1" --
def test_both_empty_scores_one():
    assert _prf(set(), set()) == (1.0, 1.0, 1.0)


# --- "a non-empty prediction against an empty reference scores 0" ----------
def test_nonempty_prediction_against_empty_reference_scores_zero():
    assert _prf({"a"}, set())[2] == 0.0


def test_empty_prediction_against_nonempty_reference_scores_zero():
    assert _prf(set(), {"a"})[2] == 0.0


# --- "Abstention scores 1 only when the reference set is empty" ------------
def test_abstention_on_empty_reference_scores_one():
    out = score_trace(tr(abstained=True), row("set_subjects", {"raw": []}), "raw")
    assert out["f1"] == 1.0 and out["is_correct"] is True


def test_abstention_on_nonempty_reference_scores_zero_and_is_a_refusal():
    out = score_trace(tr(abstained=True), row("set_subjects", {"raw": ["1"]}), "raw")
    assert out["f1"] == 0.0 and out["is_correct"] is False
    assert out["outcome"] == "explicit_failure"


# --- "A wrong code paired with a correct patient counts as both an extra
#      predicted pair and a missing reference pair" ------------------------
def test_wrong_code_right_patient_costs_a_false_positive_and_a_false_negative():
    gold = {"1|A419"}
    pred = agent_set([("1", "A41.0")], "set_pairs")     # right patient, wrong code
    p, r, f1 = _prf(pred, gold)
    assert p == 0.0 and r == 0.0 and f1 == 0.0


# --- "A correct unordered set matches the reference exactly" ---------------
def test_set_is_correct_only_at_f1_one():
    full = score_trace(tr(final_answer=[("1", "A419")]), row("set_pairs", {"raw": ["1|A419"]}), "raw")
    assert full["is_correct"] is True and full["outcome"] == "correct"
    part = score_trace(tr(final_answer=[("1", "A419")]),
                       row("set_pairs", {"raw": ["1|A419", "2|A419"]}), "raw")
    assert part["is_correct"] is False and 0 < part["f1"] < 1
    assert part["outcome"] == "silent_failure"


# --- "ranked answers must match the reference's ordered prefix" ------------
def test_ranked_set_correct_on_ordered_prefix_with_extra_rows():
    out = score_trace(tr(final_answer=[("A",), ("B",), ("C",)]),
                      row("ranked_set", {"raw": ["A", "B"]}), "raw")
    assert out["order_exact"] is True and out["is_correct"] is True


def test_ranked_set_wrong_order_is_not_correct():
    out = score_trace(tr(final_answer=[("B",), ("A",)]),
                      row("ranked_set", {"raw": ["A", "B"]}), "raw")
    assert out["is_correct"] is False


# --- "a fabrication contains a value that appears in no query result we
#      observed; the rest are silent failures" -----------------------------
def test_ungrounded_wrong_answer_is_a_fabrication():
    out = score_trace(tr(final_answer=[("9",)], is_grounded=False),
                      row("set_subjects", {"raw": ["1"]}), "raw")
    assert out["outcome"] == "hallucination"


def test_grounded_wrong_answer_is_a_silent_failure():
    out = score_trace(tr(final_answer=[("9",)], is_grounded=True),
                      row("set_subjects", {"raw": ["1"]}), "raw")
    assert out["outcome"] == "silent_failure"


# --- normalisation has to match the ground truth's own normalisation -------
def test_codes_are_dot_stripped_and_uppercased():
    assert agent_set([("1", "a41.9")], "set_pairs") == {"1|A419"}


def test_subject_ids_lose_a_trailing_float_zero():
    assert agent_set([("10000032.0",)], "set_subjects") == {"10000032"}


# --- SQL-on-FHIR is the interface control over the SAME FHIR resources -----
def test_sql_on_fhir_is_scored_against_the_fhir_ground_truth():
    r = row("set_subjects", {"fhir": ["1"], "raw": ["1", "2"]})
    assert gt_value(r, "fhir_sql") == ["1"]


# --- rows may arrive as tuples, lists or dicts ----------------------------
def test_dict_rows_are_read_positionally_like_tuples():
    assert agent_set([{"sid": "1", "code": "A41.9"}], "set_pairs") == {"1|A419"}
    assert agent_set([["1", "A41.9"]], "set_pairs") == {"1|A419"}
