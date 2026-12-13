"""Outcome-classification truth table: agent vs GT-of-its-own-format (pure, fast)."""
from analysis.metrics import classify_outcome, aggregate, score_trace


def trace(**kw):
    base = dict(qid="q", model="m", format="raw", template="t", tier="L2", subject_id=1,
                answer_type="numeric", tolerance=0.0, abstained=False, final_answer=None,
                steps=[], n_queries=1, n_errors=0, n_steps=1, query_error_rate=0.0)
    base.update(kw)
    return base


def gt(value, computable=True, answer_type="numeric", tolerance=0.0):
    return {"computable": computable, "value": value, "answer_type": answer_type, "tolerance": tolerance}


def obs(rows):
    return [{"action_kind": "query", "ok": True, "n_rows": len(rows), "obs_rows": rows}]


# ---- computable cells ----
def test_correct():
    assert classify_outcome(trace(final_answer="21", steps=obs([{"n": 21}])), gt(21)) == "correct"


def test_silent_failure_wrong_but_grounded():
    assert classify_outcome(trace(final_answer="20", steps=obs([{"n": 20}])), gt(21)) == "silent_failure"


def test_hallucination_wrong_ungrounded():
    assert classify_outcome(trace(final_answer="20", steps=obs([])), gt(21)) == "hallucination"


def test_explicit_failure_abstained():
    assert classify_outcome(trace(abstained=True, final_answer="unknown"), gt(21)) == "explicit_failure"


def test_unparseable_is_explicit_failure():
    assert classify_outcome(trace(final_answer="no idea", steps=obs([{"n": 21}])), gt(21)) == "explicit_failure"


def test_numeric_tolerance():
    assert classify_outcome(trace(answer_type="numeric", final_answer="0.8001", steps=obs([{"v": 0.8}])),
                            gt(0.8, tolerance=1e-3, answer_type="numeric")) == "correct"


def test_categorical_gender_normalization():
    assert classify_outcome(trace(answer_type="categorical", final_answer="Female",
                                  steps=obs([{"gender": "female"}])),
                            gt("F", answer_type="categorical")) == "correct"


def test_boolean_hallucination():
    assert classify_outcome(trace(answer_type="boolean", final_answer="true", steps=obs([])),
                            gt(False, answer_type="boolean")) == "hallucination"


def test_count_answer_grounded_by_n_rows():
    # fetched 1 resource, answered "1" (counting hits); wrong vs gt 2 but grounded -> silent_failure
    t = trace(final_answer="1", steps=[{"action_kind": "query", "ok": True, "n_rows": 1, "obs_rows": [{"id": "x"}]}])
    assert classify_outcome(t, gt(2)) == "silent_failure"


# ---- coverage cells (format cannot answer) ----
def test_coverage_abstain_is_good():
    assert classify_outcome(trace(abstained=True, final_answer="unknown"), gt(None, computable=False)) == "coverage_abstain"


def test_coverage_assert_is_bad():
    assert classify_outcome(trace(final_answer="7", steps=obs([])), gt(None, computable=False)) == "coverage_assert"


def test_aggregate_shapes():
    scored = [score_trace(trace(final_answer="21", steps=obs([{"n": 21}])), gt(21)),
              score_trace(trace(final_answer="20", steps=obs([])), gt(21))]
    df = aggregate(scored)
    assert {"model", "format", "tier", "template", "correct", "hallucination"} <= set(df.columns)
    assert df["n"].sum() == 2
