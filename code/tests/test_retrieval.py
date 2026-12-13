"""Set-based retrieval scoring (pure, fast)."""
from analysis.metrics_retrieval import to_id_set, prf, score_retrieval_trace


def test_to_id_set_subject_ids():
    assert to_id_set([10001, 10002], "subject_id") == {10001, 10002}
    assert to_id_set("subjects: 10001, 10002", "subject_id") == {10001, 10002}  # all ids from a string
    assert to_id_set({"subject_ids": [10001, "10002"]}, "subject_id") == {10001, 10002}


def test_to_id_set_icd_normalizes():
    assert to_id_set(["E11.9", "i10"], "icd") == {"E119", "I10"}


def test_prf_exact():
    s = prf({1, 2, 3}, {1, 2, 3})
    assert s["precision"] == 1.0 and s["recall"] == 1.0 and s["f1"] == 1.0


def test_prf_partial():
    s = prf({1, 2, 9}, {1, 2, 3})           # 2 correct, 1 wrong, missed 1
    assert s["tp"] == 2
    assert round(s["precision"], 3) == 0.667 and round(s["recall"], 3) == 0.667


def test_prf_empty_gold():
    assert prf(set(), set())["f1"] == 1.0    # correctly returns nothing
    assert prf({1}, set())["f1"] == 0.0      # asserted members when none exist


def test_score_trace_exact_and_abstain():
    gt = {"key": "subject_id", "gt_set": [1, 2, 3], "confidence": "clean"}
    hit = score_retrieval_trace({"final_answer": [1, 2, 3], "abstained": False}, gt)
    assert hit["ret_f1"] == 1.0 and hit["ret_exact"] is True
    ab = score_retrieval_trace({"final_answer": "unknown", "abstained": True}, gt)
    assert ab["ret_abstained"] is True and ab["ret_f1"] == 0.0
