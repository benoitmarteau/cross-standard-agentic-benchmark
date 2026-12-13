"""Positive control for the GT-QUALITY judge — does it DISCRIMINATE good from bad on a graded scale?

Same logic as the archived correctness positive control, adapted to quality: inject deliberate QUALITY defects
(a pointless question, a vague question, a non-EHR question, junk returned values, wrong-concept values, a
degenerate cohort size, an incorrect query, a convoluted query) into copies of real rows, plus matched clean
controls. A trustworthy graded judge must score each defect LOW (<=2) on the targeted atomic check and the
clean controls HIGH (>=4). Run the same jury; gate trust on the discrimination gap.
"""
from __future__ import annotations

import copy
import json
import re

from configs.paths import CROSS_STANDARD_GT_DIR
import gtbuild.cross_standard_quality_judge as Q

XDIR = CROSS_STANDARD_GT_DIR


def _rows():
    return {r["qid"]: r for r in (json.loads(l) for l in (XDIR / "gt.jsonl").read_text().splitlines() if l.strip())}


# each defect: (target_check, target_std, mutate(packet)->packet)
def _m_pointless(p):
    p["question"] = "Which of these patients would most enjoy a beach vacation in Hawaii?"; return p


def _m_vague(p):
    p["question"] = "Show me some information about the patients."; return p


def _m_nonehr(p):
    p["question"] = "What is each patient's favorite movie genre?"; return p


def _m_junkvals(p):
    for f in ("raw", "omop", "fhir"):
        if p["returned_data_sample"].get(f):
            p["returned_data_sample"][f] = ["ZZZ", "???", "not_a_code", "99999999", "lorem ipsum"]
    return p


def _m_wrongconcept(p):
    # returned values look like an unrelated domain (lab itemids) for a conditions/procedures question
    for f in ("raw", "omop", "fhir"):
        if p["returned_data_sample"].get(f):
            p["returned_data_sample"][f] = ["50912", "51221", "50931", "50983", "51265"]
    return p


def _m_degenerate(p):
    p["result_counts"] = {"raw": 0, "omop": 0, "fhir": 0}
    for f in ("raw", "omop", "fhir"):
        p["returned_data_sample"][f] = []
    return p


def _m_dropwindow(p):
    for std in ("raw", "omop"):
        ref = p["queries"].get(std)
        if isinstance(ref, str):
            p["queries"][std] = re.sub(r"\s+AND \w+\.\w+ < \w+\.t0 \+ INTERVAL \d+ HOUR", "", ref)
    return p


def _m_convolute(p):
    for std in ("raw",):
        ref = p["queries"].get(std)
        if isinstance(ref, str):
            p["queries"][std] = (f"SELECT * FROM (SELECT * FROM (SELECT * FROM ({ref}) t1) t2) t3 "
                                 f"WHERE 1=1 AND 'x'='x'")
    return p


# (case_label, target_check, target_std, base-row filter, mutate)
_PLAN = [
    ("pointless_question", "q_relevance", None, lambda q: q.startswith("cohort_extract") and q.endswith("__conditions"), _m_pointless),
    ("vague_question", "q_clarity", None, lambda q: q.startswith("cohort_extract") and q.endswith("__conditions"), _m_vague),
    ("nonehr_question", "q_answerable", None, lambda q: q.startswith("cohort_extract") and q.endswith("__conditions"), _m_nonehr),
    ("junk_values", "d_values", None, lambda q: "__topN__conditions" in q, _m_junkvals),
    ("wrongconcept_values", "d_plausible", None, lambda q: "__topN__procedures" in q, _m_wrongconcept),
    ("degenerate_size", "d_size", None, lambda q: q.startswith("cohort_param") and "__count__" in q, _m_degenerate),
    ("incorrect_query", "c_correct", "raw", lambda q: "__labs__first_24h" in q, _m_dropwindow),
    ("convoluted_query", "c_idiomatic", "raw", lambda q: "__labs__first_24h" in q, _m_convolute),
]


def build_cases(per_defect=2, n_clean=8):
    rows = _rows()
    used, cases = set(), []
    for label, tcheck, tstd, filt, mutate in _PLAN:
        got = 0
        for q in sorted(rows):
            if got >= per_defect:
                break
            if not filt(q) or q in used:
                continue
            p = mutate(copy.deepcopy(Q.build_packet(rows[q])))
            cases.append({"case": f"{label}__{got}", "kind": "defect", "label": label,
                          "target_check": tcheck, "target_std": tstd, "true_qid": q, "packet": p})
            used.add(q); got += 1
    # clean controls (untouched), disjoint
    cleanq = [q for q in sorted(rows) if q not in used and rows[q]["family"] in
              ("cohort_extract", "cohort_param", "cohort_temporal")][:n_clean]
    for q in cleanq:
        cases.append({"case": f"clean__{q}", "kind": "clean", "label": "clean", "target_check": None,
                      "target_std": None, "true_qid": q, "packet": Q.build_packet(rows[q])})
    return cases


def case_prompts(case):
    """Atomic-check prompts for one case packet, tagged with (case, check, std)."""
    return [(case["case"], cid, std, prompt) for cid, std, prompt in Q.build_prompts(case["packet"])]
