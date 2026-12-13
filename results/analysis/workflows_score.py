"""Score agentic extraction against the EXPERT reference GT (workflows.py), for both stages:
cohort (patient-set) and extraction (record-set). Agent vs expert per format, with the reliability
taxonomy carried over to sets:

  correct          F1 == 1.0 (exactly reproduced the expert set)
  partial          0 < F1 < 1 and not abstained (incomplete/over-broad)
  silent_failure   not abstained and recall < 1 and precision high (>=0.9): confidently MISSING
                   records with no warning -> the biased-cohort harm
  hallucination    not abstained and precision < 0.5: returned many ids/codes NOT in the data
  explicit_failure abstained / no parseable set

Plus raw precision/recall/F1 for the headline tables.
"""
from __future__ import annotations

import json
import re

from configs.paths import RESULTS

WF_DIR = RESULTS.parent / "workflows"
_INT = re.compile(r"-?\d+")


def to_patient_set(answer):
    """Extract subject_ids (ints) from any agent answer shape (list, list-of-dicts, string)."""
    if answer is None:
        return set()
    out = set()
    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        elif isinstance(x, (int, float)):
            out.add(int(x))
        elif isinstance(x, str):
            for m in _INT.findall(x):
                out.add(int(m))
    walk(answer)
    return out


def _norm_code(x):
    s = str(x).upper().replace(".", "").strip()
    return s


def _maybe_int(x):
    m = re.search(r"-?\d+", str(x))
    return int(m.group()) if m else None


def to_record_set(answer, key, gold_subjects=None):
    """Extract (subject_id, code) pairs. Accepts list of [sid, code] / {subject_id,code} / dict
    {sid: [codes]}. key in {icd, itemid}. If gold_subjects is given, ORIENT each pair so the element
    that is a known cohort subject_id is the subject — robust to agents that SELECT (code, subject_id)."""
    out = set()
    def add(a, b):
        if gold_subjects is not None:                 # pick the subject by cohort membership
            ai, bi = _maybe_int(a), _maybe_int(b)
            if ai in gold_subjects:
                sid_raw, code = a, b
            elif bi in gold_subjects:
                sid_raw, code = b, a
            else:
                sid_raw, code = a, b
        else:
            sid_raw, code = a, b
        sid = _maybe_int(sid_raw)
        if sid is None:
            return
        if key == "itemid":
            c = _maybe_int(code)
            if c is not None:
                out.add((sid, c))
        else:
            c = _norm_code(code)
            if c:
                out.add((sid, c))
    if isinstance(answer, dict):
        for k, v in answer.items():
            if isinstance(v, (list, tuple)):       # {sid: [codes]}
                for c in v:
                    add(k, c)
            else:
                add(k, v)
    elif isinstance(answer, (list, tuple)):
        for item in answer:
            if isinstance(item, dict):
                sid = item.get("subject_id") or item.get("patient") or item.get("id")
                code = item.get(key) or item.get("code") or item.get("value")
                add(sid, code)
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                add(item[0], item[1])
    return out


def prf(pred, gold):
    if not gold:
        return {"precision": 1.0 if not pred else 0.0, "recall": 1.0, "f1": 1.0 if not pred else 0.0,
                "tp": 0, "n_pred": len(pred), "n_gold": 0}
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold)
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "n_pred": len(pred), "n_gold": len(gold)}


def classify(s, abstained):
    if abstained:
        return "explicit_failure"
    if s["f1"] == 1.0:
        return "correct"
    if s["precision"] < 0.5:
        return "hallucination"
    if s["recall"] < 1.0 and s["precision"] >= 0.9:
        return "silent_failure"
    return "partial"


def score_trace(trace, gt_cell):
    abst = bool(trace.get("abstained")) or trace.get("final_answer") in (None, "", "unknown")
    if gt_cell["task"] == "cohort":
        gold = set(gt_cell["gt_set"])
        pred = set() if abst else to_patient_set(trace.get("final_answer"))
    else:
        gold = {tuple([int(x[0]), (int(x[1]) if gt_cell["key"] == "itemid" else _norm_code(x[1]))])
                for x in gt_cell["gt_set"]}
        gold_subjects = {g[0] for g in gold}
        pred = set() if abst else to_record_set(trace.get("final_answer"), gt_cell["key"], gold_subjects)
    s = prf(pred, gold)
    s["outcome"] = classify(s, abst)
    s["abstained"] = abst
    return s


if __name__ == "__main__":   # quick self-test on synthetic answers vs the built GT
    cohort = [json.loads(l) for l in open(WF_DIR / "cohort_gt.jsonl") if l.strip()]
    cell = next(c for c in cohort if c["fmt"] == "raw")
    gold = cell["gt_set"]
    for name, ans in [("perfect", gold), ("half", gold[:len(gold) // 2]),
                      ("hallucinated", [9999999, 8888888]), ("abstain", "unknown")]:
        print(name, score_trace({"final_answer": ans}, cell))
