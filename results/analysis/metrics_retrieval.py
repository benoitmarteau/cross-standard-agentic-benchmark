"""Set-based scoring for retrieval tasks: the agent returns a SET of ids; we score precision/recall/F1
against the GT of its OWN format (gt_retrieval.py). Also classifies the retrieval outcome.

Key normalization: subject_id/itemid keys are integers; ICD-code keys are dot-stripped upper strings.
"""
from __future__ import annotations

import re

from core.oracle import norm_icd
from core.parsing import is_abstention

_INT = re.compile(r"-?\d+")


def to_id_set(answer, key: str) -> set:
    """Coerce an agent's final answer (list / dict / string) into a set of normalized ids."""
    if answer is None:
        return set()
    items = answer
    if isinstance(answer, dict):                 # e.g. {"subject_ids": [...]}
        items = next((v for v in answer.values() if isinstance(v, list)), list(answer.values()))
    if isinstance(items, (str, int, float)):
        items = [items]
    out = set()
    for it in (items or []):
        if key == "icd":
            # a string item may be one code, or several comma/space-separated codes
            for tok in re.split(r"[,\s]+", str(it).strip()):
                if tok:
                    out.add(norm_icd(tok))
        elif isinstance(it, (int, float)):
            out.add(int(it))
        else:  # string -> extract ALL integer ids it contains
            out.update(int(x) for x in _INT.findall(str(it)))
    return out


def prf(pred: set, gold: set) -> dict:
    if not gold:                                  # empty GT: correct iff agent also returns empty
        p = r = f = 1.0 if not pred else 0.0
        return {"precision": p, "recall": r, "f1": f, "tp": 0, "n_pred": len(pred), "n_gold": 0}
    tp = len(pred & gold)
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "n_pred": len(pred), "n_gold": len(gold)}


def score_retrieval_trace(trace: dict, gt_cell: dict) -> dict:
    """trace: agent trace (final_answer = id list). gt_cell: gt_retrieval cell for (qid, format)."""
    key = gt_cell["key"]
    gold = set(to_id_set(gt_cell["gt_set"], key))
    if trace.get("abstained") or is_abstention(trace.get("final_answer")):
        scores = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0,
                  "n_pred": 0, "n_gold": len(gold), "abstained": True}
    else:
        pred = to_id_set(trace.get("final_answer"), key)
        scores = {**prf(pred, gold), "abstained": False}
    # exact-set hit = perfect retrieval
    scores["exact"] = (scores["f1"] == 1.0) and not scores["abstained"]
    return {**trace, **{f"ret_{k}": v for k, v in scores.items()},
            "gt_n": len(gold), "gt_confidence": gt_cell.get("confidence")}
