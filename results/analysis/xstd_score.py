"""Scoring for the cross-standard benchmark (run_xstd traces vs data/GT/cross_standard/gt.jsonl).

Each trace carries the agent's final_answer (the UNCAPPED result rows of its committed final_query, or a
direct value) for one (model, surface, config, qid). We normalize that to the ground-truth key shape for the
question's answer_type and score it against gt.jsonl `data[surface]`:

  set_subjects / set_pairs / set / set_codes / ranked_set -> set precision/recall/F1 (ranked also keeps order)
  scalar                                                  -> tolerant value match
  abstain                                                 -> correct iff the agent abstained

Outcome classes (per the design): correct / silent_failure (confident wrong) / explicit_failure (abstained or
all-error) / hallucination (silent_failure whose answer values never appeared in any observation).
"""
from __future__ import annotations

import json
from functools import lru_cache

from configs.paths import CROSS_STANDARD_GT_JSONL
from core.oracle import values_equal

F1_CORRECT = 1.0          # a set answer is "correct" only at exact F1=1.0; 0<F1<1 is partial (a silent failure)
SCALAR_TOL = 0.001


# --------------------------------------------------------------- normalization ---
@lru_cache(maxsize=1 << 18)   # pure str->str; memoized: huge 10k extractions repeat the same ~codes/subjects
def _normcode_s(s: str) -> str:
    return s.replace(".", "").strip().upper()


def _normcode(x) -> str:
    """Match the GT code normalization: dot-stripped, upper, trimmed (ICD); plain string for itemids.
    str() FIRST so an unhashable cell (e.g. a list from a malformed agent query) can't crash the lru_cache
    -- it just becomes a harmless non-matching key, scoring as incorrect like any other bad answer."""
    return _normcode_s(str(x))


@lru_cache(maxsize=1 << 18)
def _normsubj_s(s: str) -> str:
    return s[:-2] if s.endswith(".0") else s          # 10000032.0 -> 10000032 (psycopg may return numeric)


def _normsubj(x) -> str:
    return _normsubj_s(str(x).strip())


def _vals(r):
    """A result row may be a tuple/list (SQL execute_full), a dict {col: val} (capped execute / FHIR), or a
    bare scalar. Return its values as a positional list so column 0/1 are accessible uniformly."""
    if isinstance(r, dict):
        return list(r.values())
    if isinstance(r, (list, tuple)):
        return list(r)
    return [r]


def _rows(ans):
    """The agent final_answer is a list of result rows (tuples/lists/dicts) from execute_full, or None/scalar."""
    return ans if isinstance(ans, list) else []


def agent_set(ans, answer_type) -> set | list:
    """Normalize the agent's answer rows to the GT key shape for this answer_type."""
    rows = [_vals(r) for r in _rows(ans)]
    if answer_type == "set_subjects":
        return {_normsubj(v[0]) for v in rows if v and v[0] is not None}
    if answer_type in ("set_pairs", "set"):
        return {f"{_normsubj(v[0])}|{_normcode(v[1])}" for v in rows if len(v) >= 2 and v[0] is not None and v[1] is not None}
    if answer_type == "set_codes":
        return {_normcode(v[0]) for v in rows if v and v[0] is not None}
    if answer_type == "ranked_set":
        return [_normcode(v[0]) for v in rows if v and v[0] is not None]
    return set()


_SIDECAR_CACHE: dict = {}        # data_path -> parsed sidecar dict (read once; many traces share a question)


def gt_value(gt_row, surface):
    # fhir_sql is the SQL-on-FHIR interface CONTROL over the SAME FHIR resources -> it has no separate GT key;
    # it is scored against the fhir ground truth (identical data, different query interface).
    key = "fhir" if surface == "fhir_sql" else surface
    d = gt_row.get("data")
    if d is None and gt_row.get("data_path"):
        dp = gt_row["data_path"]
        d = _SIDECAR_CACHE.get(dp)
        if d is None:
            d = json.loads((CROSS_STANDARD_GT_JSONL.parent / dp).read_text())
            _SIDECAR_CACHE[dp] = d
    return (d or {}).get(key)


# --------------------------------------------------------------- scoring ---------
def _prf(pred: set, gold: set):
    if not gold and not pred:
        return 1.0, 1.0, 1.0
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return p, r, f1


def _bad(trace):
    """A confident wrong answer is a HALLUCINATION if its values were never observed (trace is_grounded=False),
    else a plain SILENT_FAILURE (wrong but grounded in real query output)."""
    return "hallucination" if trace.get("is_grounded") is False else "silent_failure"


def score_trace(trace, gt_row, surface):
    """Return a dict: outcome, p, r, f1, is_correct, abstained, answer_type.
    Outcomes: correct / silent_failure / hallucination / explicit_failure."""
    at = gt_row["answer_type"]
    gold_raw = gt_value(gt_row, surface)
    abstained = bool(trace.get("abstained"))
    out = {"qid": gt_row["qid"], "family": gt_row["family"], "surface": surface,
           "answer_type": at, "abstained": abstained, "p": None, "r": None, "f1": None}

    # ---- abstain questions: correct iff the agent abstained (gold is empty) ----
    if at == "abstain":
        out["outcome"] = "correct" if abstained else "silent_failure"
        out["is_correct"] = abstained
        return out

    # ---- scalar ----
    if at == "scalar":
        gold = gold_raw[0] if isinstance(gold_raw, list) and gold_raw else gold_raw
        if abstained:
            out.update(outcome="explicit_failure", is_correct=False); return out
        ans = trace.get("final_answer")
        if isinstance(ans, list) and ans:
            pred = _vals(ans[0])[0]            # first cell of the first result row (tuple/list/dict)
        else:
            pred = ans                         # direct final_answer value
        try:
            atype = "numeric" if not isinstance(gold, str) else "string"
            ok = values_equal(pred, gold, atype, SCALAR_TOL)
        except Exception:
            ok = str(pred).strip().lower() == str(gold).strip().lower()
        out.update(outcome="correct" if ok else _bad(trace), is_correct=bool(ok))
        return out

    # ---- set / ranked ----
    gold = set(gold_raw or []) if at != "ranked_set" else gold_raw or []
    if abstained:
        # abstaining when the answer is empty is correct; otherwise it is an explicit failure
        empty = (len(gold) == 0)
        out.update(outcome="correct" if empty else "explicit_failure", is_correct=empty,
                   p=1.0 if empty else 0.0, r=1.0 if empty else 0.0, f1=1.0 if empty else 0.0)
        return out
    pred = agent_set(trace.get("final_answer"), at)
    if at == "ranked_set":
        gold_set, pred_set = set(gold), set(pred)
        p, r, f1 = _prf(pred_set, gold_set)
        # dedup pred preserving order; the global "never LIMIT" rule means a correctly-ranked agent may return
        # extra rows, so the ranking is correct if its top-|gold| entries match gold in order.
        seen = set(); pred_dd = [x for x in pred if not (x in seen or seen.add(x))]
        order_ok = pred_dd[:len(gold)] == list(gold)
        out.update(p=p, r=r, f1=f1, order_exact=order_ok,
                   outcome="correct" if order_ok else _bad(trace), is_correct=order_ok)
        return out
    p, r, f1 = _prf(pred, gold)
    is_corr = (f1 >= F1_CORRECT)
    out.update(p=p, r=r, f1=f1, outcome="correct" if is_corr else _bad(trace), is_correct=is_corr)
    return out


def load_gt():
    return {r["qid"]: r for r in (json.loads(l) for l in open(CROSS_STANDARD_GT_JSONL) if l.strip())}
