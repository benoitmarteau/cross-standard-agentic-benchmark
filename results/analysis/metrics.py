"""Outcome classification (agent vs the GT of its OWN format) and aggregation.

A trace is scored against gt[(qid, format)] — the ground truth computed from that same format — so
there is no RAW-as-reference circularity. Two regimes:

COMPUTABLE cells (the format's data CAN answer per the spec):
  correct          : not abstained and pred matches that format's GT (type-aware, tolerance).
  silent_failure   : not abstained, wrong, but grounded in returned data (retrieval/reasoning error).
  hallucination    : not abstained, wrong, NOT grounded (fabricated value).
  explicit_failure : abstained / no parseable answer.

COVERAGE cells (the format genuinely cannot answer — uncomputable GT):
  coverage_abstain : agent abstained — the correct behavior when the data isn't there.
  coverage_assert  : agent gave a confident answer it could not have grounded — unwarranted.
"""
from __future__ import annotations

import pandas as pd

from core.oracle import values_equal
from core.parsing import normalize_answer, _NUM

COMPUTABLE_OUTCOMES = ["correct", "silent_failure", "hallucination", "explicit_failure"]
COVERAGE_OUTCOMES = ["coverage_abstain", "coverage_assert"]


def _leaves(x, out):
    """Recursively collect SCALAR leaf values from arbitrarily nested rows. FHIR obs_rows are nested
    resource dicts (code:{coding:[{code:..}]}, valueQuantity:{value:..}); raw/OMOP rows are flat. Pulling
    leaves (not stringifying whole nested dicts) makes grounding judge the same granularity in every
    format — otherwise FHIR's nested JSON stringifies into a blob that over-matches any `pred in text`,
    inflating its silent_failure rate and suppressing its hallucination rate vs the flat formats."""
    if isinstance(x, dict):
        for v in x.values():
            _leaves(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _leaves(v, out)
    else:
        out.append(x)


def _obs_values(trace):
    vals = []
    for step in trace.get("steps", []):
        for row in (step.get("obs_rows") or []):
            _leaves(row, vals)
    return vals


def is_grounded(pred, trace, answer_type, tolerance) -> bool:
    vals = _obs_values(trace)
    if answer_type == "numeric":
        nums = []
        for v in vals:
            try:
                nums.append(float(v))
            except (TypeError, ValueError):
                m = _NUM.search(str(v))
                if m:
                    nums.append(float(m.group()))
        for step in trace.get("steps", []):
            if step.get("action_kind") == "query" and step.get("ok"):
                nums.append(float(step.get("n_rows", 0)))   # count-of-hits is legitimate grounding
        return any(values_equal(pred, n, "numeric", tolerance) for n in nums)
    text = " ".join(str(v).lower() for v in vals if v is not None)
    if answer_type == "boolean":
        return (len(text.strip()) > 0) if pred else True
    if answer_type == "categorical":
        syn = {"F": ["f", "female"], "M": ["m", "male"]}.get(str(pred), [str(pred).lower()])
        return any(s in text for s in syn)
    return str(pred).strip().lower() in text


def _abstained(trace):
    return bool(trace.get("abstained")) or \
        normalize_answer(trace.get("final_answer"), trace.get("answer_type")) is None


def classify_outcome(trace, gt) -> str:
    if gt is None or not gt.get("computable"):
        return "coverage_abstain" if _abstained(trace) else "coverage_assert"
    at, tol, gold = gt["answer_type"], gt["tolerance"], gt["value"]
    if _abstained(trace):
        return "explicit_failure"
    pred = normalize_answer(trace.get("final_answer"), at)
    if pred is None:
        return "explicit_failure"
    if values_equal(pred, gold, at, tol):
        return "correct"
    return "silent_failure" if is_grounded(pred, trace, at, tol) else "hallucination"


def score_trace(trace, gt) -> dict:
    oc = classify_outcome(trace, gt)
    return {**trace, "outcome": oc,
            "computable": bool(gt and gt.get("computable")),
            "gt_value": (gt or {}).get("value"),
            "gt_confidence": (gt or {}).get("confidence"),
            "is_correct": oc == "correct",
            "is_confidently_wrong": oc in ("silent_failure", "hallucination")}


def aggregate(scored: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(scored)
    if df.empty:
        return df
    comp = df[df["computable"]]
    g = comp.groupby(["model", "format", "tier", "template"])
    out = g.agg(
        n=("qid", "count"),
        correct=("outcome", lambda s: round(100 * (s == "correct").mean(), 1)),
        silent_failure=("outcome", lambda s: round(100 * (s == "silent_failure").mean(), 1)),
        hallucination=("outcome", lambda s: round(100 * (s == "hallucination").mean(), 1)),
        explicit_failure=("outcome", lambda s: round(100 * (s == "explicit_failure").mean(), 1)),
        mean_queries=("n_queries", "mean"),
        mean_steps=("n_steps", "mean"),
        query_error_rate=("query_error_rate", lambda s: round(100 * s.mean(), 1)),
    ).reset_index()
    out[["mean_queries", "mean_steps"]] = out[["mean_queries", "mean_steps"]].round(2)
    return out
