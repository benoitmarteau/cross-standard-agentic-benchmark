"""Per-format ground-truth engine + cross-format reconciliation.

For each (template, patient) we compute the answer independently in each format (RAW/OMOP/FHIR) via
its reference solver. Two products:
  1. GT cells (gt.jsonl): per (qid, format) -> value, evidence, ref_query, computable, confidence.
     The agent is later scored against the GT *of the format it queried* (no RAW circularity).
  2. Cross-format fidelity (gt_fidelity.json): how the three formats' GTs agree/diverge per template
     -> quantifies what each standard/ETL loses or changes. 3-way cross-format agreement is itself a
     strong triangulation of GT correctness; divergences are flagged for adjudication/calibration.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Any

from configs.experiment import FORMATS
from configs.paths import GT_JSONL, GT_FIDELITY, RESULTS
from core import db
from core.cohort import load_cohort, question_subjects
from core.oracle import values_equal
from gtbuild.specs import TEMPLATES, PILOT_TEMPLATES, Uncomputable


@dataclass
class GTCell:
    qid: str
    template: str
    tier: str
    subject_id: int
    fmt: str
    answer_type: str
    tolerance: float
    computable: bool
    value: Any
    evidence_ids: list
    ref_query: str
    confidence: str       # uncomputable | clean | divergent | single_source
    error: str | None = None


def _consensus(values, answer_type, tol):
    """Most-common value among computable cells (by normalized string key)."""
    keys = {}
    for v in values:
        k = round(float(v), 6) if answer_type == "numeric" else (bool(v) if answer_type == "boolean"
                                                                  else str(v).strip().lower())
        keys.setdefault(k, v)
    counts = Counter(round(float(v), 6) if answer_type == "numeric"
                     else (bool(v) if answer_type == "boolean" else str(v).strip().lower())
                     for v in values)
    return keys[counts.most_common(1)[0][0]]


def build_gt(write: bool = True):
    cohort = load_cohort()
    subject_ids = [int(s) for s in cohort["subject_id"]]
    conns = {f: getattr(db, f"{f}_conn")(subject_ids) for f in FORMATS}
    raw = conns["raw"]

    cells: list[GTCell] = []
    fidelity = {t: {"n": 0, "all_agree": 0, "divergences": []} for t in PILOT_TEMPLATES}
    drops = []

    for sid in question_subjects():   # patient-scoped templates -> capped sample
        for tname in PILOT_TEMPLATES:
            tmpl = TEMPLATES[tname]
            # canonical params from RAW (e.g. lab itemid, longest-admission hadm)
            try:
                params = tmpl.params_fn(raw, sid) if tmpl.params_fn else {}
            except Uncomputable as e:
                drops.append({"subject_id": sid, "template": tname, "reason": str(e)})
                continue

            qid = f"{tname}__{sid}"
            results = {}   # fmt -> (value, SolveResult) or None
            row_cells = {}
            for fmt in FORMATS:
                try:
                    sr = tmpl.solve[fmt](conns[fmt], sid, params)
                    results[fmt] = sr
                    row_cells[fmt] = GTCell(qid, tname, tmpl.tier, sid, fmt, tmpl.answer_type,
                                            tmpl.tolerance, True, sr.value, sr.evidence_ids,
                                            sr.ref_query, confidence="single_source")
                except Uncomputable as e:
                    row_cells[fmt] = GTCell(qid, tname, tmpl.tier, sid, fmt, tmpl.answer_type,
                                            tmpl.tolerance, False, None, [], "", "uncomputable", str(e))
                except Exception as e:  # solver bug -> mark uncomputable but record the error
                    row_cells[fmt] = GTCell(qid, tname, tmpl.tier, sid, fmt, tmpl.answer_type,
                                            tmpl.tolerance, False, None, [], "", "uncomputable",
                                            f"{type(e).__name__}: {e}")

            # cross-format reconciliation among computable cells
            comp = [f for f in FORMATS if row_cells[f].computable]
            fidelity[tname]["n"] += 1
            if len(comp) >= 2:
                vals = [row_cells[f].value for f in comp]
                cons = _consensus(vals, tmpl.answer_type, tmpl.tolerance)
                agree = all(values_equal(row_cells[f].value, cons, tmpl.answer_type, tmpl.tolerance)
                            for f in comp)
                if agree:
                    fidelity[tname]["all_agree"] += 1
                else:
                    fidelity[tname]["divergences"].append(
                        {"qid": qid, **{f: row_cells[f].value for f in comp}})
                for f in comp:
                    row_cells[f].confidence = "clean" if values_equal(
                        row_cells[f].value, cons, tmpl.answer_type, tmpl.tolerance) else "divergent"
            # (len(comp)==1 stays 'single_source'; 0 -> all uncomputable)
            cells.extend(row_cells.values())

    if write:
        RESULTS.mkdir(parents=True, exist_ok=True)
        with open(GT_JSONL, "w") as fh:
            for c in cells:
                fh.write(json.dumps(asdict(c), default=str) + "\n")
        fid = {t: {"n": d["n"], "all_agree_pct": round(100 * d["all_agree"] / d["n"], 1) if d["n"] else None,
                   "n_divergent": len(d["divergences"]), "divergences": d["divergences"][:20]}
               for t, d in fidelity.items()}
        GT_FIDELITY.write_text(json.dumps({"drops": drops, "fidelity": fid}, indent=2, default=str))
        print(json.dumps({"n_cells": len(cells), "n_drops": len(drops),
                          "fidelity": {t: fid[t]["all_agree_pct"] for t in fid}}, indent=2))
    return cells


def load_gt() -> dict:
    """-> {(qid, fmt): GTCell-dict}."""
    out = {}
    with open(GT_JSONL) as fh:
        for line in fh:
            if line.strip():
                c = json.loads(line)
                out[(c["qid"], c["fmt"])] = c
    return out


if __name__ == "__main__":
    build_gt()
