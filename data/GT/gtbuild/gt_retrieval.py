"""Per-format set ground truth for retrieval tasks + cross-format set fidelity (Jaccard).

Mirrors gt.py but for SET answers: each (task, format) GT is a set of format-agnostic keys
(subject_ids / ICD codes / itemids). Two products: gt_retrieval.jsonl (per-(qid,format) set, used to
score the agent by precision/recall/F1 vs its OWN format's set) and a fidelity report (how the three
formats' sets agree — Jaccard — quantifying standard/ETL divergence at the set level).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from configs.experiment import FORMATS
from configs.paths import RESULTS
from core import db
from core.cohort import load_cohort
from gtbuild.retrieval import TEMPLATES, PILOT_TEMPLATES

GT_RETRIEVAL = RESULTS / "gt_retrieval.jsonl"
GT_RETRIEVAL_FIDELITY = RESULTS / "gt_retrieval_fidelity.json"


def _jaccard(a, b):
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def build_retrieval_gt(write: bool = True):
    cohort = load_cohort()
    subject_ids = [int(s) for s in cohort["subject_id"]]
    conns = {f: getattr(db, f"{f}_conn")(subject_ids) for f in FORMATS}
    raw = conns["raw"]

    cells = []      # one per (qid, fmt)
    fidelity = {}
    for tname in PILOT_TEMPLATES:
        t = TEMPLATES[tname]
        params_list = t.params_fn(raw, subject_ids)
        jaccs = []
        for params in params_list:
            key = (str(params.get("subject_id")) if t.scope == "patient"
                   else "_".join(str(params[k]) for k in sorted(params)))
            qid = f"{tname}__{key}"
            sets = {}
            refs = {}
            for fmt in FORMATS:
                s, ref = (t.solve[fmt](conns[fmt], params["subject_id"], params) if t.scope == "patient"
                          else t.solve[fmt](conns[fmt], subject_ids, params))
                sets[fmt] = sorted(s)
                refs[fmt] = ref
            # consensus = most common set across formats
            counts = Counter(tuple(sets[f]) for f in FORMATS)
            consensus = list(counts.most_common(1)[0][0])
            jaccs.append(sum(_jaccard(sets[f], consensus) for f in FORMATS) / len(FORMATS))
            for fmt in FORMATS:
                cells.append({
                    "qid": qid, "template": tname, "tier": t.tier, "scope": t.scope, "key": t.key,
                    "fmt": fmt, "params": params, "gt_set": sets[fmt], "n": len(sets[fmt]),
                    "ref_query": refs[fmt], "jaccard_to_consensus": round(_jaccard(sets[fmt], consensus), 3),
                    "confidence": "clean" if sets[fmt] == consensus else "divergent",
                })
        fidelity[tname] = {"tier": t.tier, "scope": t.scope, "n_questions": len(params_list),
                           "mean_cross_format_jaccard": round(sum(jaccs) / len(jaccs), 3) if jaccs else None}

    if write:
        RESULTS.mkdir(parents=True, exist_ok=True)
        with open(GT_RETRIEVAL, "w") as fh:
            for c in cells:
                fh.write(json.dumps(c, default=str) + "\n")
        GT_RETRIEVAL_FIDELITY.write_text(json.dumps(fidelity, indent=2))
        print(json.dumps({"n_cells": len(cells),
                          "fidelity (mean cross-format Jaccard)": {t: fidelity[t]["mean_cross_format_jaccard"]
                                                                   for t in fidelity}}, indent=2))
    return cells


def load_retrieval_gt() -> dict:
    out = {}
    with open(GT_RETRIEVAL) as fh:
        for line in fh:
            if line.strip():
                c = json.loads(line)
                out[(c["qid"], c["fmt"])] = c
    return out


if __name__ == "__main__":
    build_retrieval_gt()
