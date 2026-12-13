"""Retrieval pilot runner: agent returns ID SETS, queried over the live Postgres/HAPI servers,
scored by precision/recall/F1 vs the GT of its own format (gt_retrieval.py).

Reuses the per-job ephemeral servers (services.py), loaders, adapters, and the step-synchronous
agent loop. Questions are derived from gt_retrieval.jsonl so qids align with the set GT.

Usage: python -m analysis.run_retrieval --model llama31-8b --formats raw,omop,fhir
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass

from configs.experiment import FORMATS, MAX_STEPS
from configs.models import MODELS
from configs.paths import RESULTS
from core import services, loaders
from sources.adapters import RawAdapter, OmopAdapter, FhirAdapter
from core.agent import run_agents_step_synchronous
from core.cohort import load_cohort
from core.llm import VLLMChat
from gtbuild.gt_retrieval import load_retrieval_gt
from gtbuild.retrieval import TEMPLATES

TRACES = RESULTS / "retrieval"
_FORMAT_INSTR = (' Return your final answer as a JSON array of the ids only, '
                 'e.g. {"final_answer": [10001, 10002]}.')


@dataclass
class RetrievalQuestion:
    qid: str
    template: str
    tier: str
    subject_id: int
    answer_type: str
    tolerance: float
    question_text: str


def build_questions():
    """One question per unique qid in the set GT (params/text reconstructed from the template)."""
    gt = load_retrieval_gt()
    seen, qs = set(), []
    for (qid, _fmt), cell in gt.items():
        if qid in seen:
            continue
        seen.add(qid)
        t = TEMPLATES[cell["template"]]
        params = cell["params"]
        qs.append(RetrievalQuestion(
            qid=qid, template=cell["template"], tier=cell["tier"],
            subject_id=int(params.get("subject_id", 0)), answer_type="set", tolerance=0.0,
            question_text=t.text(params) + _FORMAT_INSTR))
    return qs


def _adapter(fmt, pg, hapi):
    if fmt == "raw":
        return RawAdapter(pg.connect(loaders.RAW_DB))
    if fmt == "omop":
        return OmopAdapter(pg.connect(loaders.OMOP_DB))
    return FhirAdapter(hapi.base_url)


def _path(model, fmt, qid):
    return TRACES / f"{model}__{fmt}__{qid}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--formats", default=",".join(FORMATS))
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = ap.parse_args()
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    spec = MODELS[args.model]
    subject_ids = [int(s) for s in load_cohort()["subject_id"]]
    questions = build_questions()
    TRACES.mkdir(parents=True, exist_ok=True)

    todo = {f: [q for q in questions if not _path(args.model, f, q.qid).exists()] for f in formats}
    for f in formats:
        print(f"[{args.model}/{f}] {len(todo[f])}/{len(questions)} retrieval Qs to run", flush=True)
    if not any(todo.values()):
        print("nothing to do"); return

    import os
    t0 = time.time()
    snap = services.default_snapshot_path(subject_ids)
    pg, hapi = services.bring_up(subject_ids, snapshot_tar=snap, need_fhir=bool(todo.get("fhir")))
    try:
        print(f"[services up ({'restored' if os.path.exists(snap) else 'loaded'}) "
              f"in {time.time()-t0:.1f}s]", flush=True)

        llm = VLLMChat(spec["path"], tp_size=spec["tp_size"], max_model_len=spec["max_model_len"])
        for fmt in formats:
            if not todo[fmt]:
                continue
            adapter = _adapter(fmt, pg, hapi)
            t1 = time.time()
            traces = run_agents_step_synchronous(todo[fmt], adapter, llm, args.model, fmt,
                                                 max_steps=args.max_steps)
            adapter.close()
            for tr in traces:
                _path(args.model, fmt, tr["qid"]).write_text(json.dumps(tr, default=str))
            print(f"[{args.model}/{fmt}] done {len(traces)} in {time.time()-t1:.1f}s", flush=True)
    finally:
        if hapi:
            hapi.stop()
        pg.stop()
        print("services torn down.", flush=True)


if __name__ == "__main__":
    main()
