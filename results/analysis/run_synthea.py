"""Synthea agent runner — the synthetic-track analogue of run_pilot, on the same realistic stack
(Postgres raw+omop, HAPI fhir). Restores the Synthea server snapshot, loads the model once, runs the
ReAct agent across all three Synthea standards, writes per-question traces (scored later by
scripts/aggregate against synthea_gt.jsonl). Question keys are standard-vocab UUIDs (no raw-native
key bias), so this tests whether raw>omop>fhir generalizes to synthetic, standard-keyed data.

Usage: python -m analysis.run_synthea --model gemma3-27b --formats raw,omop,fhir
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass

from configs.models import MODELS
from configs.paths import SYNTHEA_RESULTS
from sources import synthea, synthea_loaders
from core.agent import run_agents_step_synchronous
from core.llm import VLLMChat
from sources.synthea_adapters import SyntheaRawAdapter, SyntheaOmopAdapter, SyntheaFhirAdapter

TRACES = SYNTHEA_RESULTS / "traces"
Q_JSONL = SYNTHEA_RESULTS / "synthea_questions.jsonl"


@dataclass
class Q:
    qid: str
    template: str
    tier: str
    subject_id: str
    question_text: str
    answer_type: str
    tolerance: float


def load_questions():
    out = []
    with open(Q_JSONL) as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                out.append(Q(d["qid"], d["template"], d["tier"], d["subject_id"],
                             d["question_text"], d["answer_type"], d["tolerance"]))
    return out


def _build_adapter(fmt, pg, hapi):
    if fmt == "raw":
        return SyntheaRawAdapter(pg.connect(synthea_loaders.SYN_RAW_DB))
    if fmt == "omop":
        return SyntheaOmopAdapter(pg.connect(synthea_loaders.SYN_OMOP_DB))
    if fmt == "fhir":
        return SyntheaFhirAdapter(hapi.base_url)
    raise ValueError(fmt)


def _trace_path(model, fmt, qid):
    return TRACES / f"{model}__{fmt}__{qid}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--formats", default="raw,omop,fhir")
    ap.add_argument("--max-steps", type=int, default=6)
    args = ap.parse_args()

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    spec = MODELS[args.model]
    uuids = synthea.question_uuids()
    questions = load_questions()
    TRACES.mkdir(parents=True, exist_ok=True)

    todo_by_fmt = {f: [q for q in questions if not _trace_path(args.model, f, q.qid).exists()]
                   for f in formats}
    for f in formats:
        print(f"[synthea/{args.model}/{f}] {len(todo_by_fmt[f])}/{len(questions)} to run", flush=True)
    if not any(todo_by_fmt.values()):
        print("nothing to do; exiting.")
        return

    t0 = time.time()
    snap = synthea_loaders.snapshot_path(uuids)
    pg, hapi = synthea_loaders.bring_up_servers(uuids, snapshot_tar=snap,
                                                need_fhir=bool(todo_by_fmt.get("fhir")))
    try:
        print(f"[synthea services up ({'restored' if os.path.exists(snap) else 'loaded'}) "
              f"in {time.time()-t0:.1f}s]", flush=True)
        llm = VLLMChat(spec["path"], tp_size=spec["tp_size"], max_model_len=spec["max_model_len"])
        for fmt in formats:
            todo = todo_by_fmt[fmt]
            if not todo:
                continue
            adapter = _build_adapter(fmt, pg, hapi)
            t1 = time.time()
            traces = run_agents_step_synchronous(todo, adapter, llm, args.model, fmt,
                                                 max_steps=args.max_steps)
            adapter.close()
            for tr in traces:
                _trace_path(args.model, fmt, tr["qid"]).write_text(json.dumps(tr, default=str))
            print(f"[synthea/{args.model}/{fmt}] done {len(traces)} in {time.time()-t1:.1f}s", flush=True)
    finally:
        if hapi:
            hapi.stop()
        pg.stop()
        print("synthea services torn down.", flush=True)


if __name__ == "__main__":
    main()
