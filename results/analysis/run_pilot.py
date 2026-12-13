"""Pilot runner against the realistic per-standard stack.

One SLURM array task = one model. The job brings up PostgreSQL (RAW + OMOP) and a HAPI FHIR server
on localhost, loads the cohort into them, loads the model once, runs the agent across all three
formats (RAW/OMOP via SQL over psycopg; FHIR via REST), writes per-question traces (idempotent),
and tears the servers down.

Usage:  python -m analysis.run_pilot --model llama31-8b --formats raw,omop,fhir
"""
from __future__ import annotations

import argparse
import json
import time

from configs.experiment import FORMATS, MAX_STEPS
from configs.models import MODELS
from configs.paths import TRACES
from core import services, loaders
from sources.adapters import RawAdapter, OmopAdapter, FhirAdapter
from core.agent import run_agents_step_synchronous
from core.cohort import load_cohort
from core.llm import VLLMChat
from gtbuild.questions import load_questions


def _trace_path(model, fmt, qid):
    return TRACES / f"{model}__{fmt}__{qid}.json"


def _build_adapter(fmt, pg, hapi):
    if fmt == "raw":
        return RawAdapter(pg.connect(loaders.RAW_DB))
    if fmt == "omop":
        return OmopAdapter(pg.connect(loaders.OMOP_DB))
    if fmt == "fhir":
        return FhirAdapter(hapi.base_url)
    raise ValueError(fmt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--formats", default=",".join(FORMATS))
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = ap.parse_args()

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    spec = MODELS[args.model]
    cohort = load_cohort()
    subject_ids = [int(s) for s in cohort["subject_id"]]
    all_questions = load_questions()
    TRACES.mkdir(parents=True, exist_ok=True)

    todo_by_fmt = {f: [q for q in all_questions if not _trace_path(args.model, f, q.qid).exists()]
                   for f in formats}
    for f in formats:
        print(f"[{args.model}/{f}] {len(todo_by_fmt[f])}/{len(all_questions)} to run "
              f"({len(all_questions) - len(todo_by_fmt[f])} cached)", flush=True)
    if not any(todo_by_fmt.values()):
        print("nothing to do; exiting.")
        return

    # ---- bring up the realistic backends (restore snapshot if present, else load) ----
    t0 = time.time()
    snap = services.default_snapshot_path(subject_ids)
    pg, hapi = services.bring_up(subject_ids, snapshot_tar=snap, need_fhir=bool(todo_by_fmt.get("fhir")))
    try:
        print(f"[services up ({'restored' if __import__('os').path.exists(snap) else 'loaded'}) "
              f"in {time.time() - t0:.1f}s]", flush=True)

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
            print(f"[{args.model}/{fmt}] done {len(traces)} in {time.time() - t1:.1f}s", flush=True)
    finally:
        if hapi:
            hapi.stop()
        pg.stop()
        print("services torn down.", flush=True)


if __name__ == "__main__":
    main()
