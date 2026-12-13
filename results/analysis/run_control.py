"""Control-experiment runner: same realistic stack + question set as run_pilot, but the agent loop
is parameterized by an AgentConfig so each arm flips ONE factor vs the baseline. Writes traces to a
per-arm directory so the baseline results are never touched.

Arms (--arm):
  robustness  max_steps=16 + compact FHIR observation rendering   (step-budget + verbosity)
  code        + sandboxed Python 'code' tool (client-side compute) (FHIR-AgentBench lever)
  cot_sc      + chain-of-thought + few-shot + self-consistency vote (n=5, temp=0.7) (prompting)
  baseline    no change (sanity: should reproduce the main sweep on the subset)

Compute is bounded by running a representative model SUBSET (default: a small/mid/large/diverse set).
Usage: python -m analysis.run_control --arm robustness --model gemma3-27b --formats raw,omop,fhir
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import time

from configs.experiment import FORMATS
from configs.models import MODELS
from configs.paths import RESULTS
from core import services, loaders
from sources.adapters import RawAdapter, OmopAdapter, FhirAdapter
from core.agent import run_agents_step_synchronous
from core.agent_config import AgentConfig
from core.cohort import load_cohort
from core.llm import VLLMChat
from core.parsing import normalize_answer
from gtbuild.questions import load_questions

# All arms run on the SAME deterministic question subset (Q_CAP) so arm-vs-arm and vs the on-subset
# 'baseline' arm are apples-to-apples. cot_sc is bounded (n=3, 10 steps) to fit the wall clock.
Q_CAP = 800

ARMS = {
    "baseline": AgentConfig(label="baseline", q_cap=Q_CAP),                              # on-subset reference
    "steps16":  AgentConfig(label="steps16", max_steps=16, q_cap=Q_CAP),                 # step-budget only
    "compact":  AgentConfig(label="compact", compact_obs=True, q_cap=Q_CAP),             # verbosity only
    "code":     AgentConfig(label="code", max_steps=16, compact_obs=True,                # + client-side compute
                            code_tool=True, q_cap=Q_CAP),
    "cot_sc":   AgentConfig(label="cot_sc", max_steps=10, compact_obs=True,              # + prompting + self-consistency
                            cot=True, few_shot=True, n_samples=3, temperature=0.7, q_cap=Q_CAP),
    # SQL-on-FHIR: FHIR data model, SQL interface. Pure baseline knobs (steps=6) — the ONLY change
    # vs baseline-FHIR is the backend, isolating the REST-search interface effect.
    "sqlonfhir": AgentConfig(label="sqlonfhir", q_cap=Q_CAP),
}

CONTROL_DIR = RESULTS.parent / "controls"


def _trace_path(arm, model, fmt, qid):
    return CONTROL_DIR / arm / f"{model}__{fmt}__{qid}.json"


def _build_adapter(fmt, pg, hapi):
    if fmt == "raw":
        return RawAdapter(pg.connect(loaders.RAW_DB))
    if fmt == "omop":
        return OmopAdapter(pg.connect(loaders.OMOP_DB))
    if fmt == "fhir":
        return FhirAdapter(hapi.base_url)
    raise ValueError(fmt)


def _vote(traces_per_sample, questions):
    """Majority-vote the final answers across self-consistency samples (per qid), normalizing by the
    question's answer_type. Returns one merged trace list; keeps the modal answer + vote provenance."""
    by_qid = collections.defaultdict(list)
    for sample in traces_per_sample:
        for tr in sample:
            by_qid[tr["qid"]].append(tr)
    qmap = {q.qid: q for q in questions}
    merged = []
    for qid, trs in by_qid.items():
        q = qmap[qid]
        norm = [normalize_answer(t["final_answer"], q.answer_type) for t in trs]
        counts = collections.Counter(json.dumps(n, default=str) for n in norm)
        winner_key, nvotes = counts.most_common(1)[0]
        # pick a representative trace whose normalized answer == winner
        rep = next(t for t, n in zip(trs, norm) if json.dumps(n, default=str) == winner_key)
        rep = dict(rep)
        rep["n_samples"] = len(trs)
        rep["vote_winner_count"] = nvotes
        rep["vote_distribution"] = dict(counts)
        merged.append(rep)
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--formats", default=",".join(FORMATS))
    args = ap.parse_args()

    cfg = ARMS[args.arm]
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    if args.arm == "sqlonfhir":
        formats = ["fhir"]   # this arm only redefines the FHIR backend
    spec = MODELS[args.model]
    subject_ids = [int(s) for s in load_cohort()["subject_id"]]
    all_questions = load_questions()
    if cfg.q_cap:
        # deterministic subset STRATIFIED by template (equal per template, covering all tiers) —
        # identical questions for every arm/model.
        import collections as _c
        bytmpl = _c.defaultdict(list)
        for q in sorted(all_questions, key=lambda q: q.qid):
            bytmpl[q.template].append(q)
        per = max(1, cfg.q_cap // len(bytmpl))
        all_questions = [q for tmpl in sorted(bytmpl) for q in bytmpl[tmpl][:per]]
    (CONTROL_DIR / args.arm).mkdir(parents=True, exist_ok=True)

    todo_by_fmt = {f: [q for q in all_questions if not _trace_path(args.arm, args.model, f, q.qid).exists()]
                   for f in formats}
    for f in formats:
        print(f"[{args.arm}/{args.model}/{f}] {len(todo_by_fmt[f])}/{len(all_questions)} to run", flush=True)
    if not any(todo_by_fmt.values()):
        print("nothing to do; exiting.")
        return

    # SQL-on-FHIR needs only the DuckDB FHIR cache (no live PG/HAPI) — lighter job.
    if args.arm == "sqlonfhir":
        from core import db
        from sources.adapters.sqlonfhir_adapter import SqlOnFhirAdapter
        llm = VLLMChat(spec["path"], tp_size=spec["tp_size"], max_model_len=spec["max_model_len"])
        todo = todo_by_fmt["fhir"]
        adapter = SqlOnFhirAdapter(db.fhir_conn(subject_ids))
        t1 = time.time()
        traces = run_agents_step_synchronous(todo, adapter, llm, args.model, "fhir", config=cfg)
        adapter.close()
        for tr in traces:
            _trace_path(args.arm, args.model, "fhir", tr["qid"]).write_text(json.dumps(tr, default=str))
        print(f"[{args.arm}/{args.model}/fhir] done {len(traces)} in {time.time()-t1:.1f}s", flush=True)
        return

    t0 = time.time()
    snap = services.default_snapshot_path(subject_ids)
    pg, hapi = services.bring_up(subject_ids, snapshot_tar=snap, need_fhir=bool(todo_by_fmt.get("fhir")))
    try:
        print(f"[services up ({'restored' if os.path.exists(snap) else 'loaded'}) in {time.time()-t0:.1f}s]",
              flush=True)
        llm = VLLMChat(spec["path"], tp_size=spec["tp_size"], max_model_len=spec["max_model_len"])
        for fmt in formats:
            todo = todo_by_fmt[fmt]
            if not todo:
                continue
            adapter = _build_adapter(fmt, pg, hapi)
            t1 = time.time()
            if cfg.n_samples > 1:
                samples = []
                for k in range(cfg.n_samples):
                    llm.set_sampling(temperature=cfg.temperature, seed=cfg.temperature and (1000 + k))
                    samples.append(run_agents_step_synchronous(todo, adapter, llm, args.model, fmt, config=cfg))
                traces = _vote(samples, todo)
            else:
                traces = run_agents_step_synchronous(todo, adapter, llm, args.model, fmt, config=cfg)
            adapter.close()
            for tr in traces:
                _trace_path(args.arm, args.model, fmt, tr["qid"]).write_text(json.dumps(tr, default=str))
            print(f"[{args.arm}/{args.model}/{fmt}] done {len(traces)} in {time.time()-t1:.1f}s", flush=True)
    finally:
        if hapi:
            hapi.stop()
        pg.stop()
        print("services torn down.", flush=True)


if __name__ == "__main__":
    main()
