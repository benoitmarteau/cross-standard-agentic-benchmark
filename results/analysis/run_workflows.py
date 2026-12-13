"""Run the agentic research-workflow pilot (cohort definition + extraction) for the SQL arms
(raw-SQL / omop-SQL / sqlonfhir), scoring the AGENT against the EXPERT reference GT (workflows.py).

Stage 2 (extraction) is decoupled from stage 1: the gold cohort is materialized into a `cohort(subject_id)`
table the agent JOINs against, isolating extraction skill from cohort-definition errors.

Usage: python -m analysis.run_workflows --model gemma3-27b --arms raw,omop,sqlonfhir
"""
from __future__ import annotations

import argparse
import json
import os
import time

from configs.models import MODELS
from configs.paths import RESULTS
from core import services, loaders, db; from analysis import workflows, workflows_score as ws
from sources.adapters import RawAdapter, OmopAdapter
from sources.adapters.sqlonfhir_adapter import SqlOnFhirAdapter
from core.cohort import load_cohort
from core.llm import VLLMChat
from analysis.workflow_agent import run_workflow_agents

WF_DIR = RESULTS.parent / "workflows"
TRACES = WF_DIR / "traces"
ARM_FMT = {"raw": "raw", "omop": "omop", "sqlonfhir": "fhir"}   # which GT format each arm is scored vs
DOMAIN_DESC = {"conditions": "ICD diagnosis code", "labs": "lab itemid",
               "procedures": "ICD procedure code", "encounters": "hospital admission id (hadm_id)"}
BUNDLE_DOMAINS = ["conditions", "procedures"]   # realistic multi-table research ask (one request)

COHORT_NOTE = {  # how the gold cohort table joins to patients, per arm
    "raw": "A table `cohort(subject_id)` holds the target patients; join it on subject_id.",
    "omop": "A table `cohort(subject_id)` holds the target patients; join person.person_source_value "
            "= CAST(cohort.subject_id AS VARCHAR).",
    "sqlonfhir": "A table `cohort(subject_id)` holds the target patients; join Patient.subject_id = cohort.subject_id.",
}


def _load_gt():
    cohort = {}
    for l in open(WF_DIR / "cohort_gt.jsonl"):
        c = json.loads(l); cohort[(c["cohort"], c["fmt"])] = c
    extract = {}
    for l in open(WF_DIR / "extract_gt.jsonl"):
        c = json.loads(l); extract[(c["cohort"], c["domain"], c["fmt"])] = c
    return cohort, extract


def _make_cohort_table(con, subject_ids, is_duck):
    """Materialize the gold cohort as a `cohort(subject_id)` table the agent can JOIN against.
    DuckDB connections expose .execute(); psycopg2 connections need a cursor."""
    vals = ", ".join(f"({int(s)})" for s in subject_ids)
    ddl = ["DROP TABLE IF EXISTS cohort",
           f"CREATE {'' if is_duck else 'TEMP '}TABLE cohort AS SELECT * FROM (VALUES {vals}) AS t(subject_id)"]
    if is_duck:
        for q in ddl:
            con.execute(q)
    else:
        with con.cursor() as cur:   # psycopg2 (autocommit=True on the SqlAdapter conn)
            for q in ddl:
                cur.execute(q)


def _build_adapter(arm, pg, fhir_con):
    if arm == "raw":
        return RawAdapter(pg.connect(loaders.RAW_DB))
    if arm == "omop":
        return OmopAdapter(pg.connect(loaders.OMOP_DB))
    if arm == "sqlonfhir":
        return SqlOnFhirAdapter(fhir_con)
    raise ValueError(arm)


def _raw_con(adapter):
    return getattr(adapter, "conn", None) or getattr(adapter, "con", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--arms", default="raw,omop,sqlonfhir")
    ap.add_argument("--regime", default="naive", choices=["naive", "equipped"])
    ap.add_argument("--max-steps", type=int, default=6)
    # ablation overrides (#39): isolate a single technique. Defaults None -> use the regime presets,
    # so existing naive/equipped invocations are unchanged. --tools none|vocab|code|vocab,code.
    ap.add_argument("--tools", default=None,
                    help="override toolset: 'none' or comma list of {vocab,code}")
    sc = ap.add_mutually_exclusive_group()
    sc.add_argument("--self-correct", dest="self_correct", action="store_true", default=None)
    sc.add_argument("--no-self-correct", dest="self_correct", action="store_false", default=None)
    ap.add_argument("--out-tag", default=None, help="output subdir under traces/ (default: regime)")
    ap.add_argument("--no-snapshot", action="store_true",
                    help="load raw+omop fresh instead of restoring the snapshot (use after schema changes)")
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    # naive = bare ReAct (exposes guessing risk); equipped = SOTA toolchain (vocab-RAG + code +
    # self-correction). Larger step budget when any tool/self-correct is on (tool calls consume steps).
    EQUIP = args.regime == "equipped"
    tools = {"vocab", "code"} if EQUIP else None
    self_corr = EQUIP
    if args.tools is not None:                       # ablation: explicit toolset
        t = args.tools.strip().lower()
        tools = None if t in ("none", "") else {x.strip() for x in t.split(",") if x.strip()}
    if args.self_correct is not None:                # ablation: explicit self-correction
        self_corr = args.self_correct
    equipped_loop = bool(tools) or self_corr
    akw = dict(tools=tools, self_correct=self_corr,
               max_steps=(12 if equipped_loop else args.max_steps))
    out_dir = TRACES / (args.out_tag or args.regime)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = MODELS[args.model]
    subject_ids = [int(s) for s in load_cohort()["subject_id"]]
    cohort_gt, extract_gt = _load_gt()
    TRACES.mkdir(parents=True, exist_ok=True)

    need_pg = any(a in ("raw", "omop") for a in arms)
    pg = hapi = fhir_con = None
    t0 = time.time()
    if need_pg:
        # --no-snapshot forces a fresh load (raw+omop) instead of restoring the snapshot — needed when
        # the OMOP schema/tables changed (e.g. added the vocabulary hierarchy) and the snapshot is stale.
        snap = None if args.no_snapshot else services.default_snapshot_path(subject_ids)
        pg, hapi = services.bring_up(subject_ids, snapshot_tar=snap, need_fhir=False)
        restored = bool(snap) and os.path.exists(snap)
        print(f"[pg up ({'restored' if restored else 'loaded fresh'}) in {time.time()-t0:.0f}s]", flush=True)
    if "sqlonfhir" in arms:
        fhir_con = db.fhir_conn(subject_ids)

    llm = VLLMChat(spec["path"], tp_size=spec["tp_size"], max_model_len=spec["max_model_len"])
    try:
        for arm in arms:
            fmt = ARM_FMT[arm]
            adapter = _build_adapter(arm, pg, fhir_con)
            is_duck = arm == "sqlonfhir"
            results = []
            # ---- cohort-definition tasks ----
            ctasks = [{"id": cid, "task_kind": "cohort",
                       "prompt": f"Return the subject_id of every patient who has {desc}."}
                      for cid, (tier, desc, _) in workflows.COHORTS.items()]
            res = run_workflow_agents(ctasks, adapter, llm, args.model, fmt, arm, **akw)
            for r in res:
                r["score"] = ws.score_trace(r, cohort_gt[(r["id"], fmt)])
            results += res
            # ---- extraction tasks: per-domain (all 4) + a bundled multi-domain request ----
            con = _raw_con(adapter)
            note = COHORT_NOTE[arm]
            for cid in workflows.COHORTS:
                gold_patients = cohort_gt[(cid, "raw")]["gt_set"]   # gold cohort = raw expert set
                _make_cohort_table(con, gold_patients, is_duck)
                # per-domain (batched together for this cohort's table)
                dtasks = [{"id": f"{cid}|{d}", "task_kind": f"extract_{d}",
                           "prompt": f"{note} Extract ALL {d} for those patients as rows of "
                                     f"(subject_id, {DOMAIN_DESC[d]})."} for d in workflows.EXTRACTORS]
                dres = run_workflow_agents(dtasks, adapter, llm, args.model, fmt, arm, **akw)
                for r, d in zip(dres, workflows.EXTRACTORS):
                    r["score"] = ws.score_trace(r, extract_gt[(cid, d, fmt)])
                    results.append(r)
                # bundled request (realistic: several tables in one ask) -> per-domain final_queries
                bd = BUNDLE_DOMAINS
                btask = {"id": f"{cid}|bundle", "task_kind": "bundle", "bundle_domains": bd,
                         "prompt": f"{note} Extract, for those patients, ALL of: "
                                   + "; ".join(f"{d} as (subject_id, {DOMAIN_DESC[d]})" for d in bd) + "."}
                br = run_workflow_agents([btask], adapter, llm, args.model, fmt, arm, **akw)[0]
                br["score_by_domain"] = {d: ws.score_trace(
                    {"final_answer": (br.get("bundle_answers") or {}).get(d), "abstained": br["abstained"]},
                    extract_gt[(cid, d, fmt)]) for d in bd}
                results.append(br)
            adapter.close()
            out = out_dir / f"{args.model}__{arm}.jsonl"
            out.write_text("\n".join(json.dumps(r, default=str) for r in results))
            corr = sum((x.get("score") or {}).get("outcome") == "correct" for x in results)
            print(f"[{arm}] {len(results)} tasks, {corr} correct -> {out}", flush=True)
    finally:
        if hapi:
            hapi.stop()
        if pg:
            pg.stop()
        print("done.", flush=True)


if __name__ == "__main__":
    main()
