#!/usr/bin/env python
"""Build the authoritative per-QUESTION scored dataset for the top-3 models, joined with GT metadata
(difficulty/domain/family/answer_type). One parallel, mega-trace-guarded pass over the traces; the result
(top3/perqid_scored.parquet) then drives EVERY table and figure with no trace re-reading and no OOM risk.

Row = one (model, surface, config, qid): f1/p/r/outcome/is_correct/abstained + tokens/steps/seconds + meta.
"""
import os, json, pickle
from pathlib import Path
from multiprocessing import Pool
import pandas as pd
import analysis.xstd_score as S
from configs.paths import CROSS_STANDARD_GT_JSONL
from analysis.run_xstd import build_tasks, clean_configs, _trace_path

S.CROSS_STANDARD_GT_JSONL = CROSS_STANDARD_GT_JSONL
MODELS = ["gemma4-31b", "gpt-oss-120b", "gemma4-26b-a4b"]
SURFACES = ["raw", "omop_source", "omop_cdm", "fhir_sql", "fhir"]
PROBES = ["ceiling", "oracle_ceiling"]
MEGA = 250_000_000
OUT = Path("results/analysis/top3"); OUT.mkdir(parents=True, exist_ok=True)

ROWS = [json.loads(l) for l in open(CROSS_STANDARD_GT_JSONL) if l.strip()]
GT = {r["qid"]: r for r in ROWS}


def _meta(q):
    r = GT.get(q, {}); m = r.get("meta") or {}
    dom = m.get("domains") or []
    if isinstance(dom, str): dom = [dom]
    return {"family": r.get("family"), "answer_type": r.get("answer_type"),
            "difficulty": m.get("difficulty"), "domain": (dom[0] if dom else None)}


def _init(gt):
    import analysis.xstd_score as _S; _S.CROSS_STANDARD_GT_JSONL = Path(gt)


def score_one(t):
    m, s, c, q = t
    row = GT.get(q)
    if row is None: return None
    p = _trace_path(m, s, c, q)
    if not p.exists(): return None
    base = {"model": m, "surface": s, "config": c, "qid": q, **_meta(q)}
    try:
        if p.stat().st_size > MEGA:      # giant dumped-result trace -> silent_failure, size-classified (no parse)
            base.update(f1=0.0, p=0.0, r=None, outcome="silent_failure", is_correct=False,
                        abstained=False, tok=0, steps=0, sec=0.0, mega=True)
            return base
        tr = json.loads(p.read_text()); sc = S.score_trace(tr, row, s)
    except Exception:
        return None
    base.update(f1=sc.get("f1"), p=sc.get("p"), r=sc.get("r"), outcome=sc.get("outcome"),
                is_correct=bool(sc.get("is_correct")), abstained=bool(sc.get("abstained")),
                tok=tr.get("total_tokens") or ((tr.get("prompt_tokens") or 0) + (tr.get("completion_tokens") or 0)),
                steps=tr.get("n_steps") or 0,
                sec=(tr.get("gen_seconds") or 0) + (tr.get("retrieval_seconds") or 0), mega=False)
    return base


CKPT = OUT / "_partial_recs.pkl"

if __name__ == "__main__":
    tasks = []
    for m in MODELS:
        for s in SURFACES:
            for c in clean_configs(s) + PROBES:
                for t in build_tasks(ROWS, s, c)[0]:
                    tasks.append((m, s, c, t["id"]))
    # RESUME: reload any checkpointed recs and skip their (m,s,c,q) keys (reap-safe -> never re-score)
    recs = []
    if CKPT.exists():
        try: recs = pickle.loads(CKPT.read_bytes())
        except Exception: recs = []
    done = {(r["model"], r["surface"], r["config"], r["qid"]) for r in recs}
    todo = [t for t in tasks if t not in done]
    print(f"[build] {len(tasks)} total tasks; resumed {len(recs)} done; {len(todo)} to score", flush=True)
    nproc = int(os.environ.get("NPROC", "16"))
    with Pool(nproc, initializer=_init, initargs=(str(CROSS_STANDARD_GT_JSONL),)) as pool:
        since = 0
        for i, r in enumerate(pool.imap_unordered(score_one, todo, chunksize=200)):
            if r is not None: recs.append(r); since += 1
            if (i + 1) % 20000 == 0:
                CKPT.write_bytes(pickle.dumps(recs)); since = 0   # checkpoint -> reap-safe
                print(f"[build] {i+1}/{len(todo)} scored (ckpt {len(recs)})", flush=True)
    df = pd.DataFrame(recs)
    df.to_parquet(OUT / "perqid_scored.parquet", index=False)
    CKPT.unlink(missing_ok=True)
    print(f"[build] wrote {OUT/'perqid_scored.parquet'}  rows={len(df)}  models={df.model.nunique()}", flush=True)
    print(f"[build] mega-traces size-classified: {int(df['mega'].sum())}", flush=True)
    print("BUILD_DATASET_DONE", flush=True)
