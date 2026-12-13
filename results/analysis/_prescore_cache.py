#!/usr/bin/env python
"""Incremental, persistent, TRACE-parallel score store so we NEVER re-score a cell
whose traces are unchanged, and one slow cell can't cap wall-time.

- Master store: results/analysis/.score_store.pkl
      {gt_sig, cells: {(model,surface,config): {"n": trace_count, "recs": [...]}}}
  A cell is re-scored ONLY if its current trace count != cached n (traces are
  append-only). GT-file mtime change invalidates the whole store.
- Parallelism is at the TRACE level (flatten all pending traces, imap over workers)
  so the load is balanced regardless of per-cell size.
- CHECKPOINTED: the store is saved every few finalized cells, so a walltime kill
  loses only in-flight cells (re-scored cheaply next run).
- Exports the requested model's slice into make_figures' cache {OUT}/.score_cache_<sig>.pkl.

Env: XSTD_MODEL (or XSTD_MODELS csv), XSTD_TRACE_DIR, XSTD_GT_JSONL, XSTD_FIG_OUT.
"""
import os, json, hashlib, pickle, collections, time
from pathlib import Path
from multiprocessing import Pool
import analysis.xstd_score as S
from configs.paths import CROSS_STANDARD_GT_JSONL as _DEFAULT_GT

MODELS   = [m for m in os.environ.get("XSTD_MODELS", os.environ.get("XSTD_MODEL","medgemma-27b")).split(",") if m]
TRACE_DIR= Path(os.environ.get("XSTD_TRACE_DIR", "results/xstd"))
GT_JSONL = Path(os.environ.get("XSTD_GT_JSONL", str(_DEFAULT_GT)))
OUT      = os.environ.get("XSTD_FIG_OUT", "results/analysis/figures/medgemma_10k")
STORE    = Path("results/analysis/.score_store.pkl")
_SIG     = hashlib.md5(f"{TRACE_DIR}|{GT_JSONL}".encode()).hexdigest()[:10]
GT_SIG   = f"{GT_JSONL}:{os.path.getmtime(GT_JSONL):.0f}"
Path(OUT).mkdir(parents=True, exist_ok=True)
ROWS = {r["qid"]: r for r in (json.loads(l) for l in open(GT_JSONL) if l.strip())}

def _init(gt):
    import analysis.xstd_score as _S
    _S.CROSS_STANDARD_GT_JSONL = Path(gt)          # each worker: gt as Path (sidecar resolution)

MEGA_BYTES = 250_000_000   # >250MB trace = a weak model's unbounded query dumped millions of result rows.
# precision vs any cohort-sized gold -> ~0, so it is a silent_failure. json.loads on a multi-GB file would
# stall/OOM the scorer (med42-8b emitted up to 7.8GB traces), so classify these by size without parsing.
def score_one(task):
    m, s, c, q = task
    row = ROWS.get(q)
    if row is None: return (m, s, c), None
    p = TRACE_DIR / f"{m}__{s}__{c}__{q}.json"
    try:
        if p.stat().st_size > MEGA_BYTES:
            return (m, s, c), {"f1": 0.0, "p": 0.0, "r": None, "exact": 0.0,
                "tok": 0, "steps": 0, "time": 0.0, "outcome": "silent_failure", "mega": True}
        tr = json.loads(p.read_text())
        r = S.score_trace(tr, row, s)
    except Exception:
        return (m, s, c), None
    f1 = r.get("f1")
    return (m, s, c), {"f1": f1, "p": r.get("p"), "r": r.get("r"),
        "exact": (1.0 if (f1 is not None and f1 >= 0.999) else 0.0),
        "tok": tr.get("total_tokens") or ((tr.get("prompt_tokens") or 0)+(tr.get("completion_tokens") or 0)),
        "steps": tr.get("n_steps") or 0,
        "time": (tr.get("gen_seconds") or 0)+(tr.get("retrieval_seconds") or 0),
        "outcome": r.get("outcome", "?")}

if __name__ == "__main__":
    S.CROSS_STANDARD_GT_JSONL = GT_JSONL
    # ONE scan -> bucket qids by cell
    buckets = collections.defaultdict(list)
    with os.scandir(TRACE_DIR) as it:
        for e in it:
            if not e.name.endswith(".json"): continue
            p = e.name[:-5].split("__")
            if len(p) >= 4: buckets[(p[0], p[1], p[2])].append("__".join(p[3:]))
    print(f"[store] scanned {sum(len(v) for v in buckets.values())} traces, {len(buckets)} cells", flush=True)

    store = {"gt_sig": GT_SIG, "cells": {}}
    if STORE.exists():
        try:
            s0 = pickle.loads(STORE.read_bytes())
            if s0.get("gt_sig") == GT_SIG: store = s0
            else: print("[store] GT changed -> reset", flush=True)
        except Exception: pass
    cells = store["cells"]

    # pending cells (count changed) -> flat trace tasks
    pend = [(k, qids) for k, qids in buckets.items()
            if k[0] in MODELS and (cells.get(k) is None or cells[k].get("n") != len(qids))]
    exp = {k: len(qids) for k, qids in pend}
    tasks = [(k[0], k[1], k[2], q) for k, qids in pend for q in qids]
    print(f"[store] pending cells={len(pend)} traces={len(tasks)} (reusing {sum(1 for k in cells if k[0] in MODELS)})", flush=True)

    if tasks:
        nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
        got = collections.Counter(); acc = collections.defaultdict(list)
        t0 = time.time(); last = 0; done_cells = 0
        with Pool(nproc, initializer=_init, initargs=(str(GT_JSONL),)) as pool:
            for cell, rec in pool.imap_unordered(score_one, tasks, chunksize=200):
                got[cell] += 1
                if rec is not None: acc[cell].append(rec)
                if got[cell] == exp[cell]:                    # cell fully scored -> finalize
                    cells[cell] = {"n": exp[cell], "recs": acc.pop(cell)}
                    done_cells += 1
                    if done_cells % 8 == 0:                   # checkpoint
                        store["gt_sig"] = GT_SIG; STORE.write_bytes(pickle.dumps(store))
                        el = time.time()-t0
                        print(f"[store] ckpt: {done_cells}/{len(pend)} cells, {sum(got.values())} traces, {el:.0f}s", flush=True)
        store["gt_sig"] = GT_SIG; STORE.write_bytes(pickle.dumps(store))
        print(f"[store] DONE {len(pend)} cells in {time.time()-t0:.0f}s -> {STORE}", flush=True)

    M = MODELS[0]
    export = {(s, c): cells[(M, s, c)]["recs"] for (mm, s, c) in cells if mm == M}
    cf = Path(OUT) / f".score_cache_{_SIG}.pkl"
    cf.write_bytes(pickle.dumps(export))
    print(f"[store] exported {len(export)} cells for {M} -> {cf}", flush=True)
