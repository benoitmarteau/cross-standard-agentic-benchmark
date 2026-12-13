#!/usr/bin/env python
"""FAST filter table: per-model capability on a few meaningful cells. Reuses .score_store.pkl where a cell
is cached; scores only the missing cells on the fly (small). Prints a ranked discard table. No full re-score."""
import os, json, pickle, statistics as st
from pathlib import Path
from multiprocessing import Pool
import analysis.xstd_score as S
from configs.paths import CROSS_STANDARD_GT_JSONL
from analysis.run_xstd import build_tasks, _trace_path

S.CROSS_STANDARD_GT_JSONL = CROSS_STANDARD_GT_JSONL
ROWS = [json.loads(l) for l in open(CROSS_STANDARD_GT_JSONL) if l.strip()]
GT = {r["qid"]: r for r in ROWS}
STORE = Path("results/analysis/.score_store.pkl")
CELLS = pickle.loads(STORE.read_bytes())["cells"] if STORE.exists() else {}

MODELS = ["gemma4-31b", "gpt-oss-120b", "gemma4-26b-a4b", "llama33-70b", "medgemma-27b",
          "gemma4-e4b", "med42-70b", "llama31-8b", "med42-8b", "llama4-scout"]
# meaningful, cheap cells: raw baseline (schema-only capability), raw peak (codes+all help = ceiling),
# omop_source & fhir baseline (does capability transfer across standards)
PROBE = [("raw", "baseline"), ("raw", "oracle_ceiling"), ("omop_source", "baseline"), ("fhir", "baseline")]
MEGA = 250_000_000


def _init(gt):
    import analysis.xstd_score as _S; _S.CROSS_STANDARD_GT_JSONL = Path(gt)


def score_one(t):
    m, s, c, q = t
    p = _trace_path(m, s, c, q)
    if not p.exists(): return None
    try:
        if p.stat().st_size > MEGA: return 0.0
        r = S.score_trace(json.loads(p.read_text()), GT[q], s)
    except Exception:
        return None
    return r.get("f1")


def cell_meanf1(m, s, c, pool):
    if (m, s, c) in CELLS:                       # cached -> instant
        fs = [r["f1"] for r in CELLS[(m, s, c)]["recs"] if r.get("f1") is not None]
        return st.mean(fs) if fs else float("nan")
    qids = [t["id"] for t in build_tasks(ROWS, s, c)[0]]     # score on the fly
    fs = [f for f in pool.map(score_one, [(m, s, c, q) for q in qids]) if f is not None]
    return st.mean(fs) if fs else float("nan")


if __name__ == "__main__":
    rows = []
    with Pool(int(os.environ.get("NPROC", "12")), initializer=_init, initargs=(str(CROSS_STANDARD_GT_JSONL),)) as pool:
        for m in MODELS:
            vals = {(s, c): cell_meanf1(m, s, c, pool) for s, c in PROBE}
            rows.append((m, vals))
            print(f"...scored {m}", flush=True)
    rb = lambda v: v[("raw", "oracle_ceiling")]
    rows.sort(key=lambda r: -(rb(r[1]) if rb(r[1]) == rb(r[1]) else -1))
    print("\n" + "=" * 84)
    print(f"{'model':16} {'raw_base':>9} {'raw_PEAK':>9} {'omop_base':>10} {'fhir_base':>10}   verdict")
    print("-" * 84)
    for m, v in rows:
        pk = v[("raw", "oracle_ceiling")]
        verdict = "FLOOR (discard?)" if (pk != pk or pk < 0.15) else ("weak" if pk < 0.30 else "OK")
        print(f"{m:16} {v[('raw','baseline')]:>9.3f} {pk:>9.3f} "
              f"{v[('omop_source','baseline')]:>10.3f} {v[('fhir','baseline')]:>10.3f}   {verdict}")
