#!/usr/bin/env python
"""Per-model performance summary from the persisted score store (.score_store.pkl) -- NO re-scoring.
Answers 'which models to discard for poor performance': ranks all models by capability with
baseline (schema-only), peak (best config), overall mean F1, and outcome mix.

Reads results/analysis/.score_store.pkl:
  cells[(model,surface,config)] = {"n": int, "recs": [{f1,p,r,exact,tok,steps,time,outcome}, ...]}
Set-valued cells carry f1; scalar/abstain cells have f1=None but an outcome -> use is_correct via outcome=='correct'.
"""
import pickle, collections, statistics as st
from pathlib import Path

STORE = Path("results/analysis/.score_store.pkl")
MODELS = ["gemma4-31b", "gpt-oss-120b", "gemma4-26b-a4b", "llama33-70b", "medgemma-27b",
          "gemma4-e4b", "med42-70b", "llama31-8b", "med42-8b", "llama4-scout"]
SURFACES = ["raw", "omop_source", "omop_cdm", "fhir_sql", "fhir"]

cells = pickle.loads(STORE.read_bytes())["cells"]


def recs(m, s=None, c=None):
    out = []
    for (mm, ss, cc), v in cells.items():
        if mm != m: continue
        if s is not None and ss != s: continue
        if c is not None and cc != c: continue
        out.extend(v["recs"])
    return out


def mean_f1(rs):
    fs = [r["f1"] for r in rs if r.get("f1") is not None]
    return st.mean(fs) if fs else float("nan")


def acc(rs):  # fraction 'correct' over ALL cells (incl scalar/abstain), the headline accuracy
    return (sum(1 for r in rs if r.get("outcome") == "correct") / len(rs)) if rs else float("nan")


def peak_raw(m):  # best mean-F1 config on raw (the easiest surface) = ceiling capability
    best, bc = -1.0, None
    by = collections.defaultdict(list)
    for (mm, ss, cc), v in cells.items():
        if mm == m and ss == "raw": by[cc].extend(v["recs"])
    for cc, rs in by.items():
        f = mean_f1(rs)
        if f == f and f > best: best, bc = f, cc
    return best, bc


rows = []
for m in MODELS:
    allr = recs(m)
    rows.append({
        "m": m, "n": len(allr),
        "overall_f1": mean_f1(allr), "overall_acc": acc(allr),
        "raw_base": mean_f1(recs(m, "raw", "baseline")),
        "raw_peak": peak_raw(m),
        "omop_base": mean_f1(recs(m, "omop_source", "baseline")),
        "fhir_base": mean_f1(recs(m, "fhir", "baseline")),
    })

rows.sort(key=lambda r: -(r["overall_f1"] if r["overall_f1"] == r["overall_f1"] else -1))

print(f"{'model':16} {'nrec':>7} {'overallF1':>9} {'acc%':>6} | {'raw_base':>8} {'raw_PEAK':>17} {'omop_b':>7} {'fhir_b':>7}")
print("-" * 96)
for r in rows:
    pk, pc = r["raw_peak"]
    flag = "   <-- FLOOR" if (pk != pk or pk < 0.15) else ""
    print(f"{r['m']:16} {r['n']:>7} {r['overall_f1']:>9.3f} {100*r['overall_acc']:>5.1f} | "
          f"{r['raw_base']:>8.3f} {pk:>7.3f} ({pc:<7}) {r['omop_base']:>7.3f} {r['fhir_base']:>7.3f}{flag}")
