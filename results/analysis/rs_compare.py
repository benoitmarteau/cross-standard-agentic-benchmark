#!/usr/bin/env python
"""Compare resolve_scaffold vs baseline vs t3_vocab on the CODE-DEFINED cohort questions, for one model+surface.
Reports mean F1 per family + vocab-tool invocation rate, over exactly the questions the scaffold applies to.
usage: MODEL=gemma4-31b SURFACE=raw python rs_compare.py
"""
import os, json, collections, statistics as st
from analysis.run_xstd import build_tasks, _oracle_block, _trace_path
import analysis.xstd_score as S
from analysis.xstd_score import score_trace
from configs.paths import CROSS_STANDARD_GT_JSONL
S.CROSS_STANDARD_GT_JSONL = CROSS_STANDARD_GT_JSONL
ROWS = [json.loads(l) for l in open(CROSS_STANDARD_GT_JSONL) if l.strip()]
GT = {r["qid"]: r for r in ROWS}
M = os.environ.get("MODEL", "gemma4-31b"); SURF = os.environ.get("SURFACE", "raw")
CONFIGS = [c for c in ["baseline", "t3_vocab", "resolve_scaffold", "resolve_steps12", "resolve_inject", "oracle"]]

# the code-defined questions the scaffold applies to (gate = _oracle_block not None), by family
scaffolded = [r["qid"] for r in ROWS
              if r["family"] in ("cohort_extract", "cohort_temporal", "cohort_param", "cohort_sequence")
              and _oracle_block(r, SURF) is not None]
sset = set(scaffolded)
fam = {r["qid"]: r["family"] for r in ROWS}

# resolve_inject only covers questions whose concept the vocab tool can resolve by name (~70). For a FAIR
# inject-vs-oracle-vs-scaffold comparison, also compute a run restricted to the INJECT-ABLE subset.
from analysis.run_xstd import _vocab_block
INJECTABLE = {r["qid"] for r in ROWS if r["qid"] in sset and _vocab_block(r, SURF) is not None}


def f1_and_invoke(cfg, subset=None):
    qids = subset if subset is not None else scaffolded
    by_fam = collections.defaultdict(list); invoked = 0; n = 0; missing = 0
    for qid in qids:
        p = _trace_path(M, SURF, cfg, qid)
        if not p.exists():
            missing += 1; continue
        try:
            tr = json.load(open(p))
        except Exception:
            continue
        sc = score_trace(tr, GT[qid], SURF)
        if sc.get("f1") is not None:
            by_fam[fam[qid]].append(sc["f1"]); n += 1
        ops = [s.get("op") for s in (tr.get("steps") or []) if s.get("kind") == "vocab"]
        if "search" in ops and "expand" in ops:
            invoked += 1
    overall = st.mean([v for vs in by_fam.values() for v in vs]) if n else float("nan")
    return overall, {f: st.mean(v) for f, v in by_fam.items()}, (invoked / max(1, n)), missing, n


print(f"=== {M} / {SURF} — code-defined questions (n scaffolded target = {len(scaffolded)}) ===")
print(f"{'config':18} {'overall F1':>10} {'invoke%':>8} {'n':>5} {'missing':>7} | per-family F1")
rows = {}
for cfg in CONFIGS:
    ov, byf, inv, miss, n = f1_and_invoke(cfg)
    rows[cfg] = ov
    pf = "  ".join(f"{f.split('_')[1][:4]}={byf.get(f, float('nan')):.3f}" for f in sorted(byf))
    print(f"{cfg:18} {ov:>10.3f} {100*inv:>7.0f}% {n:>5} {miss:>7} | {pf}")
print(f"\n=== SAME comparison restricted to the {len(INJECTABLE)} INJECT-ABLE questions (fair inject vs oracle) ===")
print(f"{'config':18} {'F1':>8} {'invoke%':>8} {'n':>5}")
for cfg in CONFIGS:
    ov, byf, inv, miss, n = f1_and_invoke(cfg, subset=INJECTABLE)
    if n:
        print(f"{cfg:18} {ov:>8.3f} {100*inv:>7.0f}% {n:>5}")
