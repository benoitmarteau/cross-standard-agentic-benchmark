#!/usr/bin/env python
"""Find + dump representative traces by failure category, to see WHY a tier fails.
usage: python inspect.py MODEL SURFACE CONFIG CATEGORY [N]
CATEGORY in {correct,near_miss,wrong,hallucinate,abstained}
"""
import json, sys
from configs.paths import CROSS_STANDARD_GT_JSONL
import analysis.xstd_score as S
from analysis.xstd_score import score_trace, gt_value
from analysis.run_xstd import build_tasks, _trace_path
S.CROSS_STANDARD_GT_JSONL = CROSS_STANDARD_GT_JSONL
ROWS = [json.loads(l) for l in open(CROSS_STANDARD_GT_JSONL) if l.strip()]
GT = {r["qid"]: r for r in ROWS}


def classify(sc):
    o, f = sc.get("outcome"), sc.get("f1")
    if o == "correct": return "correct"
    if o == "hallucination": return "hallucinate"
    if o == "explicit_failure": return "abstained"
    if f is None or f <= 0: return "wrong"
    if f >= 0.999: return "correct"
    return "near_miss"


def dump(model, surface, config, qid):
    g = GT[qid]; tr = json.load(open(_trace_path(model, surface, config, qid))); sc = score_trace(tr, g, surface)
    gold = gt_value(g, surface); fa = tr.get("final_answer")
    print("=" * 95)
    print(f"{model} | {surface}/{config} | {qid}  [{classify(sc)}]")
    print("Q:", g["nl"], f"  (answer_type={g['answer_type']}, difficulty={g['meta'].get('difficulty')})")
    print("GOLD:", str(gold)[:220], f"(|gold|={len(gold) if isinstance(gold,list) else 1})")
    print("SCORE:", {k: sc.get(k) for k in ["outcome", "f1", "p", "r", "abstained"]})
    print(f"trace: n_queries={tr.get('n_queries')} n_errors={tr.get('n_errors')} n_steps={tr.get('n_steps')} "
          f"hit_cap={tr.get('hit_step_cap')} grounded={tr.get('is_grounded')}")
    print("FINAL_ANSWER:", (str(fa)[:200] + f" (|={len(fa)})") if isinstance(fa, list) else str(fa)[:200])
    for i, s in enumerate(tr.get("steps") or []):
        print(f"  --step{i} [{s.get('kind')}]--")
        if s.get("thought"): print("   thought:", " ".join(str(s["thought"]).split())[:260])
        if s.get("query"): print("   query:", " ".join(str(s["query"]).split())[:320])
        for kk, vv in s.items():
            if kk in ("kind", "query", "thought"): continue
            print(f"   {kk}:", " ".join(str(vv).split())[:240])


def find(model, surface, config, want, n=1, maxq=500):
    ids = [t["id"] for t in build_tasks(ROWS, surface, config)[0]]
    found = []
    for qid in ids[:maxq]:
        p = _trace_path(model, surface, config, qid)
        if not p.exists(): continue
        try: sc = score_trace(json.load(open(p)), GT[qid], surface)
        except Exception: continue
        if classify(sc) == want:
            found.append(qid)
            if len(found) >= n: break
    return found


if __name__ == "__main__":
    model, surface, config, want = sys.argv[1:5]
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    qs = find(model, surface, config, want, n)
    if not qs: print(f"no {want} example for {model} {surface}/{config}")
    for q in qs: dump(model, surface, config, q)
