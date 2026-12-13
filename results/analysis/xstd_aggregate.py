"""Aggregate cross-standard benchmark traces -> a scored long-format results table + grouped summaries.

For every results/xstd/<model>__<surface>__<config>__<qid>.json trace we score it against the GT and emit ONE
tidy row carrying the outcome AND the question's GT metadata (family, difficulty, query_class, domains,
clinical_source, answer_type, cohort size). That long table (results/xstd_scored.parquet/.csv) is the single
analysis substrate: ANY subset analysis — by difficulty, by family, by query class, by domain — is just a
groupby/filter on it. The CLI prints a grouped summary over whatever axes you pass to --by.

Provenance: a config NAME is immutable (filename = model__surface__config__qid). config_spec records the
resolved stack as an automatic backstop; _check_config_consistency flags any label that mixes two stacks.

Usage:
  python -m analysis.xstd_aggregate --by surface,config          # headline
  python -m analysis.xstd_aggregate --by surface,difficulty      # difficulty curves
  python -m analysis.xstd_aggregate --by surface,config,family   # per-family
  python -m analysis.xstd_aggregate --export                     # (re)write the long table only
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from collections import defaultdict

from configs.paths import RESULTS
import analysis.xstd_score as S

TRACE_DIR = RESULTS.parent / "xstd"
SCORED_PARQUET = RESULTS.parent / "xstd_scored.parquet"
SCORED_CSV = RESULTS.parent / "xstd_scored.csv"

# every column available to --by (trace identity + GT metadata subsets)
GROUP_AXES = ["surface", "config", "model", "family", "answer_type",
              "difficulty", "difficulty_label", "query_class", "domains", "clinical_source"]


def score_all():
    gt = S.load_gt()
    rows = []
    for f in glob.glob(str(TRACE_DIR / "*.json")):
        try:
            tr = json.load(open(f))
        except Exception:
            continue
        qid = tr.get("id")
        if qid not in gt:
            continue
        g = gt[qid]
        m = g.get("meta") or {}
        sc = S.score_trace(tr, g, tr["surface"])
        rows.append({
            "model": tr["model"], "surface": tr["surface"], "config": tr["config"], "qid": qid,
            # --- GT metadata for subset analysis ---
            "family": g["family"], "answer_type": g["answer_type"],
            "difficulty": m.get("difficulty"), "difficulty_label": m.get("difficulty_label"),
            "query_class": m.get("query_class"), "domains": "|".join(m.get("domains") or []),
            "clinical_source": m.get("clinical_source"), "cohort_size_raw": m.get("cohort_size_raw"),
            # --- outcome ---
            "outcome": sc["outcome"], "is_correct": sc["is_correct"],
            "f1": sc.get("f1"), "precision": sc.get("p"), "recall": sc.get("r"),
            "tokens": tr.get("total_tokens", 0), "n_steps": tr.get("n_steps"),
            "config_spec": json.dumps(tr.get("config_spec"), sort_keys=True) if tr.get("config_spec") else None,
        })
    _check_config_consistency(rows)
    return rows


def _check_config_consistency(rows):
    """Backstop for the parallel-edit hazard: within each (surface, config), every trace carrying a
    config_spec must share the SAME resolved stack (else a label silently mixes two configs)."""
    specs = defaultdict(set)
    for r in rows:
        if r.get("config_spec"):
            specs[(r["surface"], r["config"])].add(r["config_spec"])
    bad = {k: v for k, v in specs.items() if len(v) > 1}
    if bad:
        print("!!! CONFIG CONTAMINATION — a (surface,config) cell mixes resolved stacks (re-run that cell):")
        for (surf, cfg), v in bad.items():
            print(f"    {surf}/{cfg}: {sorted(v)}")
    else:
        print("config consistency: OK")


def export(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_parquet(SCORED_PARQUET, index=False)
    df.to_csv(SCORED_CSV, index=False)
    print(f"exported {len(df)} scored rows -> {SCORED_PARQUET.name} / {SCORED_CSV.name}")
    return df


def summarize(rows, keys):
    agg = defaultdict(list)
    for r in rows:
        agg[tuple(r.get(k) for k in keys)].append(r)
    out = []
    for key, rs in sorted(agg.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        n = len(rs)
        f1s = [r["f1"] for r in rs if isinstance(r["f1"], (int, float))]
        out.append(dict(zip(keys, key)) | {
            "n": n,
            "correct%": round(100 * sum(r["is_correct"] for r in rs) / n, 1),
            "silent%": round(100 * sum(r["outcome"] == "silent_failure" for r in rs) / n, 1),
            "explicit%": round(100 * sum(r["outcome"] == "explicit_failure" for r in rs) / n, 1),
            "meanF1": round(st.mean(f1s), 3) if f1s else None,
            "tokens": int(st.mean([r["tokens"] for r in rs])) if rs else 0,
        })
    return out


def coverage():
    """Run manifest: per (surface, config), how many of the 12 sweep models have a COMPLETE cell (= all
    applicable questions answered), how many are partial, and which are missing. Scans trace filenames
    (fast, no scoring). 'expected' applicable counts come from run_xstd.build_tasks."""
    import json as _j
    from configs.models import ALL_SWEEP_MODELS
    from configs.paths import CROSS_STANDARD_GT_JSONL
    from analysis.run_xstd import build_tasks, CONFIGS, BE
    gt_rows = [_j.loads(l) for l in open(CROSS_STANDARD_GT_JSONL) if l.strip()]
    surfaces = ["raw", "omop_cdm", "omop_source", "fhir", "fhir_sql"]
    configs = list(CONFIGS) + ["be"]
    present = defaultdict(int)
    for f in glob.glob(str(TRACE_DIR / "*.json")):
        parts = f.split("/")[-1][:-5].split("__", 3)
        if len(parts) >= 3:
            present[(parts[0], parts[1], parts[2])] += 1
    print(f"{'surface':12s} {'config':16s} {'expect':>6s} {'complete':>8s} {'partial':>7s} {'missing':>7s}")
    for s in surfaces:
        for c in configs:
            exp = len(build_tasks(gt_rows, s, c)[0])
            if exp == 0:
                continue
            comp = part = miss = 0
            for m in ALL_SWEEP_MODELS:
                n = present.get((m, s, c), 0)
                comp += (n >= exp); part += (0 < n < exp); miss += (n == 0)
            flag = "" if comp == len(ALL_SWEEP_MODELS) else ("  <-- incomplete" if comp else "  <-- NOT STARTED")
            print(f"{s:12s} {c:16s} {exp:>6d} {comp:>6d}/12 {part:>7d} {miss:>7d}{flag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--by", default="surface,config", help="comma list of group axes: " + ",".join(GROUP_AXES))
    ap.add_argument("--export", action="store_true", help="(re)write the scored long table to parquet+csv")
    ap.add_argument("--filter", default="", help="col=val[,col=val] to restrict rows, e.g. difficulty=4")
    ap.add_argument("--coverage", action="store_true", help="run manifest: per-cell completion vs expected")
    args = ap.parse_args()
    if args.coverage:
        coverage(); return
    rows = score_all()
    if not rows:
        print("no scored traces yet."); return
    print(f"scored {len(rows)} traces from {TRACE_DIR}")
    try:
        export(rows)
    except Exception as e:
        print(f"(parquet/csv export skipped: {e})")
    if args.export:
        return
    if args.filter:
        for kv in args.filter.split(","):
            c, v = kv.split("="); rows = [r for r in rows if str(r.get(c)) == v]
        print(f"filtered to {len(rows)} rows ({args.filter})")
    keys = [k.strip() for k in args.by.split(",") if k.strip() in GROUP_AXES]
    table = summarize(rows, keys)
    hdr = keys + ["n", "correct%", "silent%", "explicit%", "meanF1", "tokens"]
    print("  ".join(f"{h:>12s}" for h in hdr))
    for r in table:
        print("  ".join(f"{str(r[h]):>12s}" for h in hdr))


if __name__ == "__main__":
    main()
