"""Fast preliminary look at the cross-standard sweep: threaded scoring (NFS I/O bound) of whatever
traces exist so far, grouped by surface and config. Reuses xstd_score; does not export."""
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from configs.paths import RESULTS
import analysis.xstd_score as S

TRACE_DIR = RESULTS.parent / "xstd"
GT = S.load_gt()


def score_one(name):
    try:
        tr = json.load(open(TRACE_DIR / name))
    except Exception:
        return None
    qid = tr.get("id")
    g = GT.get(qid)
    if g is None:
        return None
    sc = S.score_trace(tr, g, tr["surface"])
    at = g.get("answer_type", "?")
    meta = g.get("meta") or {}
    diff = g.get("difficulty", meta.get("difficulty", "?"))
    return (tr["model"], tr["surface"], tr["config"], sc.get("outcome"),
            sc.get("p"), sc.get("r"), sc.get("f1"), bool(sc.get("is_correct")),
            at, diff, tr.get("abstained"), tr.get("n_errors", 0))


def main():
    # only score the configs we report (default baseline+oracle) to keep NFS file reads small/fast
    want = os.environ.get("QL_CONFIGS", "baseline,oracle").split(",")
    tags = tuple(f"__{c}__" for c in want)
    names = [e.name for e in os.scandir(TRACE_DIR)
             if e.name.endswith(".json") and any(t in e.name for t in tags)]
    print(f"scoring {len(names)} traces (configs={want}) ...", flush=True)
    agg = defaultdict(lambda: {"n": 0, "correct": 0, "silent": 0, "explicit": 0, "hallu": 0,
                               "p": 0.0, "r": 0.0, "f1": 0.0, "pr_n": 0})
    # recall-overlap distribution per surface (baseline, set-type answers that produced something):
    # how much of the gold set did the agent capture? bands are recall ranges.
    BANDS = ["=0", "1-25", "26-50", "51-75", "76-99", "=100"]

    def band_of(r):
        if r <= 0: return "=0"
        if r < 0.26: return "1-25"
        if r < 0.51: return "26-50"
        if r < 0.76: return "51-75"
        if r < 1.0: return "76-99"
        return "=100"
    bands = defaultdict(lambda: {b: 0 for b in BANDS} | {"n": 0, "rsum": 0.0, "psum": 0.0})
    with ProcessPoolExecutor(max_workers=24) as ex:
        for res in ex.map(score_one, names, chunksize=200):
            if res is None:
                continue
            model, surface, config, outcome, p, r, f1, corr, at, diff, abst, nerr = res
            keys = [("surface", surface, config), ("model", model, config)]
            if config == "baseline":   # difficulty + answer_type cuts, pooled over models/surfaces
                keys += [("atype", at, config), ("difficulty", f"L{diff}", config)]
            for key in keys:
                a = agg[key]
                a["n"] += 1
                a["correct"] += int(outcome == "correct")
                a["silent"] += int(outcome == "silent_failure")
                a["explicit"] += int(outcome == "explicit_failure")
                a["hallu"] += int(outcome == "hallucination")
                if p is not None:
                    a["p"] += p; a["r"] += r; a["f1"] += f1; a["pr_n"] += 1
            if r is not None and at in (
                    "set", "set_subjects", "set_pairs", "set_codes", "ranked_set"):
                b = bands[config]   # distribution per config, pooled over surfaces
                b[band_of(r)] += 1; b["n"] += 1; b["rsum"] += r; b["psum"] += (p or 0.0)

    out = open(RESULTS.parent / "xstd_quicklook.txt", "w")

    def w(line=""):
        out.write(line + "\n"); out.flush()

    w(f"scored {sum(v['n'] for k, v in agg.items() if k[0]=='surface')} surface-rows "
      f"({len(names)} traces)")

    def dump(kind, configs):
        w(f"\n==== by {kind}  (config in {configs}) ====")
        w(f"{'group':14} {'cfg':16} {'N':>6} {'corr%':>6} {'silent%':>7} "
          f"{'expl%':>6} {'meanP':>6} {'meanR':>6} {'meanF1':>6}")
        rows = [(k, v) for k, v in agg.items() if k[0] == kind and k[2] in configs]
        for (_, grp, cfg), v in sorted(rows, key=lambda x: (cfg_key(x[0][2]), x[0][1])):
            n = v["n"]; prn = max(v["pr_n"], 1)
            w(f"{grp:14} {cfg:16} {n:6d} {100*v['correct']/n:6.1f} {100*v['silent']/n:7.1f} "
              f"{100*v['explicit']/n:6.1f} {v['p']/prn:6.3f} {v['r']/prn:6.3f} {v['f1']/prn:6.3f}")

    CFG_ORDER = ["baseline", "baseline_nocot", "t1_selfcorrect", "t2_docs", "t3_vocab", "t4_code",
                 "pair_t3t1", "pair_t2t3", "t5_selfconsist", "be", "oracle"]

    def cfg_key(c):
        return (CFG_ORDER.index(c) if c in CFG_ORDER else 99, c)

    def dump_recall_bands():
        w("\n==== RECALL overlap distribution by CONFIG (set-type answers, pooled surfaces) ====")
        w("    how much of the gold cohort did the agent capture, and does help shift it up?")
        w(f"{'config':16} {'N':>6} {'meanR':>6} {'meanP':>6}   " + "  ".join(f"{b+'%':>7}" for b in BANDS))
        for cfg in sorted(bands, key=cfg_key):
            b = bands[cfg]; n = max(b["n"], 1)
            cells = "  ".join(f"{100*b[bd]/n:6.1f}" for bd in BANDS)
            w(f"{cfg:16} {b['n']:6d} {b['rsum']/n:6.3f} {b['psum']/n:6.3f}   {cells}")

    ALLCFG = sorted({k[2] for k in agg}, key=cfg_key)
    dump("surface", ALLCFG)
    dump("model", ["baseline"])
    dump("atype", ["baseline"])
    dump("difficulty", ["baseline"])
    dump_recall_bands()
    out.close()
    print("WROTE results/xstd_quicklook.txt", flush=True)


if __name__ == "__main__":
    main()
