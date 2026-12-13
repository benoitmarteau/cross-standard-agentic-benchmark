"""Live status of the cross-standard agent sweep: per-config and per-standard cell breakdown.

A cell = one (model x standard x config) = the 649 applicable cohort questions. The in-scope grid is
5 standards x 10 configs x 12 models = 600 cells. Fast (filename based, no JSON parse). Prints a snapshot
table; used by the monitor loop to keep the status current.

  PYTHONPATH=code:data/raw_data:data/GT:results python -m analysis.sweep_status
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import time
from collections import defaultdict

from configs.models import ALL_SWEEP_MODELS
from configs.paths import CROSS_STANDARD_GT_JSONL, RESULTS

SURF = ["raw", "omop_cdm", "omop_source", "fhir", "fhir_sql"]
CFG = ["baseline", "t1_selfcorrect", "t2_docs", "t3_vocab", "t4_code",
       "oracle", "pair_t3t1", "pair_t2t3", "t5_selfconsist", "be"]
TRACE_DIR = RESULTS.parent / "xstd"
USER = os.environ.get("USER", "")


def _expected():
    from analysis.run_xstd import build_tasks
    rows = [json.loads(l) for l in open(CROSS_STANDARD_GT_JSONL) if l.strip()]
    return {(s, c): set(t["id"] for t in build_tasks(rows, s, c)[0]) for s in SURF for c in CFG}


def _present():
    pres = defaultdict(set)
    for f in glob.glob(str(TRACE_DIR / "*.json")):
        p = os.path.basename(f)[:-5].split("__", 3)
        if len(p) >= 4:
            pres[(p[0], p[1], p[2])].add(p[3])
    return pres


def _cells_in_state():
    out = subprocess.run('squeue -u %s -h -o "%%j|%%T"' % USER, shell=True,
                         capture_output=True, text=True).stdout
    run, pend = set(), set()
    for line in out.splitlines():
        nm, _, st = line.strip().partition("|")
        if not nm.startswith("xstd_"):
            continue
        b = nm[len("xstd_"):]
        cell = next(((b[:-(len(s) + 1)], s) for s in sorted(SURF, key=len, reverse=True)
                     if b.endswith("_" + s)), None)
        if cell:
            (run if st == "RUNNING" else pend if st == "PENDING" else set()).add(cell)
    return run, pend


def snapshot():
    exp = _expected()
    pres = _present()
    run, pend = _cells_in_state()

    def status(m, s, c):
        if exp[(s, c)] and pres.get((m, s, c), set()) >= exp[(s, c)]:
            return "done"
        if (m, s) in run:
            return "inprog"
        if (m, s) in pend:
            return "queued"
        return "notsub"

    lines = []
    lines.append(time.strftime("=== SWEEP STATUS %Y-%m-%d %H:%M:%S ==="))
    ctrl_pids = []          # only real python controller processes, not the bash monitor matching the name
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if not open("/proc/%s/comm" % pid).read().startswith("python"):
                continue
            if "sweep_controller.py" in open("/proc/%s/cmdline" % pid, "rb").read().decode("latin1"):
                ctrl_pids.append(pid)
        except Exception:
            pass
    ctrl = ",".join(ctrl_pids)
    nrun = len([1 for l in subprocess.run('squeue -u %s -h -t RUNNING -o "%%j"' % USER, shell=True,
                capture_output=True, text=True).stdout.splitlines() if "xstd" in l])
    npend = len([1 for l in subprocess.run('squeue -u %s -h -t PENDING -o "%%j"' % USER, shell=True,
                 capture_output=True, text=True).stdout.splitlines() if "xstd" in l])
    lines.append(f"controller={'ALIVE pid ' + ctrl if ctrl else 'DOWN'} | jobs running={nrun} pending={npend} "
                 f"| traces={sum(len(v) for v in pres.values())}")
    lines.append(f"{'config':16s} {'cells':>5s} {'done':>5s} {'run':>5s} {'queue':>5s} {'wait':>5s}")
    tot = defaultdict(int)
    for c in CFG:
        cnt = defaultdict(int)
        for s in SURF:
            for m in ALL_SWEEP_MODELS:
                cnt[status(m, s, c)] += 1
        lines.append(f"{c:16s} {60:>5d} {cnt['done']:>5d} {cnt['inprog']:>5d} {cnt['queued']:>5d} {cnt['notsub']:>5d}")
        for k in ("done", "inprog", "queued", "notsub"):
            tot[k] += cnt[k]
    lines.append("-" * 44)
    lines.append(f"{'TOTAL':16s} {600:>5d} {tot['done']:>5d} {tot['inprog']:>5d} {tot['queued']:>5d} {tot['notsub']:>5d}")
    lines.append(f"per-standard done:  " + "  ".join(
        f"{s}={sum(1 for c in CFG for m in ALL_SWEEP_MODELS if status(m, s, c) == 'done')}/120" for s in SURF))
    return "\n".join(lines), tot["done"]


if __name__ == "__main__":
    txt, done = snapshot()
    print(txt)
    print(f"DONE_CELLS={done}")
