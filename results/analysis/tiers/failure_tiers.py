#!/usr/bin/env python
"""Categorize the 10 models into 3 performance tiers and chart their FAILURE-TYPE composition.
Reads results/analysis/.score_store.pkl (per-cell scored recs: f1 + outcome) -- no re-scoring.
Failure taxonomy (per set/scalar question, at BASELINE over the 4 SQL surfaces -- FHIR-REST excluded as it
floors everyone and would mask tier differences):
  correct     F1==1
  near_miss   0<F1<1  (partial: right shape, wrong rows -> off-by-code / boundary)
  wrong       F1==0 but grounded in real query output (silent_failure) -- confidently wrong
  hallucinate confident wrong whose values were never observed (is_grounded False)
  abstained   explicit_failure (gave up / all queries errored)
"""
import os, pickle, collections
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_x"); os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/analysis/tiers"); OUT.mkdir(parents=True, exist_ok=True)
cells = pickle.loads(Path("results/analysis/.score_store.pkl").read_bytes())["cells"]

TIERS = [
    ("Well (strong)",   "#1a9850", ["gemma4-31b", "gpt-oss-120b", "gemma4-26b-a4b"]),
    ("Medium (moderate)", "#fdae61", ["llama4-scout", "gemma4-e4b", "llama33-70b", "medgemma-27b"]),
    ("Poor (floor)",    "#d73027", ["med42-70b", "llama31-8b", "med42-8b"]),
]
MLAB = {"gemma4-31b": "Gemma-3-27B", "gpt-oss-120b": "gpt-oss-120B", "gemma4-26b-a4b": "Gemma-3n-A4B",
        "llama4-scout": "Llama-4-Scout", "gemma4-e4b": "Gemma-3n-E4B", "llama33-70b": "Llama-3.3-70B",
        "medgemma-27b": "MedGemma-27B", "med42-70b": "Med42-70B", "llama31-8b": "Llama-3.1-8B", "med42-8b": "Med42-8B"}
SQLS = {"raw", "omop_source", "omop_cdm", "fhir_sql"}
CATS = [("correct", "#1a9850"), ("near_miss", "#91cf60"), ("wrong", "#fee08b"),
        ("hallucinate", "#d73027"), ("abstained", "#999999")]


def cat(rec):
    o, f = rec.get("outcome"), rec.get("f1")
    if o == "correct": return "correct"
    if o == "hallucination": return "hallucinate"
    if o == "explicit_failure": return "abstained"
    # silent_failure
    if f is None or f <= 0.0: return "wrong"
    if f >= 0.999: return "correct"
    return "near_miss"


def comp(model, config="baseline"):
    c = collections.Counter(); tot = 0
    for (m, s, cc), v in cells.items():
        if m != model or cc != config or s not in SQLS: continue
        for r in v["recs"]:
            c[cat(r)] += 1; tot += 1
    return {k: (c[k] / tot if tot else 0.0) for k, _ in CATS}, tot


order = [m for _, _, ms in TIERS for m in ms]
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(order)); bottoms = np.zeros(len(order))
comps = {m: comp(m)[0] for m in order}
for ck, col in CATS:
    vals = np.array([comps[m][ck] * 100 for m in order])
    ax.bar(x, vals, 0.72, bottom=bottoms, color=col, label=ck, edgecolor="white", linewidth=0.5)
    bottoms += vals
ax.set_xticks(x); ax.set_xticklabels([MLAB[m] for m in order], rotation=30, ha="right", fontsize=10)
ax.set_ylabel("% of questions (baseline, SQL surfaces)"); ax.set_ylim(0, 100)
# tier separators + labels
i = 0
for tname, tcol, ms in TIERS:
    x0 = i - 0.45; x1 = i + len(ms) - 0.55
    ax.axvspan(x0, x1, color=tcol, alpha=0.06, zorder=0)
    ax.text((x0 + x1) / 2, 103, tname, ha="center", va="bottom", fontsize=11, fontweight="bold", color=tcol)
    if i > 0: ax.axvline(i - 0.5, color="#cccccc", lw=1, ls="--")
    i += len(ms)
ax.set_title("Failure-type composition by performance tier", fontsize=14, fontweight="bold", pad=28)
ax.legend(ncol=5, fontsize=9.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.28))
ax.grid(axis="x", visible=False); ax.set_ylim(0, 108)
fig.tight_layout(); fig.savefig(OUT / "failure_tiers.png", bbox_inches="tight"); fig.savefig(OUT / "failure_tiers.pdf", bbox_inches="tight")

# print the numbers
print(f"{'model':16} {'tier':8} | " + "  ".join(f"{k:>10}" for k, _ in CATS))
for tname, _, ms in TIERS:
    for m in ms:
        c, tot = comp(m)
        print(f"{MLAB[m]:16} {tname[:7]:8} | " + "  ".join(f"{100*c[k]:>9.1f}%" for k, _ in CATS) + f"   (n={tot})")
print("TIERS_DONE ->", OUT / "failure_tiers.png")
