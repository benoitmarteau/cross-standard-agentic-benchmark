#!/usr/bin/env python
"""Top-3 aggregate analysis + figures, driven ENTIRELY by top3/perqid_scored.parquet (no trace reads).
Emits, under results/analysis/top3/:
  tables:  aggregate_results.{parquet,csv,md}  (per surface x config, mean+-std over the 3 models)
           per_model_cells.{parquet,csv}       (per model x surface x config means)
  figures: agg1_performance, agg2_permodel, agg3_failuremix, agg4_technique, agg5_difficulty,
           agg6_domain, agg7_heatmap  (png+pdf)
All outputs on /storage. MPLCONFIGDIR forced to scratch so matplotlib never writes HOME.
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/claude-979782/mplconfig"); os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/analysis/top3"); FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "axes.edgecolor": "#555", "figure.dpi": 130})
df = pd.read_parquet(OUT / "perqid_scored.parquet")
MODELS = ["gemma4-31b", "gpt-oss-120b", "gemma4-26b-a4b"]
# Display names MUST match the submitted paper, which calls the primary model "Gemma 4 (31B)".
# (A previous version mislabelled these as Gemma-3-27B / Gemma-3n-A4B, contradicting the manuscript.)
MLAB = {"gemma4-31b": "Gemma-4-31B", "gpt-oss-120b": "gpt-oss-120B", "gemma4-26b-a4b": "Gemma-4-26B-A4B"}
SURF = ["raw", "omop_source", "omop_cdm", "fhir_sql", "fhir"]
SLAB = {"raw": "Raw\n(SQL)", "omop_source": "OMOP\nsrc", "omop_cdm": "OMOP\nconcept", "fhir_sql": "SQL-on\nFHIR", "fhir": "FHIR\n(REST)"}
SCOL = {"raw": "#4d9221", "omop_source": "#3690c0", "omop_cdm": "#08519c", "fhir_sql": "#e08214", "fhir": "#b2182b"}
APPROACH = [("baseline", "Baseline (schema only)", "#9e9e9e"), ("be", "Combined techniques", "#5aa9d6"),
            ("ceiling", "All techniques + more steps", "#08519c"), ("oracle", "Correct codes provided", "#e08214"),
            ("oracle_ceiling", "Codes + all techniques", "#1b7837")]
MCOL = {"gemma4-31b": "#1b7837", "gpt-oss-120b": "#762a83", "gemma4-26b-a4b": "#2166ac"}
OUTC = [("correct", "#1a9850"), ("silent_failure", "#f46d43"), ("hallucination", "#a50026"), ("explicit_failure", "#bbbbbb")]

# ---- per (model,surface,config) cell means; then aggregate mean+-std OVER models (equal weight) ----
cell = df.groupby(["model", "surface", "config"]).agg(
    f1=("f1", "mean"), p=("p", "mean"), r=("r", "mean"), acc=("is_correct", "mean"),
    tok=("tok", "mean"), steps=("steps", "mean"), sec=("sec", "mean"), n=("qid", "count")).reset_index()
for oc, _ in OUTC:
    frac = df.assign(_o=(df.outcome == oc)).groupby(["model", "surface", "config"])["_o"].mean().reset_index(name=oc)
    cell = cell.merge(frac, on=["model", "surface", "config"], how="left")
agg = cell.groupby(["surface", "config"]).agg(
    f1_mean=("f1", "mean"), f1_std=("f1", "std"), p_mean=("p", "mean"), r_mean=("r", "mean"),
    acc_mean=("acc", "mean"), tok_mean=("tok", "mean"), steps_mean=("steps", "mean"), sec_mean=("sec", "mean"),
    **{f"{oc}_frac": (oc, "mean") for oc, _ in OUTC}).reset_index()

cell.to_parquet(OUT / "per_model_cells.parquet", index=False); cell.to_csv(OUT / "per_model_cells.csv", index=False)
agg.to_parquet(OUT / "aggregate_results.parquet", index=False); agg.to_csv(OUT / "aggregate_results.csv", index=False)


def af1(s, c):
    v = agg[(agg.surface == s) & (agg.config == c)]
    return (float(v.f1_mean.iloc[0]), float(v.f1_std.iloc[0])) if len(v) else (np.nan, np.nan)


def cf1(m, s, c):
    v = cell[(cell.model == m) & (cell.surface == s) & (cell.config == c)]
    return float(v.f1.iloc[0]) if len(v) else np.nan


# ---- markdown summary table (headline configs) ----
with open(OUT / "aggregate_results.md", "w") as fh:
    fh.write("# Top-3 aggregate results (mean over Gemma-4-31B, gpt-oss-120B, Gemma-4-26B-A4B)\n\n")
    for c, lab, _ in APPROACH:
        fh.write(f"## {lab} (`{c}`)\n\n| surface | F1 (mean±std) | accuracy | correct% | silent% | halluc% | mean tokens |\n|---|---|---|---|---|---|---|\n")
        for s in SURF:
            v = agg[(agg.surface == s) & (agg.config == c)]
            if not len(v): continue
            v = v.iloc[0]
            fh.write(f"| {s} | {v.f1_mean:.3f}±{(0 if np.isnan(v.f1_std) else v.f1_std):.3f} | {v.acc_mean:.3f} | "
                     f"{100*v.correct_frac:.0f}% | {100*v.silent_failure_frac:.0f}% | {100*v.hallucination_frac:.0f}% | {v.tok_mean:.0f} |\n")
        fh.write("\n")
print("[analyze] wrote tables (aggregate_results + per_model_cells: parquet/csv/md)")

# ============================================================ AGG1: cross-standard performance (mean over 3, error=model spread)
fig, ax = plt.subplots(figsize=(11, 5.2)); x = np.arange(len(SURF)); w = 0.16
for k, (c, lab, col) in enumerate(APPROACH):
    ms = [af1(s, c)[0] for s in SURF]; es = [af1(s, c)[1] for s in SURF]
    ax.bar(x + (k - 2) * w, ms, w, yerr=es, capsize=2, color=col, label=lab, edgecolor="white", linewidth=0.4,
           error_kw=dict(elinewidth=0.8, ecolor="#666"))
ax.set_xticks(x); ax.set_xticklabels([SLAB[s] for s in SURF]); ax.set_ylim(0, 1); ax.set_ylabel("mean F1 (over 3 models)")
ax.set_title("Cross-standard retrieval performance by assistance level\n(top-3 capable models; error bars = model spread)", fontweight="bold", fontsize=13)
ax.grid(axis="x", visible=False); ax.legend(fontsize=9, ncol=2, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "agg1_performance.png"); fig.savefig(FIG / "agg1_performance.pdf"); plt.close(fig)

# ============================================================ AGG2: per-model comparison, baseline vs peak
fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), sharey=True)
for ax, (cfg, ttl) in zip(axes, [("baseline", "Baseline (schema only)"), ("oracle_ceiling", "Codes + all techniques (peak)")]):
    w = 0.25
    for j, m in enumerate(MODELS):
        vals = [cf1(m, s, cfg) for s in SURF]
        ax.bar(x + (j - 1) * w, vals, w, color=MCOL[m], label=MLAB[m], edgecolor="white", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels([SLAB[s] for s in SURF]); ax.set_ylim(0, 1)
    ax.set_title(ttl, fontweight="bold", fontsize=12.5); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("mean F1"); axes[0].legend(fontsize=9.5, frameon=False, loc="upper right")
fig.suptitle("Per-model performance by data standard", fontweight="bold", fontsize=13)
fig.tight_layout(); fig.savefig(FIG / "agg2_permodel.png"); fig.savefig(FIG / "agg2_permodel.pdf"); plt.close(fig)

# ============================================================ AGG3: failure-mode composition by surface (baseline), mean over 3
fig, ax = plt.subplots(figsize=(10, 5.0)); bottom = np.zeros(len(SURF))
for oc, col in OUTC:
    fr = agg[(agg.config == "baseline")].set_index("surface").reindex(SURF)[f"{oc}_frac"].values * 100
    ax.bar(x, fr, 0.6, bottom=bottom, color=col, label=oc.replace("_", " "), edgecolor="white", linewidth=0.4)
    bottom += np.nan_to_num(fr)
ax.set_xticks(x); ax.set_xticklabels([SLAB[s] for s in SURF]); ax.set_ylabel("% of questions"); ax.set_ylim(0, 100)
ax.set_title("Outcome composition at baseline, by data standard (mean over 3 models)", fontweight="bold", fontsize=12.5)
ax.grid(axis="x", visible=False); ax.legend(fontsize=9.5, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.16))
fig.tight_layout(); fig.savefig(FIG / "agg3_failuremix.png"); fig.savefig(FIG / "agg3_failuremix.pdf"); plt.close(fig)

# ============================================================ AGG4: technique attribution (mean F1 delta vs baseline, over models & SQL surfaces)
TECH = [("Self-correction", "reflexion"), ("Disease knowledge", "clinical_docs"), ("Code-lookup tool", "t3_vocab"),
        ("Interface docs", "t2_docs"), ("Code interpreter", "t4_code"), ("Decomposition", "decompose"),
        ("Few-shot", "fewshot"), ("Few-shot (retrieved)", "fewshot_rag"), ("Multi-candidate vote", "mcs"),
        ("Multi-agent", "multi_agent"), ("Combined (be)", "be")]
SQLS = ["raw", "omop_source", "omop_cdm", "fhir_sql"]
def delta(cfg):
    ds = []
    for m in MODELS:
        for s in SQLS:
            b = cf1(m, s, "baseline"); v = cf1(m, s, cfg)
            if not (np.isnan(b) or np.isnan(v)): ds.append(v - b)
    return (np.mean(ds) if ds else np.nan)
labs = [t[0] for t in TECH]; dvals = [delta(t[1]) for t in TECH]
order = np.argsort(dvals); labs = [labs[i] for i in order]; dvals = [dvals[i] for i in order]
fig, ax = plt.subplots(figsize=(9, 5.6))
ax.barh(range(len(labs)), dvals, color=["#1a9850" if d > 0 else "#d73027" for d in dvals], edgecolor="white")
ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=10); ax.axvline(0, color="#333", lw=0.8)
ax.set_xlabel("mean ΔF1 vs baseline (over 3 models × SQL surfaces)")
ax.set_title("Technique attribution", fontweight="bold", fontsize=12.5); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(FIG / "agg4_technique.png"); fig.savefig(FIG / "agg4_technique.pdf"); plt.close(fig)

# ============================================================ AGG5: reliability vs difficulty (mean over 3), be config
LVLS = sorted([int(v) for v in df.difficulty.dropna().unique()])
fig, ax = plt.subplots(figsize=(8, 5.0))
for s in SURF:
    ys = []
    for L in LVLS:
        sub = df[(df.surface == s) & (df.config == "be") & (df.difficulty == L) & (df.f1.notna())]
        ys.append(sub.groupby("model").f1.mean().mean() if len(sub) else np.nan)
    ax.plot(LVLS, ys, marker="o", lw=2, color=SCOL[s], label=SLAB[s].replace("\n", " "))
ax.set_xticks(LVLS); ax.set_xlabel("question difficulty level"); ax.set_ylabel("mean F1"); ax.set_ylim(0, 1)
ax.set_title("Reliability vs question difficulty (combined techniques, mean over 3 models)", fontweight="bold", fontsize=12)
ax.legend(fontsize=9.5, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "agg5_difficulty.png"); fig.savefig(FIG / "agg5_difficulty.pdf"); plt.close(fig)

# ============================================================ AGG6: reliability by data domain (mean over 3), be config
DOMS = [d for d in ["demographic", "condition", "lab", "procedure"] if d in set(df.domain.dropna())]
fig, ax = plt.subplots(figsize=(10, 5.0)); xd = np.arange(len(DOMS)); w = 0.16
for k, s in enumerate(SURF):
    ys = []
    for d in DOMS:
        sub = df[(df.surface == s) & (df.config == "be") & (df.domain == d) & (df.f1.notna())]
        ys.append(sub.groupby("model").f1.mean().mean() if len(sub) else np.nan)
    ax.bar(xd + (k - 2) * w, ys, w, color=SCOL[s], label=SLAB[s].replace("\n", " "), edgecolor="white", linewidth=0.4)
ax.set_xticks(xd); ax.set_xticklabels(DOMS); ax.set_ylim(0, 1); ax.set_ylabel("mean F1")
ax.set_title("Reliability by data domain (combined techniques, mean over 3 models)", fontweight="bold", fontsize=12)
ax.grid(axis="x", visible=False); ax.legend(fontsize=9, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.09))
fig.tight_layout(); fig.savefig(FIG / "agg6_domain.png"); fig.savefig(FIG / "agg6_domain.pdf"); plt.close(fig)

# ============================================================ AGG7: config × surface F1 heatmap (mean over 3)
CFGS = [c for c, _, _ in APPROACH] + ["reflexion", "clinical_docs", "t3_vocab", "decompose", "fewshot", "mcs", "multi_agent"]
H = np.full((len(CFGS), len(SURF)), np.nan)
for i, c in enumerate(CFGS):
    for j, s in enumerate(SURF):
        H[i, j] = af1(s, c)[0]
fig, ax = plt.subplots(figsize=(7.5, 8)); im = ax.imshow(H, cmap="viridis", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(SURF))); ax.set_xticklabels([SLAB[s].replace("\n", " ") for s in SURF], rotation=30, ha="right")
ax.set_yticks(range(len(CFGS))); ax.set_yticklabels(CFGS, fontsize=9)
for i in range(len(CFGS)):
    for j in range(len(SURF)):
        if not np.isnan(H[i, j]): ax.text(j, i, f"{H[i,j]:.2f}", ha="center", va="center", fontsize=7.5,
                                          color="white" if H[i, j] < 0.6 else "black")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="mean F1")
ax.set_title("F1 by config × standard (mean over 3 models)", fontweight="bold", fontsize=12)
fig.tight_layout(); fig.savefig(FIG / "agg7_heatmap.png"); fig.savefig(FIG / "agg7_heatmap.pdf"); plt.close(fig)

print("ANALYZE_DONE:", len(list(FIG.glob("*.png"))), "png figures +", len(list(FIG.glob("*.pdf"))), "pdf")
