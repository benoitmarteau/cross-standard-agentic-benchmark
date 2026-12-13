import json, os
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import numpy as np
from collections import Counter
import analysis.xstd_score as S
from configs.paths import CROSS_STANDARD_GT_JSONL as _DEFAULT_GT

# ---- data source (parametrized so the SAME script serves the 1k archive and the future 10k run) ----
# XSTD_GT_JSONL : the ground-truth jsonl to score against (default = current canonical GT)
# XSTD_TRACE_DIR: directory of per-(model,surface,config,qid) trace JSONs (default = live results/xstd)
# XSTD_FIG_OUT  : output directory for the figures
GT_JSONL = Path(os.environ.get("XSTD_GT_JSONL", str(_DEFAULT_GT)))
TRACE_DIR = Path(os.environ.get("XSTD_TRACE_DIR", "results/xstd"))
CROSS_STANDARD_GT_JSONL = GT_JSONL                       # consumed by the loader below
# CRITICAL: xstd_score.gt_value resolves the gold sidecars (records/*.json) via the MODULE-level
# CROSS_STANDARD_GT_JSONL, independent of the GT rows we pass. Pin it to GT_JSONL or 1k traces get
# scored against 10k golds -> silently HALVED, wrong F1. (Audited 2026-06-28.)
S.CROSS_STANDARD_GT_JSONL = GT_JSONL
def _trace_path(model, surface, config, qid):           # mirrors run_xstd._trace_path exactly
    return TRACE_DIR / f"{model}__{surface}__{config}__{qid}.json"
print(f"[make_figures] GT={GT_JSONL}  TRACE_DIR={TRACE_DIR}  (sidecar dir={GT_JSONL.parent}/records)")

plt.rcParams.update({
    "figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white",
    "text.color":"#1a1a1a","axes.labelcolor":"#1a1a1a","xtick.color":"#1a1a1a","ytick.color":"#1a1a1a",
    "axes.edgecolor":"#555","font.size":11,"axes.grid":True,"grid.color":"#e3e3e3","grid.linewidth":0.8,
    "axes.axisbelow":True,"figure.dpi":130,
    "pdf.fonttype":42,"ps.fonttype":42})   # TrueType, not Type 3: IEEE/ACM camera-ready font rule
rows={r["qid"]:r for r in (json.loads(l) for l in open(CROSS_STANDARD_GT_JSONL) if l.strip())}
M=os.environ.get("XSTD_MODEL","gemma4-31b")   # single-model panel; override to score e.g. medgemma-27b
SURF=["raw","omop_source","omop_cdm","fhir","fhir_sql"]
SLAB={"raw":"Raw MIMIC\n(SQL)","omop_source":"OMOP source\n(SQL)","omop_cdm":"OMOP concept\n(SQL)","fhir":"FHIR\n(REST)","fhir_sql":"SQL-on-FHIR"}
SLAB_S={"raw":"Raw\n(SQL)","omop_source":"OMOP\nsrc","omop_cdm":"OMOP\nconcept","fhir":"FHIR\n(REST)","fhir_sql":"SQL-on\nFHIR"}
OUT=os.environ.get("XSTD_FIG_OUT","results/analysis/figures/clean_2026-06-27"); os.makedirs(OUT,exist_ok=True)
# TIGHT mode (XSTD_TIGHT=1): drop the in-figure suptitle + grey METHOD footnote on the FOUR paper figures,
# because the LaTeX \caption already carries that text and the duplication wastes vertical space (paper is
# 1 page over). Other figures (cost/heatmap/domain) keep their titles since they are not in the manuscript.
TIGHT=os.environ.get("XSTD_TIGHT")=="1"
# PRINT mode (XSTD_PRINT=1): draw fig1/fig3 at their TRUE printed size (IEEEtran conference:
# textwidth 7.14in, columnwidth 3.49in) so \includegraphics places them 1:1 and every font renders
# at the pt size set here. Previously fig1 was drawn 14.5in wide and printed at ~6in, i.e. scaled to
# 41%, which turned 9pt tick labels into 3.7pt and made the figures unreadable in the PDF.
PRINT=os.environ.get("XSTD_PRINT")=="1"
TW_IN, CW_IN = 7.14, 3.49          # IEEEtran conference \textwidth / \columnwidth, measured
def P(normal, printed): return printed if PRINT else normal
_MLABEL={"gemma4-31b":"gemma-4-31B","gemma4-26b-a4b":"gemma-4-26B-A4B","gemma4-e4b":"gemma-4-E4B",
         "llama33-70b":"Llama-3.3-70B","llama31-8b":"Llama-3.1-8B","med42-8b":"Med42-8B","med42-70b":"Med42-70B",
         "medgemma-27b":"MedGemma-27B","gpt-oss-120b":"gpt-oss-120B","llama4-scout":"Llama-4-Scout"}.get(M,M)
METHOD=("" if TIGHT else
        f"{_MLABEL}  ·  F1/precision/recall averaged over set-valued questions (n≈545); 'codes-provided' arms use the 382 code-defined subset")
def suptitle(fig,*a,**k):
    if not TIGHT: fig.suptitle(*a,**k)
SAVE_KW={"bbox_inches":"tight"} if TIGHT else {}

# Optional per-question parquet (e.g. top3/perqid_scored.parquet): if set, fig6/fig7 read difficulty/domain
# F1 from it instead of RE-READING every trace per (surface,config) -- that path is slow off /storage and blew
# the SLURM walltime. Same scorer produced the parquet, so the values are identical, just precomputed.
_PERQID=None
_pq=os.environ.get("XSTD_PERQID_PARQUET")
if _pq and Path(_pq).exists():
    import pandas as _pd
    _d=_pd.read_parquet(_pq); _d=_d[_d["model"]==M]
    if len(_d): _PERQID=_d; print(f"[make_figures] fig6/7 from parquet {_pq} ({len(_d)} rows for {M})")

# ---------------- data loader: per (surface,config) -> list of records {f1,p,r,exact,tok,steps,time,outcome}
# Scoring ~62k traces takes ~1-2 min, so cache the scored records to disk keyed by (trace dir, GT).
# Delete the .score_cache_*.pkl (or set XSTD_NO_CACHE=1) to force a re-score.
import pickle, hashlib
_SIG=hashlib.md5(f"{TRACE_DIR}|{GT_JSONL}".encode()).hexdigest()[:10]
_CACHE_FILE=Path(OUT)/f".score_cache_{_SIG}.pkl"
if _CACHE_FILE.exists() and os.environ.get("XSTD_NO_CACHE")!="1":
    _cache=pickle.loads(_CACHE_FILE.read_bytes()); print(f"[make_figures] loaded score cache ({len(_cache)} cells) from {_CACHE_FILE.name}")
else:
    _cache={}
def recs(s,c):
    if (s,c) in _cache: return _cache[(s,c)]
    out=[]
    for q in rows:
        p=_trace_path(M,s,c,q)
        if not p.exists(): continue
        try:
            tr=json.loads(p.read_text()); sc=S.score_trace(tr,rows[q],s)
        except Exception: continue
        f1=sc.get("f1")
        out.append({"f1":f1,"p":sc.get("p"),"r":sc.get("r"),
                    "exact":(1.0 if (f1 is not None and f1>=0.999) else 0.0),
                    "tok":tr.get("total_tokens") or ((tr.get("prompt_tokens") or 0)+(tr.get("completion_tokens") or 0)),
                    "steps":tr.get("n_steps") or 0,
                    "time":(tr.get("gen_seconds") or 0)+(tr.get("retrieval_seconds") or 0),  # wall-clock per question
                    "outcome":sc.get("outcome","?")})
    _cache[(s,c)]=out; return out
def agg(s,c,key):
    v=[x[key] for x in recs(s,c) if x.get(key) is not None]
    return (sum(v)/len(v)) if v else np.nan
def f1(s,c): return agg(s,c,"f1")

# ---------------- clean names
APPROACH=[("baseline","Baseline (schema only)","#9e9e9e"),
          ("be","Combined techniques","#5aa9d6"),
          ("ceiling","All techniques + more steps","#08519c"),
          ("oracle","Correct codes provided","#e08214"),
          ("oracle_ceiling","Codes + all techniques","#1b7837")]
# techniques for attribution (label, config, baseline-to-compare)
TECH=[("Chain-of-thought","baseline","baseline_nocot"),   # delta = baseline - nocot
      ("Self-correction","reflexion","baseline"),
      ("Disease knowledge","clinical_docs","baseline"),
      ("Code-lookup tool","t3_vocab","baseline"),
      ("Interface docs","t2_docs","baseline"),
      ("Code interpreter","t4_code","baseline"),
      ("Decomposition","decompose","baseline"),
      ("Few-shot","fewshot","baseline"),
      ("Few-shot (retrieved)","fewshot_rag","baseline"),
      ("Multi-candidate vote","mcs","baseline"),
      ("Multi-agent","multi_agent","baseline"),
      ("Client assembly (FHIR)","fhir_assemble","baseline")]
ALLCFG=[("Baseline","baseline"),("no chain-of-thought","baseline_nocot"),("Self-correction","reflexion"),
        ("Disease knowledge","clinical_docs"),("Code-lookup tool","t3_vocab"),("Interface docs","t2_docs"),
        ("Code interpreter","t4_code"),("Decomposition","decompose"),("Few-shot","fewshot"),
        ("Few-shot (retrieved)","fewshot_rag"),("Multi-candidate vote","mcs"),("Multi-agent","multi_agent"),
        ("Prefix-expand (FHIR)","expand_skill"),("Client assembly (FHIR)","fhir_assemble"),
        ("Combined techniques","be"),("All techniques + more steps","ceiling"),
        ("Correct codes provided","oracle"),("Codes + all techniques","oracle_ceiling")]
def labelbars(ax,bars,fmt="{:.2f}",fs=7,dy=0.01,skipnan=True):
    for b in bars:
        h=b.get_height()
        if np.isfinite(h): ax.text(b.get_x()+b.get_width()/2,h+dy,fmt.format(h),ha="center",va="bottom",fontsize=fs,color="#1a1a1a")
def foot(fig): fig.text(0.008,0.005,METHOD,fontsize=7.5,color="#9a9a9a")

# ============================================================ FIG 1: performance, key approaches x standards x metrics
METR=[("F1","f1"),("Precision","p"),("Recall","r")]
fig,axes=plt.subplots(1,3,figsize=(P((14.5,3.9),(TW_IN,1.80)) if TIGHT else (14.5,5.8)),sharey=True)
x=np.arange(len(SURF)); w=0.165
for ax,(mlab,mk) in zip(axes,METR):
    for k,(c,lab,col) in enumerate(APPROACH):
        vals=[agg(s,c,mk) for s in SURF]
        ax.bar(x+(k-2)*w,vals,w,color=col,label=lab,edgecolor="white",linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels([SLAB_S[s] for s in SURF],fontsize=P(9,6.6)); ax.set_ylim(0,1)
    ax.tick_params(axis="y",labelsize=P(11,6.6),pad=P(3,1.5))
    ax.tick_params(axis="x",pad=P(3,1.5))
    ax.set_title(mlab,fontsize=P(13,8.0),fontweight="bold",pad=P(6,3))
    ax.grid(axis="x",visible=False); ax.grid(axis="y",color="#e3e3e3")
    ax.set_xlim(-0.55,len(SURF)-0.45)
axes[0].set_ylabel("score",fontsize=P(11,7.0),labelpad=P(4,2))
h,l=axes[0].get_legend_handles_labels()
# explicit margins so nothing overlaps: panels in [0.26,0.88], legend at y=0.10, footnote at y=0.02
fig.subplots_adjust(left=P(0.055,0.052),right=0.995,top=(P(0.965,0.905) if TIGHT else 0.86),bottom=(P(0.185,0.30) if TIGHT else 0.26),wspace=P(0.08,0.06))
fig.legend(h,l,fontsize=P(9.5,6.6),loc="lower center",ncol=5,frameon=False,handlelength=P(2.0,1.1),handletextpad=P(0.8,0.4),columnspacing=P(2.0,1.0),bbox_to_anchor=(0.5,(P(0.0,-0.012) if TIGHT else 0.085)))
suptitle(fig,"Retrieval performance by data standard and assistance level",fontsize=14,fontweight="bold",y=0.965)
if not TIGHT: fig.text(0.5,0.018,METHOD,fontsize=7.5,color="#9a9a9a",ha="center")
fig.savefig(f"{OUT}/fig1_performance.pdf",**SAVE_KW); fig.savefig(f"{OUT}/fig1_performance.png",**SAVE_KW); plt.close(fig)

# ============================================================ FIG 2: cost vs performance — ONE FIGURE PER METRIC,
# the 3 cost measures stacked VERTICALLY. R² printed at each trend line's end; one clear shared legend per figure.
SCOL={"raw":"#4d9221","omop_source":"#3690c0","omop_cdm":"#08519c","fhir":"#b2182b","fhir_sql":"#e08214"}
SCAT=[c for _,c in ALLCFG if c not in ("oracle","oracle_ceiling")]   # honest-effort arms (cost is meaningful)
def fit_r2(xv,yv):
    xv=np.asarray(xv,float); yv=np.asarray(yv,float)
    if len(xv)<3: return None
    a,b=np.polyfit(xv,yv,1); yh=a*xv+b
    ss_res=np.sum((yv-yh)**2); ss_tot=np.sum((yv-np.mean(yv))**2)
    return a,b,(1-ss_res/ss_tot if ss_tot>0 else 0.0)
COSTS=[("tokens","tok",True),("agent steps","steps",False),("wall-clock seconds","time",True)]
METRICS=[("F1","f1","f1"),("Precision","p","precision"),("Recall","r","recall")]
for mlab,mk,mslug in METRICS:
    fig,axes=plt.subplots(3,1,figsize=(7.6,12.4))                      # 3 cost panels stacked vertically
    for ax,(clab,ck,logx) in zip(axes,COSTS):
        for s in SURF:
            xs=[agg(s,c,ck) for c in SCAT]; ys=[agg(s,c,mk) for c in SCAT]
            pts=[(xx,yy) for xx,yy in zip(xs,ys) if np.isfinite(xx) and np.isfinite(yy) and xx>0]
            if not pts: continue
            px=np.array([p[0] for p in pts]); py=np.array([p[1] for p in pts])
            ax.scatter(px,py,s=34,color=SCOL[s],alpha=0.7,edgecolor="white",linewidth=0.4,zorder=3)
            fx=np.log10(px) if logx else px
            fr=fit_r2(fx,py)
            if fr:
                a,b,r2=fr; xr=np.linspace(fx.min(),fx.max(),50)
                xline=10**xr if logx else xr
                ax.plot(xline,a*xr+b,color=SCOL[s],lw=1.4,ls="--",alpha=0.85,zorder=2)
                ax.annotate(f"R²={r2:.2f}",xy=(xline[-1],(a*xr+b)[-1]),xytext=(5,0),
                            textcoords="offset points",color=SCOL[s],fontsize=8,fontweight="bold",
                            va="center",ha="left",zorder=6,clip_on=False,
                            path_effects=[pe.withStroke(linewidth=2,foreground="white")])
            ax.plot([],[],color=SCOL[s],marker="o",lw=1.4,ls="--",label=SLAB[s].replace("\n"," "))
        if logx: ax.set_xscale("log")
        ax.set_xlim(right=ax.get_xlim()[1]*(2.2 if logx else 1.0)+(0 if logx else 2.8))   # room for R² labels
        ax.set_ylim(-0.02,1.0); ax.set_axisbelow(True); ax.grid(color="#ececec",lw=0.7)
        ax.set_ylabel(f"mean {mlab}",fontsize=12,fontweight="bold")
        ax.set_xlabel(f"mean {clab} per question"+("  (log scale)" if logx else ""),fontsize=10.5)
        ax.set_title(f"cost  =  {clab}",fontsize=12,fontweight="bold",loc="left",pad=6)
    h,l=axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.11,right=0.97,top=0.93,bottom=0.10,hspace=0.32)
    fig.suptitle(f"Retrieval {mlab} versus agent cost, by data standard",fontsize=14.5,fontweight="bold",y=0.975)
    fig.legend(h,l,loc="lower center",ncol=5,fontsize=9.5,frameon=True,fancybox=False,edgecolor="#cccccc",
               bbox_to_anchor=(0.5,0.018))
    fig.text(0.5,0.002,METHOD,fontsize=7,color="#9a9a9a",ha="center")
    fig.savefig(f"{OUT}/fig2_cost_{mslug}.pdf"); fig.savefig(f"{OUT}/fig2_cost_{mslug}.png"); plt.close(fig)

# ============================================================ FIG 3: failure type & rates (honest, set-aware)
# Strict "correct" = exact set match; but partial retrievals (F1 in (0,1)) must NOT be lumped into "silent
# failure" -- that overstates failure for set retrieval. So we add a PARTIAL-RETRIEVAL category.
CATS=["exact","partial","silent_miss","hallucination","refusal"]
CLAB=["exact match","partial retrieval","silent miss (0% correct)","fabricated (hallucination)","refusal (abstained)"]
CCOL=["#1a9850","#a6d96a","#b2182b","#762a83","#cfcfcf"]
def classify(x):
    o=x.get("outcome"); f=x.get("f1")
    if o=="explicit_failure": return "refusal"
    if o=="hallucination":    return "hallucination"
    if f is not None and f>=0.999: return "exact"
    if f is not None and f>0:      return "partial"
    return "silent_miss"
FAIL_COL=os.environ.get("XSTD_FAIL_COL")=="1"   # single-COLUMN layout: panels stacked vertically
def _stack(ax,cfg):
    data=[]
    for s in SURF:
        rc=recs(s,cfg); n=len(rc) or 1; cc=Counter(classify(x) for x in rc)
        data.append([cc.get(t,0)/n for t in CATS])
    data=np.array(data); bottom=np.zeros(len(SURF))
    for j,(t,lab,col) in enumerate(zip(CATS,CLAB,CCOL)):
        ax.bar(range(len(SURF)),data[:,j],bottom=bottom,color=col,label=lab,width=.66,edgecolor="white")
        for i in range(len(SURF)):
            if data[i,j]>0.06: ax.text(i,bottom[i]+data[i,j]/2,f"{data[i,j]*100:.0f}%",ha="center",va="center",fontsize=P(7.5,5.0),color="white" if col in("#b2182b","#762a83","#1a9850") else "#1a1a1a")
        bottom+=data[:,j]
    ax.set_ylim(0,1); ax.set_xticks(range(len(SURF)))
if FAIL_COL:
    fig,(a0,a1)=plt.subplots(2,1,figsize=P((6.4,5.2),(CW_IN,2.62)),sharex=True,sharey=True)
    for ax,cfg,ttl in [(a0,"baseline","Baseline agent"),(a1,"be","Combined-techniques agent")]:
        _stack(ax,cfg); ax.set_title(ttl,fontsize=P(13,7.4),fontweight="bold",pad=P(6,2.5))
        ax.set_ylabel("fraction",fontsize=P(11,6.6),labelpad=P(4,1.5))
        ax.tick_params(axis="both",labelsize=P(11,6.2),pad=P(3,1.2))
        ax.set_xticklabels([SLAB_S[s] for s in SURF],fontsize=P(9,6.2))
    h,l=a0.get_legend_handles_labels()
    fig.subplots_adjust(left=P(0.12,0.115),right=0.985,top=P(0.94,0.915),bottom=P(0.165,0.205),hspace=P(0.18,0.26))
    fig.legend(h,l,fontsize=P(8.5,6.0),loc="lower center",ncol=3,frameon=False,handlelength=P(2.0,1.0),handletextpad=P(0.8,0.35),columnspacing=P(2.0,0.9),bbox_to_anchor=(0.5,P(0.0,-0.014)))
    fig.savefig(f"{OUT}/fig3_failure_types.pdf",**SAVE_KW); fig.savefig(f"{OUT}/fig3_failure_types.png",**SAVE_KW); plt.close(fig)
else:
    fig,(a0,a1)=plt.subplots(1,2,figsize=((15,4.3) if TIGHT else (15,5.6)),sharey=True)
    for ax,cfg,ttl in [(a0,"baseline","Baseline agent"),(a1,"be","Combined-techniques agent")]:
        _stack(ax,cfg)
        ax.set_xticklabels([SLAB_S[s] for s in SURF],fontsize=9); ax.set_title(ttl,fontsize=13,fontweight="bold")
    a0.set_ylabel("fraction of questions")
    a1.legend(fontsize=9,loc="center left",bbox_to_anchor=(1.01,.5),title="retrieval outcome")
    suptitle(fig,"Retrieval outcome composition by data standard (baseline vs. combined techniques)",fontsize=14,fontweight="bold",y=1.0)
    if not TIGHT: foot(fig)
    fig.tight_layout(rect=[0,0,1,(1.0 if TIGHT else 0.95)])
    fig.savefig(f"{OUT}/fig3_failure_types.pdf",**SAVE_KW); fig.savefig(f"{OUT}/fig3_failure_types.png",**SAVE_KW); plt.close(fig)

# ============================================================ FIG 4: full heatmap (all approaches x standards) x 3 metrics
fig,axes=plt.subplots(1,3,figsize=(15.5,9),sharey=True)
cmap=plt.cm.YlGnBu.copy(); cmap.set_bad("#e8e8e8")
for ax,(mlab,mk) in zip(axes,METR):
    G=np.full((len(ALLCFG),len(SURF)),np.nan)
    for i,(lab,c) in enumerate(ALLCFG):
        for j,s in enumerate(SURF):
            G[i,j]=agg(s,c,mk)
    Gm=np.ma.masked_invalid(G)
    im=ax.imshow(Gm,cmap=cmap,aspect="auto",vmin=0,vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(SURF))); ax.set_xticklabels([SLAB[s] for s in SURF],fontsize=8)
    ax.set_yticks(range(len(ALLCFG))); ax.set_yticklabels([lab for lab,_ in ALLCFG],fontsize=8.5)
    for i in range(len(ALLCFG)):
        for j in range(len(SURF)):
            if np.isfinite(G[i,j]): ax.text(j,i,f"{G[i,j]:.2f}",ha="center",va="center",fontsize=6.5,color="white" if G[i,j]>.6 else "#1a1a1a")
    ax.set_title(mlab,fontsize=13,fontweight="bold")
fig.colorbar(im,ax=axes,fraction=.02,pad=0.02).set_label("score")
fig.suptitle("Retrieval performance across all approaches, standards, and metrics  (grey = not applicable)",fontsize=13.5,fontweight="bold",y=0.995)
foot(fig); fig.savefig(f"{OUT}/fig4_full_heatmap.pdf"); fig.savefig(f"{OUT}/fig4_full_heatmap.png",bbox_inches="tight"); plt.close(fig)

# ============================================================ FIG 5: technique attribution (delta F1 vs baseline)
D=np.full((len(TECH),len(SURF)),np.nan)
for i,(lab,c,base) in enumerate(TECH):
    for j,s in enumerate(SURF):
        a=f1(s,c); b=f1(s,base)
        if np.isfinite(a) and np.isfinite(b): D[i,j]=a-b
Dm=np.ma.masked_invalid(D)
fig,ax=plt.subplots(figsize=((8.4,5.6) if TIGHT else (9,8)))
dcm=plt.cm.RdBu.copy(); dcm.set_bad("#e8e8e8")
vmax=0.35
im=ax.imshow(Dm,cmap=dcm,aspect="auto",vmin=-vmax,vmax=vmax)
ax.grid(False)
ax.set_xticks(range(len(SURF))); ax.set_xticklabels([SLAB[s] for s in SURF],fontsize=9)
ax.set_yticks(range(len(TECH))); ax.set_yticklabels([t[0] for t in TECH],fontsize=9.5)
for i in range(len(TECH)):
    for j in range(len(SURF)):
        if np.isfinite(D[i,j]):
            star="*" if abs(D[i,j])>0.03 else ""
            ax.text(j,i,f"{D[i,j]:+.2f}{star}",ha="center",va="center",fontsize=7.5,
                    color="white" if abs(D[i,j])>0.18 else "#1a1a1a")
if not TIGHT: ax.set_title("Per-technique change in F1 relative to baseline, by data standard",fontsize=13,fontweight="bold",pad=28)
ax.text(0.5,(1.012 if TIGHT else 1.03),"*  marks |ΔF1| > 0.03;  grey = not applicable to that standard",transform=ax.transAxes,ha="center",fontsize=9,color="#555")
cb=fig.colorbar(im,fraction=.046,pad=0.04); cb.set_label("Δ F1 vs baseline")
if not TIGHT: foot(fig)
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_technique_attribution.pdf",**SAVE_KW); fig.savefig(f"{OUT}/fig5_technique_attribution.png",**SAVE_KW); plt.close(fig)

# ============================================================ FIG 6: reliability vs question difficulty (per standard)
# NOTE: fig6/fig7 must re-read traces (the score cache stores f1 but not qid, so it can't group by
# difficulty/domain). A weak model can dump millions of result rows -> multi-GB traces (scout: up to 12GB);
# json.loads on those OOM-kills the process. Guard by SIZE exactly like _prescore_cache: a >MEGA trace is a
# silent_failure (precision~0 vs any cohort gold) -> score it 0.0 without parsing. Keeps fig6/7 consistent
# with the cached fig1-5 (which already treat mega-traces as f1=0.0).
MEGA=250_000_000
LVLS=[1,2,3]
def _lvl(q):
    m=rows[q].get("meta") or {}; return m.get("difficulty")
def lvl_f1(s,c):
    if _PERQID is not None:                                      # fast path: precomputed per-question F1
        sub=_PERQID[(_PERQID.surface==s)&(_PERQID.config==c)&(_PERQID.f1.notna())]
        g=sub.groupby("difficulty").f1.mean()
        return {L:(float(g.loc[L]) if L in g.index else np.nan) for L in LVLS}
    acc={L:[] for L in LVLS}
    for q in rows:
        L=_lvl(q)
        if L not in acc: continue
        p=_trace_path(M,s,c,q)
        if not p.exists(): continue
        if p.stat().st_size>MEGA: acc[L].append(0.0); continue   # giant dump: f1~0, don't OOM parsing it
        try: tr=json.loads(p.read_text()); sc=S.score_trace(tr,rows[q],s)
        except Exception: continue
        f=sc.get("f1")
        if f is not None: acc[L].append(f)
    return {L:(np.mean(v) if v else np.nan) for L,v in acc.items()}
# COL mode (XSTD_DIFF_COL=1): render as a single-COLUMN figure with the two panels stacked
# vertically, so the paper carries only two full-width floats and this one flows in a column.
COL=os.environ.get("XSTD_DIFF_COL")=="1"
BEONLY=os.environ.get("XSTD_DIFF_BEONLY")=="1"   # single best-effort panel (saves height; avoids baseline fixation)
PANELS=[("be","")] if BEONLY else [("baseline","Baseline (schema only)"),("be","Combined techniques")]
if COL:
    n=len(PANELS)
    fig,axes=plt.subplots(n,1,figsize=(6.4, 2.9 if n==1 else 5.6),sharex=True,sharey=True,squeeze=False)
    axes=axes[:,0]
    for ax,(cfg,ttl) in zip(axes,PANELS):
        for s in SURF:
            d=lvl_f1(s,cfg); ys=[d[L] for L in LVLS]
            ax.plot(LVLS,ys,marker="o",color=SCOL[s],lw=2.0,ms=6,label=SLAB[s].replace("\n"," "))
        ax.set_ylim(0,1)
        if ttl: ax.set_title(ttl,fontsize=13,fontweight="bold")
        ax.set_axisbelow(True); ax.grid(color="#ececec",lw=0.8); ax.set_ylabel("mean F1")
    axes[-1].set_xticks(LVLS); axes[-1].set_xlabel("question difficulty level",labelpad=4)
    h,l=axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.13,right=0.975,top=(0.97 if n==1 else 0.945),
                        bottom=(0.32 if n==1 else 0.225),hspace=0.22)
    fig.legend(h,l,loc="lower center",ncol=3,fontsize=(9.5 if n==1 else 10.5),frameon=False,bbox_to_anchor=(0.5,0.0))
    fig.savefig(f"{OUT}/fig6_difficulty.pdf",**SAVE_KW); fig.savefig(f"{OUT}/fig6_difficulty.png",**SAVE_KW); plt.close(fig)
else:
    fig,axes=plt.subplots(1,2,figsize=((12,4.0) if TIGHT else (12,5.2)),sharey=True)
    for ax,(cfg,ttl) in zip(axes,PANELS):
        for s in SURF:
            d=lvl_f1(s,cfg); ys=[d[L] for L in LVLS]
            ax.plot(LVLS,ys,marker="o",color=SCOL[s],lw=1.8,label=SLAB[s].replace("\n"," "))
        ax.set_xticks(LVLS); ax.set_xlabel("question difficulty level"); ax.set_ylim(0,1)
        ax.set_title(ttl,fontsize=12.5,fontweight="bold"); ax.set_axisbelow(True); ax.grid(color="#ececec",lw=0.7)
    axes[0].set_ylabel("mean F1 (retrieval accuracy)")
    h,l=axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.075,right=0.985,top=(0.95 if TIGHT else 0.86),bottom=(0.155 if TIGHT else 0.20),wspace=0.06)
    suptitle(fig,"Retrieval reliability falls with question difficulty, at different rates by standard",fontsize=14,fontweight="bold",y=0.965)
    fig.legend(h,l,loc="lower center",ncol=5,fontsize=9.5,frameon=False,bbox_to_anchor=(0.5,(0.0 if TIGHT else 0.02)))
    if not TIGHT: fig.text(0.5,0.005,METHOD,fontsize=7,color="#9a9a9a",ha="center")
    fig.savefig(f"{OUT}/fig6_difficulty.pdf",**SAVE_KW); fig.savefig(f"{OUT}/fig6_difficulty.png",**SAVE_KW); plt.close(fig)

# ============================================================ FIG 7: reliability by data domain (per standard)
DOMS=["demographic","condition","lab","procedure"]
def _dom(q):
    ds=(rows[q].get("meta") or {}).get("domains") or []
    if isinstance(ds,str): ds=[ds]
    return ds[0] if ds else None
def dom_f1(s,c):
    if _PERQID is not None:                                      # fast path: precomputed per-question F1
        sub=_PERQID[(_PERQID.surface==s)&(_PERQID.config==c)&(_PERQID.f1.notna())]
        g=sub.groupby("domain").f1.mean()
        return {d:(float(g.loc[d]) if d in g.index else np.nan) for d in DOMS}
    acc={d:[] for d in DOMS}
    for q in rows:
        d=_dom(q)
        if d not in acc: continue
        p=_trace_path(M,s,c,q)
        if not p.exists(): continue
        if p.stat().st_size>MEGA: acc[d].append(0.0); continue   # giant dump: f1~0, don't OOM parsing it
        try: tr=json.loads(p.read_text()); sc=S.score_trace(tr,rows[q],s)
        except Exception: continue
        f=sc.get("f1")
        if f is not None: acc[d].append(f)
    return {d:(np.mean(v) if v else np.nan) for d,v in acc.items()}
fig,axes=plt.subplots(1,2,figsize=(13,5.4),sharey=True)
x=np.arange(len(DOMS)); w=0.16
for ax,(cfg,ttl) in zip(axes,[("baseline","Baseline (schema only)"),("be","Combined techniques")]):
    for k,s in enumerate(SURF):
        d=dom_f1(s,cfg); vals=[d[dm] for dm in DOMS]
        ax.bar(x+(k-2)*w,vals,w,color=SCOL[s],label=SLAB[s].replace("\n"," "),edgecolor="white",linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels([d.capitalize() for d in DOMS],fontsize=10.5)
    ax.set_ylim(0,1); ax.set_title(ttl,fontsize=12.5,fontweight="bold")
    ax.set_axisbelow(True); ax.grid(axis="y",color="#ececec",lw=0.7); ax.grid(axis="x",visible=False)
axes[0].set_ylabel("mean F1 (retrieval accuracy)")
h,l=axes[0].get_legend_handles_labels()
fig.subplots_adjust(left=0.075,right=0.985,top=0.86,bottom=0.20,wspace=0.06)
fig.suptitle("Retrieval reliability by data category, across standards",fontsize=14,fontweight="bold",y=0.965)
fig.legend(h,l,loc="lower center",ncol=5,fontsize=9.5,frameon=False,bbox_to_anchor=(0.5,0.02))
fig.text(0.5,0.005,METHOD,fontsize=7,color="#9a9a9a",ha="center")
fig.savefig(f"{OUT}/fig7_domain.pdf"); fig.savefig(f"{OUT}/fig7_domain.png"); plt.close(fig)

_CACHE_FILE.write_bytes(pickle.dumps(_cache))   # persist scored records for fast re-renders
FIGS=["fig1_performance","fig2_cost_f1","fig2_cost_precision","fig2_cost_recall","fig6_difficulty","fig7_domain",
      "fig3_failure_types","fig4_full_heatmap","fig5_technique_attribution"]
print(f"WROTE {len(FIGS)} figures to",OUT)
for f in FIGS:
    print("  ",f+".png")
