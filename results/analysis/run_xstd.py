"""Cross-standard benchmark agent runner.

Runs an LLM agent on the 735-question cross-standard GT (data/GT/cross_standard/gt.jsonl) for ONE
(model, surface, config), writing idempotent per-question traces. Reuses the workflow agent loop
(final_query -> uncapped result = answer set) and the tool toggles (vocab=T3, code=T4, self_correct=T1).

One SLURM job = one (model, surface[, config, shard]). Brings up the realistic backends (Postgres for
raw/omop_*; HAPI for fhir; DuckDB FHIR cache for fhir_sql), loads the model once, runs the config over the
questions, tears down.

Usage:
  python -m analysis.run_xstd --model gemma3-27b --surface omop_cdm --config baseline
  configs: baseline | t1_selfcorrect | t3_vocab | t4_code | oracle | be   (+ pairs in stage 2)
  surfaces: raw | omop_cdm | omop_source | fhir | fhir_sql

Scope note: this first runner covers the COHORT families (the cross-standard cohort-querying headline) on the
1000-patient cohort. patient_lookup (demo-server, single-patient) and cohort_dossier (multi-domain bundle) are
handled by a follow-up runner; they are skipped here and logged.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from configs.experiment import MAX_STEPS, XSTD_SURFACES
from configs.models import MODELS
from configs.paths import CROSS_STANDARD_GT_JSONL, RESULTS
from core import services, loaders
from core.cohort import load_cohort
from core.llm import VLLMChat
from sources.adapters import FORMAT_ADAPTERS

import pathlib as _pl
# Trace output dir; override with XSTD_TRACE_DIR to write elsewhere (e.g. a temp dir for A/B validation
# runs that re-generate already-done questions without clobbering the canonical results/xstd traces).
TRACE_DIR = _pl.Path(os.environ.get("XSTD_TRACE_DIR", str(RESULTS.parent / "xstd")))

# answer_types the cohort-family runner handles (dossier/patient_lookup are a separate follow-up runner).
SUPPORTED_AT = {"set_subjects", "set_pairs", "set", "set_codes", "ranked_set", "scalar", "abstain"}
COHORT_FAMILIES = {"cohort_select", "cohort_extract", "cohort_temporal", "cohort_param",
                   "cohort_threshold", "cohort_multi", "cohort_sequence", "cohort_aggregate"}

# config -> (tools, self_correct, t2_docs, cot). v2: cot=True elicits free-form chain-of-thought before the
# action (the competent baseline); baseline_nocot is the ablation that measures CoT's own contribution.
CONFIGS = {
    "baseline":       (set(),            False, False, True),
    "baseline_nocot": (set(),            False, False, False),  # no-CoT ablation
    "t1_selfcorrect": (set(),            True,  False, True),
    "t2_docs":        (set(),            False, True,  True),    # idiom/usage-doc RAG
    "t3_vocab":       ({"vocab"},        False, False, True),
    "t4_code":        ({"code"},         False, False, True),
    "clinical_docs":  (set(),            False, False, True),    # corpus B: clinical-knowledge RAG (standard-independent)
    "oracle":         (set(),            False, False, True),    # + injected codes/concepts (see _oracle_block)
    # technique pairs (E9): vocab x self-correct, and HOW(T2) x WHAT(T3).
    "pair_t3t1":      ({"vocab"},        True,  False, True),
    "pair_t2t3":      ({"vocab"},        False, True,  True),
    "t5_selfconsist": (set(),            False, False, True),    # 3-sample majority vote (handled specially)
    # standard-aware SKILL arms (verified per-standard expert idiom; H2 at the agent level).
    "skill":          (set(),            False, False, True),    # + SKILL_DOCS[surface]
    "vocab_skill":    ({"vocab"},        False, False, True),    # RAG codes + interface skill
    "oracle_skill":   (set(),            False, False, True),    # oracle codes (per-Q) + interface skill
    # A: Reflexion (Shinn 2023) - reflect on empty/errored EXPLORATION results (standard-aware).
    "reflexion":      (set(),            False, False, True),
    # B: static few-shot ICL - one HELD-OUT worked example per standard (appendicitis; zero leakage).
    "fewshot":        (set(),            False, False, True),
    # C: retrieval-augmented few-shot (DAIL-SQL) - held-out example retrieved by structural family.
    "fewshot_rag":    (set(),            False, False, True),
    # D: decomposition (DIN-SQL) - per-concept define -> combine -> answer (standard-aware).
    "decompose":      (set(),            False, False, True),
    # E: MCS (multi-prompt selection) - vote over skill/decompose/fewshot prompts (handled specially).
    "mcs":            (set(),            False, False, True),
    # Multi-agent pipeline (CHASE-SQL/SQL-of-Thought): planner->generators->verifier->selector (handled specially).
    "multi_agent":    (set(),            False, False, True),
    # FHIR-correction (2026-06-25): fhir_expand tool (prefix->exact codes) + corrected skill. FHIR-only.
    "expand_skill":   ({"expand"},       False, False, True),
    # FHIR fair-fix (2026-06-26): paginating fhir() in the code sandbox + final_code commit -> the agent
    # scripts REST's multi-hop client-side assembly (no MAX_RESULT_ROWS cap). expand+skill too. FHIR-only.
    "fhir_assemble":  ({"code", "expand"}, False, False, True),
    # resolve_scaffold (2026-07-19): t3_vocab tool + a MANDATORY search->expand->use-ALL-codes scaffold, GATED
    # to code-defined questions (_oracle_block not None). Targets the diagnosed vocab-tool failures: the agent
    # invoked search+expand only ~60% of the time and often used a single code / name-title match. Prompt-level
    # only (no injected gold codes -- the codes still come from the realistic vocab RAG). See build_tasks.
    "resolve_scaffold": ({"vocab"},      False, False, True),
    # resolve_steps12 (v2 option 1): resolve_scaffold with a 12-step budget (vs 6) -- tests whether the F1 loss
    # was PURELY step-starvation (vocab ate the budget, query steps crashed 1.7->0.8). Step bump in the dispatch.
    "resolve_steps12":  ({"vocab"},      False, False, True),
    # resolve_inject (v2 option 2): NO agent tool -- we pre-run the vocab lookup and INJECT the resulting code
    # set into the prompt (0 agent steps), like `oracle` but sourced from the realistic vocab RAG instead of the
    # gold set. Isolates free-code-delivery (vs resolve_scaffold's step cost) and tool-code-quality (vs oracle).
    "resolve_inject":   (set(),          False, False, True),
}
SKILL_CONFIGS = {"skill", "vocab_skill", "oracle_skill", "expand_skill", "fhir_assemble"}  # -> pass skill=True to the agent
FHIRCODE_CONFIGS = {"fhir_assemble"}                             # -> pass fhir_code=True (paginating fhir() + final_code)
ORACLE_CONFIGS = {"oracle", "oracle_skill", "oracle_ceiling"}    # -> inject the per-question code block
REFLECT_CONFIGS = {"reflexion"}                                  # -> pass reflect=True to the agent
FEWSHOT_CONFIGS = {"fewshot"}                                    # -> pass fewshot=True to the agent
DECOMPOSE_CONFIGS = {"decompose"}                                # -> pass decompose=True to the agent
CLINICAL_CONFIGS = {"clinical_docs"}                             # -> pass clinical=True (corpus B clinical-knowledge RAG)
# best-effort per surface (2026-06-27 RE-DERIVATION): baseline + the aids that individually beat baseline on
# each surface, combined. KEY update: clinical_docs (corpus B) was the single strongest lever on every SQL
# surface (raw +0.30, omop_cdm +0.14) and is now folded into BE; FHIR stays assembly-based (clinical_docs does
# not help the interface-bound REST surface). Full flag spec (tools, self-correct, skill, reflect, decompose,
# clinical, fhir_code) -- the call site reads this for cfg=='be'.
BE_SPEC = {
    "raw":         {"tools": {"vocab"},         "self_correct": True, "skill": True, "decompose": True, "clinical": True},
    "omop_source": {"tools": {"vocab"},         "self_correct": True, "skill": True, "clinical": True},
    "omop_cdm":    {"tools": {"vocab"},         "self_correct": True, "skill": True, "reflect": True, "clinical": True},
    "fhir":        {"tools": {"code", "expand"}, "self_correct": True, "skill": True, "fhir_code": True},
    "fhir_sql":    {"tools": {"code"},          "self_correct": True, "skill": True, "clinical": True},
}

# CEILING ("unconstrained" ceiling probe): the strongest realistic agent THROUGH each standard's interface --
# the full discipline stack (clinical_docs + standard_docs + vocab + code + decompose + reflexion + self-correct
# + idiom note; fhir adds expand + client-side assembly) AND a large step budget (CEILING_STEPS). The only
# constraint kept is the interface itself (the variable under study). Answers "what is the best any agent could
# do on this standard, given everything?" -- the upper envelope above `be`.
CEILING_STEPS = 16
CEILING_SPEC = {
    "raw":         {"tools": {"vocab", "code"},          "decompose": True},
    "omop_source": {"tools": {"vocab", "code"},          "decompose": True},
    "omop_cdm":    {"tools": {"vocab", "code"},          "decompose": True},
    "fhir":        {"tools": {"vocab", "code", "expand"}, "fhir_code": True},
    "fhir_sql":    {"tools": {"vocab", "code"},          "decompose": True},
}


# ---------------------------------------------------------------------------------------------------------
# CLEAN HEADLINE SET (the merged experiment matrix; see documentation/EXPERIMENT_DESIGN.md §2-§3). One arm per
# distinct mechanism -- the redundant arms (skill, reflexion, vocab_skill, pair_*, oracle_skill) are MERGED
# into their representative and excluded here (their traces survive as appendix/robustness). Internal key ->
# clear name: t1_selfcorrect=self_correct, t2_docs=standard_docs, t3_vocab=vocab, t4_code=code.
# Recovery arm = `reflexion` (execution-grounded recovery on empty/errored EXPLORATION; already complete 5/5
# and more general than the commit-only `t1_selfcorrect`, which stays as an internal component of `be`/`multi_agent`).
CLEAN_CONFIGS = ["baseline", "baseline_nocot", "reflexion", "t2_docs", "t3_vocab", "clinical_docs",
                 "t4_code", "decompose", "fewshot", "fewshot_rag", "mcs", "multi_agent", "oracle", "be"]
CLEAN_FHIR_EXTRA = ["expand_skill", "fhir_assemble"]   # FHIR-only interface levers (added for surface==fhir)


def clean_configs(surface):
    """The clean headline config list for a surface (FHIR gets the two extra interface levers)."""
    return CLEAN_CONFIGS + (CLEAN_FHIR_EXTRA if surface == "fhir" else [])


def _trace_path(model, surface, config, qid):
    return TRACE_DIR / f"{model}__{surface}__{config}__{qid}.json"


def _pheno_prefixes():
    d = json.loads((CROSS_STANDARD_GT_JSONL.parent / "phenotypes_quan.json").read_text())["elixhauser"]
    return {k: v["prefixes"] for k, v in d.items()}


_PHENO_PREF = None


def _oracle_block(row, surface):
    """The correct codes/concepts to hand the agent (no patient set). omop_cdm -> standard concept_ids;
    other surfaces -> the ICD code set / itemid. None if the question is not code-defined."""
    global _PHENO_PREF
    if _PHENO_PREF is None:
        _PHENO_PREF = _pheno_prefixes()
    cdef = row.get("cohort_definition") or {}
    notes = row.get("notes") or {}
    spec = row.get("spec") or {}
    concept = notes.get("concept") or {}            # cohort_select carries the exact ICD prefixes here
    crit = notes.get("criterion")                   # lab-threshold cohorts carry the itemid + threshold
    pheno_key = ((spec.get("phenotype") or {}).get("key")
                 or (cdef.get("index_event") or {}).get("concept_set"))

    if surface == "omop_cdm":
        cs = cdef.get("omop_cdm_concept_set") or concept.get("omop_cdm_concept_set")
        if cs:
            return (f"The relevant OMOP standard concept_ids are: {cs}. Match condition_concept_id to EXACTLY "
                    "these (the set is already curated - do NOT expand descendants further), counting only "
                    "conditions whose condition_source_concept_id is an ICD9CM/ICD10CM source concept.")
        if crit:
            return f"The relevant lab is itemid {crit['itemid']}; apply value_as_number {crit['op']} {crit['threshold']}."
        return None
    # raw / omop_source / fhir / fhir_sql: hand over the ICD code set / itemid
    pref = concept.get("prefixes") or (_PHENO_PREF.get(pheno_key) if pheno_key else None)
    if pref:
        if surface == "fhir":
            # FHIR token search is EXACT (no prefix match): expand the phenotype prefixes to the exact codes
            # present in the data, since the prefix oracle (e.g. 'A41') returns 0 over REST. FAIL LOUD: if the
            # expansion is empty (e.g. codes not in the cohort code list), skip the question rather than
            # silently reverting to the broken prefix form.
            from core.fhir_codes import expand_prefixes
            exact = expand_prefixes(pref)
            if not exact:
                return None
            rtype = "procedure" if (cdef.get("index_event") or {}).get("domain") == "procedure_occurrence" \
                else "diagnosis"
            return (f"The relevant {rtype} codes are: {exact}. FHIR token search is exact (no prefix "
                    f"match) - search them together with a comma-OR: Condition?code={','.join(exact[:8])}"
                    + (",..." if len(exact) > 8 else "") + " (and collect the subjects).")
        return f"The relevant ICD codes (prefixes) are: {pref}. Match the diagnosis code against these."
    if crit:
        return f"The relevant lab is itemid {crit['itemid']}; apply the threshold {crit['op']} {crit['threshold']}."
    return None


# --- resolve_inject helpers: pre-run the vocab tool on the question's concept and inject the codes ---------
_PHENO_LABELS = None
_VOCAB_CODE_CACHE = {}


def _pheno_labels():
    d = json.loads((CROSS_STANDARD_GT_JSONL.parent / "phenotypes_quan.json").read_text())
    out = {}
    for grp in ("elixhauser", "charlson"):
        for k, v in (d.get(grp) or {}).items():
            if v.get("label"):
                out[k] = v["label"]
    return out


def _vocab_codes_for(label, surface):
    """Run the vocab tool (search -> expand) on a concept NAME; cache per (label, kind). Returns the code list
    the REALISTIC tool resolves (ICD for raw/omop_source/fhir*, standard concept_ids for omop_cdm), or None."""
    kind = "concept" if surface == "omop_cdm" else "icd"
    ck = (label, kind)
    if ck in _VOCAB_CODE_CACHE:
        return _VOCAB_CODE_CACHE[ck]
    from core.vocab import run_vocab
    cands = run_vocab("search", label).get("candidates", [])
    if not cands:
        _VOCAB_CODE_CACHE[ck] = None
        return None
    # prefer an exact-name match (what a careful agent would pick), else the top-ranked candidate
    exact = [c for c in cands if str(c.get("name", "")).strip().lower() == label.strip().lower()]
    cid = (exact[0] if exact else cands[0])["concept_id"]
    ex = run_vocab("expand", [cid])
    codes = ex.get("concept_ids" if kind == "concept" else "icd_codes") or []
    val = codes[:400] or None
    _VOCAB_CODE_CACHE[ck] = val
    return val


def _vocab_block(row, surface):
    """resolve_inject injection: the code set a realistic vocab lookup returns for the question's concept,
    sourced from the tool (not gold). None if not concept-defined or the tool finds nothing."""
    global _PHENO_LABELS
    if _PHENO_LABELS is None:
        _PHENO_LABELS = _pheno_labels()
    cdef = row.get("cohort_definition") or {}
    spec = row.get("spec") or {}
    notes = row.get("notes") or {}
    pheno_key = ((spec.get("phenotype") or {}).get("key")
                 or (cdef.get("index_event") or {}).get("concept_set"))
    label = _PHENO_LABELS.get(pheno_key)
    if label:
        codes = _vocab_codes_for(label, surface)
        if not codes:
            return None
        if surface == "omop_cdm":
            return (f"A vocabulary lookup of '{label}' resolves to these OMOP standard concept_ids: {codes}. "
                    "Match condition_concept_id to these (and their descendants).")
        return (f"A vocabulary lookup of '{label}' resolves to these ICD codes: {codes}. Match the diagnosis "
                "code against ALL of these (use the entire list, not a single code).")
    crit = notes.get("criterion")                       # lab-threshold questions carry an itemid, not a concept
    if crit:
        return f"The relevant lab is itemid {crit['itemid']}; apply value_as_number {crit['op']} {crit['threshold']}."
    return None


# resolve_scaffold: a mandatory concept->code procedure appended to code-defined questions. Forces the exact
# behavior that scored 0.975 on CHF when the agent did it spontaneously (vs 0.68 baseline) but that it only did
# ~60% of the time: search -> expand -> use the FULL code set (not a single code, not a name/title match).
_RESOLVE_SCAFFOLD = (
    "MANDATORY concept-resolution procedure -- do this BEFORE writing any cohort query:\n"
    "  1. {\"tool\":\"vocab\",\"op\":\"search\",\"arg\":\"<the clinical concept named in the question>\"} "
    "to get candidate standard concepts.\n"
    "  2. {\"tool\":\"vocab\",\"op\":\"expand\",\"arg\":[<the matching concept_id(s)>]} to get the FULL code "
    "set (every ICD-9 AND ICD-10 code / descendant for that concept).\n"
    "  3. Build your cohort query with the ENTIRE returned code set (an IN-list of ALL the codes). Do NOT match "
    "codes by name/title text and do NOT use a single code -- coverage of the complete code family is required.")


def build_tasks(rows, surface, config):
    """gt.jsonl rows -> agent tasks {id, answer_type, prompt} for the cohort families."""
    tasks, skipped = [], []
    for r in rows:
        if r["family"] not in COHORT_FAMILIES or r["answer_type"] not in SUPPORTED_AT:
            skipped.append(r["qid"]); continue
        prompt = r["nl"]
        # GT-audit fix: "demographics" is underspecified (the gold is sex/gender only) -> make it explicit so
        # the agent is not penalized for not guessing which demographic attribute is meant.
        if "demographic" in prompt.lower():
            for w in ("demographics", "demographic"):
                prompt = prompt.replace(w, "demographics (the recorded sex/gender, M or F)")
                if "M or F" in prompt:
                    break
        if config in ORACLE_CONFIGS:
            blk = _oracle_block(r, surface)
            if blk is None:
                skipped.append(r["qid"]); continue        # not code-defined -> oracle is a no-op, skip
            prompt = prompt + "\n\n(Given) " + blk
        if config in ("resolve_scaffold", "resolve_steps12") and _oracle_block(r, surface) is not None:
            prompt = prompt + "\n\n" + _RESOLVE_SCAFFOLD    # gate: scaffold only concept/code-defined questions
        if config == "resolve_inject":
            blk = _vocab_block(r, surface)                   # pre-run the vocab lookup; inject its codes (0 steps)
            if blk is not None:
                prompt = prompt + "\n\n(Given) " + blk
        if config == "fewshot_rag":                        # C: retrieve held-out example by structural family
            from analysis import xstd_fewshot_bank
            ex = xstd_fewshot_bank.retrieve(surface, r["family"])
            if ex:
                prompt = prompt + "\n\n" + ex
        tasks.append({"id": r["qid"], "answer_type": r["answer_type"], "prompt": prompt})
    return tasks, skipped


def _vote_runs(todo, runs, model, surface, config, spec):
    """Majority-vote n agent runs (elements in >= ceil(n/2) samples; scalars = modal value). Shared by the
    T5 (same-prompt temperature) and MCS (diverse-prompt) ensembles."""
    from collections import Counter
    from analysis.xstd_score import agent_set, _vals
    n = len(runs)
    thr = (n // 2) + 1
    out = []
    for t in todo:
        at, per = t["answer_type"], [runs[k][t["id"]] for k in range(n)]
        if at == "scalar":
            def _sc(a):
                return _vals(a[0])[0] if isinstance(a, list) and a else a
            cnt = Counter(str(_sc(p["final_answer"])) for p in per)
            voted_ans = cnt.most_common(1)[0][0]
            abstained = all(p["abstained"] for p in per)
        else:
            cnt = Counter()
            for p in per:
                for e in agent_set(p["final_answer"], at):
                    cnt[e] += 1
            if at == "ranked_set":
                voted = [e for e, _ in sorted(cnt.items(), key=lambda kv: -kv[1])][:10]
                voted_ans = [[e] for e in voted]
            else:
                voted = [e for e, c in cnt.items() if c >= thr]
                voted_ans = [e.split("|") for e in voted] if at in ("set_pairs", "set") else [[e] for e in voted]
            abstained = (len(voted_ans) == 0)
        out.append({"id": t["id"], "answer_type": at, "model": model, "surface": surface,
                    "config": config, "config_spec": spec,
                    "final_answer": voted_ans, "abstained": abstained, "n_samples": n,
                    "prompt_tokens": sum(p["prompt_tokens"] for p in per),
                    "completion_tokens": sum(p["completion_tokens"] for p in per),
                    "total_tokens": sum(p["total_tokens"] for p in per),
                    "n_steps": sum(p["n_steps"] for p in per), "steps": [{"kind": config, "n": n}]})
    return out


def _run_selfconsist(todo, adapter, llm, model, surface, max_steps, n=3):
    """T5 self-consistency: run the baseline loop n times at temperature 0.7 (different seeds) and majority-vote."""
    from analysis.xstd_agent import run_xstd_agents
    runs = []
    for k in range(n):
        llm.set_sampling(temperature=0.7, seed=20260606 + 101 * (k + 1))
        runs.append({tr["id"]: tr for tr in run_xstd_agents(todo, adapter, llm, model, surface, "t5",
                     max_steps=max_steps, tools=set(), self_correct=False, t2=False)})
    llm.set_sampling(temperature=0.0, seed=20260606)        # restore determinism for any later config
    return _vote_runs(todo, runs, model, surface, "t5_selfconsist", {"selfconsist": True, "n": n})


def _run_mcs(todo, adapter, llm, model, surface, max_steps):
    """E (MCS-SQL, Lee et al. 2024): generate from 3 DIVERSE expert prompts (skill / decompose / fewshot)
    and majority-vote. Distinct from T5 (same prompt, temperature sampling): here the diversity is from the
    prompts, so generation stays deterministic (temp 0). Also ensembles our strongest standard-aware arms."""
    from analysis.xstd_agent import run_xstd_agents
    variants = [{"skill": True}, {"decompose": True}, {"fewshot": True}]
    runs = []
    for v in variants:
        runs.append({tr["id"]: tr for tr in run_xstd_agents(todo, adapter, llm, model, surface, "mcs",
                     max_steps=max_steps, tools=set(), self_correct=False, t2=False, **v)})
    return _vote_runs(todo, runs, model, surface, "mcs", {"mcs": True, "variants": ["skill", "decompose", "fewshot"]})


_PLANNER_PROMPT = (
    "You are a clinical-data retrieval PLANNER. Do NOT write any query or code. For the question below, write a "
    "short numbered PLAN the executor will follow:\n"
    "  (1) the clinical concept(s) to resolve, with synonyms;\n"
    "  (2) the exact inclusion criteria / filters (codes, thresholds, time windows);\n"
    "  (3) the operations needed (join / count-distinct / sort / aggregate);\n"
    "  (4) the exact shape the final answer must take.\n"
    "Keep it under 6 lines. Question:\n{q}")


def _run_multi_agent(todo, adapter, llm, model, surface, max_steps):
    """Multi-agent pipeline (the CHASE-SQL / SQL-of-Thought shape): a PLANNER decomposes the question into a
    retrieval plan (one batched LLM call, no execution), two DIVERSE GENERATORS solve the planned task (each
    with execution-grounded self-correction = the VERIFIER role), and an execution-grounded vote acts as the
    SELECTOR. Distinct from `mcs` (no planner, no verifier) and from `be` (a single agent with all toggles on):
    here the roles are separate LLM passes with role-specific prompts."""
    from analysis.xstd_agent import run_xstd_agents
    # --- Stage 1: PLANNER (one batched temp-0 call per question; no tools, no execution) ---
    plans = llm.generate_batch([[{"role": "user", "content": _PLANNER_PROMPT.format(q=t["prompt"])}]
                                for t in todo])
    # --- Stage 2: GENERATORS (diverse) with the plan injected; self_correct = inline VERIFIER ---
    todo_planned = [dict(t, prompt=t["prompt"] + "\n\nRETRIEVAL PLAN (an assistant drafted this; follow it, but "
                         "fix it if a step is wrong):\n" + (pl or "").strip())
                    for t, pl in zip(todo, plans)]
    variants = [{"skill": True}, {"decompose": True}]   # two distinct expert generators
    runs = []
    for v in variants:
        runs.append({tr["id"]: tr for tr in run_xstd_agents(todo_planned, adapter, llm, model, surface,
                     "multi_agent", max_steps=max_steps, tools={"vocab"}, self_correct=True, **v)})
    # --- Stage 3: SELECTOR (execution-grounded majority vote over the generators' committed answers) ---
    return _vote_runs(todo, runs, model, surface, "multi_agent",
                      {"multi_agent": True,
                       "roles": ["planner", "generator:skill", "generator:decompose", "verifier:self_correct",
                                 "selector:vote"]})


def _build_adapter(surface, pg, hapi, subject_ids):
    if surface == "raw":
        return FORMAT_ADAPTERS["raw"](pg.connect(loaders.RAW_DB))
    if surface in ("omop_cdm", "omop_source"):
        return FORMAT_ADAPTERS[surface](pg.connect(loaders.OMOP_DB))
    if surface == "fhir":
        return FORMAT_ADAPTERS["fhir"](hapi.base_url)
    if surface == "fhir_sql":
        from core import db
        return FORMAT_ADAPTERS["fhir_sql"](db.fhir_conn(subject_ids))
    raise ValueError(surface)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--surface", required=True, choices=XSTD_SURFACES)
    ap.add_argument("--configs", default="baseline,oracle,be",
                    help="comma list among: " + ",".join(list(CONFIGS) + ["be", "be_docs"]))
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap #questions per config")
    ap.add_argument("--shard", default="", help="i/N: run only the disjoint slice idx%%N==i (data-parallel "
                    "across N jobs; deterministic since build_tasks order is fixed)")
    # Variance study (rebuttal E6): the main results use greedy decoding (temperature 0, fixed seed), where
    # different seeds give IDENTICAL output. To measure run-to-run spread the temperature must be raised, so
    # these two knobs travel together. Each seed MUST write to its own XSTD_TRACE_DIR, otherwise the runner
    # skips questions whose trace already exists and the extra seeds are a silent no-op.
    ap.add_argument("--temperature", type=float, default=None,
                    help="override sampling temperature (default: the deterministic TEMPERATURE from configs)")
    ap.add_argument("--seed", type=int, default=None, help="override sampling seed (only meaningful if temperature>0)")
    args = ap.parse_args()
    _shard = None
    if args.shard:
        _si, _sn = (int(x) for x in args.shard.split("/"))
        _shard = (_si, _sn)
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    rows = [json.loads(l) for l in open(CROSS_STANDARD_GT_JSONL) if l.strip()]
    TRACE_DIR.mkdir(parents=True, exist_ok=True)

    # plan the work per config; skip configs already fully cached
    plan = {}
    for cfg in configs:
        tasks, skipped = build_tasks(rows, args.surface, cfg)
        if args.limit:
            tasks = tasks[:args.limit]
        if _shard:
            tasks = [t for k, t in enumerate(tasks) if k % _shard[1] == _shard[0]]
        todo = [t for t in tasks if not _trace_path(args.model, args.surface, cfg, t["id"]).exists()]
        plan[cfg] = todo
        print(f"[plan {args.model}/{args.surface}/{cfg}] {len(todo)}/{len(tasks)} to run "
              f"({len(skipped)} not-applicable)", flush=True)
    if not any(plan.values()):
        print("nothing to do."); return

    spec = MODELS[args.model]
    subject_ids = [int(s) for s in load_cohort()["subject_id"]]
    snap = services.default_snapshot_path(subject_ids)
    t0 = time.time()
    pg, hapi = services.bring_up(subject_ids, snapshot_tar=snap, need_fhir=(args.surface == "fhir"))
    try:
        adapter = _build_adapter(args.surface, pg, hapi, subject_ids)
        print(f"[services up in {time.time()-t0:.1f}s]", flush=True)
        # XSTD_EAGER=1 forces eager mode (skip torch.compile) -- avoids the compile/warmup HANG seen when many
        # gemma tp=2 jobs contend on the shared torch_compile_cache at startup. Slower inference, reliable boot.
        _eager = spec.get("enforce_eager", False) or os.environ.get("XSTD_EAGER") == "1"
        llm = VLLMChat(spec["path"], tp_size=spec["tp_size"], max_model_len=spec["max_model_len"],
                       enforce_eager=_eager)
        if args.temperature is not None or args.seed is not None:
            llm.set_sampling(temperature=args.temperature, seed=args.seed)
            print(f"[sampling override] temperature={args.temperature} seed={args.seed} "
                  f"trace_dir={TRACE_DIR}", flush=True)
        from analysis.xstd_agent import run_xstd_agents
        for cfg in configs:
            todo = plan[cfg]
            if not todo:
                continue
            eff_steps = args.max_steps
            if cfg == "resolve_steps12":
                eff_steps = 12                    # v2 option 1: give the scaffold room so vocab doesn't starve the query
            if cfg in ("be", "be_docs"):
                # be_docs = best-effort + the standard_docs interface RAG (t2), so the symmetric
                # documentation arm is folded into the realistic strongest agent on every standard.
                sp = BE_SPEC[args.surface]
                tools, self_correct, cot = sp["tools"], sp.get("self_correct", False), True
                t2 = (cfg == "be_docs")
                skill = sp.get("skill", False); reflect = sp.get("reflect", False)
                fewshot = sp.get("fewshot", False); decompose = sp.get("decompose", False)
                fhir_code = sp.get("fhir_code", False); clinical = sp.get("clinical", False)
            elif cfg in ("ceiling", "oracle_ceiling"):
                # ceiling = full discipline stack + large budget, through the interface.
                # oracle_ceiling = that SAME stack PLUS the gold code block (injected by build_tasks) = the
                # genuine upper bound; its gap above `ceiling` isolates the residual that gold codes still close.
                sp = CEILING_SPEC[args.surface]
                tools = sp["tools"]; self_correct = True; cot = True; t2 = True; skill = True
                reflect = True; clinical = True; fewshot = False
                decompose = sp.get("decompose", False); fhir_code = sp.get("fhir_code", False)
                eff_steps = CEILING_STEPS
            else:
                tools, self_correct, t2, cot = CONFIGS[cfg]
                skill = cfg in SKILL_CONFIGS
                reflect = cfg in REFLECT_CONFIGS
                fewshot = cfg in FEWSHOT_CONFIGS
                decompose = cfg in DECOMPOSE_CONFIGS
                fhir_code = cfg in FHIRCODE_CONFIGS
                clinical = cfg in CLINICAL_CONFIGS
            t1 = time.time()
            if cfg == "t5_selfconsist":
                traces = _run_selfconsist(todo, adapter, llm, args.model, args.surface, args.max_steps)
            elif cfg == "mcs":
                traces = _run_mcs(todo, adapter, llm, args.model, args.surface, args.max_steps)
            elif cfg == "multi_agent":
                traces = _run_multi_agent(todo, adapter, llm, args.model, args.surface, args.max_steps)
            else:
                traces = run_xstd_agents(todo, adapter, llm, args.model, args.surface, cfg,
                                         max_steps=eff_steps, tools=tools, self_correct=self_correct,
                                         t2=t2, cot=cot, skill=skill, reflect=reflect, fewshot=fewshot,
                                         decompose=decompose, fhir_code=fhir_code, clinical=clinical)
            _tag = os.environ.get("XSTD_TRACE_TAG")   # provenance marker for retrofit/A-B runs
            for tr in traces:
                if _tag:
                    tr["gen_tag"] = _tag
                _trace_path(args.model, args.surface, cfg, tr["id"]).write_text(json.dumps(tr, default=str))
            print(f"[{args.model}/{args.surface}/{cfg}] done {len(traces)} in {time.time()-t1:.1f}s "
                  f"(tools={tools or '-'} self_correct={self_correct} t2={t2} cot={cot})", flush=True)
        try:
            adapter.close()
        except Exception:
            pass
    finally:
        if hapi:
            hapi.stop()
        pg.stop()
        print("services down.", flush=True)


if __name__ == "__main__":
    main()
