"""Agent loop for the research-workflow tasks (cohort definition / extraction). Unlike the scalar-QA
loop, the ANSWER is a large SET, so the agent must not re-type it. Instead it explores with queries
(results are SUMMARIZED: row count + a small sample), then commits a `final_query` whose FULL,
uncapped result is taken as the answer set. This both reflects how an analyst actually works and
removes the row-cap artifact. Small/assembled answers can still be given directly via `final_answer`.

Action grammar (one JSON object per turn):
  {"thought": "...", "query": "<q>"}         explore; observation = "N rows; sample: [...]"
  {"thought": "...", "final_query": "<q>"}   commit; full result of <q> = answer set  (SQL arms)
  {"thought": "...", "final_answer": [...]}  give the set directly (FHIR REST/Bulk assembled in code)
"""
from __future__ import annotations

import json

from core.parsing import extract_json

WF_SYSTEM = """You are a clinical data analyst building a research dataset by querying a database.

{schema}

TASK: {task}

Work step by step. Each turn respond with EXACTLY ONE JSON object, nothing else:
- Explore:  {{"thought": "<brief>", "query": <QUERY>}}              (results are summarized: row count + a few sample rows)
- COMMIT:   {commit}
Requirements for the COMMIT query / answer:
- {answer_shape}
- Return the COMPLETE set, not a sample. Do not add LIMIT to the final query.
- Base the answer ONLY on the database. If it cannot be answered, respond {{"final_answer": "unknown"}}.
Output the single JSON object only."""

_COMMIT_SINGLE = '{{"thought": "<brief>", "final_query": <QUERY>}}        the FULL result of this query is your answer'
_COMMIT_BUNDLE = ('{{"thought": "<brief>", "final_queries": {{"<domain>": <QUERY>, ...}}}}   one query per '
                  'requested domain; each query\'s full result is that domain\'s answer')

# SOTA-equipped toolchain (vocabulary-RAG + code). DO NOT guess codes; look them up.
# NOTE: appended to the system prompt directly (NOT via str.format), so use SINGLE braces here.
_TOOLS_PROMPT = """
You have RETRIEVAL TOOLS — use them, do NOT guess clinical codes:
- Find codes for a clinical concept:
    {"thought":"...","tool":"vocab","op":"search","arg":"type 2 diabetes mellitus"}  -> candidate standard concepts (concept_id, name)
    {"thought":"...","tool":"vocab","op":"expand","arg":[201826]}                     -> ALL concept_ids + ICD codes for those concept(s)
  Use the returned ICD codes for raw/FHIR (icd_code IN (...) / code.coding), or the concept_ids for OMOP
  (condition_concept_id IN (...)). Searching may return several candidates; pick the right one(s) then expand.
- Compute over your retrieved results in Python:
    {"thought":"...","tool":"code","code":"<python>"}    obs = list of your prior query result-lists; print(...) the result."""

_SHAPE = {
    "cohort": "select exactly ONE column `subject_id` (the distinct patient ids matching the criteria).",
    "extract_conditions": "select TWO columns: subject_id, and the diagnosis code (ICD).",
    "extract_labs": "select TWO columns: subject_id, and the lab itemid.",
    "extract_procedures": "select TWO columns: subject_id, and the procedure code (ICD).",
    "extract_encounters": "select TWO columns: subject_id, and the hospital admission id (hadm).",
}


def _summarize(res, n=5):
    if not res.ok:
        return f"ERROR: {res.error}"
    rows = res.rows or []
    total = res.n_rows if not res.truncated else f"{res.n_rows}+ (truncated)"
    return f"{total} rows. sample: {json.dumps(rows[:n], default=str)}"


def run_workflow_agents(tasks, adapter, llm, model, fmt, arm, max_steps=6, tools=None, self_correct=False):
    """tasks: list of dicts {id, task_kind, prompt}. adapter exposes execute() (capped) + execute_full()
    (uncapped). tools: set among {'vocab','code'} for the SOTA-equipped regime (else naive). self_correct:
    if a committed final_query errors / returns 0 rows, feed that back and let the agent revise."""
    tools = set(tools or ())
    from core.vocab import run_vocab
    from core.agent_config import run_code
    states = []
    for t in tasks:
        is_bundle = t["task_kind"] == "bundle"
        if is_bundle:
            shape = ("for EACH requested domain, a SELECT of (subject_id, code) for that domain; "
                     "key the queries by domain name.")
            commit = _COMMIT_BUNDLE
        else:
            shape = _SHAPE[t["task_kind"]]
            commit = _COMMIT_SINGLE
        sysp = WF_SYSTEM.format(schema=adapter.schema_prompt(), task=t["prompt"],
                                answer_shape=shape, commit=commit)
        if tools:
            sysp += "\n" + _TOOLS_PROMPT
        states.append({"t": t, "conv": [{"role": "user", "content": sysp}], "done": False,
                       "answer": None, "final_q": None, "final_qs": None, "steps": [], "abstained": False,
                       "n_queries": 0, "n_errors": 0, "hit_cap": False, "obs_lists": [],
                       "prompt_tokens": 0, "completion_tokens": 0, "gen_seconds": 0.0})

    for step in range(max_steps):
        active = [s for s in states if not s["done"]]
        if not active:
            break
        last = step == max_steps - 1
        if last:
            for s in active:
                s["conv"][-1]["content"] += ('\n\nYou are out of steps. Respond NOW with '
                                             '{"final_query": <your best query>}.')
        from core.agent import gen_with_meta
        outs, metas = gen_with_meta(llm, [s["conv"] for s in active])
        for s, text, meta in zip(active, outs, metas):
            s["prompt_tokens"] += meta["prompt_tokens"]
            s["completion_tokens"] += meta["completion_tokens"]
            s["gen_seconds"] += (meta["batch_seconds"] / meta["batch_n"]) if meta["batch_n"] else 0.0
            s["conv"].append({"role": "assistant", "content": text})
            obj = extract_json(text) or {}
            if "final_queries" in obj and isinstance(obj["final_queries"], dict):
                s["final_qs"] = obj["final_queries"]
                s["steps"].append({"kind": "final_queries", "queries": obj["final_queries"]})
                s["done"] = True
            elif "final_query" in obj:
                if self_correct and not last:          # probe before committing; revise if bad
                    chk = adapter.execute(obj["final_query"])
                    if not chk.ok or chk.n_rows == 0:
                        s["steps"].append({"kind": "final_query_reject", "query": obj["final_query"],
                                           "ok": chk.ok, "n_rows": chk.n_rows})
                        msg = ("errored: " + str(chk.error)) if not chk.ok else "returned 0 rows"
                        s["conv"].append({"role": "user", "content":
                                          f"Your final_query {msg}. Revise it (use the vocab tool to find "
                                          f"the right codes if needed) and resubmit, or {{\"final_answer\":\"unknown\"}}."})
                        continue
                s["final_q"] = obj["final_query"]
                s["steps"].append({"kind": "final_query", "query": obj["final_query"]})
                s["done"] = True
            elif "final_answer" in obj:
                s["answer"] = obj["final_answer"]
                s["abstained"] = str(obj["final_answer"]).strip().lower() in ("unknown", "none", "")
                s["steps"].append({"kind": "final_answer"})
                s["done"] = True
            elif tools and obj.get("tool") == "vocab":
                out = run_vocab(obj.get("op"), obj.get("arg"))
                s["steps"].append({"kind": "vocab", "op": obj.get("op"), "arg": obj.get("arg")})
                if not last:
                    s["conv"].append({"role": "user", "content": "Vocab: " + json.dumps(out, default=str)[:1800]})
            elif tools and obj.get("tool") == "code" and "code" in obj:
                out = run_code(obj["code"], s["obs_lists"])
                s["steps"].append({"kind": "code"})
                if not last:
                    s["conv"].append({"role": "user", "content": "Observation: " + out})
            elif "query" in obj:
                res = adapter.execute(obj["query"])
                s["n_queries"] += 1
                s["n_errors"] += (0 if res.ok else 1)
                if res.ok and res.rows:
                    s["obs_lists"].append(res.rows)
                s["steps"].append({"kind": "query", "query": obj["query"], "ok": res.ok,
                                   "n_rows": res.n_rows})
                if not last:
                    s["conv"].append({"role": "user", "content": "Observation: " + _summarize(res)})
            else:
                s["steps"].append({"kind": "parse_error"})
                if not last:
                    s["conv"].append({"role": "user", "content":
                                      'Respond with ONE JSON object: {"query": ...} or {"final_query": ...}.'})

    # resolve final_query commits by executing them UNCAPPED -> the answer set
    out = []
    for s in states:
        if not s["done"]:
            s["abstained"] = True
            s["hit_cap"] = True
        answer, bundle_answers = s["answer"], None
        if s["final_qs"] is not None:                    # bundle: one query per domain, uncapped
            bundle_answers = {}
            for d, q in s["final_qs"].items():
                res = adapter.execute_full(q)
                bundle_answers[d] = res.rows if res.ok else None
            if not any(v for v in bundle_answers.values()):
                s["abstained"] = True
        elif s["final_q"] is not None:
            res = adapter.execute_full(s["final_q"])
            answer = res.rows if res.ok else None
            if not res.ok:
                s["abstained"] = True
                s["steps"].append({"kind": "final_query_error", "error": res.error})
        out.append({"id": s["t"]["id"], "task_kind": s["t"]["task_kind"], "model": model,
                    "format": fmt, "arm": arm, "final_answer": answer, "bundle_answers": bundle_answers,
                    "abstained": s["abstained"],
                    "n_queries": s["n_queries"], "n_errors": s["n_errors"],
                    "n_steps": len(s["steps"]), "hit_step_cap": s["hit_cap"],
                    "prompt_tokens": s["prompt_tokens"], "completion_tokens": s["completion_tokens"],
                    "total_tokens": s["prompt_tokens"] + s["completion_tokens"],
                    "gen_seconds": round(s["gen_seconds"], 4), "steps": s["steps"]})
    return out
