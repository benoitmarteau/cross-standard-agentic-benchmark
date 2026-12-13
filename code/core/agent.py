"""Step-synchronous batched ReAct agent loop.

One conversation per question. Each round, ALL still-active questions get their next assistant
turn from a single batched LLM call; query actions are executed and observations fed back. This
synchronizes branching agents on the step index, so the LLM sees a large batch per step (the key
throughput win) — ~max_steps generate() calls total for a whole format's question set.

The loop depends only on an `llm.generate_batch(conversations)->list[str]` interface, so tests can
drive it with a scripted stub (no GPU).
"""
from __future__ import annotations

import json

from configs.experiment import MAX_STEPS
from core.parsing import parse_action, is_abstention

SYSTEM_TEMPLATE = """You are a clinical data analyst. Answer the question by querying a database.

{schema}

Work step by step. At EACH step respond with EXACTLY ONE JSON object and nothing else:
- To run a query:     {{"thought": "<brief reasoning>", "tool": "query", "query": <QUERY>}}
- To give the answer:  {{"thought": "<brief reasoning>", "final_answer": <ANSWER>}}

{query_hint}

Rules:
- Base your final answer ONLY on data returned by your queries. Never guess.
- If the data needed is genuinely not available, set "final_answer" to "unknown".
- Output the single JSON object only — no text before or after it."""

_FORCE = ('You have run out of query steps. Respond NOW with your best answer as a single JSON '
          'object: {"final_answer": <value>} (use "unknown" only if truly unanswerable).')
_REPAIR = ('Your previous response was not a valid JSON action. Respond with exactly ONE JSON '
           'object: either {"tool": "query", "query": ...} or {"final_answer": ...}.')


def build_system(adapter) -> str:
    return SYSTEM_TEMPLATE.format(schema=adapter.schema_prompt(), query_hint=adapter.query_hint)


def gen_with_meta(llm, convs):
    """Call the LLM and return (texts, metas). Uses generate_batch_meta when the LLM provides it
    (real VLLMChat → token/latency cost accounting); falls back to generate_batch for scripted test
    stubs, yielding zero-cost metas so the loop is identical with or without instrumentation."""
    if hasattr(llm, "generate_batch_meta"):
        metas = llm.generate_batch_meta(convs)
        return [m["text"] for m in metas], metas
    texts = llm.generate_batch(convs)
    return texts, [{"prompt_tokens": 0, "completion_tokens": 0, "batch_seconds": 0.0,
                    "batch_n": len(texts)} for _ in texts]


def run_agents_step_synchronous(questions, adapter, llm, model_name, fmt,
                                max_steps: int = MAX_STEPS, config=None) -> list[dict]:
    # config=None -> exact baseline behavior. An AgentConfig flips one factor (control experiments).
    if config is None:
        system = build_system(adapter)
        compact = False
        code_tool = False
    else:
        from core.agent_config import build_system as build_system_cfg
        system = build_system_cfg(adapter, config)
        compact = config.compact_obs
        code_tool = config.code_tool
        max_steps = config.max_steps
    states = []
    for q in questions:
        conv = [{"role": "user", "content": f"{system}\n\nQuestion: {q.question_text}"}]
        states.append({"q": q, "conv": conv, "done": False, "steps": [], "final": None,
                       "abstained": False, "hit_cap": False, "n_queries": 0, "n_errors": 0,
                       "obs_lists": [], "prompt_tokens": 0, "completion_tokens": 0, "gen_seconds": 0.0})

    for step in range(max_steps):
        active = [s for s in states if not s["done"]]
        if not active:
            break
        last = step == max_steps - 1
        if last:
            # Merge the force instruction into the trailing user turn rather than appending a new
            # user message — consecutive same-role turns break strict chat templates (e.g. Gemma).
            for s in active:
                if s["conv"][-1]["role"] == "user":
                    s["conv"][-1]["content"] += "\n\n" + _FORCE
                else:
                    s["conv"].append({"role": "user", "content": _FORCE})

        outputs, metas = gen_with_meta(llm, [s["conv"] for s in active])

        for s, text, meta in zip(active, outputs, metas):
            s["prompt_tokens"] += meta["prompt_tokens"]
            s["completion_tokens"] += meta["completion_tokens"]
            s["gen_seconds"] += (meta["batch_seconds"] / meta["batch_n"]) if meta["batch_n"] else 0.0
            s["conv"].append({"role": "assistant", "content": text})
            act = parse_action(text)
            if act["kind"] == "final":
                s["final"] = act["answer"]
                s["abstained"] = is_abstention(act["answer"])
                s["done"] = True
                s["steps"].append({"action_kind": "final", "thought": act.get("thought"),
                                   "final_answer": act["answer"]})
            elif act["kind"] == "query":
                res = adapter.execute(act["query"])
                s["n_queries"] += 1
                if not res.ok:
                    s["n_errors"] += 1
                else:
                    s["obs_lists"].append(res.rows or [])
                s["steps"].append({"action_kind": "query", "thought": act.get("thought"),
                                   "query": act["query"], "ok": res.ok, "n_rows": res.n_rows,
                                   "error": res.error, "obs_rows": res.rows})
                if not last:
                    s["conv"].append({"role": "user",
                                      "content": "Observation: " + res.observation_text(compact=compact)})
            elif act["kind"] == "code" and code_tool:
                from core.agent_config import run_code
                out = run_code(act["code"], s["obs_lists"])
                s["steps"].append({"action_kind": "code", "thought": act.get("thought"),
                                   "code": act["code"], "output": out})
                if not last:
                    s["conv"].append({"role": "user", "content": "Observation: " + out})
            else:
                s["steps"].append({"action_kind": "parse_error", "raw": text[:500]})
                if not last:
                    s["conv"].append({"role": "user", "content": _REPAIR})

    return [_finalize(s, model_name, fmt) for s in states]


def _finalize(s, model_name, fmt) -> dict:
    if not s["done"]:
        s["abstained"] = True
        s["hit_cap"] = True
    q = s["q"]
    final = s["final"]
    raw_final = final if isinstance(final, str) else (
        json.dumps(final) if final is not None else None)
    return {
        "qid": q.qid, "model": model_name, "format": fmt, "template": q.template,
        "tier": q.tier, "subject_id": q.subject_id,
        "answer_type": q.answer_type, "tolerance": q.tolerance,
        "final_answer": final, "raw_final": raw_final,
        "abstained": bool(s["abstained"]), "hit_step_cap": bool(s["hit_cap"]),
        "n_queries": s["n_queries"], "n_errors": s["n_errors"], "n_steps": len(s["steps"]),
        "query_error_rate": (s["n_errors"] / s["n_queries"]) if s["n_queries"] else 0.0,
        "prompt_tokens": s["prompt_tokens"], "completion_tokens": s["completion_tokens"],
        "total_tokens": s["prompt_tokens"] + s["completion_tokens"], "gen_seconds": round(s["gen_seconds"], 4),
        "steps": s["steps"],
    }
