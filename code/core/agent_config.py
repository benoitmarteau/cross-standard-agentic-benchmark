"""Configuration knobs for the agent loop, used by the control experiments that disentangle the
raw/OMOP/FHIR gap into its causes. Defaults reproduce the BASELINE agent exactly, so a default
AgentConfig() changes nothing — each control flips ONE factor.

Factors (one per control arm):
  max_steps          step-budget control (baseline 6; robustness arm 16)
  compact_obs        compact observation rendering (project FHIR resources / trim) — verbosity control
  cot                richer chain-of-thought system prompt
  few_shot           prepend worked exemplars
  code_tool          expose a sandboxed Python 'code' action (client-side compute) — FHIR-AgentBench lever
  n_samples          self-consistency: run the whole loop n times (temp>0) and majority-vote the answer
  temperature        sampling temperature for self-consistency (>0 when n_samples>1)
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from dataclasses import dataclass

from configs.experiment import MAX_STEPS, TEMPERATURE


@dataclass
class AgentConfig:
    max_steps: int = MAX_STEPS
    compact_obs: bool = False
    cot: bool = False
    few_shot: bool = False
    code_tool: bool = False
    n_samples: int = 1
    temperature: float = TEMPERATURE
    q_cap: int = 0            # >0: run only a deterministic subset of this many questions (bounds cost)
    label: str = "baseline"


# --------------------------------------------------------------- prompt fragments
COT_BLOCK = """\

Reason explicitly before each action: in "thought", (1) restate what the question asks, (2) name the
table/resource and field that holds it, (3) state the single operation that yields the answer, then
emit the query. After a query returns, check the rows actually contain the answer before finalizing."""

# Format-agnostic worked exemplars (no leakage of this cohort's values; generic ids).
FEW_SHOT_BLOCK = """\

Worked examples (style only):
Q: "How many distinct hospital admissions does patient X have?"
  step: {"thought":"distinct admissions = count distinct admission ids for the patient","tool":"query","query": <count query>}
  step: {"thought":"the query returned 3","final_answer": 3}
Q: "Most recent value of lab L for patient X?"
  step: {"thought":"sort that patient's lab L results by time descending, take the first value","tool":"query","query": <latest-value query>}
  step: {"thought":"latest value is 4.1","final_answer": 4.1}"""

CODE_BLOCK = """\

You also have a Python tool for computing over data you have retrieved (FHIR resources are nested;
counting/sorting/joining is often easier in code):
- To run code:  {"thought":"<why>","tool":"code","code":"<python>"}
  `obs` is a list of your previous queries' result-lists (obs[-1] = latest). Each element is the FULL
  row/resource dict exactly as the backend returned it — for FHIR that is the complete nested resource
  (use the field paths from the schema, e.g. r["code"]["coding"][0]["code"], r["valueQuantity"]["value"]),
  not the trimmed view shown in observations. `print(...)` your result; stdout is returned. Only json,
  math, statistics, collections, datetime, re are available; no network/files."""


def build_system(adapter, cfg: "AgentConfig") -> str:
    from core.agent import SYSTEM_TEMPLATE
    base = SYSTEM_TEMPLATE.format(schema=adapter.schema_prompt(), query_hint=adapter.query_hint)
    extra = ""
    if cfg.cot:
        extra += COT_BLOCK
    if cfg.few_shot:
        extra += FEW_SHOT_BLOCK
    if cfg.code_tool:
        extra += CODE_BLOCK
    return base + extra


# --------------------------------------------------------------- code sandbox
_SANDBOX = textwrap.dedent("""
    import json, math, statistics, collections, datetime, re, sys
    data = json.loads(sys.stdin.read())
    obs = data["obs"]
    _src = data["code"]
    _g = {"json": json, "math": math, "statistics": statistics, "collections": collections,
          "datetime": datetime, "re": re, "obs": obs,
          "__builtins__": {k: getattr(__import__("builtins"), k) for k in
            ("len","range","sum","min","max","sorted","set","list","dict","tuple","abs","round",
             "enumerate","zip","map","filter","str","int","float","bool","print","any","all",
             "isinstance","reversed","getattr")}}
    try:
        exec(_src, _g)
    except Exception as e:
        print("CODE ERROR:", type(e).__name__, e)
""")


def run_code(code: str, obs_lists: list) -> str:
    """Execute model-written python in a locked-down subprocess (no net/files, 10s, trimmed builtins).
    `obs` = the list of prior query result-lists. Returns captured stdout (truncated)."""
    payload = json.dumps({"code": code, "obs": obs_lists}, default=str)
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _SANDBOX], input=payload,
                           capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return "CODE ERROR: timeout (10s)"
    out = (p.stdout or "") + (("\nSTDERR: " + p.stderr) if p.stderr.strip() else "")
    out = out.strip() or "(code produced no output)"
    return out[:4000]


# FHIR-assembly sandbox (fair-fix arm): same locked-down exec, but EXPOSES a fhir(query) helper that
# issues UNCAPPED, paginated REST searches to the local HAPI server and returns flattened rows. This lets
# the agent script the multi-hop client-side assembly a real FHIR engineer writes against REST's lack of
# joins (find cohort -> fetch members' resources -> assemble) -- the exact procedure the GT reference uses.
# Network is scoped to the passed base_url (the local cohort HAPI). Longer timeout: pagination is slow.
_SANDBOX_FHIR = textwrap.dedent("""
    import json, math, statistics, collections, datetime, re, sys, urllib.request
    data = json.loads(sys.stdin.read())
    obs = data["obs"]; _src = data["code"]; _base = data["base"].rstrip("/"); _u2s = data["u2s"]
    def fhir(query, _cap=200000):
        '''Run a FHIR search STRING, follow every `next` page, return rows
        [{"sid": subject_id, "code": code, "ref": "Patient/<uuid>"}] (uncapped).'''
        rows = []; url = _base + "/" + str(query).lstrip("/"); first = True
        while url and len(rows) < _cap:
            req = urllib.request.Request(url, headers={"Accept": "application/fhir+json"})
            body = json.loads(urllib.request.urlopen(req, timeout=60).read())
            if body.get("resourceType") != "Bundle":
                break
            for e in (body.get("entry") or []):
                r = e.get("resource") or {}
                ref = (r.get("subject") or {}).get("reference", "")
                if not ref and r.get("resourceType") == "Patient":
                    ref = "Patient/" + str(r.get("id", ""))   # _has/_revinclude return Patient rows: surface their own id
                cod = ((r.get("code") or {}).get("coding") or [{}])[0].get("code")
                val = (r.get("valueQuantity") or {}).get("value")
                rng = (r.get("referenceRange") or [{}])[0]
                rows.append({"sid": _u2s.get(ref), "code": cod, "ref": ref,
                             "time": r.get("effectiveDateTime"),
                             "enc": (r.get("encounter") or {}).get("reference", ""),
                             "value": val,
                             "low": (rng.get("low") or {}).get("value"),
                             "high": (rng.get("high") or {}).get("value")})
            url = next((l.get("url") for l in (body.get("link") or []) if l.get("relation") == "next"), None)
        return rows
    _ALLOWED = {"json","re","math","statistics","collections","datetime","itertools","functools"}
    def _safe_import(name, *a, **k):
        if name.split(".")[0] not in _ALLOWED:
            raise ImportError("import of '%s' not allowed in sandbox" % name)
        return __import__(name, *a, **k)
    _b = {k: getattr(__import__("builtins"), k) for k in
            ("len","range","sum","min","max","sorted","set","list","dict","tuple","abs","round",
             "enumerate","zip","map","filter","str","int","float","bool","print","any","all",
             "isinstance","reversed","getattr","frozenset","hasattr","repr","chr","ord","Exception",
             "next","iter","type","format","divmod","slice","setattr","KeyError","ValueError",
             "TypeError","StopIteration","sorted","dict","set")}
    _b["__import__"] = _safe_import
    _g = {"json": json, "math": math, "statistics": statistics, "collections": collections,
          "datetime": datetime, "re": re, "obs": obs, "fhir": fhir, "__builtins__": _b}
    try:
        exec(_src, _g)
    except Exception as e:
        print("CODE ERROR:", type(e).__name__, e)
""")


def run_fhir_code(code: str, obs_lists: list, base_url: str, uuid2sid: dict,
                  timeout: int = 90, max_out: int = 6000) -> str:
    """Execute model python with a paginating fhir() helper bound to the local HAPI server. Returns stdout.
    max_out caps the returned text: keep it small (6000) for an exploration observation shown to the model,
    but LARGE (multi-MB) for a final_code COMMIT, whose full printed JSON must survive to be parsed as the answer."""
    payload = json.dumps({"code": code, "obs": obs_lists, "base": base_url, "u2s": uuid2sid}, default=str)
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _SANDBOX_FHIR], input=payload,
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"CODE ERROR: timeout ({timeout}s)"
    out = (p.stdout or "") + (("\nSTDERR: " + p.stderr) if p.stderr.strip() else "")
    return (out.strip() or "(code produced no output)")[:max_out]
