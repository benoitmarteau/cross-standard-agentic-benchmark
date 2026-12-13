"""Cross-standard benchmark agent loop (v2: free-form CoT + reasoning-aware action parsing).

The agent answers by querying the live backend for one (model, surface, config, question). It explores with
capped queries (preview = row count + a few sample rows), then COMMITS one of:
  {"final_query": q}    the UNCAPPED result of q is the answer set        (SQL / SQL-on-FHIR / FHIR REST search)
  {"final_answer": v}   a directly-given value / assembled list / "unknown" (scalars, abstain)

v2 protocol change (grounded in Tam et al. "Let Me Speak Freely?", arXiv 2408.02442): v1 forced "output EXACTLY
ONE JSON object and nothing else", which suppresses chain-of-thought and degraded reasoning models (60-67% of
their turns were unparseable). v2 lets the model REASON FREELY in plain text and then emit the action as a JSON
object in a fenced block; `_parse_action` lifts the LAST json action out of the prose (reasoning is never
constrained). `cot=False` gives the no-CoT ablation arm (action-only, no reasoning).

Optional tools (per config): vocab (resolve a term -> codes/concept_ids), code (compute over retrieved rows).
Self-correction (T1): a committed final_query that errors or returns 0 rows is fed back once for revision.
Step-synchronous batching: every active task's next turn is generated in a single vLLM call.
"""
from __future__ import annotations

import json
import re
import time

from core.parsing import extract_json


def _timed(state, fn, *args, **kwargs):
    """Run fn and accumulate its wall time into state['retrieval_seconds'] (the RETRIEVAL latency cost:
    REST/SQL round-trips + tool calls). Separate from gen_seconds (GPU). Lets the cost figure show that
    FHIR-over-REST is intrinsically slower than SQL, which token/GPU cost alone hides."""
    _t = time.perf_counter()
    r = fn(*args, **kwargs)
    state["retrieval_seconds"] += time.perf_counter() - _t
    return r

# CoT instruction (baseline default) vs the no-CoT ablation.
COT_INSTR = ("Think step by step in plain language: what does the question ask, and which query returns the "
             "COMPLETE answer. Then ")
NOCOT_INSTR = "Do not explain your reasoning. Directly "

SYSTEM = """You are a clinical data analyst. Answer the QUESTION using ONLY the database described below.

{schema}

QUESTION: {question}

ANSWER SHAPE: {shape}

{cot_instr}give your next action as a JSON object inside a fenced ```json block:
  {{"query": <QUERY>}}         EXPLORE: I run it and return a short preview, then you continue
  {{"final_query": <QUERY>}}   COMMIT: I execute it in FULL and its entire result becomes your answer
  {{"final_answer": <VALUE>}}  a single value, an assembled list, or "unknown"

Rules:
- Base the answer ONLY on this database. If it cannot be answered here, give {{"final_answer": "unknown"}}.
- Return the COMPLETE answer set; never put LIMIT on the final query.
- When asked for the records (conditions, labs, procedures, demographics) OF a cohort, return ALL such records
  for EVERY cohort member, NOT only the codes that define the cohort.{tools_instr}"""

# answer_type -> the COMMIT shape instruction
SHAPE = {
    "set_subjects": "a query selecting exactly ONE column: the distinct subject_id of every matching patient.",
    "set_pairs":    "a query selecting TWO columns: subject_id, and the code/itemid (one row per patient-code pair).",
    "set":          "a query selecting TWO columns: subject_id, and the code/itemid (one row per patient-code pair).",
    "set_codes":    "a query selecting exactly ONE column: each distinct code/itemid.",
    "ranked_set":   "a query selecting ONE column of codes in ranked order (most frequent first); the row order IS the ranking.",
    "scalar":       "a single number (e.g. final_query 'SELECT count(...)'), or final_answer with the value.",
    "abstain":      "if this is not answerable in the data, respond {\"final_answer\": \"unknown\"}.",
}

def _tools_instr(tools):
    """Assemble only the tool lines relevant to this config's enabled tools."""
    if not tools:
        return ""
    lines = ["\nYou also have RETRIEVAL TOOLS (use them instead of guessing clinical codes), each as a "
             "```json action:"]
    if "vocab" in tools:
        lines.append('  {"tool":"vocab","op":"search","arg":"type 2 diabetes mellitus"} -> candidate standard concepts (id, name)')
        lines.append('  {"tool":"vocab","op":"expand","arg":[201826]} -> all concept_ids + ICD codes for those concepts')
    if "expand" in tools:
        lines.append('  {"tool":"fhir_expand","arg":["A41","R652"]} -> the EXACT dot-stripped ICD codes present in the data under those prefixes (FHIR token search needs exact codes, not prefixes)')
    if "code" in tools:
        lines.append('  {"tool":"code","code":"<python>"} # obs = your prior query result-lists; print(...) the result')
    return "\n".join(lines)

# Standard-aware SKILL: a verified, per-standard "expert idiom" note injected into the prompt. Content is
# grounded in the ACTUAL served data (FHIR CodeSystem URIs and dot-stripped codes confirmed against
# MimicCondition; OMOP descendant idiom; ICD-9/10 dual-family coding). It teaches HOW to query each
# standard correctly without revealing any answer; it is the agent-level test of H2 (is the FHIR gap a
# fixable interface-knowledge gap?). Keyed by surface.
SKILL_DOCS = {
    "raw": (
        "EXPERT NOTE (raw MIMIC): A diagnosis exists under BOTH ICD-9 (icd_version=9) and ICD-10 "
        "(icd_version=10); the same clinical concept has codes in EACH family, so a complete cohort must "
        "match codes from both. Codes are stored dot-stripped (e.g. 99591, not 995.91). "
        "An ABNORMAL lab is a labevents row outside its reference range: valuenum < ref_range_lower OR "
        "valuenum > ref_range_upper (the precomputed flag='abnormal' marks the same numeric rows)."
    ),
    "omop_source": (
        "EXPERT NOTE (OMOP by source code): condition_occurrence.condition_source_value holds the original "
        "dot-stripped ICD string (both ICD-9 and ICD-10 families) - match it exactly as you would the raw "
        "icd_code, and include codes from BOTH families for a complete cohort. "
        "An ABNORMAL lab is a measurement outside its reference range: value_as_number < range_low OR "
        "value_as_number > range_high (range_low/range_high NOT NULL)."
    ),
    "omop_cdm": (
        "EXPERT NOTE (OMOP idiomatic): resolve the clinical term to the STANDARD SNOMED concept(s) its ICD "
        "codes map to, and match condition_occurrence.condition_concept_id to those concepts (already at the "
        "phenotype's grain - do NOT blanket-expand concept_ancestor descendants, which over-captures). CRITICAL: "
        "restrict to genuine ICD diagnoses with a source-domain filter - JOIN concept sv ON "
        "co.condition_source_concept_id=sv.concept_id AND sv.vocabulary_id IN ('ICD9CM','ICD10CM') - because "
        "MIMIC's ETL also writes non-ICD chart rows into condition_occurrence. "
        "An ABNORMAL lab is a measurement outside its reference range: value_as_number < range_low OR "
        "value_as_number > range_high (range_low/range_high NOT NULL)."
    ),
    "fhir": (
        "EXPERT NOTE (FHIR search semantics - read carefully):\n"
        "- Condition.code token search is EXACT, dot-stripped, case-sensitive: code=A4101 matches; code=A41 "
        "(a PREFIX) or code=A41.01 (dotted) match NOTHING. A clinical phenotype is defined by ICD PREFIXES "
        "(e.g. sepsis = A41, R652, 0380...), but each prefix expands to MANY exact codes in the data "
        "(A41 -> A4101, A4102, A411, A4151, A4159, A419, ...). You MUST enumerate the exact codes - search a "
        "prefix and you get 0.\n"
        "- Search the exact codes TOGETHER with a comma-OR in one call: Condition?code=A4101,A419,99591,R6520 "
        "then collect the subjects. Diagnoses span BOTH ICD-9 and ICD-10 - include codes from both.\n"
        "- Use the fhir_expand tool to turn a prefix/concept into the exact codes present (do NOT guess them).\n"
        "- A 0-result means your code was a prefix or wrong, NOT that the data is absent - reformulate, do not abstain.\n"
        "- Cohort workflow: expand -> Condition?code=<exact,exact,...> -> collect subjects -> GET each child "
        "resource (Observation/Procedure) by subject=Patient/<uuid>, and assemble client-side.\n"
        "- An ABNORMAL lab is an Observation whose valueQuantity.value is outside its referenceRange "
        "(value < referenceRange.low.value OR > referenceRange.high.value). MIMIC-FHIR has no "
        "Observation.interpretation, so fetch the labs with their referenceRange and filter client-side."
    ),
    "fhir_sql": (
        "EXPERT NOTE (SQL-on-FHIR): the FHIR data is exposed as relational views; match the diagnosis code "
        "column as a dot-stripped string (e.g. 99591), and include codes from BOTH ICD-9 and ICD-10 families "
        "for a complete cohort. No REST needed. "
        "An ABNORMAL lab is an Observation whose valueQuantity.value is outside its referenceRange: "
        "value < referenceRange[1].low.value OR value > referenceRange[1].high.value."
    ),
}

# Technique A (Reflexion, Shinn 2023): standard-aware reflection injected when an EXPLORATION query returns
# 0 rows or errors. Unlike self-correct (which only probes the committed final_query), this catches the
# silent "valid-but-empty" failure DURING exploration - the exact path on which FHIR agents abstain. The
# reflection says "empty != absent" and gives the standard-specific reason an empty result usually has.
REFLECT_DOCS = {
    "raw": ("REFLECT: 0 rows usually means your code set was wrong or incomplete, NOT that no patient "
            "qualifies. Did you include BOTH the ICD-9 and ICD-10 code families (dot-stripped)? Revise and retry."),
    "omop_source": ("REFLECT: 0 rows usually means the source-code set was wrong/incomplete, NOT absence. "
                    "Did you match condition_source_value against BOTH ICD-9 and ICD-10 codes (dot-stripped)? Retry."),
    "omop_cdm": ("REFLECT: 0 (or very few) rows usually means you matched too few concept_ids, NOT absence. "
                 "Did you expand concept_ancestor descendants of the standard concept rather than one concept_id? Retry."),
    "fhir": ("REFLECT: a 0-result FHIR search does NOT mean the data is absent - it almost always means the "
             "code was wrong. Token search is EXACT and dot-stripped: 'code=995.91' or a prefix matches "
             "nothing; use 'code=99591'. Diagnoses live under mimic-diagnosis-icd9 AND mimic-diagnosis-icd10. "
             "Re-issue with corrected dot-stripped codes from BOTH families before concluding absence."),
    "fhir_sql": ("REFLECT: 0 rows usually means the code string was wrong, NOT absence. Codes are dot-stripped "
                 "and span ICD-9 and ICD-10 families. Reformulate and retry."),
}

# Technique B (static few-shot ICL, DIN-SQL-style): ONE worked example per standard, written for a HELD-OUT
# phenotype ('appendicitis' = OMOP std concept 440448, ICD-9 540-543 / ICD-10 K35-K37) that is NOT among the
# 50 benchmark cohorts -> teaches the query SHAPE/idiom with zero leakage of any test cohort's codes. The
# example only demonstrates format; the agent still must resolve the test question's own codes.
FEWSHOT_DOCS = {
    "raw": ("WORKED EXAMPLE (held-out phenotype 'appendicitis'; format only, NOT an answer). To build a "
            "cohort and return its conditions, match BOTH ICD families and self-join on subject_id:\n"
            "SELECT DISTINCT d2.subject_id, d2.icd_code FROM diagnoses_icd d1 "
            "JOIN diagnoses_icd d2 ON d1.subject_id=d2.subject_id "
            "WHERE d1.icd_code IN ('540','5400','5401','5409','541','542')   -- ICD-9 appendicitis\n"
            "   OR d1.icd_code IN ('K35','K3520','K3530','K3580','K36','K37') -- ICD-10 appendicitis"),
    "omop_source": ("WORKED EXAMPLE ('appendicitis'; format only). condition_source_value holds the dot-stripped "
                    "ICD string; match BOTH families:\n"
                    "SELECT DISTINCT p.person_source_value, co.condition_source_value FROM person p "
                    "JOIN condition_occurrence co ON co.person_id=p.person_id "
                    "WHERE co.condition_source_value IN ('540','5400','5409','K35','K3580','K36')"),
    "omop_cdm": ("WORKED EXAMPLE ('appendicitis'; format only). Expand descendants of the standard concept via "
                 "concept_ancestor and match condition_concept_id:\n"
                 "SELECT DISTINCT p.person_source_value, co.condition_concept_id FROM concept_ancestor ca "
                 "JOIN condition_occurrence co ON co.condition_concept_id=ca.descendant_concept_id "
                 "JOIN person p ON p.person_id=co.person_id "
                 "WHERE ca.ancestor_concept_id = 440448   -- 'Appendicitis' standard SNOMED concept"),
    "fhir": ("WORKED EXAMPLE ('appendicitis'; format only). Search each dot-stripped code (BOTH families), "
             "union the subjects, then fetch child resources per subject:\n"
             "GET Condition?code=5409   -> read each entry's subject reference\n"
             "GET Condition?code=K3580  -> ... (a 0-result for one code just means try the other codes)\n"
             "then GET Observation?subject=Patient/<uuid> for each collected subject."),
    "fhir_sql": ("WORKED EXAMPLE ('appendicitis'; format only). Match the condition view's code column as a "
                 "dot-stripped string across BOTH families:\n"
                 "SELECT DISTINCT subject_id, code FROM <condition view> "
                 "WHERE code IN ('540','5400','5409','K35','K3580','K36')"),
}

# Technique D (decomposition, DIN-SQL: Pourreza & Rafiei 2023): solve in explicit stages (per-concept code
# definition -> combine with the question's logic -> answer). Standard-aware; directly targets the
# multi-criterion compounding failure (an incomplete code set for ANY criterion drops patients).
DECOMPOSE_DOCS = {
    "raw": ("DECOMPOSE the task into stages. (1) DEFINE: for EACH clinical concept named in the question, "
            "write its exact dot-stripped ICD code set SEPARATELY, including BOTH ICD-9 and ICD-10 families. "
            "(2) COMBINE: join the per-concept sets with the exact AND/OR/NOT logic the question states. "
            "(3) ANSWER: run the final query over that cohort. Re-check the row count after each stage."),
    "omop_source": ("DECOMPOSE into stages. (1) DEFINE each concept's dot-stripped ICD source codes separately "
                    "(both ICD-9 and ICD-10). (2) COMBINE per the question's AND/OR/NOT logic on "
                    "condition_source_value. (3) ANSWER over the cohort. Verify the count at each stage."),
    "omop_cdm": ("DECOMPOSE into stages. (1) DEFINE: resolve EACH concept to the standard concepts its ICD codes "
                 "map to (no blanket descendant expansion), separately per concept. (2) COMBINE on "
                 "condition_concept_id with the question's AND/OR/NOT logic, restricting to ICD-sourced "
                 "conditions (condition_source_concept_id -> vocabulary_id IN ('ICD9CM','ICD10CM')). (3) ANSWER; verify counts."),
    "fhir": ("DECOMPOSE into stages. (1) DEFINE: list the exact dot-stripped codes for EACH concept (both "
             "ICD-9 and ICD-10 families). (2) BUILD: GET Condition?code=<code> for each code, collect subject "
             "references, and combine per the question's logic. (3) ANSWER: fetch per-subject records. A "
             "0-result for one code just means try the others - do not conclude absence."),
    "fhir_sql": ("DECOMPOSE into stages. (1) DEFINE each concept's dot-stripped code set separately (both ICD "
                 "families). (2) COMBINE with the question's AND/OR/NOT logic. (3) ANSWER over the cohort."),
}

# fhir_assemble fair-fix arm: FHIR REST has no joins, so cohort work needs client-side multi-hop assembly
# (find cohort -> fetch members' resources -> combine). A single capped search cannot express that. This arm
# gives the code action a fhir() helper that PAGINATES every page (uncapped), so the agent writes the
# retrieval script a real engineer would, then COMMITS the script's printed answer via {"final_code": ...}.
FHIR_ASSEMBLE_DOC = (
    "CLIENT-SIDE ASSEMBLY (use this for cohort/extraction questions): a single FHIR search cannot join "
    "across resources or return more than a page. You have a python code action whose sandbox exposes:\n"
    "  fhir(search_string) -> runs the search, FOLLOWS EVERY PAGE (uncapped), and returns a list of rows; each "
    "row is a dict with keys: 'sid' (subject_id = the answer-key id), 'code' (the ICD/itemid), "
    "'ref' ('Patient/<uuid>', for re-querying that patient), 'time' (effectiveDateTime, for temporal windows), "
    "'enc' (encounter reference), 'value' (numeric lab value), 'low'/'high' (its reference range). Use ONLY "
    "these keys (e.g. r['sid'], r['time']); there is no 'id' or 'subject' key.\n"
    "Workflow: (1) {\"tool\":\"code\",\"code\":\"...\"} to explore/print counts; (2) when ready, COMMIT with "
    "{\"final_code\": \"<python>\"} whose LAST line prints json.dumps(answer) where answer is the list of rows "
    "in the EXACT shape the question asks (e.g. [[sid, code], ...] for code pairs; [sid, ...] for a patient set; "
    "[code, ...] for a code set; or a scalar).\n"
    "Example (conditions for a diagnosis cohort): \n"
    "  cohort = {r['ref'] for r in fhir('Condition?code=I509,I5022,42822,...&_elements=subject,code')}\n"
    "  allc = fhir('Condition?subject=' + ','.join(sorted(cohort)) + '&_elements=subject,code')\n"
    "  import json; print(json.dumps(sorted({(r['sid'], r['code']) for r in allc if r['sid']})))\n"
    "fhir() may be called multiple times; batch subjects with comma-OR to stay within the step budget.")

_ACTION_KEYS = ("final_query", "final_answer", "final_code", "query", "tool")


def _parse_code_answer(stdout: str):
    """A final_code commit prints json.dumps(answer) on its last output line. Recover that JSON value
    (a list of rows / a scalar). Returns the parsed value, or None if no JSON line is present."""
    if not stdout:
        return None
    for line in reversed([l for l in stdout.splitlines() if l.strip()]):
        try:
            v = json.loads(line)
            if isinstance(v, (list, int, float, str)):
                return v
        except Exception:
            continue
    return None
_FENCE = re.compile(r"```(?:json|sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _is_action(o):
    return isinstance(o, dict) and any(k in o for k in _ACTION_KEYS)


def _parse_action(text: str):
    """Lift the model's JSON action out of free-form reasoning. Prefer the LAST fenced ```json block (the
    action usually follows the reasoning), then the last balanced object in the text, then the lenient
    whole-text extractor (handles brace-repair for small models). Returns the action dict or {}."""
    if not text:
        return {}
    for block in reversed(_FENCE.findall(text)):     # last fence first = the action after the reasoning
        o = extract_json(block)
        if _is_action(o):
            return o
    # scan all balanced {...} objects, take the LAST that is an action
    found = None
    for m in re.finditer(r"\{", text):
        blob = _balanced(text, m.start())
        if blob:
            try:
                o = json.loads(blob, strict=False)
            except Exception:
                o = None
            if _is_action(o):
                found = o
    if found is not None:
        return found
    o = extract_json(text)                            # lenient + brace-repair
    if _is_action(o):
        return o
    return _sql_fallback(text)                         # last resort: recover an unquoted/unfenced query


def _sql_fallback(text):
    """Weak models often emit a query that is not valid JSON: an UNQUOTED value
    (\"final_query\": SELECT ...), a bare ```sql block, or a bare SELECT/WITH in prose. Recover the SQL so a
    competent query is scored on its data, not lost to a missing quote. A bare statement is treated as an
    exploratory query (the loop forces a commit at the last step), so this never fabricates a final answer."""
    m = re.search(r'"(final_query|query)"\s*:\s*"?\s*((?:SELECT|WITH)\b.*?)(?:"\s*[}\]]|\n\s*[}\]]|$)',
                  text, re.IGNORECASE | re.DOTALL)
    if m:
        sql = m.group(2).strip().rstrip("`").rstrip('"').strip()
        return {m.group(1): sql}
    fb = re.findall(r"```(?:sql)?\s*((?:SELECT|WITH)\b.*?)```", text, re.IGNORECASE | re.DOTALL)
    if fb:
        return {"query": fb[-1].strip()}
    mb = re.search(r"\b(?:SELECT|WITH)\b.+", text, re.IGNORECASE | re.DOTALL)
    if mb:
        return {"query": mb.group(0).strip().rstrip("`").strip()}
    return {}


def _balanced(s, start):
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None


def _summarize(res, n=5):
    if not res.ok:
        return f"ERROR: {res.error}"
    rows = res.rows or []
    total = res.n_rows if not res.truncated else f"{res.n_rows}+ (truncated)"
    return f"{total} rows. sample: {json.dumps(rows[:n], default=str)}"


def _row_values(r):
    if isinstance(r, dict):
        return list(r.values())
    if isinstance(r, (list, tuple)):
        return list(r)
    return [r]


def _grounded(answer, s):
    """True iff every value in the answer was actually observed by the agent. A committed final_query result
    is real DB output -> grounded by construction; a TYPED final_answer (s['final_q'] is None) is grounded only
    if its values appeared in some prior observation (s['obs_lists']) -> else it was fabricated (hallucination)."""
    if s["final_q"] is not None:
        return True
    obs = set()
    for rows in s["obs_lists"]:
        for r in (rows or []):
            for v in _row_values(r):
                obs.add(str(v).strip())
    ansvals = []
    if isinstance(answer, list):
        for r in answer:
            ansvals += [str(v).strip() for v in _row_values(r)]
    elif answer is not None:
        ansvals = [str(answer).strip()]
    ansvals = [v for v in ansvals if v not in ("", "None")]
    return all(v in obs for v in ansvals) if ansvals else True


def _exec_full(adapter, q, answer_type=None):
    """Uncapped commit execution. FHIR's execute_full paginates + reduces resources to the canonical answer
    shape, so it needs the answer_type; SQL adapters don't take it. Pass it only when the signature accepts it."""
    if hasattr(adapter, "execute_full"):
        import inspect
        if "answer_type" in inspect.signature(adapter.execute_full).parameters:
            return adapter.execute_full(q, answer_type=answer_type)
        return adapter.execute_full(q)
    return adapter.execute(q)


def run_xstd_agents(tasks, adapter, llm, model, surface, config, max_steps=6, tools=None,
                    self_correct=False, t2=False, cot=True, skill=False, reflect=False, fewshot=False,
                    decompose=False, fhir_code=False, clinical=False):
    """tasks: [{id, answer_type, prompt}]. Returns one trace dict per task with the committed answer + cost.
    cot=True (default) elicits free-form chain-of-thought before the action; cot=False is the no-CoT ablation.
    t2=True injects retrieved interface/usage docs (analysis.xstd_t2docs, the standard_docs arm).
    clinical=True injects retrieved clinical-knowledge notes (analysis.xstd_clinical_docs, corpus B) -- the
    'what the condition IS' axis, standard-independent (same corpus for every surface).
    skill=True injects the verified standard-aware expert idiom note (SKILL_DOCS[surface])."""
    tools = set(tools or ())
    from core.vocab import run_vocab
    from core.agent_config import run_code, run_fhir_code
    if t2:
        from analysis import xstd_t2docs
    if clinical:
        from analysis import xstd_clinical_docs
    # fhir_assemble fair-fix arm: bind the paginating fhir() helper to THIS cohort's live HAPI server.
    fhir_code = fhir_code and surface == "fhir" and hasattr(adapter, "base_url")
    _fbase = adapter.base_url if fhir_code else None
    _fu2s = adapter._uuid2sid() if fhir_code else None

    states = []
    for t in tasks:
        shape = SHAPE.get(t["answer_type"], SHAPE["set_subjects"])
        # FHIR REST cannot COUNT-DISTINCT or ORDER-BY-frequency in a single search, so for scalar/ranked the
        # agent must retrieve the resources and compute the answer client-side, returning it as final_answer.
        if surface == "fhir" and t["answer_type"] in ("scalar", "ranked_set"):
            shape += (' NOTE: a single FHIR search cannot COUNT-DISTINCT or rank by frequency. Retrieve the '
                      'relevant resources, compute the answer yourself, and return it directly as '
                      '{"final_answer": <the number, or the ranked list of codes>}.')
        sysp = SYSTEM.format(schema=adapter.schema_prompt(), question=t["prompt"], shape=shape,
                             cot_instr=(COT_INSTR if cot else NOCOT_INSTR),
                             tools_instr=_tools_instr(tools))
        if t2:
            doc = xstd_t2docs.retrieve(surface, t["prompt"])
            if doc:
                sysp += "\n\n" + doc
        if clinical:
            cdoc = xstd_clinical_docs.retrieve(t["prompt"])
            if cdoc:
                sysp += "\n\n" + cdoc
        if skill and SKILL_DOCS.get(surface):
            sysp += "\n\n" + SKILL_DOCS[surface]
        if fewshot and FEWSHOT_DOCS.get(surface):
            sysp += "\n\n" + FEWSHOT_DOCS[surface]
        if decompose and DECOMPOSE_DOCS.get(surface):
            sysp += "\n\n" + DECOMPOSE_DOCS[surface]
        if fhir_code:
            sysp += "\n\n" + FHIR_ASSEMBLE_DOC
        states.append({"t": t, "conv": [{"role": "user", "content": sysp}], "done": False,
                       "answer": None, "final_q": None, "final_code": None, "steps": [], "abstained": False,
                       "n_queries": 0, "n_errors": 0, "hit_cap": False, "obs_lists": [],
                       "prompt_tokens": 0, "completion_tokens": 0, "gen_seconds": 0.0,
                       "retrieval_seconds": 0.0})

    for step in range(max_steps):
        active = [s for s in states if not s["done"]]
        if not active:
            break
        last = step == max_steps - 1
        if last:
            for s in active:
                s["conv"][-1]["content"] += ('\n\nYou are out of steps. Respond NOW with a ```json '
                                             '{"final_query": <your best query>} or {"final_answer": <value>}.')
        metas = llm.generate_batch_meta([s["conv"] for s in active])
        for s, meta in zip(active, metas):
            text = meta["text"]
            s["prompt_tokens"] += meta["prompt_tokens"]
            s["completion_tokens"] += meta["completion_tokens"]
            s["gen_seconds"] += (meta["batch_seconds"] / meta["batch_n"]) if meta["batch_n"] else 0.0
            s["conv"].append({"role": "assistant", "content": text})
            obj = _parse_action(text)
            _n0 = len(s["steps"])

            if "final_query" in obj:
                if self_correct and not last:                  # probe before committing; revise once if bad
                    chk = _timed(s, adapter.execute, obj["final_query"])
                    if not chk.ok or chk.n_rows == 0:
                        s["steps"].append({"kind": "final_query_reject", "ok": chk.ok, "n_rows": chk.n_rows})
                        why = ("errored: " + str(chk.error)) if not chk.ok else "returned 0 rows"
                        s["conv"].append({"role": "user", "content":
                                          f'Your final_query {why}. Revise it'
                                          + (' (use the vocab tool to find the right codes)' if "vocab" in tools else '')
                                          + ' and resubmit, or {"final_answer": "unknown"}.'})
                        continue
                s["final_q"] = obj["final_query"]
                s["steps"].append({"kind": "final_query", "query": str(obj["final_query"])})
                s["done"] = True
            elif "final_answer" in obj:
                s["answer"] = obj["final_answer"]
                s["abstained"] = str(obj["final_answer"]).strip().lower() in ("unknown", "none", "")
                s["steps"].append({"kind": "final_answer"})
                s["done"] = True
            elif fhir_code and "final_code" in obj:               # commit: the script's printed JSON IS the answer
                s["final_code"] = obj["final_code"]
                s["steps"].append({"kind": "final_code", "code": str(obj["final_code"])[:500]})
                s["done"] = True
            elif (fhir_code or "code" in tools) and obj.get("tool") == "code" and "code" in obj:
                out = (_timed(s, run_fhir_code, obj["code"], s["obs_lists"], _fbase, _fu2s) if fhir_code
                       else _timed(s, run_code, obj["code"], s["obs_lists"]))
                s["steps"].append({"kind": "code"})
                if not last:
                    s["conv"].append({"role": "user", "content": "Observation: " + out})
            elif tools and obj.get("tool") == "vocab":
                out = _timed(s, run_vocab, obj.get("op"), obj.get("arg"))
                s["steps"].append({"kind": "vocab", "op": obj.get("op"), "arg": obj.get("arg")})
                if not last:
                    s["conv"].append({"role": "user", "content": "Vocab: " + json.dumps(out, default=str)[:1800]})
            elif "expand" in tools and obj.get("tool") == "fhir_expand":
                from core.fhir_codes import expand_prefixes
                exact = _timed(s, expand_prefixes, obj.get("arg"))
                s["steps"].append({"kind": "fhir_expand", "arg": obj.get("arg"), "n": len(exact)})
                if not last:
                    s["conv"].append({"role": "user", "content": "Exact codes in data: "
                                      + json.dumps(exact, default=str)[:1800]})
            elif "query" in obj:
                res = _timed(s, adapter.execute, obj["query"])
                s["n_queries"] += 1
                s["n_errors"] += (0 if res.ok else 1)
                if res.ok and res.rows:
                    s["obs_lists"].append(res.rows)
                s["steps"].append({"kind": "query", "query": str(obj["query"])[:500],
                                   "ok": res.ok, "n_rows": res.n_rows,
                                   "error": (res.error[:200] if not res.ok and res.error else None)})
                if not last:
                    obs = "Observation: " + _summarize(res)
                    if reflect and (not res.ok or res.n_rows == 0) and REFLECT_DOCS.get(surface):
                        obs += "\n" + REFLECT_DOCS[surface]
                        s["steps"][-1]["reflected"] = True
                    s["conv"].append({"role": "user", "content": obs})
            else:
                s["steps"].append({"kind": "parse_error"})
                if not last:
                    s["conv"].append({"role": "user", "content":
                                      'I could not find an action. End your reply with a ```json block '
                                      'containing {"query": ...}, {"final_query": ...}, or {"final_answer": ...}.'})
            # thought-logging: store the model's reasoning (the full free-text minus huge tails) on every turn,
            # and the raw output when the turn could not be parsed -> lets us read HOW the model reasoned.
            if len(s["steps"]) > _n0:
                th = obj.get("thought") if isinstance(obj, dict) else None
                s["steps"][-1]["thought"] = th if th is not None else text[:600]
                if s["steps"][-1].get("kind") == "parse_error":
                    s["steps"][-1]["raw"] = text[:800]

    # The fhir_assemble final_code commits each paginate the live server (HTTP-I/O-bound) -> running them
    # SERIALLY leaves ~15 of 16 cores idle. Execute them CONCURRENTLY (threads overlap the pagination waits;
    # each run_fhir_code is its own subprocess, states are independent, HAPI serves concurrent requests). This
    # does NOT change any answer -- same script, same server -- only the wall-clock.
    _fc_raw = {}
    if fhir_code:
        _fc_idx = [i for i, s in enumerate(states) if s["final_code"] is not None]
        if _fc_idx:
            from concurrent.futures import ThreadPoolExecutor
            def _commit(i):
                s = states[i]; _t = time.perf_counter()
                raw = run_fhir_code(s["final_code"], s["obs_lists"], _fbase, _fu2s, timeout=120, max_out=8_000_000)
                return i, raw, time.perf_counter() - _t
            with ThreadPoolExecutor(max_workers=min(12, len(_fc_idx))) as _ex:
                for i, raw, dt in _ex.map(_commit, _fc_idx):
                    _fc_raw[i] = raw; states[i]["retrieval_seconds"] += dt

    # resolve committed final_query by executing it UNCAPPED -> the answer set
    out = []
    for _i, s in enumerate(states):
        if not s["done"]:
            s["abstained"] = True
            s["hit_cap"] = True
        answer = s["answer"]
        code_committed = False
        if s["final_code"] is not None:                       # fhir_assemble: run the script, its printed JSON is the answer
            raw = _fc_raw.get(_i)
            if raw is None:
                raw = _timed(s, run_fhir_code, s["final_code"], s["obs_lists"], _fbase, _fu2s, timeout=120, max_out=8_000_000)
            parsed = _parse_code_answer(raw)
            if parsed is not None:
                answer = parsed; code_committed = True
            else:
                s["abstained"] = True
                s["steps"].append({"kind": "final_code_error", "raw": raw[:300]})
        elif s["final_q"] is not None:
            res = _timed(s, _exec_full, adapter, s["final_q"], s["t"]["answer_type"])
            answer = res.rows if res.ok else None
            if not res.ok:
                s["abstained"] = True
                s["steps"].append({"kind": "final_query_error", "error": res.error})
        # GROUNDING (hallucination detection): a committed final_query/final_code result is real server data ->
        # grounded by construction; a TYPED final_answer is grounded only if its values were actually observed.
        is_grounded = True if code_committed else (_grounded(answer, s) if not s["abstained"] else None)
        out.append({"id": s["t"]["id"], "answer_type": s["t"]["answer_type"], "model": model,
                    "surface": surface, "config": config,
                    "config_spec": {"tools": sorted(tools), "self_correct": self_correct, "t2": t2,
                                    "cot": cot, "skill": skill, "reflect": reflect, "fewshot": fewshot, "decompose": decompose},
                    "final_answer": answer, "is_grounded": is_grounded,
                    "abstained": s["abstained"], "n_queries": s["n_queries"], "n_errors": s["n_errors"],
                    "n_steps": len(s["steps"]), "hit_step_cap": s["hit_cap"],
                    "prompt_tokens": s["prompt_tokens"], "completion_tokens": s["completion_tokens"],
                    "total_tokens": s["prompt_tokens"] + s["completion_tokens"],
                    "gen_seconds": round(s["gen_seconds"], 4),
                    "retrieval_seconds": round(s["retrieval_seconds"], 4), "steps": s["steps"]})
    return out
