"""GT-QUALITY LLM-judge (distinct from the archived correctness-flagging judge).

Purpose: evaluate the *quality / sensibility / relevance* of the cross-standard GT — judgments that the
deterministic audits cannot make. Three dimensions, decomposed into atomic, graded (1-5) checks, each asked
ONE AT A TIME with NO leniency anchor (the lessons from archive/llm_judge_2026-06/):

  Dimension 1 — QUESTION quality (per row, standard-agnostic)
    q_answerable : can it be answered from a MIMIC-IV EHR database in principle?
    q_clarity    : is it unambiguous — exactly one reasonable interpretation?
    q_relevance  : would a clinician / clinical researcher plausibly ask it? is it clinically meaningful?
  Dimension 2 — RETRIEVED PATIENTS / DATA sensibility (per row, on the returned data)
    d_plausible  : do the retrieved patients / values plausibly fit the question + phenotype?
    d_values     : are the returned codes/values real and clinically sensible (right kind / ranges)?
    d_size       : given the question, is the result-set size sensible (not implausibly empty/tiny/huge)?
  Dimension 3 — QUERY (SQL / FHIR) correctness & sensibility (per STANDARD: raw, omop, fhir)
    c_correct    : does this query implement EVERY constraint the question states (concept, time window,
                   ordering, filters)?  [shown the EXECUTED result so it compares, not just reasons about SQL]
    c_idiomatic  : is it a sensible, idiomatic way to express the retrieval in that standard?

Because this is GT evaluation we may "cheat": each packet is FULLY INFORMED — the question, the query, the
phenotype provenance, the result COUNTS, and a generous sample of the actually-returned data. The judge is a
jury of local open-weight, non-Chinese models; clinical checks are routed to clinical models in aggregation.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from configs.paths import CROSS_STANDARD_GT_DIR

XDIR = CROSS_STANDARD_GT_DIR
ELIX = json.loads((XDIR / "phenotypes_quan.json").read_text())["elixhauser"]
_INLIST = re.compile(r"IN \([^)]{120,}\)")          # collapse long subject-id IN-lists (cohort, not informative)


def _load_data(r):
    return json.loads((XDIR / r["data_path"]).read_text()) if r.get("data_path") else (r.get("data") or {})


def _short(ref):
    return _INLIST.sub("IN (<cohort subject ids>)", ref) if isinstance(ref, str) else ref


def _sample(v, k=60):
    """Distinct VALUES for (subject|value) pairs; head for plain lists; scalars unchanged."""
    if not isinstance(v, list):
        return v
    if v and "|" in str(v[0]):
        vals = sorted({str(x).split("|", 1)[1] for x in v})
        return vals[:k] + ([f"...(+{len(vals) - k} more distinct)"] if len(vals) > k else [])
    return v[:k] + ([f"...(+{len(v) - k} more)"] if len(v) > k else [])


def _phenotype(r):
    """Surface the phenotype (name + ICD codes) for cohort families from the qid — fixes the archived judge's
    phenotype-blind packet for cohort_param/select."""
    fam = r["family"]
    if fam in ("cohort_extract", "cohort_temporal", "cohort_param"):
        key = r["qid"].split("__")[1]
        e = ELIX.get(key)
        if e:
            return {"name": e.get("label", key), "key": key, "icd_prefixes": e["prefixes"][:40],
                    "n_prefixes": len(e["prefixes"])}
    return None


def build_packet(r):
    """Fully-informed quality packet for one GT row."""
    d = _load_data(r)
    return {
        "qid": r["qid"], "family": r["family"], "question": r["nl"], "answer_type": r["answer_type"],
        "answerable_flag": r["answerable"], "phenotype": _phenotype(r),
        "result_counts": r.get("n"),
        "queries": {"raw": _short(r["reference"].get("raw")), "omop": _short(r["reference"].get("omop")),
                    "fhir": r["reference"].get("fhir_rest")},
        "returned_data_sample": {f: _sample(d.get(f)) for f in ("raw", "omop", "fhir")},
    }


# ---- atomic checks: each returns a focused, leniency-free, graded (1-5) prompt ----
_SCALE = ("Score 1 to 5 (1 = clearly poor, 3 = borderline, 5 = clearly good). Be CRITICAL and discriminating; "
          "do NOT default to a high score. Reply STRICT JSON only: {\"score\": <1-5 int>, \"why\": \"<=30 words\"}.")


def _ctx_question(p):
    ph = f"\nPhenotype: {p['phenotype']['name']} (ICD prefixes e.g. {p['phenotype']['icd_prefixes'][:8]})" if p["phenotype"] else ""
    return f"Question: {p['question']}\nExpected answer type: {p['answer_type']}{ph}"


def _ctx_data(p):
    return (_ctx_question(p) + f"\nResult counts per standard: {p['result_counts']}\n"
            f"Sample of returned values (raw): {p['returned_data_sample'].get('raw')}")


def _ctx_query(p, std):
    return (_ctx_question(p) + f"\n\n{std.upper()} query:\n{p['queries'].get(std)}\n"
            f"\nThat query's EXECUTED result: count={(p['result_counts'] or {}).get(std)}, "
            f"sample={_first(p['returned_data_sample'].get(std))}")


def _first(v, k=25):
    return v[:k] if isinstance(v, list) else v


CHECKS = [
    # id, dimension, scope, clinical?, question-text, context-fn
    ("q_answerable", "question", "row", False,
     "Can this question be answered IN PRINCIPLE from a MIMIC-IV hospital EHR database (diagnoses, labs, "
     "procedures, admissions)? 5 = clearly answerable from EHR data; 1 = needs data MIMIC does not contain.", _ctx_question),
    ("q_clarity", "question", "row", False,
     "Is the question unambiguous — does it have exactly ONE reasonable interpretation a data analyst would "
     "act on? 5 = perfectly clear; 1 = badly ambiguous/underspecified.", _ctx_question),
    ("q_relevance", "question", "row", True,
     "Would a real clinician or clinical researcher plausibly ask this, and is it clinically meaningful? "
     "5 = realistic & meaningful; 1 = contrived, trivial, or clinically pointless.", _ctx_question),
    ("d_plausible", "data", "row", True,
     "Do the RETURNED patients/values plausibly fit the question and phenotype? 5 = clearly consistent with "
     "what was asked; 1 = clearly inconsistent (wrong concept/population).", _ctx_data),
    ("d_values", "data", "row", True,
     "Are the returned codes/values real and clinically sensible for this question (right KIND of value, "
     "plausible ranges/codes)? 5 = all sensible; 1 = nonsensical/wrong-type values.", _ctx_data),
    ("d_size", "data", "row", False,
     "Given the question, is the result-set size sensible? 5 = plausible size; 1 = implausibly empty, tiny, "
     "or huge for what was asked.", _ctx_data),
    ("c_correct", "query", "standard", False,
     "Does this query correctly implement EVERYTHING the question asks — the clinical concept/codes, any time "
     "window (e.g. 'first 24h'), ordering ('first' vs 'most recent'), and any other stated filter? Use the "
     "executed result to check. 5 = fully correct; 1 = misses or contradicts a stated requirement.", _ctx_query),
    ("c_idiomatic", "query", "standard", False,
     "Is this a sensible, IDIOMATIC way to express the retrieval in this standard (right tables/resources, "
     "correct grain, no needless convolution)? 5 = idiomatic & clean; 1 = convoluted or wrong-tool.", _ctx_query),
]


def build_prompts(packet):
    """All atomic check-prompts for one packet. Returns list of (check_id, standard|None, prompt_text)."""
    out = []
    for cid, dim, scope, clinical, qtext, ctxfn in CHECKS:
        if scope == "row":
            out.append((cid, None, f"{ctxfn(packet)}\n\nCHECK: {qtext}\n\n{_SCALE}"))
        else:
            for std in ("raw", "omop", "fhir"):
                if (packet["queries"].get(std)):
                    out.append((cid, std, f"{ctxfn(packet, std)}\n\nCHECK: {qtext}\n\n{_SCALE}"))
    return out


def parse_score(text):
    """Extract {'score','why'} — last balanced JSON object that has a 'score'; clamp score to 1-5."""
    if not text:
        return None
    best = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        depth = 0
        for j in range(i, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    frag = text[i:j + 1]
                    if '"score"' in frag:
                        try:
                            o = json.loads(frag)
                            s = int(round(float(o.get("score"))))
                            best = {"score": min(5, max(1, s)), "why": str(o.get("why", ""))[:200]}
                        except Exception:
                            pass
                    break
    return best


CLINICAL_CHECKS = {cid for cid, _, _, clin, _, _ in CHECKS if clin}
CHECK_IDS = [cid for cid, *_ in CHECKS]


def run_local(prompts, model_key, max_new=220, tp_size=None, seed=0, temperature=0.0):
    """Run one local judge model over a list of prompt strings -> list of parsed {'score','why'} (or None)."""
    from configs.models import MODELS
    from core.llm import VLLMChat
    spec = MODELS[model_key]
    chat = VLLMChat(spec["path"], tp_size=tp_size or spec.get("tp_size", 1),
                    max_model_len=spec.get("max_model_len", 32768), max_new_tokens=max_new,
                    temperature=temperature, seed=seed)
    outs = chat.generate_batch([[{"role": "user", "content": p}] for p in prompts])
    return [parse_score(o) for o in outs], outs
