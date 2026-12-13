"""Parse the agent's JSON actions and normalize its final answers.

Action grammar (one JSON object per assistant turn):
  query:  {"thought": "...", "tool": "query", "query": <SQL string | FHIR search object>}
  final:  {"thought": "...", "final_answer": <value>}
"""
from __future__ import annotations

import json
import re

from core import oracle

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_TRUE = {"true", "yes", "y", "1", "present", "deceased", "dead"}
_FALSE = {"false", "no", "n", "0", "absent", "alive", "not deceased"}
_ABSTAIN = ("unknown", "n/a", "na", "cannot", "can't", "could not", "couldn't", "not available",
            "no data", "not found", "insufficient", "unable", "unclear", "don't know", "dont know",
            "not determine", "no record")


def is_abstention(answer) -> bool:
    """True if the final answer is an explicit non-answer (abstention/refusal)."""
    if answer is None:
        return True
    s = str(answer).strip().lower()
    if s == "":
        return True
    return any(p in s for p in _ABSTAIN)


def extract_json(text: str):
    """Return the first JSON object found in text (handles ```json fences); else None."""
    if not text:
        return None
    candidates = _FENCE.findall(text) + [text]
    for cand in candidates:
        # try the whole candidate, then the first balanced {...}
        for blob in (cand, _first_brace_block(cand)):
            if not blob:
                continue
            try:
                obj = json.loads(blob, strict=False)   # strict=False: allow raw newlines/tabs inside string
                if isinstance(obj, dict):               # values (multi-line SQL is common and otherwise breaks)
                    return obj
            except Exception:
                continue
    # last resort: small models often drop trailing closing braces on nested objects — try to
    # balance unclosed {/[ (and an open string) from the first '{' and parse that.
    repaired = _balance_braces(text)
    if repaired:
        try:
            obj = json.loads(repaired, strict=False)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _balance_braces(text):
    start = text.find("{")
    if start < 0:
        return None
    stack, in_str, esc = [], False, False
    for ch in text[start:]:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
    if not stack and not in_str:
        return None  # already balanced (would have parsed) — nothing to repair
    fix = text[start:]
    if in_str:
        fix += '"'
    fix += "".join("}" if c == "{" else "]" for c in reversed(stack))
    return fix


def _first_brace_block(s: str):
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None


def parse_action(text: str) -> dict:
    """-> {"kind": "final"|"query"|"error", ...}."""
    obj = extract_json(text)
    if obj is None:
        return {"kind": "error", "raw": text, "reason": "no JSON object found"}
    if "final_answer" in obj:
        return {"kind": "final", "answer": obj["final_answer"], "thought": obj.get("thought")}
    if obj.get("tool") == "query" and "query" in obj:
        return {"kind": "query", "query": obj["query"], "thought": obj.get("thought")}
    if obj.get("tool") == "code" and "code" in obj:
        return {"kind": "code", "code": obj["code"], "thought": obj.get("thought")}
    return {"kind": "error", "raw": text, "reason": "JSON lacks 'final_answer' or 'query'"}


def normalize_answer(answer, answer_type):
    """Coerce a raw model answer to a comparable value (float / bool / 'M'|'F' / str). None if unparseable."""
    if answer is None:
        return None
    if answer_type == "numeric":
        if isinstance(answer, (int, float)):
            return float(answer)
        m = _NUM.search(str(answer))
        return float(m.group()) if m else None
    if answer_type == "boolean":
        if isinstance(answer, bool):
            return answer
        s = str(answer).strip().lower()
        if s in _TRUE:
            return True
        if s in _FALSE:
            return False
        return None
    # categorical (pilot: gender). Normalize gender words to 'M'/'F'; else stripped string.
    g = oracle.norm_gender(answer)
    return g if g is not None else str(answer).strip()
