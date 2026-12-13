"""Agent-facing questions, enumerated from the spec registry.

A question carries only what the agent sees (text, params, answer_type) — NOT a gold answer. Ground
truth is per-format and lives in gt.jsonl (built by gt.py); scoring joins traces with GT at
aggregate time. params chosen canonically from RAW must match gt.py exactly (same params_fn), so a
(template, patient) is included here iff it is in the GT.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict

from configs.paths import QUESTIONS_JSONL, RESULTS
from core import db
from core.cohort import load_cohort, question_subjects
from gtbuild.specs import TEMPLATES, PILOT_TEMPLATES, Uncomputable


@dataclass
class Question:
    qid: str
    template: str
    tier: str
    subject_id: int
    params: dict
    question_text: str
    answer_type: str
    tolerance: float

    def to_json(self):
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(line):
        return Question(**json.loads(line))


def build_questions(write: bool = True) -> list[Question]:
    cohort = load_cohort()
    subject_ids = [int(s) for s in cohort["subject_id"]]
    raw = db.raw_conn(subject_ids)
    questions, drops = [], []
    for sid in question_subjects():   # patient-scoped templates -> capped sample
        for tname in PILOT_TEMPLATES:
            tmpl = TEMPLATES[tname]
            try:
                params = tmpl.params_fn(raw, sid) if tmpl.params_fn else {}
            except Uncomputable as e:
                drops.append({"subject_id": sid, "template": tname, "reason": str(e)})
                continue
            questions.append(Question(
                qid=f"{tname}__{sid}", template=tname, tier=tmpl.tier, subject_id=sid,
                params=params, question_text=tmpl.text(sid, params),
                answer_type=tmpl.answer_type, tolerance=tmpl.tolerance))
    raw.close()
    if write:
        RESULTS.mkdir(parents=True, exist_ok=True)
        with open(QUESTIONS_JSONL, "w") as f:
            for q in questions:
                f.write(q.to_json() + "\n")
        by_tier = {}
        for q in questions:
            by_tier[q.tier] = by_tier.get(q.tier, 0) + 1
        print(json.dumps({"n_questions": len(questions), "n_drops": len(drops),
                          "by_tier": by_tier}, indent=2))
    return questions


def load_questions() -> list[Question]:
    with open(QUESTIONS_JSONL) as f:
        return [Question.from_json(line) for line in f if line.strip()]


if __name__ == "__main__":
    build_questions()
