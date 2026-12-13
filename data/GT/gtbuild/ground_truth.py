"""Canonical ground truth = the RAW-MIMIC oracle, plus lab-item selection.

GT is computed ONCE from RAW (the most reliable source) and frozen into questions.jsonl.
OMOP/FHIR are never used to define truth — only to test answerability (oracle.py).
"""
from __future__ import annotations

from core import oracle

# Priority of clinically common labs for the most_recent_lab question (itemid -> nice label).
# Chosen so the same lab is asked across patients when present. Verified itemids (d_labitems).
LAB_PRIORITY = [
    (50912, "Creatinine"),
    (50983, "Sodium"),
    (50971, "Potassium"),
    (51222, "Hemoglobin"),
    (50931, "Glucose"),
    (51301, "White Blood Cells"),
    (50882, "Bicarbonate"),
    (51265, "Platelet Count"),
]


def canonical_answer(raw_con, template, subject_id, params):
    """Ground-truth answer from RAW MIMIC for a question."""
    return oracle.oracle_answer(raw_con, "raw", template, subject_id, params)


def pick_lab_itemid(raw_con, subject_id):
    """Pick a lab for a patient: first priority lab they have a numeric value for, else most
    frequent numeric lab. Returns (itemid, label) or (None, None) if the patient has no numeric lab.
    """
    have = {
        int(r[0]) for r in raw_con.execute(
            "SELECT DISTINCT itemid FROM labevents WHERE subject_id=? AND valuenum IS NOT NULL",
            [subject_id]
        ).fetchall()
    }
    for itemid, label in LAB_PRIORITY:
        if itemid in have:
            return itemid, label
    # fallback: most frequent numeric lab, label from d_labitems
    r = raw_con.execute(
        "SELECT l.itemid, d.label FROM labevents l "
        "LEFT JOIN d_labitems d ON l.itemid=d.itemid "
        "WHERE l.subject_id=? AND l.valuenum IS NOT NULL "
        "GROUP BY l.itemid, d.label ORDER BY COUNT(*) DESC, l.itemid LIMIT 1",
        [subject_id]
    ).fetchone()
    return (int(r[0]), r[1]) if r else (None, None)
