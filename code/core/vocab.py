"""Vocabulary-RAG tool — the SOTA-equipped agent's concept/value-set retrieval (what real cohort-
building uses instead of guessing ICD codes). Two actions, mirroring an OHDSI ATLAS concept-set builder:

  search(query)        -> candidate STANDARD concepts whose name matches the clinical phrase
                          [{concept_id, name, domain, vocab}], ranked (the agent must pick the right ones)
  expand(concept_ids)  -> for the chosen standard concept(s): their descendant standard concept_ids
                          (concept_ancestor) AND the source ICD9/10 codes mapping to them
                          (concept_relationship 'Maps to'). OMOP uses concept_ids; raw/FHIR use ICD.

This is REALISTIC RAG, not an oracle: name matching is imperfect (many candidates / synonyms), so the
agent can still err — but it reveals each standard's vocabulary-navigability (OMOP's concept hierarchy
turns one concept into its full descendant set in a single hop; raw/FHIR need the enumerated ICD set).
A slim searchable index over standard clinical concepts is cached once.
"""
from __future__ import annotations

import duckdb

from configs.paths import omop as omop_path, RESULTS
from core.oracle import norm_icd

INDEX = RESULTS.parent / "workflows" / "vocab_index.parquet"
_CLINICAL_DOMAINS = ("Condition", "Procedure", "Drug", "Measurement", "Observation")


def _con():
    con = duckdb.connect()
    con.execute("SET memory_limit='24GB'")
    return con


def build_index(force=False):
    """Slim parquet of STANDARD clinical concepts (concept_id, name, domain, vocab) for fast search."""
    if INDEX.exists() and not force:
        return
    con = _con()
    doms = "', '".join(_CLINICAL_DOMAINS)
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
        COPY (SELECT concept_id, concept_name, domain_id, vocabulary_id
              FROM read_parquet('{omop_path('concept')}')
              WHERE standard_concept='S' AND domain_id IN ('{doms}'))
        TO '{INDEX}' (FORMAT parquet)""")
    n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{INDEX}')").fetchone()[0]
    print(f"vocab index: {n} standard clinical concepts -> {INDEX}")


def search(query: str, k: int = 15):
    """Candidate standard concepts whose name matches `query` (case-insensitive). Exact/word matches
    rank first, then shorter (more specific) names."""
    build_index()
    con = _con()
    q = query.strip().lower()
    rows = con.execute(f"""
        SELECT concept_id, concept_name, domain_id, vocabulary_id
        FROM read_parquet('{INDEX}')
        WHERE lower(concept_name) LIKE '%' || ? || '%'
        ORDER BY (lower(concept_name) = ?) DESC,
                 (lower(concept_name) LIKE ? || '%') DESC,
                 length(concept_name) ASC
        LIMIT ?""", [q, q, q, k]).fetchall()
    return [{"concept_id": int(r[0]), "name": r[1], "domain": r[2], "vocab": r[3]} for r in rows]


def expand(concept_ids, max_codes: int = 400):
    """For chosen standard concept(s): descendant standard concept_ids + mapped source ICD codes."""
    if isinstance(concept_ids, (int, str)):
        concept_ids = [concept_ids]
    ids = ",".join(str(int(c)) for c in concept_ids)
    if not ids:
        return {"concept_ids": [], "icd_codes": [], "n_concepts": 0}
    con = _con()
    desc = [int(r[0]) for r in con.execute(
        f"SELECT DISTINCT descendant_concept_id FROM read_parquet('{omop_path('concept_ancestor')}') "
        f"WHERE ancestor_concept_id IN ({ids})").fetchall()]
    desc = sorted(set(desc) | {int(c) for c in concept_ids})
    dids = ",".join(str(i) for i in desc)
    icd = [r[0] for r in con.execute(
        f"SELECT DISTINCT c.concept_code FROM read_parquet('{omop_path('concept')}') c "
        f"JOIN read_parquet('{omop_path('concept_relationship')}') cr "
        f"  ON cr.concept_id_1=c.concept_id AND cr.relationship_id='Maps to' "
        f"WHERE c.vocabulary_id IN ('ICD9CM','ICD10CM','ICD9Proc','ICD10PCS') "
        f"  AND cr.concept_id_2 IN ({dids})").fetchall()]
    icd = sorted({norm_icd(x) for x in icd if x})
    return {"concept_ids": desc[:max_codes], "icd_codes": icd[:max_codes],
            "n_concepts": len(desc), "n_icd": len(icd)}


# ---- agent-facing dispatch (a single 'vocab' tool with two ops) ----
def run_vocab(op: str, arg):
    try:
        if op == "search":
            res = search(str(arg))
            return {"candidates": res}
        if op == "expand":
            return expand(arg)
        return {"error": f"unknown vocab op '{op}' (use 'search' or 'expand')"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    build_index(force=True)
    for term in ["essential hypertension", "type 2 diabetes mellitus", "chronic kidney disease"]:
        cands = search(term, k=3)
        print(f"\nsearch('{term}') ->", [(c["concept_id"], c["name"]) for c in cands])
        if cands:
            ex = expand(cands[0]["concept_id"])
            print(f"  expand({cands[0]['concept_id']}): {ex['n_concepts']} concepts, {ex['n_icd']} ICD codes; "
                  f"sample icd={ex['icd_codes'][:6]}")
