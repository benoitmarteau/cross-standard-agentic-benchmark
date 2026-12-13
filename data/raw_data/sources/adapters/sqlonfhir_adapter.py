"""SQL-on-FHIR control adapter: the agent writes SQL over FHIR resources kept in their NATIVE nested
shape (DuckDB over the cohort FHIR cache — Patient/Encounter/Condition/Observation as nested
structs/lists, exactly as the FHIR GT solver sees them). This is the scientific control that holds
the QUERY LANGUAGE constant (SQL, same as raw/OMOP) while keeping FHIR's DATA MODEL (resource-
oriented, nested codings, reference links). It mirrors the SQL-on-FHIR v2 idea (tabular/relational
access to FHIR via FHIRPath-style field navigation) without a Spark/Pathling dependency.

Comparing this arm's FHIR accuracy to the baseline FHIR-REST accuracy separates:
  data-model difficulty  (persists here, since the model is unchanged)  vs
  REST-search-interface difficulty  (removed here, since we now have full SQL).
"""
from __future__ import annotations

import re

from configs.experiment import MAX_RESULT_ROWS
from sources.adapters.base import FormatAdapter, ExecResult

_READONLY = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)

SQLONFHIR_SCHEMA = """\
You are querying FHIR (R4) resources stored in their native nested form in DuckDB SQL. Each resource
type is a table; clinical codes and values are NESTED (DuckDB lists are 1-indexed; access struct
fields with dot, list elements with [1]).

Tables (cohort-scoped) and how to read the key fields:
- Patient(subject_id [= MIMIC subject_id, VARCHAR], patient_ref [='Patient/<uuid>'], gender,
          deceasedDateTime, identifier[].value)
- Condition(subject_ref [-> Patient.patient_ref], code)         -- diagnosis ICD code = code.coding[1].code
- Procedure(subject_ref, code)                                  -- procedure ICD code = code.coding[1].code
- Observation(subject_ref, code, valueQuantity, effectiveDateTime, encounter)
                                                                 -- lab itemid = code.coding[1].code
                                                                 -- numeric value = valueQuantity.value
- Encounter(subject_ref, identifier, "class", period)           -- hadm id is the identifier whose
                                                                    system contains 'encounter-hosp'

Join children to the patient on  child.subject_ref = Patient.patient_ref.
Examples:
  SELECT gender FROM Patient WHERE subject_id = '10000032';
  SELECT COUNT(DISTINCT c.code.coding[1].code) FROM Condition c JOIN Patient p ON c.subject_ref=p.patient_ref
    WHERE p.subject_id='10000032';
  SELECT o.valueQuantity.value FROM Observation o JOIN Patient p ON o.subject_ref=p.patient_ref
    WHERE p.subject_id='10000032' AND o.code.coding[1].code='50912'
    AND o.valueQuantity.value IS NOT NULL ORDER BY o.effectiveDateTime DESC LIMIT 1;"""


class SqlOnFhirAdapter(FormatAdapter):
    name = "fhir"   # same format label: this is an alternative FHIR backend, scored vs FHIR GT

    query_hint = ('For "query", provide a single read-only DuckDB SQL string over the FHIR tables, '
                  'e.g. "SELECT gender FROM Patient WHERE subject_id = \'10000032\'".')

    def __init__(self, duck_con):
        self.con = duck_con

    def schema_prompt(self) -> str:
        return SQLONFHIR_SCHEMA

    def execute(self, query) -> ExecResult:
        if not isinstance(query, str):
            return ExecResult(False, None, f"query must be a SQL string, got {type(query).__name__}")
        if not _READONLY.match(query):
            return ExecResult(False, None, "only read-only SELECT/WITH queries are allowed")
        try:
            cur = self.con.execute(query)
            cols = [d[0] for d in cur.description] if cur.description else []
            fetched = cur.fetchmany(MAX_RESULT_ROWS + 1)
            truncated = len(fetched) > MAX_RESULT_ROWS
            rows = [dict(zip(cols, r)) for r in fetched[:MAX_RESULT_ROWS]]
            return ExecResult(True, rows, None, n_rows=len(rows), truncated=truncated)
        except Exception as e:
            return ExecResult(False, None, f"{type(e).__name__}: {e}")

    def execute_full(self, query):
        """Uncapped execution for a committed workflow `final_query`: ALL rows as ordered tuples."""
        if not isinstance(query, str):
            return ExecResult(False, None, f"query must be a SQL string, got {type(query).__name__}")
        if not _READONLY.match(query):
            return ExecResult(False, None, "only read-only SELECT/WITH queries are allowed")
        try:
            rows = [tuple(r) for r in self.con.execute(query).fetchall()]
            return ExecResult(True, rows, None, n_rows=len(rows))
        except Exception as e:
            return ExecResult(False, None, f"{type(e).__name__}: {e}")

    def close(self):
        try:
            self.con.close()
        except Exception:
            pass
