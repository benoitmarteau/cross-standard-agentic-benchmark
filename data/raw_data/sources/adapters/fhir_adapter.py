"""FHIR adapter: the agent searches a real HAPI FHIR R4 server over REST.

Query action (one of):
  {"resource_type": "Condition", "params": {"subject": "Patient/<uuid>", "_summary": "count"}}
  "Condition?subject=Patient/<uuid>&_count=100"        (raw FHIR search string)
Returns the FHIR resources from the response Bundle (or its total for _summary=count), or the
server's OperationOutcome error text. This is a genuine FHIR server: standard search params,
chained params, _sort/_count/_offset/_summary, and real bundle semantics all work.
"""
from __future__ import annotations

import json
from urllib.parse import urlparse, parse_qs

import requests

from configs.experiment import MAX_RESULT_ROWS
from sources.adapters.base import FormatAdapter, ExecResult

FHIR_SCHEMA = """\
You are querying a live HAPI FHIR (R4) server via REST search. Provide each "query" as a FHIR
search STRING of the form  ResourceType?param=value&param=value  (exactly what follows the base URL).

Resource types loaded: Patient, Encounter, Condition, Observation (laboratory), Procedure.
Key fields (nested in the returned resources): Patient.id (UUID), Patient.identifier[].value
(= subject_id), Patient.gender, Patient.deceasedDateTime; Condition.code.coding[].code (diagnosis ICD code),
Condition.subject.reference; Procedure.code.coding[].code (procedure ICD code), Procedure.subject.reference;
Observation.code.coding[].code (lab itemid), Observation.valueQuantity.value,
Observation.effectiveDateTime; Encounter.identifier[].value (hospital admission id; system contains
'encounter-hosp'), Encounter.class.

Standard FHIR search works:
1. Find the patient by identifier:   Patient?identifier=10000032        -> read Patient.id (UUID).
2. Find their records by subject:     Condition?subject=Patient/<uuid>
   Observation?subject=Patient/<uuid>&code=50912&_sort=-date&_count=1
Use &_summary=count to get only the number of matching resources; &_count / &_offset to page;
&_sort=-date for most-recent first. Results come back as a FHIR Bundle of resources."""


class FhirAdapter(FormatAdapter):
    name = "fhir"

    query_hint = ('For "query", provide a FHIR search string (a single string), e.g. '
                  '"Condition?subject=Patient/<uuid>&_count=100" or "Patient?identifier=10000032".')

    def __init__(self, base_url, timeout=30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._uuid2sid_cache = None

    def schema_prompt(self) -> str:
        return FHIR_SCHEMA

    def _uuid2sid(self):
        """Map 'Patient/<fhir_uuid>' -> original MIMIC subject_id (the cross-standard answer key), so the
        REST agent's pulled resources reduce to the SAME id space as raw/OMOP/fhir_sql (which resolves it via
        a Patient join). Without this the committed FHIR answer cannot be compared to the subject_id gold."""
        if self._uuid2sid_cache is None:
            from core.cohort import load_cohort
            df = load_cohort()
            self._uuid2sid_cache = {f"Patient/{u}": str(s)
                                    for s, u in zip(df["subject_id"], df["fhir_uuid"])}
        return self._uuid2sid_cache

    @staticmethod
    def _resource_code(r):
        coding = (r.get("code") or {}).get("coding") or []
        return coding[0].get("code") if coding else None

    def _flatten(self, resources, answer_type):
        """Reduce pulled FHIR resources to flat rows in the canonical answer shape (resolving subjects to
        subject_id), so the standard scorer reads them exactly like a SQL result."""
        u2s = self._uuid2sid()
        out = []
        for r in resources:
            if not isinstance(r, dict):
                continue
            rt = r.get("resourceType")
            if rt == "Patient":
                subj = u2s.get(f"Patient/{r.get('id')}")
                code = r.get("gender")
            else:
                subj = u2s.get((r.get("subject") or {}).get("reference", ""))
                code = self._resource_code(r)
            if answer_type == "set_subjects":
                out.append([subj])
            elif answer_type in ("set_pairs", "set"):
                out.append([subj, code])
            elif answer_type in ("set_codes", "ranked_set"):
                out.append([code])
            else:
                out.append([subj, code])
        return out

    def execute_full(self, query, answer_type=None):
        """Committed-query execution: PAGINATE every page (follow Bundle 'next' links), then flatten the
        resources to the canonical answer shape. Fixes the bug where the REST answer was raw resources (whose
        first field is resourceType, not subject_id) and was truncated to one un-paginated page."""
        rtype, params, err = self._parse_query(query)
        if err:
            return ExecResult(False, None, err)
        if str(params.get("_summary", "")).lower() == "count":
            r = self.execute(query)                          # scalar count: extract the integer total
            if not r.ok:
                return r
            total = (r.rows[0] or {}).get("total") if r.rows else None
            return ExecResult(True, [[total]], None, n_rows=1)
        resources, url, first, HARD = [], f"{self.base_url}/{rtype}", True, 100000
        try:
            while url and len(resources) < HARD:
                resp = requests.get(url, params=(params if first else None),
                                    headers={"Accept": "application/fhir+json"}, timeout=self.timeout)
                first = False
                body = resp.json()
                if resp.status_code >= 400 or body.get("resourceType") == "OperationOutcome":
                    issues = "; ".join(i.get("diagnostics", i.get("code", "")) for i in body.get("issue", []))
                    return ExecResult(False, None, f"HTTP {resp.status_code}: {issues or resp.text[:300]}")
                if body.get("resourceType") != "Bundle":
                    resources.append(body)
                    break
                resources += [e["resource"] for e in (body.get("entry") or []) if "resource" in e]
                url = next((l.get("url") for l in (body.get("link") or []) if l.get("relation") == "next"), None)
        except Exception as e:
            return ExecResult(False, None, f"request failed: {e}")
        rows = self._flatten(resources, answer_type)
        return ExecResult(True, rows, None, n_rows=len(rows))

    def _parse_query(self, query):
        if isinstance(query, str):
            # "ResourceType?a=b&c=d"
            if "{" in query:
                try:
                    query = json.loads(query)
                except Exception:
                    return None, None, "query string is neither valid JSON nor a FHIR search path"
            else:
                u = urlparse(query)
                rtype = u.path.strip("/").split("/")[-1] or u.path.strip("/")
                params = {k: v[0] for k, v in parse_qs(u.query).items()}
                return rtype, params, None
        if isinstance(query, dict) and "resource_type" in query:
            return query["resource_type"], (query.get("params") or {}), None
        return None, None, 'query must be {"resource_type":...,"params":{...}} or a search string'

    def execute(self, query) -> ExecResult:
        rtype, params, err = self._parse_query(query)
        if err:
            return ExecResult(False, None, err)
        try:
            resp = requests.get(f"{self.base_url}/{rtype}", params=params,
                                headers={"Accept": "application/fhir+json"}, timeout=self.timeout)
        except Exception as e:
            return ExecResult(False, None, f"request failed: {e}")
        try:
            body = resp.json()
        except Exception:
            return ExecResult(False, None, f"HTTP {resp.status_code}: {resp.text[:300]}")
        if resp.status_code >= 400 or body.get("resourceType") == "OperationOutcome":
            issues = "; ".join(i.get("diagnostics", i.get("code", "")) for i in body.get("issue", []))
            return ExecResult(False, None, f"HTTP {resp.status_code}: {issues or resp.text[:300]}")
        if body.get("resourceType") != "Bundle":
            # a direct resource read (e.g. GET Patient/<id>)
            return ExecResult(True, [body], None, n_rows=1)
        total = body.get("total")
        if str(params.get("_summary", "")).lower() == "count":
            return ExecResult(True, [{"resourceType": "Bundle", "total": total}], None, n_rows=1)
        entries = body.get("entry", []) or []
        rows = [e["resource"] for e in entries[:MAX_RESULT_ROWS] if "resource" in e]
        return ExecResult(True, rows, None, n_rows=len(rows),
                          truncated=len(entries) > MAX_RESULT_ROWS)

    def close(self):
        pass
