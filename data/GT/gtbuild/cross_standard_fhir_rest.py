"""Compute the FHIR ground truth from a REAL HAPI FHIR R4 server via proper REST search.

The cross-standard GT (`cross_standard_gt.py`) stores, per standard, the idiomatic retrieval command + the data
it returns. For FHIR the *idiomatic* interface is REST search against a FHIR server — not SQL. This
module issues those real REST queries against a live HAPI server (brought up by `services.py`, loaded
with the cohort by `loaders.load_fhir_to_hapi`) and returns, per template instance:
  - `rest`: the exact REST search string(s) executed (the documented, reproducible command), and
  - `data`: the set the server actually returned (subject_ids for cohort tasks, codes/itemids for
            patient tasks, gender scalar for demographics) — the FHIR ground truth.

Why this is the "proper" FHIR setup (vs the SQL-on-FHIR file query used as a cross-check):
  - a genuine FHIR server with standard search params (token search on `code`, reference search on
    `subject`, `_count`/`_elements`, bundle paging) — exactly what a real FHIR client would do;
  - subject<->Patient/UUID resolution is done the FHIR way (Patient.identifier), as a client must.

`code` token search: MIMIC-IV-on-FHIR stores ICD/itemid codes WITHOUT dots in `*.code.coding.code`;
FHIR token search `?code=53081` matches the code part across systems, so bare codes match (validated
by `scripts/fhir_snapshot_probe.py` against the SQL-on-FHIR GT). Codes are sent dot-stripped to match.
"""
from __future__ import annotations

from urllib.parse import urlencode

import requests

_HDR = {"Accept": "application/fhir+json"}


def _strip(code: str) -> str:
    return str(code).replace(".", "").upper()


class FhirRest:
    """Thin REST client over a live HAPI base url, with cohort Patient identifier<->UUID maps."""

    def __init__(self, base_url: str, timeout: int = 120, page: int = 500):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.page = page
        self.id2sid: dict[str, str] = {}   # Patient UUID -> subject_id
        self.sid2id: dict[str, str] = {}   # subject_id   -> Patient UUID
        self._load_patient_map()

    # -- low level: run a search, follow Bundle.link[next], return all resources -------------------
    def _search(self, rtype: str, params: dict) -> list[dict]:
        out: list[dict] = []
        url = f"{self.base}/{rtype}?{urlencode(params)}"
        while url:
            b = requests.get(url, headers=_HDR, timeout=self.timeout).json()
            if b.get("resourceType") == "OperationOutcome":
                diag = "; ".join(i.get("diagnostics", "") for i in b.get("issue", []))
                raise RuntimeError(f"FHIR error on {rtype}?{urlencode(params)}: {diag}")
            out += [e["resource"] for e in (b.get("entry") or []) if "resource" in e]
            url = next((l["url"] for l in b.get("link", []) if l.get("relation") == "next"), None)
        return out

    def _load_patient_map(self):
        for p in self._search("Patient", {"_count": str(self.page)}):
            sid = next((i.get("value") for i in p.get("identifier", []) if i.get("value")), None)
            if sid:
                self.id2sid[p["id"]] = str(sid)
                self.sid2id[str(sid)] = p["id"]

    def _subjects_of(self, resources: list[dict]) -> set[str]:
        out = set()
        for r in resources:
            uuid = (r.get("subject") or {}).get("reference", "").split("/")[-1]
            if uuid in self.id2sid:
                out.add(self.id2sid[uuid])
        return out

    @staticmethod
    def _codes_of(resources: list[dict]) -> set[str]:
        out = set()
        for r in resources:
            for c in (r.get("code") or {}).get("coding", []) or []:
                if c.get("code"):
                    out.add(_strip(c["code"]))
        return out

    # -- per-template GT: returns (rest_query_string, data_set) ------------------------------------
    def gender(self, sub) -> tuple[str, list[str]]:
        q = f"Patient?identifier={sub}"
        rs = self._search("Patient", {"identifier": str(sub)})
        g = {str(r.get("gender", "")).upper()[:1] for r in rs if r.get("gender")}
        return q, sorted(g)

    def patient_conditions(self, sub) -> tuple[str, list[str]]:
        uuid = self.sid2id.get(str(sub))
        if not uuid:
            return f"Patient?identifier={sub} (not found)", []
        q = f"Patient?identifier={sub} -> Condition?subject=Patient/{uuid}&_elements=code"
        rs = self._search("Condition", {"subject": f"Patient/{uuid}", "_count": str(self.page),
                                        "_elements": "code,subject"})
        return q, sorted(self._codes_of(rs))

    def patient_lab_itemids(self, sub) -> tuple[str, list[str]]:
        uuid = self.sid2id.get(str(sub))
        if not uuid:
            return f"Patient?identifier={sub} (not found)", []
        q = (f"Patient?identifier={sub} -> "
             f"Observation?subject=Patient/{uuid}&category=laboratory&_elements=code,value")
        rs = self._search("Observation", {"subject": f"Patient/{uuid}", "_count": str(self.page),
                                          "_elements": "code,valueQuantity,subject"})
        ids = set()
        for r in rs:
            if (r.get("valueQuantity") or {}).get("value") is not None:
                ids |= self._codes_of([r])
        return q, sorted(ids)

    def cohort_dx(self, codes) -> tuple[str, list[str]]:
        return self._cohort_by_code("Condition", codes)

    def cohort_proc(self, codes) -> tuple[str, list[str]]:
        return self._cohort_by_code("Procedure", codes)

    def _cohort_by_code(self, rtype, codes) -> tuple[str, list[str]]:
        cs = ",".join(_strip(c) for c in codes)            # FHIR token OR-list
        q = f"{rtype}?code={cs}&_elements=subject"
        rs = self._search(rtype, {"code": cs, "_count": str(self.page), "_elements": "subject,code"})
        return q, sorted(self._subjects_of(rs))

    def cohort_lab(self, itemids) -> tuple[str, list[str]]:
        cs = ",".join(str(int(i)) for i in itemids)
        q = f"Observation?code={cs}&_elements=subject,value (numeric only)"
        rs = self._search("Observation", {"code": cs, "_count": str(self.page),
                                          "_elements": "subject,valueQuantity,code"})
        subs = self._subjects_of([r for r in rs if (r.get("valueQuantity") or {}).get("value") is not None])
        return q, sorted(subs)


# ---------------------------------------------------------------------------------------------------
# Bulk export: read the cohort's FHIR resources from the LIVE server via REST paging, into a DuckDB
# connection whose schema matches db.fhir_conn — so the existing SQL-on-FHIR references run unchanged
# over data that genuinely came through the server (the "FHIR Bulk-export -> relational" access pattern,
# the only way REST can serve JOIN/aggregate/temporal queries). Used to finalize the C/D/E FHIR GT.
# ---------------------------------------------------------------------------------------------------
_EXPORT_ELEMENTS = {
    "Patient": "identifier,gender,deceasedDateTime",
    "Encounter": "subject,period,class",
    "Condition": "subject,code,encounter",
    "Observation": "subject,code,valueQuantity,effectiveDateTime,encounter",
    "Procedure": "subject,code,encounter",
}


def _page_to_ndjson(base, rtype, params, fh):
    """Stream a paged FHIR search to an ndjson file (one resource/line); bounded memory. Returns count."""
    url = f"{base.rstrip('/')}/{rtype}?{urlencode(params)}"
    import json as _json
    n = 0
    while url:
        b = requests.get(url, headers=_HDR, timeout=600).json()
        if b.get("resourceType") == "OperationOutcome":
            raise RuntimeError(f"export {rtype}: {b}")
        for e in (b.get("entry") or []):
            if "resource" in e:
                fh.write(_json.dumps(e["resource"])); fh.write("\n"); n += 1
        url = next((l["url"] for l in b.get("link", []) if l.get("relation") == "next"), None)
    return n


def bulk_export_conn(base_url, tmpdir, page=1000, log=print):
    """REST bulk-export each resource type -> ndjson -> a DuckDB conn matching db.fhir_conn's schema."""
    import core.db as db
    from pathlib import Path
    tmp = Path(tmpdir); tmp.mkdir(parents=True, exist_ok=True)
    counts = {}
    for rtype in ("Patient", "Encounter", "Condition", "Observation", "Procedure"):
        params = {"_count": str(page), "_elements": _EXPORT_ELEMENTS[rtype]}
        with open(tmp / f"{rtype}.ndjson", "w") as fh:
            counts[rtype] = _page_to_ndjson(base_url, rtype, params, fh)
        log(f"  exported {rtype}: {counts[rtype]} resources")
    con = db._new_con()
    j = lambda t: f"read_json_auto('{tmp / (t + '.ndjson')}', maximum_object_size=33554432)"
    con.execute(f"CREATE TABLE Patient AS SELECT *, identifier[1].value AS subject_id, "
                f"'Patient/' || CAST(id AS VARCHAR) AS patient_ref FROM {j('Patient')}")
    for rtype in ("Encounter", "Condition", "Observation", "Procedure"):
        con.execute(f"CREATE TABLE {rtype} AS SELECT *, subject.reference AS subject_ref FROM {j(rtype)}")
    return con, counts


# template id -> (FhirRest method name, slot-key feeding it)
REST_PLAN = {
    "pt_gender":      ("gender", "subject_id"),
    "pt_conditions":  ("patient_conditions", "subject_id"),
    "pt_lab_itemids": ("patient_lab_itemids", "subject_id"),
    "cohort_dx":      ("cohort_dx", "codes"),
    "cohort_proc":    ("cohort_proc", "codes"),
    "cohort_lab":     ("cohort_lab", "itemids"),
    # unanswerable_promis: no resource type -> abstain, handled by the builder (empty)
}
