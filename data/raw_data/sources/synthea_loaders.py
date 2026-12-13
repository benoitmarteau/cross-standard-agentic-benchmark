"""Load the Synthea cohort into the live servers, mirroring the MIMIC loaders so the Synthea agent
arm runs on the SAME realistic stack (Postgres for raw+omop, HAPI for FHIR):
  raw  -> Postgres `synthea_raw`   (native CSV tables, columns lowercased for clean SQL)
  omop -> Postgres `synthea_omop`  (OMOP CDM from scripts/synthea_to_omop.py)
  fhir -> HAPI, by POSTing each patient's ORIGINAL Synthea transaction bundle as-is (lossless).
Cross-format key = patient UUID.
"""
from __future__ import annotations

import glob
import json
import os

import requests
import sqlalchemy

from configs.paths import SYNTHEA_FHIR
from sources import synthea
from core.loaders import _engine, db_user  # reuse the MIMIC engine/user helpers

SYN_RAW_DB = "synthea_raw"
SYN_OMOP_DB = "synthea_omop"
RAW_TABLES = ["patients", "conditions", "observations", "encounters"]
OMOP_TABLES = ["person", "visit_occurrence", "condition_occurrence", "measurement", "death", "concept"]


def load_raw_to_postgres(pg, uuids):
    pg.createdb(SYN_RAW_DB)
    con = synthea.raw_conn(uuids)
    eng = _engine(pg, SYN_RAW_DB)
    counts = {}
    for tbl in RAW_TABLES:
        df = con.execute(f"SELECT * FROM {tbl}").df()
        df.columns = [c.lower() for c in df.columns]   # clean unquoted SQL
        df.to_sql(tbl, eng, if_exists="replace", index=False)
        counts[tbl] = len(df)
    con.close(); eng.dispose()
    return counts


_OMOP_CONCEPT_COLS = {"person": ["gender_concept_id"], "visit_occurrence": ["visit_concept_id"],
                      "condition_occurrence": ["condition_concept_id"],
                      "measurement": ["measurement_concept_id"]}


def load_omop_to_postgres(pg, uuids):
    pg.createdb(SYN_OMOP_DB)
    con = synthea.omop_conn(uuids)
    eng = _engine(pg, SYN_OMOP_DB)
    counts, referenced = {}, set()
    for tbl in [t for t in OMOP_TABLES if t != "concept"]:
        df = con.execute(f"SELECT * FROM {tbl}").df()
        df.to_sql(tbl, eng, if_exists="replace", index=False)
        counts[tbl] = len(df)
        for col in _OMOP_CONCEPT_COLS.get(tbl, []):
            if col in df.columns:
                referenced.update(int(x) for x in df[col].dropna().unique())
    referenced.update([8507, 8532])
    referenced.discard(0)
    ids = ",".join(str(i) for i in referenced) or "0"
    cdf = con.execute(f"SELECT * FROM concept WHERE concept_id IN ({ids})").df()
    cdf.to_sql("concept", eng, if_exists="replace", index=False)
    counts["concept"] = len(cdf)
    con.close(); eng.dispose()
    return counts


def _bundle_index():
    """uuid -> bundle file path (patient bundles only; filename ends with _<uuid>.json)."""
    idx = {}
    for f in glob.glob(str(SYNTHEA_FHIR / "*.json")):
        b = os.path.basename(f)
        if b.startswith(("hospitalInformation", "practitionerInformation")):
            continue
        uid = b[:-5].rsplit("_", 1)[-1]   # strip .json, take trailing uuid
        idx[uid] = f
    return idx


_KEEP_TYPES = {"Patient", "Encounter", "Condition", "Observation"}
_KEEP_PREFIXES = tuple(f"{t}/" for t in _KEEP_TYPES)
_DROP = object()   # sentinel: an element to remove (it carries a dangling/conditional reference)


def _clean_refs(obj, refmap):
    """Rewrite urn:uuid references to relative Type/id, and PRUNE any object whose reference points
    outside the loaded resource types (Practitioner/Organization/Location/...) or is a conditional
    match URL ('Type?param=...'). HAPI tries to resolve such references at write time and fails the
    whole bundle, so we strip them — they are irrelevant to the queried facts."""
    if isinstance(obj, dict):
        if isinstance(obj.get("reference"), str):
            ref = refmap.get(obj["reference"], obj["reference"])
            if not ref.startswith(_KEEP_PREFIXES):
                return _DROP
            obj = {**obj, "reference": ref}
        out = {}
        for k, v in obj.items():
            cv = _clean_refs(v, refmap)
            if cv is _DROP:
                continue   # drop the field carrying the dangling reference
            out[k] = cv
        return out
    if isinstance(obj, list):
        return [c for c in (_clean_refs(v, refmap) for v in obj) if c is not _DROP]
    return obj


def load_fhir_to_hapi(base_url, uuids, bundle_size=100, timeout=300):
    """Load each cohort patient's Synthea resources into HAPI via the proven chunked-PUT path.
    Synthea bundles use urn:uuid: references (only valid inside a transaction); we rewrite them to
    relative Type/id references so HAPI searches (subject=Patient/<id>) resolve, keep only the 4
    queried resource types, and PUT (preserving ids: Patient.id = the Synthea UUID)."""
    from core.loaders import _put_bundles
    idx = _bundle_index()
    resources, ok_pat, miss = [], 0, 0
    for uid in uuids:
        fp = idx.get(uid)
        if not fp:
            miss += 1
            continue
        bundle = json.load(open(fp))
        entries = bundle.get("entry", [])
        # map urn:uuid:X (fullUrl) -> Type/id for every entry, so references can be rewritten
        refmap = {}
        for e in entries:
            r = e.get("resource", {})
            rid = r.get("id")
            full = e.get("fullUrl", "")
            if rid and r.get("resourceType"):
                tgt = f"{r['resourceType']}/{rid}"
                if full:
                    refmap[full] = tgt
                refmap[f"urn:uuid:{rid}"] = tgt
        for e in entries:
            r = e.get("resource", {})
            if r.get("resourceType") in _KEEP_TYPES and r.get("id"):
                resources.append(_clean_refs(r, refmap))
        ok_pat += 1
    # PUT Patients first so child references resolve under referential-integrity checks (off anyway)
    resources.sort(key=lambda r: r.get("resourceType") != "Patient")
    loaded = _put_bundles(base_url, resources, bundle_size, timeout)
    return {"patients": ok_pat, "missing_bundle": miss, "resources_put": loaded,
            "resources_total": len(resources)}


def bring_up(pg, hapi, uuids, need_fhir=True):
    out = {"raw": load_raw_to_postgres(pg, uuids), "omop": load_omop_to_postgres(pg, uuids)}
    if need_fhir:
        out["fhir"] = load_fhir_to_hapi(hapi.base_url, uuids)
    return out


def snapshot_path(uuids):
    import hashlib
    from configs.paths import SYNTHEA_RESULTS
    h = hashlib.md5(",".join(sorted(uuids)).encode()).hexdigest()[:12]
    return str(SYNTHEA_RESULTS / "server_snapshot" / f"synthea_{h}.tar.gz")


def bring_up_servers(uuids, snapshot_tar=None, need_fhir=True):
    """Start PG (synthea_raw/synthea_omop) + HAPI(fhir), loaded with the cohort. Restore the snapshot
    if present (~fast), else load fresh. Mirrors services.bring_up for the Synthea stack."""
    from core import services
    if snapshot_tar and os.path.exists(snapshot_tar):
        pg = services.PostgresService(restore_tar=snapshot_tar).start()
        hapi = services.HapiService(pg, init_db=False).start() if need_fhir else None
        return pg, hapi
    pg = services.PostgresService().start()
    load_raw_to_postgres(pg, uuids)
    load_omop_to_postgres(pg, uuids)
    hapi = None
    if need_fhir:
        hapi = services.HapiService(pg).start()
        load_fhir_to_hapi(hapi.base_url, uuids)
    return pg, hapi
