"""Realistic FHIR-via-REST sourcing for the cross-standard GT (replaces SQL-on-FHIR).

An agent queries a FHIR server through its REST API. This module reproduces that: it bulk-fetches the cohort's
resources via paged REST search (Patient/Condition/Procedure/Observation/Encounter), builds in-memory indexes,
and computes every GT family's answer with **plain client-side Python** — server-side where FHIR REST can
(code/value-quantity search), client-side where it cannot (joins, temporal sequencing, aggregation). NO
SQL-on-FHIR. Each family's stored reference becomes the realistic REST procedure; the data is what this module
computes from the live-server resources (cross-checked against the old SQL-on-FHIR data as a hidden audit).

Capabilities verified against our HAPI R4 server: multi-value `code`, `value-quantity` (lt/gt/ge/le),
`_has` reverse-chaining, `_sort=date`, `date` range, `_elements`, bundle paging.
"""
from __future__ import annotations

import re
from collections import defaultdict

import requests

_HDR = {"Accept": "application/fhir+json"}


def _strip(code):
    return re.sub(r"[.\s]", "", str(code)).upper()


class FhirSource:
    def __init__(self, base_url, timeout=300, page=1000):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.page = page
        self.id2sid = {}                 # Patient.id (uuid) -> subject_id (str)
        self.gender = {}                 # subject_id -> 'M'/'F'
        self.dx = defaultdict(set)       # subject_id -> {dx code}
        self.proc = defaultdict(set)     # subject_id -> {proc code}
        self.enc_dx = defaultdict(set)   # (subject_id, encounter_id) -> {dx code}
        self.enc_proc = defaultdict(set)
        self.obs = defaultdict(list)     # subject_id -> [(itemid, value|None, effectiveDateTime, enc_id)]
        self.abnormal = set()            # subject_id with >=1 lab whose value is outside its referenceRange
        self.enc = defaultdict(list)     # subject_id -> [(enc_id, start, end)]
        self.enc_start = {}              # (subject_id, enc_id) -> start ts

    # ---- low-level paged REST search ----
    def search(self, rtype, params):
        out, url = [], f"{self.base}/{rtype}"
        p = dict(params); p.setdefault("_count", str(self.page))
        while url:
            b = requests.get(url, params=p, headers=_HDR, timeout=self.timeout).json()
            p = None                                            # next-link already has the params
            if b.get("resourceType") == "OperationOutcome":
                raise RuntimeError("; ".join(i.get("diagnostics", "") for i in b.get("issue", [])))
            out += [e["resource"] for e in (b.get("entry") or []) if "resource" in e]
            url = next((l["url"] for l in b.get("link", []) if l.get("relation") == "next"), None)
        return out

    def count(self, rtype, params):
        p = dict(params); p["_summary"] = "count"
        return requests.get(f"{self.base}/{rtype}", params=p, headers=_HDR, timeout=self.timeout).json().get("total")

    @staticmethod
    def _sref(r):
        return (r.get("subject") or {}).get("reference", "").split("/")[-1]

    @staticmethod
    def _eref(r):
        return (r.get("encounter") or {}).get("reference", "").split("/")[-1]

    @staticmethod
    def _codes(r):
        return {_strip(c["code"]) for c in (r.get("code") or {}).get("coding", []) if c.get("code")}

    # ---- one-time bulk fetch (paged REST search) + index build ----
    def load(self):
        for p in self.search("Patient", {"_elements": "identifier,gender"}):
            sid = next((i.get("value") for i in p.get("identifier", []) if i.get("value")), None)
            if sid:
                self.id2sid[p["id"]] = str(sid)
                if p.get("gender"):
                    self.gender[str(sid)] = p["gender"].upper()[:1]
        for c in self.search("Condition", {"_elements": "subject,code,encounter"}):
            sid = self.id2sid.get(self._sref(c))
            if sid:
                cs = self._codes(c); self.dx[sid] |= cs
                e = self._eref(c)
                if e:
                    self.enc_dx[(sid, e)] |= cs
        for pr in self.search("Procedure", {"_elements": "subject,code,encounter"}):
            sid = self.id2sid.get(self._sref(pr))
            if sid:
                cs = self._codes(pr); self.proc[sid] |= cs
                e = self._eref(pr)
                if e:
                    self.enc_proc[(sid, e)] |= cs
        for o in self.search("Observation", {"category": "laboratory",
                                             "_elements": "subject,code,valueQuantity,referenceRange,effectiveDateTime,encounter"}):
            sid = self.id2sid.get(self._sref(o))
            if not sid:
                continue
            item = next((c["code"] for c in (o.get("code") or {}).get("coding", []) if c.get("code")), None)
            val = (o.get("valueQuantity") or {}).get("value")
            self.obs[sid].append((str(item), val, o.get("effectiveDateTime"), self._eref(o)))
            # abnormal: value outside its reference range (low NOT NULL; mirrors the GT predicate exactly)
            rr = (o.get("referenceRange") or [{}])[0]
            lo = (rr.get("low") or {}).get("value"); hi = (rr.get("high") or {}).get("value")
            if val is not None and lo is not None and (val < lo or (hi is not None and val > hi)):
                self.abnormal.add(sid)
        for e in self.search("Encounter", {"_elements": "subject,period"}):
            sid = self.id2sid.get(self._sref(e))
            if sid:
                per = e.get("period") or {}
                self.enc[sid].append((e["id"], per.get("start"), per.get("end")))
                self.enc_start[(sid, e["id"])] = per.get("start")
        return self

    # ---- per-patient + temporal helpers ----
    def _first_enc(self, sid, last=False):
        encs = [(s, eid) for eid, s, _ in self.enc.get(sid, []) if s]
        if not encs:
            return None
        return (max if last else min)(encs)[1]            # encounter id of earliest/latest admission

    def gender_of(self, sid):
        return self.gender.get(str(sid))

    def labs_of(self, sid):                                # distinct lab itemids with a numeric value
        return {it for it, v, _, _ in self.obs.get(str(sid), ()) if v is not None}

    def extract_demographics(self, subjects):
        return {f"{s}|{self.gender[s]}" for s in subjects if s in self.gender}

    def extract_labs(self, subjects):
        return {f"{s}|{it}" for s in subjects for it in self.labs_of(s)}

    def extract_temporal(self, subjects, domain, last=False):
        """dx/proc/labs linked to each patient's first (or last) admission encounter."""
        out = set()
        for s in subjects:
            eid = self._first_enc(s, last=last)
            if not eid:
                continue
            if domain == "conditions":
                out |= {f"{s}|{c}" for c in self.enc_dx.get((s, eid), ())}
            elif domain == "procedures":
                out |= {f"{s}|{c}" for c in self.enc_proc.get((s, eid), ())}
            elif domain == "labs":
                out |= {f"{s}|{it}" for it, v, _, e in self.obs.get(s, ()) if v is not None and e == eid}
        return out

    def extract_window(self, subjects, hours):
        """distinct labs whose effective time is within `hours` of each patient's first admission start."""
        out = set()
        for s in subjects:
            eid = self._first_enc(s)
            t0 = _ts(self.enc_start.get((s, eid))) if eid else None
            if not t0:
                continue
            for it, v, t, _ in self.obs.get(s, ()):
                tt = _ts(t)
                if v is not None and tt and t0 <= tt < t0 + _td(hours):
                    out.add(f"{s}|{it}")
        return out

    def sex_cohort(self, cohort, sex):
        return {s for s in cohort if self.gender.get(s) == sex}

    @staticmethod
    def topn(pairs, k=10):
        """top-k values by distinct-subject count (ties broken by value), from a set of 'sid|value' pairs."""
        from collections import Counter
        c = Counter(p.split("|", 1)[1] for p in pairs)
        return [v for v, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]

    @staticmethod
    def n_distinct(pairs):
        return len({p.split("|", 1)[1] for p in pairs})

    def dossier(self, pheno_pref, incl_pref, excl_pref, domains, temporal=False):
        """Compound dossier: cohort = (phenotype dx) ∩ (inclusion proc) − (exclusion proc); then a tagged
        multi-domain extract ('cond|sid|code', 'proc|sid|code', 'lab|sid|itemid', 'demo|sid|gender').
        Realistic FHIR REST: Condition?code, Procedure?code searches → client-side set algebra → per-patient
        domain fetches (restricted to the first Encounter when temporal)."""
        coh = self.cohort_dx(pheno_pref) & self.cohort_proc(incl_pref)
        if excl_pref:
            coh = coh - self.cohort_proc(excl_pref)
        out = set()
        tag = {"conditions": "cond", "procedures": "proc", "labs": "lab", "demographics": "demo"}
        for dom in domains:
            if dom == "demographics":
                out |= {f"demo|{p}" for p in self.extract_demographics(coh)}
            elif dom == "labs":
                pairs = self.extract_temporal(coh, "labs") if temporal else self.extract_labs(coh)
                out |= {f"lab|{p}" for p in pairs}
            else:
                pairs = self.extract_temporal(coh, dom) if temporal else self.extract(coh, dom)
                out |= {f"{tag[dom]}|{p}" for p in pairs}
        return out

    # ---- client-side computations (one per GT pattern) -> set of subject_id strings or (sid|value) pairs ----
    def cohort_dx(self, prefixes, exclude=()):
        # `exclude` = exact ICD-9-only contaminant codes that wrongly match an ICD-10 prefix (version
        # collision; see cross_standard_cohort_gt.pheno_exclude). A code counts only if it matches a
        # prefix and is not in the exclude set, mirroring the SQL references exactly.
        rx = re.compile("^(" + "|".join(prefixes) + ")")
        ex = set(exclude)
        return {s for s, cs in self.dx.items() if any(rx.match(c) and c not in ex for c in cs)}

    def cohort_proc(self, prefixes):
        rx = re.compile("^(" + "|".join(prefixes) + ")")
        return {s for s, cs in self.proc.items() if any(rx.match(c) for c in cs)}

    def threshold(self, itemid, op, thr):
        f = {">": lambda v: v > thr, ">=": lambda v: v >= thr, "<": lambda v: v < thr, "<=": lambda v: v <= thr}[op]
        return {s for s, rows in self.obs.items()
                if any(it == str(itemid) and v is not None and f(v) for it, v, _, _ in rows)}

    def kdigo_aki(self, itemid=50912, delta=0.3, hours=48):
        out = set()
        for s, rows in self.obs.items():
            pts = sorted((t, v) for it, v, t, _ in rows if it == str(itemid) and v is not None and t)
            for i in range(len(pts)):
                ti, vi = pts[i]
                for j in range(i + 1, len(pts)):
                    tj, vj = pts[j]
                    if (_ts(tj) - _ts(ti)).total_seconds() > hours * 3600:
                        break
                    if vj - vi >= delta:
                        out.add(s); break
                if s in out:
                    break
        return out

    def readmission(self, days=30):
        # mirror the raw/OMOP definition: this discharge < next admission start <= this discharge + `days`,
        # consecutive by start time (lead()). The strict lower bound excludes overlapping/transfer admissions.
        out = set()
        for s, encs in self.enc.items():
            spans = sorted((_ts(a), _ts(b)) for _, a, b in encs if a and b)
            for k in range(len(spans) - 1):
                gap = (spans[k + 1][0] - spans[k][1]).total_seconds()
                if 0 < gap <= days * 86400:
                    out.add(s); break
        return out

    def admissions_ge(self, n):
        return {s for s, encs in self.enc.items() if len(encs) >= n}

    def count_threshold_ge(self, itemid, op, thr, n):
        """patients with >= n lab results of `itemid` crossing the threshold (e.g. >=2 creatinines >1.5)."""
        f = {">": lambda v: v > thr, ">=": lambda v: v >= thr, "<": lambda v: v < thr, "<=": lambda v: v <= thr}[op]
        out = set()
        for s, rows in self.obs.items():
            if sum(1 for it, v, _, _ in rows if it == str(itemid) and v is not None and f(v)) >= n:
                out.add(s)
        return out

    def extract(self, subjects, domain, enc_filter=None):
        """(subject|code) pairs for a domain over `subjects`. enc_filter(sid)->set(enc_ids) restricts to those
        encounters (for temporal 'during admission X')."""
        src = {"conditions": self.dx, "procedures": self.proc}.get(domain)
        out = set()
        for s in subjects:
            if enc_filter is None:
                for c in src.get(s, ()):
                    out.add(f"{s}|{c}")
            else:
                em = {"conditions": self.enc_dx, "procedures": self.enc_proc}[domain]
                for e in enc_filter(s):
                    for c in em.get((s, e), ()):
                        out.add(f"{s}|{c}")
        return out


from datetime import datetime, timedelta


def _ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None) if s else None


def _td(hours):
    return timedelta(hours=hours)
