"""Adapter contract: one agent-facing interface, three idiomatic backends."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ExecResult:
    ok: bool
    rows: list[dict] | None    # query result rows (each a dict), truncated to MAX_RESULT_ROWS
    error: str | None          # backend error message, surfaced verbatim to the agent
    n_rows: int = 0
    truncated: bool = False

    def observation_text(self, max_chars: int = 4000, compact: bool = False) -> str:
        """Render the result as the observation string fed back to the agent.

        compact=True projects verbose nested FHIR resources down to clinically-relevant fields
        (id/code/value/time/refs) so a returned Bundle costs comparable tokens to flat SQL rows —
        the observation-verbosity control. No effect on already-flat SQL rows."""
        import json
        if not self.ok:
            return f"ERROR: {self.error}"
        if not self.rows:
            return "OK: 0 rows returned."
        rows = [_compact_fhir(r) for r in self.rows] if compact else self.rows
        body = json.dumps(rows, default=str)
        if len(body) > max_chars:
            body = body[:max_chars] + " …[truncated]"
        note = f" (showing {self.n_rows} rows{'; truncated' if self.truncated else ''})"
        return f"OK{note}:\n{body}"


def _compact_fhir(row):
    """Trim a FHIR resource dict to the fields the schema points the agent at. Pass-through if the
    row is not a FHIR resource (e.g. an SQL row, or a {'total': N} count bundle)."""
    if not isinstance(row, dict) or "resourceType" not in row:
        return row
    rt = row.get("resourceType")
    keep = {"resourceType": rt, "id": row.get("id")}

    def codes(obj):
        try:
            return [c.get("code") for c in obj["code"]["coding"]]
        except (KeyError, TypeError):
            return None
    if rt == "Patient":
        keep.update(gender=row.get("gender"), deceasedDateTime=row.get("deceasedDateTime"),
                    identifier=[i.get("value") for i in row.get("identifier", []) if isinstance(i, dict)])
    elif rt == "Condition":
        keep.update(code=codes(row), subject=(row.get("subject") or {}).get("reference"))
    elif rt == "Observation":
        vq = row.get("valueQuantity") or {}
        keep.update(code=codes(row), value=vq.get("value"), unit=vq.get("unit"),
                    effectiveDateTime=row.get("effectiveDateTime"),
                    encounter=(row.get("encounter") or {}).get("reference"))
    elif rt == "Encounter":
        keep.update(class_=(row.get("class") or {}).get("code"),
                    identifier=[i.get("value") for i in row.get("identifier", []) if isinstance(i, dict)],
                    period=row.get("period"))
    else:
        return row
    return {k: v for k, v in keep.items() if v is not None}


class FormatAdapter(ABC):
    """A queryable, cohort-scoped backend for one data standard."""
    name: str

    @abstractmethod
    def schema_prompt(self) -> str:
        """Schema + tool-usage description injected into the agent's system prompt."""

    @abstractmethod
    def execute(self, query: Any) -> ExecResult:
        """Run an agent-issued query; return rows or an error string."""

    def close(self) -> None:
        con = getattr(self, "con", None)
        if con is not None:
            con.close()
