"""Format adapters: one agent-facing contract, several idiomatic backends.

The cross-standard benchmark scores four standard arms plus one interface control:
  raw          - native MIMIC tables (SQL)
  omop_cdm     - OMOP queried by STANDARD concept_id (the OMOP standard; OmopCdmAdapter)
  omop_source  - OMOP queried by *_source_value string (attribution ablation; OmopSourceAdapter)
  fhir         - live HAPI FHIR R4 REST search (FhirAdapter)
  fhir_sql     - SQL-on-FHIR over the native nested resources (interface control; SqlOnFhirAdapter)
`omop` is kept as a back-compat alias of the legacy combined adapter for the older runners.
"""
from sources.adapters.base import FormatAdapter, ExecResult
from sources.adapters.raw_adapter import RawAdapter
from sources.adapters.omop_adapter import OmopAdapter
from sources.adapters.omop_cdm_adapter import OmopCdmAdapter
from sources.adapters.omop_source_adapter import OmopSourceAdapter
from sources.adapters.fhir_adapter import FhirAdapter
from sources.adapters.sqlonfhir_adapter import SqlOnFhirAdapter

FORMAT_ADAPTERS = {
    "raw": RawAdapter,
    "omop_cdm": OmopCdmAdapter,
    "omop_source": OmopSourceAdapter,
    "fhir": FhirAdapter,
    "fhir_sql": SqlOnFhirAdapter,
    "omop": OmopAdapter,            # legacy alias (old pilot/retrieval/workflow runners)
}

__all__ = ["FormatAdapter", "ExecResult", "FORMAT_ADAPTERS",
           "RawAdapter", "OmopAdapter", "OmopCdmAdapter", "OmopSourceAdapter",
           "FhirAdapter", "SqlOnFhirAdapter"]
