"""Prefix -> exact ICD-code expansion for FHIR (token search is EXACT, no prefix match).

Clinical phenotypes are defined by ICD PREFIXES (e.g. sepsis = 'A41' = sepsis-due-to-anything). FHIR token
search matches the full code only, so a prefix like 'A41' returns 0 and the agent must enumerate every exact
code present (A4101, A4102, A411, A4159, A419, ...). This is the FHIR analog of OMOP's concept_ancestor
descendant expansion. Codes are the dot-stripped distinct diagnoses actually present in the 1000-patient
cohort (data/GT/cross_standard/cohort_icd_codes.json), so searching them returns real patients; codes absent
from the data simply return 0 (harmless).
"""
import functools
import json

from configs.paths import CROSS_STANDARD_GT_JSONL

_CODES_PATH = CROSS_STANDARD_GT_JSONL.parent / "cohort_icd_codes.json"


@functools.lru_cache(maxsize=1)
def _cohort_codes():
    return tuple(json.loads(_CODES_PATH.read_text()))


def expand_prefixes(prefixes):
    """Return the exact cohort ICD codes that start with any of the given (dot-stripped) prefixes."""
    if isinstance(prefixes, str):
        prefixes = [prefixes]
    pref = tuple(str(p).replace(".", "").strip().upper() for p in prefixes if p)
    if not pref:
        return []
    return [c for c in _cohort_codes() if c.upper().startswith(pref)]
