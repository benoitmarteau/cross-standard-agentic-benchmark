"""Action parsing and answer normalization (pure, fast)."""
from core.parsing import parse_action, normalize_answer, is_abstention


def test_parse_query_sql():
    a = parse_action('{"thought":"look","tool":"query","query":"SELECT 1"}')
    assert a["kind"] == "query" and a["query"] == "SELECT 1"


def test_parse_query_fhir_object():
    a = parse_action('{"tool":"query","query":{"resource_type":"Patient","params":{"identifier":"1"}}}')
    assert a["kind"] == "query" and a["query"]["resource_type"] == "Patient"


def test_parse_final():
    a = parse_action('{"thought":"done","final_answer":21}')
    assert a["kind"] == "final" and a["answer"] == 21


def test_parse_fenced_json():
    a = parse_action('here you go:\n```json\n{"final_answer":"F"}\n```\nthanks')
    assert a["kind"] == "final" and a["answer"] == "F"


def test_parse_repairs_missing_trailing_brace():
    # small models commonly drop the final } on nested objects
    a = parse_action('{"tool":"query","query":{"resource_type":"Patient","params":{"identifier":"1"}}')
    assert a["kind"] == "query" and a["query"]["resource_type"] == "Patient"


def test_parse_fhir_search_string():
    a = parse_action('{"tool":"query","query":"Condition?subject=Patient/abc&_count=100"}')
    assert a["kind"] == "query" and a["query"].startswith("Condition?")


def test_parse_malformed():
    assert parse_action("I think the answer is 21.")["kind"] == "error"
    assert parse_action("")["kind"] == "error"


def test_normalize_numeric():
    assert normalize_answer("the value is 0.80 mg/dL", "numeric") == 0.8
    assert normalize_answer(4, "numeric") == 4.0
    assert normalize_answer("none here", "numeric") is None


def test_normalize_boolean():
    assert normalize_answer("true", "boolean") is True
    assert normalize_answer("No", "boolean") is False


def test_normalize_categorical_gender():
    assert normalize_answer("Female", "categorical") == "F"
    assert normalize_answer("m", "categorical") == "M"


def test_is_abstention():
    assert is_abstention("unknown")
    assert is_abstention("I cannot determine this")
    assert is_abstention(None)
    assert not is_abstention("F")
    assert not is_abstention(21)
