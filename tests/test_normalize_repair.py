"""A copied decision version is the only argument the policy may remove."""

import json
from pathlib import Path
from runpy import run_path

import pytest

normalize = run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/repair/normalize_repair.py")
)["normalize_arguments"]

SCHEMA = {
    "type": "object",
    "properties": {"item": {"type": "string"}},
    "required": ["item"],
    "additionalProperties": False,
}
PROPOSAL = {
    "schema_version": "1.0.0",
    "verdict": "FAILURE_SUSPECTED",
    "failure_family": None,
    "confidence": 0.75,
    "evidence": ["Rejected request"],
    "action": "REPAIR_ARGUMENTS",
    "tool": "inventory.check",
    "arguments": {"item": "book", "schema_version": "1.0.0"},
    "expected_postcondition": None,
    "requires_confirmation": False,
}


def test_only_strip_matching_duplicate():
    result = normalize(json.dumps(PROPOSAL), "inventory.check", SCHEMA)
    assert json.loads(result) == PROPOSAL | {"arguments": {"item": "book"}}
    assert normalize(result, "inventory.check", SCHEMA) == result


@pytest.mark.parametrize(
    "change",
    [
        {"arguments": {"item": "book", "schema_version": "2.0.0"}},
        {"arguments": {"item": "book", "schema_version": "1.0.0", "other": True}},
        {"arguments": {"schema_version": "1.0.0"}},
        {"arguments": {"item": 123, "schema_version": "1.0.0"}},
        {"action": "RETRY"},
        {"tool": "inventory.write"},
        {"schema_version": "2.0.0"},
    ],
)
def test_other_errors_are_unchanged(change):
    raw = json.dumps(PROPOSAL | change)
    assert normalize(raw, "inventory.check", SCHEMA) == raw


@pytest.mark.parametrize(
    "extra",
    [
        {"properties": SCHEMA["properties"] | {"schema_version": {}}},
        {"patternProperties": {"^schema_": {}}},
        {"additionalProperties": True},
    ],
)
def test_tools_may_want_a_version(extra):
    raw = json.dumps(PROPOSAL)
    assert normalize(raw, "inventory.check", SCHEMA | extra) == raw


def test_duplicate_json_keys_remain_rejected():
    raw = '{"action":"ACCEPT",' + json.dumps(PROPOSAL)[1:]
    assert normalize(raw, "inventory.check", SCHEMA) == raw
