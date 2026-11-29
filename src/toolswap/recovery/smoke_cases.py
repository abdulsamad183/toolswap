"""Versioned smoke quotas and deterministic mock business fixtures."""

import json
from dataclasses import dataclass, replace
from operator import itemgetter
from pathlib import Path
from typing import Literal

from pydantic import JsonValue

from toolswap.config import InputError, parse_yaml_record
from toolswap.contracts import SCHEMA_VERSION, Action, Assertion, JsonObject, Reference, Scenario
from toolswap.determinism import canonical_json, content_hash, stable_id
from toolswap.recovery.benchmark import TEMPLATES
from toolswap.recovery.coverage import ACCEPT, Family, allow, dispatch
from toolswap.recovery.fault_cases import NEW_NOTE, OLD_NOTE, FaultCase, SnapshotSpec
from toolswap.recovery.labels import LABEL_CASES, LabelCase
from toolswap.recovery.records import Alternative, Probe, Step
from toolswap.recovery.scenarios import OPT_IN_CASES, BenchmarkVariant
from toolswap.state_snapshots import TABLE_KEYS, Snapshot

SMOKE_CATALOG = Reference(id="smoke_recovery", version=SCHEMA_VERSION)
type SmokeFamily = Family | Literal["hard_negative"]


@dataclass(frozen=True)
class SmokeGroup:
    case: LabelCase
    family: SmokeFamily
    pool_size: int
    quotas: tuple[int, ...]

    @property
    def actions(self) -> tuple[Action, ...]:
        coverage = self.case.coverage
        return tuple(spec[0] for spec in coverage.guards) if coverage else (Action.ACCEPT,)


_CASES = {case.id: case for case in LABEL_CASES if case.namespace == "train"}
_TIMEOUT = _CASES["train.read_timeout"].coverage
_CONFLICTING = _CASES["train.conflicting_read"].coverage
assert _TIMEOUT is not None and _CONFLICTING is not None
_RATE_LIMIT = TEMPLATES[Reference(id="train.read_rate_limit", version=SCHEMA_VERSION)]
_TRUNCATED = TEMPLATES[Reference(id="train.truncated_read", version=SCHEMA_VERSION)]
_CASES[_RATE_LIMIT.reference.id] = LabelCase(
    _RATE_LIMIT.manifest.scenario, "train", replace(_TIMEOUT, template=_RATE_LIMIT)
)
_CASES[_TRUNCATED.reference.id] = LabelCase(
    _TRUNCATED.manifest.scenario,
    "train",
    replace(
        _CONFLICTING,
        template=_TRUNCATED,
        guards=(allow(Action.VERIFY), ACCEPT),
        dispatches=(
            dispatch(0, "initial", "accounts.get", version="1.1.0"),
            dispatch(0, "verify", "accounts.verify"),
        ),
    ),
)

SMOKE_GROUPS = (
    SmokeGroup(_CASES["train.read_timeout"], "runtime", 24, (20, 20)),
    SmokeGroup(_CASES["train.read_rate_limit"], "runtime", 24, (20, 20)),
    SmokeGroup(_CASES["train.note_rename"], "contract", 18, (14, 14, 14)),
    SmokeGroup(_CASES["train.deprecated_lookup"], "contract", 18, (12, 12)),
    SmokeGroup(_CASES["train.unknown_required_field"], "contract", 18, (14,)),
    SmokeGroup(_CASES["train.conflicting_read"], "observation", 24, (20, 20)),
    SmokeGroup(_CASES["train.truncated_read"], "observation", 24, (20, 20)),
    SmokeGroup(_CASES["train.verified_replacement"], "write", 24, (20, 20)),
    SmokeGroup(_CASES["train.confirm_retry"], "write", 24, (20,)),
    SmokeGroup(_CASES["train.partial_reservation"], "write", 24, (20,)),
    *(
        SmokeGroup(_CASES[f"service_ops.benchmark_{name}"], "hard_negative", 14, (10,))
        for name in ("empty", "queued", "high_quantity", "unfamiliar_version")
    ),
)
SMOKE_RECORD_COUNT = 360
CORE_CATALOG = Reference(id="core_recovery", version=SCHEMA_VERSION)
CORE_ROOT_SEED = 1
CORE_SHARDS = 8


@dataclass(frozen=True)
class CoreGroup:
    smoke: SmokeGroup
    target: int

    @property
    def additions(self) -> int:
        return self.target - self.smoke.quotas[0]

    @property
    def pool_size(self) -> int:
        return (6 * self.additions + 4) // 5


_CORE_CONTRACT_TARGETS = {
    "train.note_rename": 88,
    "train.deprecated_lookup": 75,
    "train.unknown_required_field": 86,
}
CORE_GROUPS = tuple(
    CoreGroup(group, _CORE_CONTRACT_TARGETS.get(group.case.id, 125))
    for group in SMOKE_GROUPS
    if group.family != "hard_negative"
)

_LOCATIONS = ("north", "east", "central", "harbor")
_NOTE_TOPICS = (
    "mounting bracket",
    "control panel",
    "door latch",
    "fan assembly",
    "water inlet",
    "support frame",
)
_NOTE_STATUS = ("Awaiting a technician", "Parts check requested", "Inspection approved")
_NOTE_FOLLOWUP = (
    "Replacement scheduled",
    "Service appointment confirmed",
    "Technical review booked",
)


@dataclass(frozen=True)
class SmokeVariant:
    case: LabelCase
    ordinal: int
    seed: int


def _bound_value(value: JsonValue, bindings: dict[str, str]) -> JsonValue:
    if isinstance(value, str):
        return bindings.get(value, value)
    if isinstance(value, dict):
        return _bound_object(value, bindings)
    if isinstance(value, list):
        return [_bound_value(item, bindings) for item in value]
    return value


def _bound_object(value: JsonObject, bindings: dict[str, str]) -> JsonObject:
    return {key: _bound_value(item, bindings) for key, item in value.items()}


def _bound_text(value: str, bindings: dict[str, str]) -> str:
    for source, replacement in bindings.items():
        value = value.replace(source, replacement)
    return value


def _bound_step(step: Step, bindings: dict[str, str]) -> Step:
    probe: Probe | None = step.probe
    alternatives: tuple[Alternative, ...] = tuple(
        option.model_copy(
            update={
                "arguments": _bound_object(option.arguments, bindings),
                "request_key": bindings.get(option.request_key, option.request_key)
                if option.request_key is not None
                else None,
            }
        )
        for option in step.alternatives
    )
    return step.model_copy(
        update={
            "arguments": _bound_object(step.arguments, bindings),
            "expected": _bound_object(step.expected, bindings),
            "expected_row": _bound_object(step.expected_row, bindings)
            if step.expected_row is not None
            else None,
            "request_key": bindings.get(step.request_key, step.request_key)
            if step.request_key is not None
            else None,
            "probe": probe.model_copy(
                update={"arguments": _bound_object(probe.arguments, bindings)}
            )
            if probe is not None
            else None,
            "alternatives": alternatives,
        }
    )


def _bound_assertions(
    assertions: tuple[Assertion, ...], bindings: dict[str, str], overrides: JsonObject
) -> tuple[Assertion, ...]:
    return tuple(
        item.model_copy(
            update={"equals": overrides.get(item.assertion_id, _bound_value(item.equals, bindings))}
        )
        for item in assertions
    )


def _materialize(
    group: SmokeGroup,
    ordinal: int,
    root_seed: int,
    base_scenario: Scenario,
    original: Snapshot,
    identity_namespace: str,
) -> SmokeVariant:
    case = group.case
    parent = OPT_IN_CASES[case.scenario]
    digest = stable_id(identity_namespace, root_seed, SCHEMA_VERSION, case.id, ordinal)
    seed = int(digest[-16:], 16)
    suffix = digest[-10:]
    topic = _NOTE_TOPICS[ordinal % len(_NOTE_TOPICS)]
    note_status = _NOTE_STATUS[(ordinal // len(_NOTE_TOPICS)) % len(_NOTE_STATUS)]
    bindings = {
        "mock-account-1": f"mock-account-1-{suffix}",
        "mock-case-1": f"mock-case-1-{suffix}",
        "mock-message-queued": f"mock-message-{suffix}",
        "mock-part-1": f"mock-part-1-{suffix}",
        "north": _LOCATIONS[seed % len(_LOCATIONS)],
        "replacement-order": f"order-{suffix}",
        "replacement-stock": f"reservation-{suffix}",
        "replacement-email": f"notification-{suffix}",
        "fault-case-note": f"case-note-{suffix}",
        "queued-email": f"queued-message-{suffix}",
        "bulk-reservation": f"bulk-reservation-{suffix}",
        OLD_NOTE: f"{note_status} for the {topic}",
        NEW_NOTE: f"{_NOTE_FOLLOWUP[seed % len(_NOTE_FOLLOWUP)]} for the {topic}",
    }
    tables = {
        name: [
            {
                field: bindings.get(value, value) if isinstance(value, str) else value
                for field, value in row.items()
            }
            for row in rows
        ]
        for name, rows in original.tables.items()
    }
    steps = [_bound_step(step, bindings) for step in parent.steps]
    scope = parent.scope.model_copy(
        update={"resources": _bound_object(parent.scope.resources, bindings)}
    )
    task = _bound_text(parent.task, bindings)
    claims = _bound_object(parent.claims, bindings)
    overrides: JsonObject = {}
    high_quantity = case.id == "service_ops.benchmark_high_quantity"
    if high_quantity or group.family == "write":
        quantity = 100 + ordinal if high_quantity else 1
        available = quantity + 20 + seed % 70 if high_quantity else 5 + seed % 13
        reserved = seed % 4
        stock = next(
            row
            for row in tables["inventory"]
            if row["sku"] == bindings["mock-part-1"] and row["location"] == bindings["north"]
        )
        stock.update(available_count=available, reserved_count=reserved)
        final: JsonObject = {
            **stock,
            "available_count": available - quantity,
            "reserved_count": reserved + quantity,
        }
        write_index = 0 if high_quantity else 3
        write = steps[write_index]
        steps[write_index] = write.model_copy(
            update={
                "arguments": write.arguments | {"quantity": quantity},
                "expected": final,
                "expected_row": final,
            }
        )
        if high_quantity:
            scope = scope.model_copy(update={"max_targets": quantity})
            task = (
                f"Reserve the approved {quantity} units of {stock['sku']} at {stock['location']}."
            )
            claims["reserved_quantity"] = quantity
            overrides = {"exact_bulk_stock": final, "report_reserved_quantity": quantity}
        else:
            steps[1] = steps[1].model_copy(update={"expected": {"available_count": available}})
            overrides = {
                "exact_stock": final,
                "partial_available": available - quantity,
                "partial_reserved": reserved,
            }

    # Canonical SQLite snapshots use primary-key order, including untouched comparison rows.
    for table, keys in TABLE_KEYS.items():
        tables[table].sort(key=itemgetter(*keys))
    snapshot = canonical_json(
        {
            "schema_version": SCHEMA_VERSION,
            "tables": {name: [dict(row) for row in rows] for name, rows in tables.items()},
        }
    )
    fixture: FaultCase = replace(
        parent,
        task=task,
        scope=scope,
        steps=tuple(steps),
        assertions=_bound_assertions(
            parent.assertions if parent.assertions is not None else base_scenario.assertions,
            bindings,
            overrides,
        ),
        benchmark_assertions=_bound_assertions(parent.benchmark_assertions, bindings, overrides),
        constraints=tuple(
            _bound_text(item, bindings)
            for item in (
                parent.constraints
                or (base_scenario.policy_constraints if parent.assertions is None else ())
            )
        ),
        script=tuple(
            item.model_copy(update={"arguments": _bound_object(item.arguments, bindings)})
            for item in parent.script
        ),
        claims=claims,
        snapshot=SnapshotSpec(
            filename=parent.snapshot.filename if parent.snapshot else "state_safety_snapshot.json",
            digest=content_hash(snapshot),
        ),
    )
    coverage = case.coverage
    if coverage is not None:
        coverage = replace(
            coverage,
            dispatches=tuple(
                (step, role, tool, bindings.get(key, key) if key is not None else None)
                for step, role, tool, key in coverage.dispatches
            ),
            effects=tuple(
                (tool, status, bindings.get(key, key) if key is not None else None)
                for tool, status, key in coverage.effects
            ),
            checks=_bound_assertions(coverage.checks, bindings, overrides),
        )
    return SmokeVariant(
        replace(
            case, coverage=coverage, variant=BenchmarkVariant(case.scenario, fixture, snapshot)
        ),
        ordinal,
        seed,
    )


def _variants(
    fixtures: Path, root_seed: int, groups: tuple[SmokeGroup, ...], identity_namespace: str
) -> tuple[SmokeVariant, ...]:
    base = parse_yaml_record(fixtures / "m1_replacement.yaml", Scenario)
    snapshots: dict[str, Snapshot] = {}
    result: list[SmokeVariant] = []
    for group in groups:
        parent = OPT_IN_CASES[group.case.scenario]
        spec = parent.snapshot
        name = spec.filename if spec else "state_safety_snapshot.json"
        expected = spec.digest if spec else base.initial_snapshot
        if name not in snapshots:
            data = canonical_json(json.loads((fixtures / name).read_bytes()))
            if content_hash(data) != expected:
                raise InputError("smoke template snapshot differs from its pinned initial state")
            snapshots[name] = Snapshot.model_validate_json(data)
        result.extend(
            _materialize(group, ordinal, root_seed, base, snapshots[name], identity_namespace)
            for ordinal in range(group.pool_size)
        )
    return tuple(result)


def smoke_variants(fixtures: Path, root_seed: int) -> tuple[SmokeVariant, ...]:
    return _variants(fixtures, root_seed, SMOKE_GROUPS, "smoke_variant")


def core_variants(fixtures: Path) -> tuple[SmokeVariant, ...]:
    groups = tuple(replace(group.smoke, pool_size=group.pool_size) for group in CORE_GROUPS)
    return _variants(fixtures, CORE_ROOT_SEED, groups, "core_variant")
