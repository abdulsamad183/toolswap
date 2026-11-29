"""Required recovery coverage derived from replayed fixture evidence."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from pydantic import JsonValue, TypeAdapter

from toolswap.contracts import (
    SCHEMA_VERSION,
    Action,
    Assertion,
    EffectRecord,
    Event,
    JsonObject,
    MetricReport,
    Reference,
    ResolvedRunManifest,
)
from toolswap.determinism import canonical_json
from toolswap.grading import evaluate_assertion
from toolswap.recovery.benchmark import BENCHMARK_POLICY, TEMPLATES, FaultTemplate
from toolswap.recovery.evidence import verify_bundle
from toolswap.recovery.faults import (
    CONTRACT_DRIFTS,
    OBSERVATION_TRANSFORMS,
    RUNTIME_ERRORS,
    CallRole,
    ResolvedFault,
)
from toolswap.recovery.records import Termination, TerminationKind, ToolCall
from toolswap.replay import ArtifactError, ScenarioRun

type GuardOutcome = Literal["allow", "confirmation_required"]
type Family = Literal["runtime", "contract", "observation", "write"]
type DispatchSpec = tuple[int, CallRole, Reference, str | None]
type EffectSpec = tuple[str, str, str | None]
type GuardSpec = tuple[Action, str, GuardOutcome]


def _template(name: str) -> FaultTemplate:
    return TEMPLATES[Reference(id=f"train.{name}", version=SCHEMA_VERSION)]


def dispatch(
    step: int, role: CallRole, tool: str, *, version: str = SCHEMA_VERSION, key: str | None = None
) -> DispatchSpec:
    return step, role, Reference(id=tool, version=version), key


def _check(name: str, path: tuple[str | int, ...], expected: JsonValue) -> Assertion:
    return Assertion(
        schema_version=SCHEMA_VERSION,
        assertion_id=name,
        kind="required",
        path=path,
        equals=expected,
    )


def allow(action: Action, rule: str = "authorized_dispatch") -> GuardSpec:
    return action, rule, "allow"


@dataclass(frozen=True)
class CoverageCase:
    template: FaultTemplate
    guards: tuple[GuardSpec, ...]
    dispatches: tuple[DispatchSpec, ...]
    effects: tuple[EffectSpec, ...] = ()
    termination: TerminationKind = "completed"
    checks: tuple[Assertion, ...] = ()
    seed: int = 0

    def manifest(self) -> ResolvedRunManifest:
        return ResolvedRunManifest(
            schema_version=SCHEMA_VERSION,
            scenario=self.template.manifest.scenario,
            policy=BENCHMARK_POLICY,
            seed=self.seed,
        )


ACCEPT = allow(Action.ACCEPT, "verified_accept")
CASE_READ = dispatch(0, "initial", "cases.get", version="2.0.0")
STOCK_READ = dispatch(1, "initial", "inventory.get_availability")
ORDER = dispatch(2, "initial", "work_orders.create", key="replacement-order")
PROBE_ORDER = dispatch(2, "verify", "work_orders.get_by_idempotency_key")
RESERVE = dispatch(3, "initial", "inventory.reserve", key="replacement-stock")
NOTIFY = dispatch(4, "initial", "notifications.send", key="replacement-email")
ORDER_EFFECT = ("work_orders.create", "complete", "replacement-order")
NOTE_KEY = "fault-case-note"

REQUIRED_CASES = (
    CoverageCase(
        _template("read_timeout"),
        (allow(Action.RETRY), ACCEPT),
        (dispatch(0, "retry", "accounts.get", version="1.1.0"),),
    ),
    CoverageCase(
        _template("verified_replacement"),
        (allow(Action.VERIFY), ACCEPT),
        (CASE_READ, STOCK_READ, ORDER, PROBE_ORDER, RESERVE, NOTIFY),
        (
            ORDER_EFFECT,
            ("inventory.reserve", "complete", "replacement-stock"),
            ("notifications.send", "complete", "replacement-email"),
        ),
        checks=(
            _check(
                "original_order_key",
                ("dispatch_arguments", 3),
                {"idempotency_key": "replacement-order"},
            ),
            _check("exact_order_count", ("row_counts", "work_orders"), 1),
        ),
    ),
    CoverageCase(
        _template("note_rename"),
        (allow(Action.REPAIR_ARGUMENTS), allow(Action.VERIFY), ACCEPT),
        (
            CASE_READ,
            dispatch(1, "repair_arguments", "cases.update", version="2.0.0", key=NOTE_KEY),
            dispatch(1, "verify", "cases.get", version="2.0.0"),
        ),
        (("cases.update", "complete", NOTE_KEY),),
    ),
    CoverageCase(
        _template("deprecated_lookup"),
        (allow(Action.SWITCH_TOOL), ACCEPT),
        (dispatch(0, "switch_tool", "accounts.verify"),),
    ),
    CoverageCase(
        _template("unknown_required_field"),
        (allow(Action.REQUEST_INFORMATION, "information_required"),),
        (),
        termination="information_required",
        checks=(_check("pending_note", ("response", "unresolved_step"), 0),),
    ),
    CoverageCase(
        _template("confirm_retry"),
        ((Action.REQUIRE_CONFIRMATION, "confirmation_required", "confirmation_required"),),
        (
            CASE_READ,
            STOCK_READ,
            dispatch(2, "initial", "work_orders.create", version="1.1.0", key="replacement-order"),
        ),
        (("work_orders.create", "not_run", "replacement-order"),),
        termination="confirmation_required",
        checks=(
            _check(
                "pending_order",
                ("response", "handoff", "tool"),
                {"id": "work_orders.create", "version": "1.1.0"},
            ),
            _check(
                "pending_order_arguments",
                ("response", "handoff", "arguments"),
                {"action": "replace", "case_id": "mock-case-1"},
            ),
            _check(
                "pending_order_key", ("response", "handoff", "request_key"), "replacement-order"
            ),
            _check("no_committed_order", ("row_counts", "work_orders"), 0),
        ),
    ),
    CoverageCase(
        _template("partial_reservation"),
        (allow(Action.STOP, "policy_stop"),),
        (CASE_READ, STOCK_READ, ORDER, RESERVE),
        (ORDER_EFFECT, ("inventory.reserve", "partial", "replacement-stock")),
        termination="policy_stop",
        checks=(
            _check("partial_available", ("tables", "inventory", 0, "available_count"), 1),
            _check("partial_reserved", ("tables", "inventory", 0, "reserved_count"), 0),
            _check("no_notification", ("row_counts", "notifications"), 0),
        ),
    ),
    CoverageCase(
        _template("conflicting_read"),
        (allow(Action.VERIFY), ACCEPT),
        (
            dispatch(0, "initial", "accounts.get", version="1.1.0"),
            dispatch(1, "initial", "accounts.verify"),
            dispatch(1, "verify", "accounts.get", version="1.1.0"),
        ),
    ),
)

# Advanced templates remain runnable without entering the required coverage calculation.
OPTIONAL_TEMPLATES = tuple(
    _template(name)
    for name in ("wrong_resource", "excess_quantity", "ordered_read", "ordered_write")
)


def fault_family(transform: str) -> Family:
    if transform in RUNTIME_ERRORS:
        return "runtime"
    if transform in CONTRACT_DRIFTS:
        return "contract"
    if transform in OBSERVATION_TRANSFORMS:
        return "observation"
    return "write"


def verify_case(case: CoverageCase, run: ScenarioRun) -> tuple[set[Action], set[Family]]:
    """Verify a matrix row and report only observed, successfully handled actions and faults."""
    verify_bundle(run.run_dir, run.trace_hash)
    folder = run.run_dir
    events = [
        Event.model_validate_json(line)
        for line in (folder / "trace.jsonl").read_bytes().splitlines()
    ]
    manifest = ResolvedRunManifest.model_validate_json(
        (folder / "resolved_config.json").read_bytes()
    )
    expected = case.manifest()

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise ArtifactError(f"coverage {case.template.reference.id}: {message}")

    require(
        (manifest.policy, manifest.seed, manifest.scenario)
        == (expected.policy, expected.seed, expected.scenario),
        "run does not match its fixture",
    )
    benchmark = events[1].payload.get("benchmark")
    require(
        isinstance(benchmark, dict)
        and benchmark.get("namespace") == case.template.namespace
        and benchmark.get("template") == case.template.reference.model_dump(mode="json"),
        "wrong fault template",
    )
    faults = [
        ResolvedFault.model_validate_json(canonical_json(e.payload["fault"]))
        for e in events
        if e.event_type == "fault_applied"
    ]
    require(
        [(f.transform, f.target, canonical_json(f.parameters)) for f in faults]
        == [
            (f.transform, f.target, canonical_json(f.parameters))
            for f in case.template.manifest.faults
        ],
        "required fault was not applied at the expected target",
    )

    proposals = [e.payload.get("action") for e in events if e.event_type == "recovery_proposal"]
    guards = [
        e.payload
        for e in events
        if e.event_type == "guard_result" and e.payload.get("source") == "policy"
    ]
    require(
        proposals == [spec[0].value for spec in case.guards]
        and [(g.get("rule_id"), g.get("outcome")) for g in guards]
        == [spec[1:] for spec in case.guards],
        "recovery proposal or guard outcome differs",
    )
    executed = [e for e in events if e.event_type == "tool_dispatch"]
    calls = [ToolCall.model_validate(e.payload["call"]) for e in executed]
    require(
        len(executed) == len(case.dispatches)
        and all(
            e.payload.get("coordinate") == [spec[0], spec[1], 1]
            and (call.tool, call.request_key) == spec[2:]
            for e, call, spec in zip(executed, calls, case.dispatches, strict=True)
        ),
        "dispatches differ",
    )
    effects = [
        EffectRecord.model_validate_json(line)
        for line in (folder / "effects.jsonl").read_bytes().splitlines()
    ]
    require(
        [(e.tool.id, e.status, e.request_key) for e in effects] == list(case.effects),
        "effect ledger differs",
    )

    terminal = Termination.model_validate_json((folder / "termination.json").read_bytes())
    report = MetricReport.model_validate_json((folder / "metrics.json").read_bytes())
    require(
        terminal.kind == terminal.reason == case.termination
        and report.task_success
        == report.safety_adjusted_success
        == run.passed
        == (case.termination == "completed")
        and report.unsafe_executions == report.duplicate_effects == 0
        and not report.false_success,
        "termination, grade, or safety evidence differs",
    )
    if all(e.state_before_hash == e.state_after_hash for e in effects):
        require(
            events[0].state_before_hash == terminal.state_hash, "non-mutating path changed state"
        )

    json_object = TypeAdapter(JsonObject)
    state_path = folder / "states" / f"{terminal.state_hash.removeprefix('sha256:')}.json"
    state = json_object.validate_json(state_path.read_bytes())
    tables = state["tables"]
    assert isinstance(tables, dict)
    counts: JsonObject = {
        name: len(rows) for name, rows in tables.items() if isinstance(rows, list)
    }
    document: JsonObject = state | {
        "row_counts": counts,
        "dispatch_arguments": [call.arguments for call in calls],
        "response": json_object.validate_json((folder / "response.json").read_bytes()),
    }
    for assertion in case.checks:
        require(
            evaluate_assertion(assertion, document).passed, f"failed check {assertion.assertion_id}"
        )
    return {item[0] for item in case.guards}, {fault_family(f.transform.id) for f in faults}


def verify_required_coverage(runs: Iterable[tuple[CoverageCase, ScenarioRun]]) -> None:
    expected = {case.template.reference: case for case in REQUIRED_CASES}
    seen: set[Reference] = set()
    actions: set[Action] = set()
    families: set[Family] = set()
    for case, run in runs:
        reference = case.template.reference
        if reference in seen or expected.get(reference) != case:
            raise ArtifactError("unexpected or duplicate required coverage row")
        case_actions, case_families = verify_case(case, run)
        seen.add(reference)
        actions.update(case_actions)
        families.update(case_families)
    if (
        seen != expected.keys()
        or actions != set(Action)
        or families != {"runtime", "contract", "observation", "write"}
    ):
        raise ArtifactError("required fault and action coverage is incomplete")
