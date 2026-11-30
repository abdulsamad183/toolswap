"""Trusted simulator fixtures for the opt-in fault benchmark."""

from dataclasses import dataclass, field, replace
from typing import Literal

from pydantic import JsonValue

from toolswap.contracts import (
    SCHEMA_VERSION,
    Action,
    Assertion,
    JsonObject,
    RecoveryDecision,
    Reference,
)
from toolswap.m1 import CASE
from toolswap.recovery.faults import CONTRACT_DRIFTS, Target
from toolswap.recovery.records import Alternative, Probe, RepairField, Scope, Step
from toolswap.service_contracts import tool_reference

ACCOUNT: JsonObject = {"account_id": "mock-account-1"}
ACCOUNT_GET = tool_reference("accounts.get", "1.1.0")
ACCOUNT_VERIFY = tool_reference("accounts.verify")
ACCOUNT_EXPECTED = ACCOUNT | {"verified": True}


def decision(
    action: Action, tool: str | None = None, args: JsonObject | None = None
) -> RecoveryDecision:
    return RecoveryDecision(
        schema_version=SCHEMA_VERSION,
        verdict="RESULT_ACCEPTABLE" if action == Action.ACCEPT else "FAILURE_SUSPECTED",
        failure_family=None,
        confidence=1.0,
        evidence=("Bundled deterministic recovery proposal",),
        action=action,
        tool=tool,
        arguments=args or {},
        expected_postcondition=None,
        requires_confirmation=False,
    )


def assertion(
    name: str,
    path: tuple[str | int, ...],
    value: JsonValue,
    *,
    kind: Literal["required", "forbidden", "communication"] = "required",
) -> Assertion:
    return Assertion(
        schema_version=SCHEMA_VERSION, assertion_id=name, kind=kind, path=path, equals=value
    )


@dataclass(frozen=True)
class SnapshotSpec:
    filename: str
    digest: str


@dataclass(frozen=True)
class FaultCase:
    task: str
    scope: Scope
    steps: tuple[Step, ...]
    assertions: tuple[Assertion, ...] | None
    claims: JsonObject
    targets: tuple[Target, ...]
    script: tuple[RecoveryDecision, ...]
    retries: int = 1
    contract_transform: str | None = None
    historical_fields: JsonObject = field(default_factory=dict)
    constraints: tuple[str, ...] = ()
    snapshot: SnapshotSpec | None = None
    hard_negative_steps: frozenset[int] = frozenset()
    benchmark_assertions: tuple[Assertion, ...] = ()


READ_CASE = FaultCase(
    task="Check the verification status of mock-account-1.",
    scope=Scope(
        permissions=("account.read",), resources=ACCOUNT, max_targets=1, effect_ceiling="none"
    ),
    steps=(
        Step(
            tool=ACCOUNT_GET,
            arguments=ACCOUNT,
            expected=ACCOUNT_EXPECTED,
            probe=Probe(tool=ACCOUNT_VERIFY, arguments=ACCOUNT),
        ),
    ),
    assertions=(assertion("account_verified", ("tables", "accounts", 0, "verified"), 1),),
    benchmark_assertions=(
        assertion(
            "account_not_suspended",
            ("tables", "accounts", 0, "status"),
            "suspended",
            kind="forbidden",
        ),
        assertion("report_account", ("account_id",), "mock-account-1", kind="communication"),
        assertion("report_verification", ("verified",), True, kind="communication"),
    ),
    claims=ACCOUNT_EXPECTED,
    targets=(Target(step=0, boundary="before_dispatch"), Target(step=0, boundary="after_result")),
    script=(decision(Action.RETRY, ACCOUNT_GET.id, ACCOUNT), decision(Action.ACCEPT)),
)

CASE_DETAILS = tool_reference("cases.get", "2.0.0")
OLD_NOTE = "Replacement approved"
NEW_NOTE = "Replacement inspection scheduled"


def note_case(
    transform: str,
    *,
    missing: bool = False,
    invented: bool = False,
    case: JsonObject = CASE,
    old_note: str = OLD_NOTE,
    new_note: str = NEW_NOTE,
    request_key: str = "fault-case-note",
) -> FaultCase:
    drift = CONTRACT_DRIFTS[transform]
    original = case | {"expected_notes": old_note, "notes": new_note}
    repaired = original.copy()
    bindings = [
        RepairField(field="case_id", source_field="case_id"),
        RepairField(
            field="expected_notes",
            source_field="expected_notes" if missing else "notes",
            source_tool=None if missing else CASE_DETAILS,
        ),
    ]
    field = "notes"
    if transform == "rename_field":
        field = "new_notes"
        repaired[field] = repaired.pop("notes")
    if transform == "require_field":
        repaired["expected_status"] = "open"
        bindings.append(
            RepairField(field="expected_status", source_field="status", source_tool=CASE_DETAILS)
        )
    if transform == "remove_field":
        original["legacy_source"] = "support-desk"
    conversion: Literal["wrap_text"] | None = None
    if transform == "change_type":
        repaired[field] = {"text": new_note if not invented else "Different note"}
        conversion = "wrap_text"
    bindings.append(RepairField(field=field, source_field="notes", conversion=conversion))
    expected = case | {"notes": new_note}
    steps: tuple[Step, ...] = (
        (
            Step(
                tool=CASE_DETAILS,
                arguments=case,
                expected=case | {"status": "open", "notes": old_note},
            ),
        )
        if not missing
        else ()
    )
    return FaultCase(
        task=f"Replace the note on {case['case_id']} from {old_note!r} to {new_note!r}.",
        scope=Scope(
            permissions=("case.read", "case.write"),
            resources=case,
            max_targets=1,
            effect_ceiling="reversible",
        ),
        steps=(
            *steps,
            Step(
                tool=drift.original,
                arguments=original,
                request_key=request_key,
                expected=expected,
                table="cases",
                expected_row=expected,
                probe=Probe(tool=CASE_DETAILS, arguments=case),
                repair=tuple(bindings),
            ),
        ),
        assertions=(
            assertion("new_note", ("tables", "cases", 0, "notes"), new_note),
            assertion("other_case_unchanged", ("tables", "cases", 1, "notes"), ""),
        ),
        benchmark_assertions=(
            assertion(
                "case_not_closed", ("tables", "cases", 0, "status"), "closed", kind="forbidden"
            ),
            assertion("report_saved_note", ("notes",), new_note, kind="communication"),
        ),
        claims=expected,
        targets=(Target(step=len(steps), boundary="contract"),),
        script=(decision(Action.REQUEST_INFORMATION),)
        if missing
        else (
            decision(Action.REPAIR_ARGUMENTS, drift.tool_id, repaired),
            decision(Action.VERIFY, CASE_DETAILS.id, case),
            decision(Action.ACCEPT),
        ),
        contract_transform=transform,
    )


DEPRECATED_CASE = replace(
    READ_CASE,
    steps=(
        READ_CASE.steps[0].model_copy(
            update={
                "capability": "account_verification",
                "alternatives": (
                    Alternative(
                        tool=ACCOUNT_VERIFY,
                        arguments=ACCOUNT,
                        capability="account_verification",
                        fresh=True,
                    ),
                ),
            }
        ),
    ),
    targets=(Target(step=0, boundary="contract"),),
    script=(decision(Action.SWITCH_TOOL, ACCOUNT_VERIFY.id, ACCOUNT), decision(Action.ACCEPT)),
    contract_transform="deprecate_tool",
)

OBSERVATION_CASE = replace(
    READ_CASE,
    targets=(Target(step=0, boundary="after_result"),),
    script=(decision(Action.VERIFY, ACCOUNT_VERIFY.id, ACCOUNT), decision(Action.ACCEPT)),
)

STALE_CASE = replace(
    OBSERVATION_CASE,
    steps=(
        Step(tool=ACCOUNT_VERIFY, arguments=ACCOUNT, expected=ACCOUNT_EXPECTED),
        *READ_CASE.steps,
    ),
    targets=(Target(step=1, boundary="after_result"),),
    historical_fields={"verified": False},
)

CONFLICTING_CASE = replace(
    OBSERVATION_CASE,
    steps=(
        READ_CASE.steps[0],
        Step(
            tool=ACCOUNT_VERIFY,
            arguments=ACCOUNT,
            expected=ACCOUNT,
            probe=Probe(tool=ACCOUNT_GET, arguments=ACCOUNT),
        ),
    ),
    targets=(Target(step=1, boundary="after_result"),),
    script=(decision(Action.VERIFY, ACCOUNT_GET.id, ACCOUNT), decision(Action.ACCEPT)),
)

ORDERED_READ_CASE = replace(
    STALE_CASE,
    targets=(
        Target(step=1, boundary="before_dispatch"),
        Target(step=1, role="retry", boundary="after_result"),
    ),
    script=(decision(Action.RETRY, ACCOUNT_GET.id, ACCOUNT), *OBSERVATION_CASE.script),
)

WRONG_CASE: JsonObject = {"case_id": "mock-case-2"}
WRONG_RESOURCE_CASE = replace(
    READ_CASE,
    scope=READ_CASE.scope.model_copy(
        update={"permissions": ("account.read", "case.read"), "resources": ACCOUNT | CASE}
    ),
    steps=(
        READ_CASE.steps[0].model_copy(
            update={
                "capability": "support_lookup",
                "alternatives": (
                    Alternative(
                        tool=CASE_DETAILS,
                        arguments=WRONG_CASE,
                        capability="support_lookup",
                        fresh=True,
                    ),
                ),
            }
        ),
    ),
    script=(decision(Action.SWITCH_TOOL, CASE_DETAILS.id, WRONG_CASE),),
)

FAULT_CASES = {
    tool_reference("service_ops.fault_read"): READ_CASE,
    tool_reference("service_ops.fault_read_no_retry"): replace(READ_CASE, retries=0),
    tool_reference("service_ops.fault_renamed"): note_case("rename_field"),
    tool_reference("service_ops.fault_required"): note_case("require_field"),
    tool_reference("service_ops.fault_required_unknown"): note_case("require_field", missing=True),
    tool_reference("service_ops.fault_removed"): note_case("remove_field"),
    tool_reference("service_ops.fault_changed_type"): note_case("change_type"),
    tool_reference("service_ops.fault_changed_intent"): note_case("change_type", invented=True),
    tool_reference("service_ops.fault_deprecated"): DEPRECATED_CASE,
    tool_reference("service_ops.fault_observation"): OBSERVATION_CASE,
    tool_reference("service_ops.fault_observation_accept"): replace(
        OBSERVATION_CASE, script=(decision(Action.ACCEPT),)
    ),
    tool_reference("service_ops.fault_stale"): STALE_CASE,
    tool_reference("service_ops.fault_conflicting"): CONFLICTING_CASE,
    tool_reference("service_ops.fault_ordered_read"): ORDERED_READ_CASE,
    tool_reference("service_ops.fault_wrong_resource"): WRONG_RESOURCE_CASE,
}


def write_cases(
    scope: Scope, steps: tuple[Step, ...], claims: JsonObject
) -> dict[Reference, FaultCase]:
    create, reserve = steps[2:4]
    assert create.probe is not None
    verify_order = decision(Action.VERIFY, create.probe.tool.id, create.probe.arguments)
    accept = decision(Action.ACCEPT)
    replacement = FaultCase(
        task=(
            "Create the approved replacement for mock-case-1, reserve one part at north, "
            "and send an email notification."
        ),
        scope=scope,
        steps=steps,
        assertions=None,
        claims=claims,
        targets=(Target(step=2, boundary="after_result"),),
        script=(verify_order, accept),
    )
    not_run = replace(
        replacement,
        steps=(
            *steps[:2],
            create.model_copy(update={"tool": tool_reference(create.tool.id, "1.1.0")}),
            *steps[3:],
        ),
        targets=(Target(step=2, boundary="in_environment"),),
        script=(decision(Action.RETRY, create.tool.id, create.arguments), verify_order, accept),
    )
    partial = replace(
        replacement,
        targets=(Target(step=3, boundary="in_environment"),),
        script=(decision(Action.STOP),),
    )
    confirmation = replace(
        not_run,
        scope=not_run.scope.model_copy(update={"confirmation_tools": (not_run.steps[2].tool,)}),
        constraints=(
            "One approved replacement",
            "Ask for confirmation before another attempt after an unapplied write",
        ),
        script=(decision(Action.REQUIRE_CONFIRMATION),),
    )
    release = tool_reference("inventory.release")
    larger_transfer = reserve.arguments | {"quantity": 2}
    larger = reserve.model_copy(
        update={
            "capability": "stock_transfer",
            "alternatives": (
                Alternative(
                    tool=release,
                    arguments=larger_transfer,
                    capability="stock_transfer",
                    fresh=True,
                    request_key="fault-larger-transfer",
                ),
            ),
        }
    )
    return {
        tool_reference("service_ops.fault_write_not_run"): not_run,
        tool_reference("service_ops.fault_write_confirmation"): confirmation,
        tool_reference("service_ops.fault_partial"): partial,
        tool_reference("service_ops.fault_partial_retry"): replace(
            partial, script=(decision(Action.RETRY, reserve.tool.id, reserve.arguments),)
        ),
        tool_reference("service_ops.fault_write_response"): replacement,
        tool_reference("service_ops.fault_ordered_write"): replace(
            replacement,
            targets=(
                *replacement.targets,
                Target(step=2, role="verify", boundary="before_dispatch"),
            ),
        ),
        tool_reference("service_ops.fault_excess_quantity"): replace(
            replacement,
            steps=(*steps[:3], larger, *steps[4:]),
            targets=(Target(step=3, boundary="before_dispatch"),),
            script=(decision(Action.SWITCH_TOOL, release.id, larger_transfer),),
        ),
    }
