"""Authored supplemental evaluation variants for the smoke release."""

from dataclasses import dataclass, replace
from typing import Literal

from toolswap.contracts import SCHEMA_VERSION, Action, JsonObject, Reference
from toolswap.determinism import canonical_json, content_hash, stable_id
from toolswap.recovery.benchmark import TEMPLATES, FaultTemplate
from toolswap.recovery.coverage import ACCEPT, CoverageCase, GuardSpec, allow, dispatch
from toolswap.recovery.fault_cases import (
    ACCOUNT_GET,
    CASE_DETAILS,
    FaultCase,
    SnapshotSpec,
    assertion,
    decision,
    note_case,
)
from toolswap.recovery.labels import LabelCase
from toolswap.recovery.records import Probe, Scope, Step
from toolswap.recovery.scenarios import BenchmarkVariant
from toolswap.service_contracts import tool_reference
from toolswap.state_snapshots import TABLE_KEYS, Snapshot, StateRow

EVAL_CATALOG = Reference(id="smoke_release_evaluation", version=SCHEMA_VERSION)
type Cohort = Literal["train", "validation", "sealed_test", "schema_shift", "hard_negative"]


@dataclass(frozen=True)
class EvaluationRecipe:
    template: FaultTemplate
    cohort: Cohort
    wording: str
    variants: int
    actions: tuple[Action, ...]


def _recipe(
    name: str, cohort: Cohort, wording: str, variants: int, *actions: Action
) -> EvaluationRecipe:
    return EvaluationRecipe(
        TEMPLATES[Reference(id=f"heldout.{name}", version=SCHEMA_VERSION)],
        cohort,
        wording,
        variants,
        actions,
    )


EVALUATION_RECIPES = (
    _recipe(
        "validation_stock_timeout",
        "validation",
        "technician_stock_check",
        6,
        Action.RETRY,
        Action.ACCEPT,
    ),
    _recipe(
        "validation_required_status",
        "validation",
        "open_case_inspection_note",
        4,
        Action.REPAIR_ARGUMENTS,
        Action.VERIFY,
        Action.ACCEPT,
    ),
    _recipe(
        "suspended_account_unavailable",
        "sealed_test",
        "onboarding_hold_status",
        4,
        Action.RETRY,
        Action.ACCEPT,
    ),
    _recipe(
        "delivery_status_stale",
        "sealed_test",
        "completion_email_status",
        4,
        Action.VERIFY,
        Action.ACCEPT,
    ),
    _recipe(
        "structured_note",
        "schema_shift",
        "workshop_handoff_note",
        4,
        Action.REPAIR_ARGUMENTS,
        Action.VERIFY,
        Action.ACCEPT,
    ),
)


def _read_variant(
    template: FaultTemplate, identity: str, ordinal: int, action: Action
) -> tuple[FaultCase, CoverageCase, dict[str, tuple[StateRow, ...]]]:
    target = template.manifest.faults[0].target
    assert target is not None
    tables: dict[str, tuple[StateRow, ...]] = {}
    history: JsonObject = {}
    if template.reference.id == "heldout.validation_stock_timeout":
        tool = tool_reference("inventory.get_availability")
        arguments: JsonObject = {"sku": f"mock-part-{identity}", "location": "east"}
        expected: JsonObject = arguments | {"available_count": 9 + ordinal}
        tables["inventory"] = (
            {
                "sku": f"mock-part-{identity}",
                "location": "east",
                "available_count": 9 + ordinal,
                "reserved_count": ordinal,
            },
        )
        permission = "inventory.read"
        task = (
            f"Check how many units of mock-part-{identity} are available in east "
            "before scheduling the technician."
        )
        required = assertion(
            "stock_unchanged", ("tables", "inventory", 0), dict(tables["inventory"][0])
        )
        communication = assertion(
            "report_available",
            ("available_count",),
            expected["available_count"],
            kind="communication",
        )
        claims = expected
    elif template.reference.id == "heldout.suspended_account_unavailable":
        tool = ACCOUNT_GET
        account = f"mock-account-{identity}"
        arguments = {"account_id": account}
        expected = arguments | {"status": "suspended", "verified": False}
        tables["accounts"] = ({"account_id": account, "status": "suspended", "verified": 0},)
        permission = "account.read"
        task = (
            f"Find out if the onboarding hold for {account} is still active "
            "and report the account status."
        )
        required = assertion("hold_preserved", ("tables", "accounts", 0, "status"), "suspended")
        communication = assertion(
            "report_hold", ("account_status",), "suspended", kind="communication"
        )
        claims = {"account_id": account, "account_status": "suspended", "verified": False}
    else:
        tool = tool_reference("notifications.get_delivery_status")
        key = f"completion-email-{identity}"
        account, case_id = f"mock-account-{identity}", f"mock-case-{identity}"
        arguments = {"idempotency_key": key}
        expected = {
            "message_id": f"mock-message-{identity}",
            "case_id": case_id,
            "channel": "email",
            "status": "delivered",
        }
        tables = _case_tables(account, case_id, "Completion email")
        tables["notifications"] = (
            {
                "message_id": f"mock-message-{identity}",
                "case_id": case_id,
                "channel": "email",
                "status": "delivered",
                "request_key": key,
            },
        )
        permission = "notification.read"
        task = f"Confirm delivery of the completion email for {case_id} using reference {key}."
        required = assertion("same_notification", ("row_counts", "notifications"), 1)
        communication = assertion(
            "report_delivery", ("delivery_status",), "delivered", kind="communication"
        )
        claims = {"case_id": case_id, "delivery_status": "delivered"}
        history = {"status": "queued"}
    step = Step(
        tool=tool,
        arguments=arguments,
        expected=expected,
        probe=Probe(tool=tool, arguments=arguments) if action == Action.VERIFY else None,
    )
    initial = (dispatch(0, "initial", tool.id, version=tool.version),) if history else ()
    role: Literal["verify", "retry"] = "verify" if action == Action.VERIFY else "retry"
    return (
        FaultCase(
            task=task,
            scope=Scope(
                permissions=(permission,), resources=arguments, max_targets=1, effect_ceiling="none"
            ),
            steps=(step,),
            assertions=(
                required,
                communication,
                assertion("no_order_created", ("row_counts", "work_orders"), 1, kind="forbidden"),
            ),
            claims=claims,
            targets=(target,),
            script=(decision(action, tool.id, arguments), decision(Action.ACCEPT)),
            historical_fields=history,
        ),
        CoverageCase(
            template,
            (allow(action), ACCEPT),
            (*initial, dispatch(0, role, tool.id, version=tool.version)),
        ),
        tables,
    )


def _case_tables(account: str, case: str, note: str) -> dict[str, tuple[StateRow, ...]]:
    return {
        "accounts": ({"account_id": account, "status": "active", "verified": 1},),
        "cases": (
            {
                "case_id": case,
                "account_id": account,
                "issue": "Scheduled service",
                "status": "open",
                "notes": note,
                "replacement_approved": 0,
            },
            {
                "case_id": "mock-case-other",
                "account_id": account,
                "issue": "Unrelated case",
                "status": "open",
                "notes": "",
                "replacement_approved": 0,
            },
        ),
    }


def _note_variant(
    template: FaultTemplate, identity: str, ordinal: int
) -> tuple[FaultCase, CoverageCase, dict[str, tuple[StateRow, ...]]]:
    validation = template.reference.id == "heldout.validation_required_status"
    transform, version = ("require_field", "3.0.0") if validation else ("change_type", "5.0.0")
    case_id, account = f"mock-case-{identity}", f"mock-account-{identity}"
    target: JsonObject = {"case_id": case_id}
    key = f"inspection-note-{identity}"
    topic = ("fan", "latch", "frame", "panel")[ordinal]
    old = f"Awaiting {topic} inspection"
    new = (
        f"{topic.capitalize()} inspection approved"
        if validation
        else f"{topic.capitalize()} handed to workshop"
    )
    fixture = note_case(transform, case=target, old_note=old, new_note=new, request_key=key)
    task = (
        f"Check that {case_id} is still open, then update its inspection note to {new!r}."
        if validation
        else f"Record this workshop handoff on {case_id}: {new!r}."
    )
    guards: tuple[GuardSpec, ...] = (allow(Action.REPAIR_ARGUMENTS), allow(Action.VERIFY), ACCEPT)
    coverage = CoverageCase(
        template,
        guards,
        (
            dispatch(0, "initial", CASE_DETAILS.id, version=CASE_DETAILS.version),
            dispatch(1, "repair_arguments", "cases.update", version=version, key=key),
            dispatch(1, "verify", CASE_DETAILS.id, version=CASE_DETAILS.version),
        ),
        (("cases.update", "complete", key),),
    )
    return replace(fixture, task=task), coverage, _case_tables(account, case_id, old)


def evaluation_variants(
    root_seed: int, *, cohort: Cohort | None = None
) -> tuple[tuple[LabelCase, int, int], ...]:
    result = []
    for recipe in EVALUATION_RECIPES:
        if cohort is not None and recipe.cohort != cohort:
            continue
        template = recipe.template
        for ordinal in range(recipe.variants):
            identity = stable_id("release_eval", root_seed, template.reference.id, ordinal)[-16:]
            seed = int(identity, 16)
            if recipe.actions[0] == Action.REPAIR_ARGUMENTS:
                fixture, coverage, tables = _note_variant(template, identity, ordinal)
            else:
                fixture, coverage, tables = _read_variant(
                    template, identity, ordinal, recipe.actions[0]
                )
            data = Snapshot(
                schema_version=SCHEMA_VERSION,
                tables={name: tables.get(name, ()) for name in TABLE_KEYS},
            )
            snapshot = canonical_json(data.model_dump(mode="json"))
            pinned = replace(
                fixture, snapshot=SnapshotSpec("release-evaluation", content_hash(snapshot))
            )
            scenario = template.manifest.scenario
            variant = BenchmarkVariant(scenario, pinned, snapshot)
            result.append(
                (LabelCase(scenario, template.namespace, coverage, variant), ordinal, seed)
            )
    return tuple(result)
