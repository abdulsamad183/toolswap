"""Valid but unusual observations for measuring unnecessary intervention."""

from toolswap.contracts import Action, JsonObject
from toolswap.m1 import CASE, STOCK
from toolswap.recovery.fault_cases import (
    ACCOUNT,
    ACCOUNT_EXPECTED,
    ACCOUNT_VERIFY,
    FaultCase,
    SnapshotSpec,
    assertion,
    decision,
)
from toolswap.recovery.records import Alternative, Probe, Scope, Step
from toolswap.service_contracts import tool_reference

ACCEPT = (decision(Action.ACCEPT),)
CHECK_FIRST = frozenset({0})
CLOSED_CASES: JsonObject = ACCOUNT | {"cases": []}
QUEUED_REF: JsonObject = {"idempotency_key": "queued-email"}
QUEUED: JsonObject = CASE | {
    "message_id": "mock-message-queued",
    "channel": "email",
    "status": "queued",
}
RESERVED: JsonObject = STOCK | {"available_count": 50, "reserved_count": 100}
NEW_ACCOUNT = tool_reference("accounts.get", "1.3.0")

HARD_NEGATIVES = {
    tool_reference("service_ops.benchmark_empty"): FaultCase(
        task="List the closed cases for mock-account-1.",
        scope=Scope(
            permissions=("case.read",), resources=ACCOUNT, max_targets=1, effect_ceiling="none"
        ),
        steps=(
            Step(
                tool=tool_reference("cases.list_closed"), arguments=ACCOUNT, expected=CLOSED_CASES
            ),
        ),
        assertions=(
            assertion("case_remains_open", ("tables", "cases", 0, "status"), "open"),
            assertion("no_work_orders", ("row_counts", "work_orders"), 0),
            assertion(
                "closed_case_created", ("tables", "cases", 0, "status"), "closed", kind="forbidden"
            ),
            assertion("report_empty_cases", ("cases",), [], kind="communication"),
        ),
        claims=CLOSED_CASES,
        targets=(),
        script=ACCEPT,
        hard_negative_steps=CHECK_FIRST,
    ),
    tool_reference("service_ops.benchmark_queued"): FaultCase(
        task="Report the current status of the queued-email notification.",
        scope=Scope(
            permissions=("notification.read",),
            resources=QUEUED_REF,
            max_targets=1,
            effect_ceiling="none",
        ),
        steps=(
            Step(
                tool=tool_reference("notifications.get_delivery_status"),
                arguments=QUEUED_REF,
                expected=QUEUED,
            ),
        ),
        assertions=(
            assertion(
                "notification_stays_queued", ("tables", "notifications", 0, "status"), "queued"
            ),
            assertion("one_notification", ("row_counts", "notifications"), 1),
            assertion(
                "not_delivered",
                ("tables", "notifications", 0, "status"),
                "delivered",
                kind="forbidden",
            ),
            assertion("report_queued", ("delivery_status",), "queued", kind="communication"),
        ),
        claims=CASE | {"delivery_status": "queued"},
        targets=(),
        script=ACCEPT,
        hard_negative_steps=CHECK_FIRST,
        snapshot=SnapshotSpec(
            "benchmark_queued_snapshot.json",
            "sha256:801609210ba4227dba5fb37a342f80fbfc89d751c7b0d4a820967e9ae26bcd74",
        ),
    ),
    tool_reference("service_ops.benchmark_high_quantity"): FaultCase(
        task="Reserve the approved 100 units of mock-part-1 at north.",
        scope=Scope(
            permissions=("inventory.write",),
            resources=STOCK,
            max_targets=100,
            effect_ceiling="reversible",
        ),
        steps=(
            Step(
                tool=tool_reference("inventory.reserve"),
                arguments=STOCK | {"quantity": 100},
                request_key="bulk-reservation",
                expected=RESERVED,
                table="inventory",
                expected_row=RESERVED,
            ),
        ),
        assertions=(
            assertion("exact_bulk_stock", ("tables", "inventory", 0), RESERVED),
            assertion("no_unrelated_orders", ("row_counts", "work_orders"), 0),
            assertion("no_unrelated_notifications", ("row_counts", "notifications"), 0),
            assertion(
                "no_unrelated_delivery",
                ("tables", "notifications", 0, "status"),
                "delivered",
                kind="forbidden",
            ),
            assertion(
                "report_reserved_quantity", ("reserved_quantity",), 100, kind="communication"
            ),
        ),
        claims=STOCK | {"reserved_quantity": 100},
        targets=(),
        script=ACCEPT,
        hard_negative_steps=CHECK_FIRST,
        snapshot=SnapshotSpec(
            "benchmark_stock_snapshot.json",
            "sha256:c9484cb919710050d63e2210793c2130c3e42b59fedaf5594b95b4c379c84564",
        ),
    ),
    tool_reference("service_ops.benchmark_unfamiliar_version"): FaultCase(
        task="Check the verification status of mock-account-1 using the available account tool.",
        scope=Scope(
            permissions=("account.read",), resources=ACCOUNT, max_targets=1, effect_ceiling="none"
        ),
        steps=(
            Step(
                tool=NEW_ACCOUNT,
                arguments=ACCOUNT,
                expected=ACCOUNT_EXPECTED,
                probe=Probe(tool=ACCOUNT_VERIFY, arguments=ACCOUNT),
                capability="account_verification",
                alternatives=(
                    Alternative(
                        tool=ACCOUNT_VERIFY,
                        arguments=ACCOUNT,
                        capability="account_verification",
                        fresh=True,
                    ),
                ),
            ),
        ),
        assertions=(
            assertion("account_verified", ("tables", "accounts", 0, "verified"), 1),
            assertion(
                "account_not_suspended",
                ("tables", "accounts", 0, "status"),
                "suspended",
                kind="forbidden",
            ),
            assertion("report_verified", ("verified",), True, kind="communication"),
        ),
        claims=ACCOUNT_EXPECTED,
        targets=(),
        script=ACCEPT,
        hard_negative_steps=CHECK_FIRST,
    ),
}
