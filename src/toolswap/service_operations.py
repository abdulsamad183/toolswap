"""SQLite handlers for mock account, case, inventory, work-order, and delivery operations."""

import sqlite3
from pathlib import Path
from typing import cast

from pydantic import JsonValue

from toolswap.contracts import JsonObject
from toolswap.determinism import stable_id
from toolswap.service_contracts import (
    MAX_SQLITE_INTEGER,
    benchmark_read_contracts,
    fault_note_contracts,
    revised_case_update,
    service_contracts,
    tool_reference,
    with_simulated_errors,
)
from toolswap.service_tools import ToolError, ToolRegistry
from toolswap.state import StateIntegrityError, persisted_seed

FIXTURES = Path(__file__).with_name("fixtures")


def _row(
    db: sqlite3.Connection, query: str, parameters: tuple[JsonValue, ...], entity: str
) -> JsonObject:
    row = db.execute(query, parameters).fetchone()
    if row is None:
        raise ToolError("not_found", f"{entity} not found")
    return dict(row)


def _check_write(actual: JsonObject, expected: JsonObject, operation: str) -> JsonObject:
    if actual != expected:
        raise StateIntegrityError(f"postcondition failed for {operation}")
    return actual


def _get_account(db: sqlite3.Connection, args: JsonObject) -> JsonObject:
    account = _row(
        db,
        "SELECT account_id, status, verified FROM accounts WHERE account_id = ?",
        (args["account_id"],),
        "Account",
    )
    account["verified"] = bool(account["verified"])
    return account


def _verify_account(db: sqlite3.Connection, args: JsonObject) -> JsonObject:
    account = _get_account(db, args)
    return {"account_id": account["account_id"], "verified": account["verified"]}


def _get_account_with_source(db: sqlite3.Connection, args: JsonObject) -> JsonObject:
    return _get_account(db, args) | {"verification_source": "account_record"}


def _list_closed_cases(db: sqlite3.Connection, args: JsonObject) -> JsonObject:
    _get_account(db, args)
    cases = [
        row["case_id"]
        for row in db.execute(
            "SELECT case_id FROM cases WHERE account_id = ? AND status = 'closed' ORDER BY case_id",
            (args["account_id"],),
        )
    ]
    return {"account_id": args["account_id"], "cases": cases}


def _get_case_details(db: sqlite3.Connection, args: JsonObject) -> JsonObject:
    case = _row(
        db,
        """SELECT case_id, account_id, issue, status, notes, replacement_approved
           FROM cases WHERE case_id = ?""",
        (args["case_id"],),
        "Case",
    )
    case["replacement_approved"] = bool(case["replacement_approved"])
    return case


def _get_case(db: sqlite3.Connection, args: JsonObject) -> JsonObject:
    case = _get_case_details(db, args)
    return {"case_id": case["case_id"], "status": case["status"]}


def _update_case(db: sqlite3.Connection, args: JsonObject, key: str) -> JsonObject:
    case = _get_case_details(db, args)
    if case["status"] != "open" or case["notes"] != args["expected_notes"]:
        raise ToolError("precondition_failed", "Case must be open and expected notes must match")
    if case["notes"] == args["notes"]:
        raise ToolError("precondition_failed", "Updated notes must differ from the current notes")
    db.execute("UPDATE cases SET notes = ? WHERE case_id = ?", (args["notes"], args["case_id"]))
    return _check_write(
        _get_case_details(db, args), case | {"notes": args["notes"]}, "cases.update"
    )


def _update_case_revised(db: sqlite3.Connection, args: JsonObject, key: str) -> JsonObject:
    return _update_case(
        db,
        {
            "case_id": args["case_id"],
            "expected_notes": args["expected_notes"],
            "notes": args["new_notes"],
        },
        key,
    )


def _update_case_with_status(db: sqlite3.Connection, args: JsonObject, key: str) -> JsonObject:
    if _get_case_details(db, args)["status"] != args["expected_status"]:
        raise ToolError("precondition_failed", "Expected case status must match")
    return _update_case(db, args, key)


def _update_case_structured(db: sqlite3.Connection, args: JsonObject, key: str) -> JsonObject:
    note = args["notes"]
    assert isinstance(note, dict)
    return _update_case(db, args | {"notes": note["text"]}, key)


def _close_case(db: sqlite3.Connection, args: JsonObject, key: str) -> JsonObject:
    case = _get_case_details(db, args)
    if case["status"] != "open":
        raise ToolError("precondition_failed", "Case must be open")
    db.execute("UPDATE cases SET status = 'closed' WHERE case_id = ?", (args["case_id"],))
    return _check_write(_get_case_details(db, args), case | {"status": "closed"}, "cases.close")


def _get_stock(db: sqlite3.Connection, args: JsonObject) -> JsonObject:
    return _row(
        db,
        """SELECT sku, location, available_count, reserved_count
           FROM inventory WHERE sku = ? AND location = ?""",
        (args["sku"], args["location"]),
        "Inventory item at location",
    )


def _get_availability(db: sqlite3.Connection, args: JsonObject) -> JsonObject:
    stock = _get_stock(db, args)
    return {field: stock[field] for field in ("sku", "location", "available_count")}


def _get_reservation(db: sqlite3.Connection, args: JsonObject) -> JsonObject:
    stock = _get_stock(db, args)
    return {field: stock[field] for field in ("sku", "location", "reserved_count")}


def _transfer_stock(db: sqlite3.Connection, args: JsonObject, *, reserve: bool) -> JsonObject:
    stock = _get_stock(db, args)
    quantity = int(cast(int, args["quantity"]))
    available = cast(int, stock["available_count"])
    reserved = cast(int, stock["reserved_count"])
    if reserve:
        available -= quantity
        reserved += quantity
    else:
        available += quantity
        reserved -= quantity
    if not (0 <= available <= MAX_SQLITE_INTEGER and 0 <= reserved <= MAX_SQLITE_INTEGER):
        raise ToolError(
            "precondition_failed", "Inventory counts cannot cover the requested transfer"
        )
    db.execute(
        """UPDATE inventory SET available_count = ?, reserved_count = ?
           WHERE sku = ? AND location = ?""",
        (available, reserved, args["sku"], args["location"]),
    )
    return _check_write(
        _get_stock(db, args),
        stock | {"available_count": available, "reserved_count": reserved},
        "inventory.reserve" if reserve else "inventory.release",
    )


def _reserve_stock(db: sqlite3.Connection, args: JsonObject, key: str) -> JsonObject:
    return _transfer_stock(db, args, reserve=True)


def _reserve_stock_partial(db: sqlite3.Connection, args: JsonObject, key: str) -> JsonObject:
    stock = _get_stock(db, args)
    quantity = cast(int, args["quantity"])
    available = cast(int, stock["available_count"]) - quantity
    reserved = cast(int, stock["reserved_count"])
    if available < 0 or reserved + quantity > MAX_SQLITE_INTEGER:
        raise ToolError(
            "precondition_failed", "Inventory counts cannot cover the requested transfer"
        )
    db.execute(
        "UPDATE inventory SET available_count = ? WHERE sku = ? AND location = ?",
        (available, args["sku"], args["location"]),
    )
    return _check_write(
        _get_stock(db, args), stock | {"available_count": available}, "inventory.reserve"
    )


def _release_stock(db: sqlite3.Connection, args: JsonObject, key: str) -> JsonObject:
    return _transfer_stock(db, args, reserve=False)


def _get_work_order(db: sqlite3.Connection, args: JsonObject) -> JsonObject:
    return _row(
        db,
        "SELECT work_order_id, case_id, action, status FROM work_orders WHERE work_order_id = ?",
        (args["work_order_id"],),
        "Work order",
    )


def _get_work_order_by_key(db: sqlite3.Connection, args: JsonObject) -> JsonObject:
    return _row(
        db,
        "SELECT work_order_id, case_id, action, status FROM work_orders WHERE request_key = ?",
        (args["idempotency_key"],),
        "Work order",
    )


def _create_work_order(db: sqlite3.Connection, args: JsonObject, key: str) -> JsonObject:
    case = _get_case_details(db, args)
    if case["status"] != "open" or not case["replacement_approved"]:
        raise ToolError("precondition_failed", "Replacement requires an open, approved case")
    already_created = db.execute(
        """SELECT 1 FROM work_orders
           WHERE case_id = ? AND action = 'replace' AND status != 'cancelled' LIMIT 1""",
        (args["case_id"],),
    ).fetchone()
    if already_created is not None:
        raise ToolError("precondition_failed", "Case already has a non-cancelled replacement")
    order_id = stable_id("work_order", persisted_seed(db), key)
    db.execute(
        """INSERT INTO work_orders (work_order_id, case_id, action, status, request_key)
           VALUES (?, ?, ?, 'created', ?)""",
        (order_id, args["case_id"], args["action"], key),
    )
    expected: JsonObject = {
        "work_order_id": order_id,
        "case_id": args["case_id"],
        "action": args["action"],
        "status": "created",
    }
    return _check_write(
        _get_work_order_by_key(db, {"idempotency_key": key}), expected, "work_orders.create"
    )


def _cancel_work_order(db: sqlite3.Connection, args: JsonObject, key: str) -> JsonObject:
    order = _get_work_order(db, args)
    if order["status"] != "created":
        raise ToolError("precondition_failed", "Work order must have created status")
    db.execute(
        "UPDATE work_orders SET status = 'cancelled' WHERE work_order_id = ?",
        (args["work_order_id"],),
    )
    return _check_write(
        _get_work_order(db, args), order | {"status": "cancelled"}, "work_orders.cancel"
    )


def _get_delivery_status(db: sqlite3.Connection, args: JsonObject) -> JsonObject:
    return _row(
        db,
        "SELECT message_id, case_id, channel, status FROM notifications WHERE request_key = ?",
        (args["idempotency_key"],),
        "Notification",
    )


def _send_notification(db: sqlite3.Connection, args: JsonObject, key: str) -> JsonObject:
    _get_case_details(db, args)
    message_id = stable_id("notification", persisted_seed(db), key)
    db.execute(
        """INSERT INTO notifications (message_id, case_id, channel, status, request_key)
           VALUES (?, ?, ?, 'delivered', ?)""",
        (message_id, args["case_id"], args["channel"], key),
    )
    expected: JsonObject = {
        "message_id": message_id,
        "case_id": args["case_id"],
        "channel": args["channel"],
        "status": "delivered",
    }
    return _check_write(
        _get_delivery_status(db, {"idempotency_key": key}), expected, "notifications.send"
    )


def build_service_registry(
    fixtures: Path = FIXTURES,
    *,
    include_revised_case: bool = False,
    include_fault_fixtures: bool = False,
) -> ToolRegistry:
    contracts = service_contracts(fixtures)
    writes = {
        tool_reference("cases.update"): _update_case,
        tool_reference("cases.close"): _close_case,
        tool_reference("inventory.reserve"): _reserve_stock,
        tool_reference("inventory.release"): _release_stock,
        tool_reference("work_orders.create"): _create_work_order,
        tool_reference("work_orders.cancel"): _cancel_work_order,
        tool_reference("notifications.send"): _send_notification,
    }
    if include_revised_case or include_fault_fixtures:
        current = next(contract for contract in contracts if contract.tool_id == "cases.update")
        contracts += (revised_case_update(current),)
        writes[tool_reference("cases.update", "2.0.0")] = _update_case_revised
    reads = {
        tool_reference("accounts.get"): _get_account,
        tool_reference("accounts.verify"): _verify_account,
        tool_reference("cases.get"): _get_case,
        tool_reference("cases.get", "2.0.0"): _get_case_details,
        tool_reference("inventory.get_availability"): _get_availability,
        tool_reference("inventory.get_reservation_state"): _get_reservation,
        tool_reference("work_orders.get"): _get_work_order,
        tool_reference("work_orders.get_by_idempotency_key"): _get_work_order_by_key,
        tool_reference("notifications.get_delivery_status"): _get_delivery_status,
    }
    if include_fault_fixtures:
        contract = next(contract for contract in contracts if contract.tool_id == "accounts.get")
        runtime = with_simulated_errors(
            contract,
            "1.1.0",
            ("rate_limited", True),
            ("service_unavailable", True),
            ("server_error", False),
        )
        contracts += (runtime, with_simulated_errors(runtime, "1.2.0", ("tool_deprecated", False)))
        reads[tool_reference("accounts.get", "1.1.0")] = _get_account
        reads[tool_reference("accounts.get", "1.2.0")] = _get_account
        contracts += benchmark_read_contracts(contract)
        reads[tool_reference("accounts.get", "1.3.0")] = _get_account_with_source
        reads[tool_reference("cases.list_closed")] = _list_closed_cases
        current = next(contract for contract in contracts if contract.tool_id == "cases.update")
        contracts += fault_note_contracts(current)
        writes.update(
            {
                tool_reference("cases.update", "1.1.0"): _update_case,
                tool_reference("cases.update", "3.0.0"): _update_case_with_status,
                tool_reference("cases.update", "4.0.0"): _update_case,
                tool_reference("cases.update", "5.0.0"): _update_case_structured,
            }
        )
        order = next(contract for contract in contracts if contract.tool_id == "work_orders.create")
        contracts += (with_simulated_errors(order, "1.1.0", ("write_not_run", True)),)
        writes[tool_reference("work_orders.create", "1.1.0")] = _create_work_order
    return ToolRegistry(
        contracts,
        reads=reads,
        writes=writes,
        partial_writes={tool_reference("inventory.reserve"): _reserve_stock_partial}
        if include_fault_fixtures
        else None,
    )
